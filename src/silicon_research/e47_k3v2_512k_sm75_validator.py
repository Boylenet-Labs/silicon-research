"""SILICON E47: Symmetric 2+1-bitplane K3V2 (84 B/kv) sm_75 512K CUDA validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe, ``mypy --strict`` clean) validator for the Operation SILICON
E47 Tesla T4 (``sm_75``) receipt packaged in Bundle 17
(``17_colab_t4_k3v2_512k_sm75_e47/``), validating the compiled Turing ``sm_75`` CUDA
kernel ``e47_k3v2_pack`` (``SignFWHT128`` + 3-bit Unbiased-IP keys [50 B] + 2-bit
L2/MMSE values [34 B] = ``84 B/kv``, exact byte-iso with ``E41`` ``e41_k2v3_pack``),
head-to-head paired ABBA latency against ``E41`` ``K2V3`` & ``K2V2``, live 32-layer
``512K`` physical VRAM residency on one 16 GB Tesla T4, and compiled-kernel real-LLM
attention quality on ``Qwen/Qwen2.5-1.5B-Instruct`` (``480`` attention heads across 8
non-overlapping ``4,096``-token WikiText-2 windows and 5 layers).

What this module independently verifies:
  * Exact verbatim receipt file SHA-256, internal canonical compact-ASCII
    ``receipt_sha256`` self-seal, recorded ``script_sha256``, and recorded
    ``cuda_source_sha256`` pins, plus ``BUNDLE_MANIFEST.json`` cross-checks (receipt,
    ``README.md``, companion validator, test suite, and all headline metrics) and
    fail-closed root ``SHA256SUMS.txt`` verification in ``--archived`` / ``--pinned``
    mode.
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict int64 & finite float parsing (rejecting ``NaN``/``Infinity``/overflow),
    unpaired UTF-16 surrogate rejection, bool-as-int/float rejection across all numeric
    fields, structural RFC1918 & Tailscale CGNAT IP scan on BOTH keys and values, and
    zero watt credit enforcement (rejecting any non-zero, bool, or non-numeric
    ``*credit*`` fields).
  * Hardware & provenance checks: Tesla T4 (``sm_75``), ``70.0 W +- 0.5 W`` power cap,
    ``15,360 MiB`` VRAM, ``SHA-256("SILICON-E39-RADEMACHER-128")`` 4-word Rademacher
    sign mask, exact quantizer constants (``0.586`` / ``0.9957``, ``50 + 34 = 84 B/kv``),
    and UTC timestamp monotonicity.
  * Suite 0: zero-default-0 PTXAS verification across all ``50/50`` pinned symbols
    (``0 B`` stack, ``0 B`` spill stores, ``0 B`` spill loads), runtime
    ``cudaFuncGetAttributes`` verification across all ``40/40`` pinned kernels
    (``local_bytes == 0``), and execution plan algebra (``ctas == 8 * num_splits``,
    ``waves``, ``spill_free``).
  * Suite 1: hardware LOP3/tile bijection probes (``64/64`` ``i2``, ``128/128`` ``i3``,
    ``4096/4096`` tiles, ``cos = 1.0`` CUDA vs PyTorch ref, ``q_rot`` max abs err
    ``0.0003824234``), ``6/6`` kernel-vs-dequantized-FP32 numerical parity cells
    (``L in {1K, 8K, 32K}``, ``M in {1, 16}``, ``max_abs_err <= 0.000617``, exact max
    ``0.000616312``), full-layer sanity, and ``20/20`` negative controls (including
    ``corrupt_k3_bitplane2_only`` proving the 3rd K3 ``hi1`` bitplane is live in CUDA).
  * Suite 2a: ``16/16`` single-layer paired ABBA speed sweep cells (``attn`` & ``layer``
    x ``32K/128K/256K/512K`` x ``M=1/16``) with palindrome schedule verification,
    bottom-up quantile-implied mean bounds / IQR / wall-event gap / projected tok/s /
    effective GB/s / peak-BW % / mJ/tok / speedup ratio re-derivation, recomputed-ratio
    and observed-resample bootstrap CI containment, and ``16/16`` ``K3V2`` median-time
    wins over byte-iso ``K2V3`` (``1`` clock-matched within ``+-10 MHz``, ``2``
    lower-clock, ``13`` higher-clock; ``13/16`` mean/wall/event wins reversing on the
    3 matched/lower-clock cells with symmetric SM clock telemetry).
  * Suite 2b: physical live 32-layer ``512K`` residency proof across all memory stages
    (NVML + ``cudaMemGetInfo`` + PyTorch allocated & reserved consistency), exact
    ``11,274,289,152 B`` (``10.500 GiB``) ``84 B/kv`` byte & peak-VRAM parity
    (``14,784.19 MiB`` NVML / ``14,336.88 MiB`` ``cudaMemGetInfo`` / ``575.81 MiB``
    free), zero post-free allocated & reserved VRAM leak, live 32L throughput
    re-derivation, and mandatory honest disclosures of sequential ``85 C`` thermal
    throttling on ``e41_k2v3_pack`` (``616.8 MHz``) and excluded ``2,004.0 MiB``
    untied FP16 ``embed_tokens`` + ``lm_head``.
  * Suite 3: compiled-kernel real ``Qwen/Qwen2.5-1.5B-Instruct`` quality proof (exact
    model & WikiText-2 pins, non-overlapping 8-window bounds, live SDPA capture parity,
    compiled-kernel vs Python FP32 simulator parity ``worst cos >= 0.9999995``,
    bottom-up per-layer -> aggregate & head-to-head re-derivation with strict
    positive-denominator checks, exact 2-bit-K identity between ``K2V3`` and ``K2V2``,
    ``40/40`` KL & logit-RMSE wins in both ``s0r0`` and ``s4r64``, and honest per-layer
    ``L0`` cosine/MSE nuance).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import hashlib
import hmac
import json
import math
import os
import posixpath
import re
import secrets
import stat
import statistics
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, NoReturn, Protocol, TextIO

__all__: tuple[str, ...] = (
    "ALL_HOLD_CODES",
    "ARM_BYTES_PER_KV",
    "ARM_ORDER",
    "BUNDLED_DIR_REL",
    "BUNDLED_MANIFEST_REL",
    "BUNDLED_README_REL",
    "BUNDLED_RECEIPT_REL",
    "COMPANION_ANALYZER_REL",
    "COMPANION_TEST_SUITE_REL",
    "DATASET_FILE",
    "DATASET_ID",
    "DATASET_SHA",
    "DATASET_TEXT_SHA256",
    "E47_EXPERIMENT_ID",
    "E47_SCHEMA_VERSION",
    "EXIT_ERROR",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXPECTED_BUNDLE_ID",
    "EXPECTED_CUDA_SOURCE_SHA256",
    "EXPECTED_E47_RECEIPT_FILE_SHA256",
    "EXPECTED_E47_RECEIPT_SHA256",
    "EXPECTED_E47_SCRIPT_SHA256",
    "EXPECTED_PTXAS_KERNELS",
    "EXPECTED_RADEMACHER_MASK_U32",
    "MANIFEST_SCHEMA",
    "MODE",
    "MODEL_ID",
    "MODEL_REVISION_SHA",
    "REPORT_SCHEMA",
    "S2A_CLOCK_MATCH_EPS_MHZ",
    "S2A_CLOCK_MATCH_TOL_MHZ",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "check_regular_directory",
    "default_bundle_dir",
    "default_manifest_path",
    "default_receipt_path",
    "load_receipt",
    "logical_bytes_1l",
    "main",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_archived_bundle17",
    "validate_bundle_dir",
    "validate_bundle_manifest",
    "validate_e47_receipt",
    "write_report",
)

REPORT_SCHEMA = "boylenet.silicon.e47.k3v2_512k_sm75_validator_report.v1"
MANIFEST_SCHEMA = "boylenet.silicon.bundle_manifest.v1"
EXPECTED_BUNDLE_ID = "BUNDLE-17-CLOUD-T4-E47-K3V2-512K-SM75"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

E47_SCHEMA_VERSION = "silicon.e47.k3v2_512k_sm75_t4.v1"
E47_EXPERIMENT_ID = "SILICON-E47-K3V2-512K-SM75-T4"
EXPECTED_VERDICT = "E47_K3V2_SM75_512K_VERIFIED"

BUNDLED_DIR_REL = Path("17_colab_t4_k3v2_512k_sm75_e47")
BUNDLED_MANIFEST_NAME = "BUNDLE_MANIFEST.json"
BUNDLED_README_NAME = "README.md"
BUNDLED_RECEIPT_NAME = "e47_k3v2_512k_sm75_t4_receipt.json"
BUNDLED_MANIFEST_REL = BUNDLED_DIR_REL / BUNDLED_MANIFEST_NAME
BUNDLED_README_REL = BUNDLED_DIR_REL / BUNDLED_README_NAME
BUNDLED_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_RECEIPT_NAME
COMPANION_ANALYZER_NAME = "e47_k3v2_512k_sm75_validator.py"
COMPANION_ANALYZER_REL = Path("src/silicon_research") / COMPANION_ANALYZER_NAME
COMPANION_TEST_SUITE_NAME = "test_bundle17_e47_validator.py"
COMPANION_TEST_SUITE_REL = Path("tests") / COMPANION_TEST_SUITE_NAME

EXPECTED_E47_SCRIPT_SHA256 = (
    "9911de34598074ea83456fa1a3b25d47864712b33a766e42e3f026fc2dc41018"
)
EXPECTED_E47_RECEIPT_FILE_SHA256 = (
    "2c6debf68d03f6aa3bf90b3af79fe3a7ff0d9725a9497f919f35e8cfe6f06358"
)
EXPECTED_E47_RECEIPT_SHA256 = (
    "b9f57e0fc1b6f805f8b1c589664962854458602b7044a602bd5c4e9a9d6bf976"
)
EXPECTED_CUDA_SOURCE_SHA256 = (
    "6a5dd3d01ab4d4ce7b3d3664f9e8533a81d0c5eccb897fae35ad9c395948a865"
)

MAX_BYTES = 4 << 20  # 4 MiB ceiling
MAX_DEPTH = 64
MAX_STRING = 8192
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY: tuple[int, int] = (7, 5)
T4_MEMORY_TOTAL_MIB = 15360
T4_NUM_SM = 40
T4_POWER_LIMIT_W = 70.0
T4_POWER_LIMIT_TOL_W = 0.5
T4_PEAK_GB_S = 320.0
S2A_CLOCK_MATCH_TOL_MHZ = 10.0
S2A_CLOCK_MATCH_EPS_MHZ = 1e-9

# Llama-3-8B single-layer / 32-layer geometry for Suites 0, 1, 2
D_MODEL = 4096
H_Q = 32
H_KV = 8
HEAD_DIM = 128
D_FF = 14336
GROUP_SIZE = 128
N_QKV = D_MODEL + 2 * H_KV * HEAD_DIM  # 6144
N_LAYERS = 32
SEQ_LEN_512K = 524288
FP16_UNTIED_EMB_LM_MIB = 2004.0  # 2 * 128256 * 4096 * 2 / 2**20


@dataclasses.dataclass(frozen=True)
class _QuantizerSpec:
    opt_delta_3bit: float
    opt_delta_2bit: float
    k3_levels: tuple[int, ...]
    v2_levels: tuple[int, ...]
    k3_bytes_per_row: int
    v2_bytes_per_row: int
    total_bytes_per_kv: int


@dataclasses.dataclass(frozen=True)
class _Suite3Spec:
    model_id: str
    revision_sha: str
    num_parameters: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    target_layers: tuple[int, ...]
    layer_keys: tuple[str, ...]
    num_windows: int
    seq_len: int
    sink_tokens: int
    recent_tokens: int
    dataset_id: str
    dataset_file: str
    dataset_sha: str
    dataset_text_sha256: str

    @property
    def prefill_total(self) -> int:
        return self.seq_len + self.sink_tokens + self.recent_tokens

    @property
    def total_pairs(self) -> int:
        return self.num_windows * len(self.target_layers)

    @property
    def total_heads(self) -> int:
        return self.total_pairs * self.num_attention_heads


_QUANT_SPEC = _QuantizerSpec(
    opt_delta_3bit=0.586,
    opt_delta_2bit=0.9957,
    k3_levels=(-7, -5, -3, -1, 1, 3, 5, 7),
    v2_levels=(-3, -1, 1, 3),
    k3_bytes_per_row=50,
    v2_bytes_per_row=34,
    total_bytes_per_kv=84,
)

_SUITE3_SPEC = _Suite3Spec(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    revision_sha="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    num_parameters=1543714304,
    num_hidden_layers=28,
    num_attention_heads=12,
    num_key_value_heads=2,
    head_dim=128,
    target_layers=(0, 7, 14, 21, 27),
    layer_keys=("L0", "L7", "L14", "L21", "L27"),
    num_windows=8,
    seq_len=4096,
    sink_tokens=4,
    recent_tokens=64,
    dataset_id="Salesforce/wikitext",
    dataset_file="wikitext-2-raw-v1/test-00000-of-00001.parquet",
    dataset_sha="b08601e04326c79dfdd32d625aee71d232d685c3",
    dataset_text_sha256=(
        "430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9"
    ),
)

MODEL_ID = _SUITE3_SPEC.model_id
MODEL_REVISION_SHA = _SUITE3_SPEC.revision_sha
DATASET_ID = _SUITE3_SPEC.dataset_id
DATASET_FILE = _SUITE3_SPEC.dataset_file
DATASET_SHA = _SUITE3_SPEC.dataset_sha
DATASET_TEXT_SHA256 = _SUITE3_SPEC.dataset_text_sha256

ARM_ORDER: tuple[str, ...] = ("e47_k3v2_pack", "e41_k2v3_pack", "e41_k2v2_pack")
ARM_BYTES_PER_KV: Mapping[str, int] = MappingProxyType(
    {
        "e47_k3v2_pack": 84,
        "e41_k2v3_pack": 84,
        "e41_k2v2_pack": 68,
    }
)

RADEMACHER_SEED_LABEL = b"SILICON-E39-RADEMACHER-128"
_RAD_DIGEST = hashlib.sha256(RADEMACHER_SEED_LABEL).digest()
EXPECTED_RADEMACHER_MASK_U32: tuple[str, ...] = tuple(
    hex(int.from_bytes(_RAD_DIGEST[i : i + 4], "little")) for i in range(0, 16, 4)
)

EXPECTED_PTXAS_KERNELS: frozenset[str] = frozenset(
    {
        "_Z30reduce_splitk_attn_fp16_kernelPKfS0_S0_P6__halfi",
        "_ZN3e3721reduce_sk2_res_kernelILb1EEEvPKfPK6__halfPS3_i",
        "_ZN3e3722mma_linear_pipe_kernelILi2ELb0ELb1EEEvPK6__halfPK5uint4S3_S3_Pviiii",
        "_ZN3e3729simt_persistent_linear_kernelILi1ELi14336ELi128ELi2ELb1EEEvPK6__halfPK5uint4S3_S3_PS1_i",
        "_ZN3e3823simt_rmsnorm_qkv_kernelILi1ELi4096ELi4EEEvPK6__halfPK5uint4S3_PS1_if",
        "_ZN3e3826simt_proj_res_rmssq_kernelILi1ELi4096ELi4EEEvPK6__halfPK5uint4S3_S3_PS1_Pfi",
        "_ZN3e3826simt_rmsnorm_swiglu_kernelILi1ELi4096ELi4EEEvPK6__halfPKfPK5uint4S3_S8_S3_PS1_if",
        "_ZN3e3827mma_rmsnorm_qkv_pipe_kernelILi2EEEvPK6__halfPK5uint4S3_PS1_iiif",
        "_ZN3e3827reduce_sk2_res_rmssq_kernelEPKfPK6__halfPS2_Pfi",
        "_ZN3e3830mma_rmsnorm_swiglu_pipe_kernelEPK6__halfPKfPK5uint4S2_S7_S2_PS0_iiif",
        "_ZN3e3834reduce_splitk_attn_zero_rms_kernelEPKfS1_S1_P6__halfPfii",
        "_ZN3e4722dequant_i2_rows_kernelEPKjPK6__halfPfi",
        "_ZN3e4723rotate_rows_fp16_kernelILb0ELb0ELb0EEEvPK6__halfPS1_i",
        "_ZN3e4723rotate_rows_fp16_kernelILb0ELb1ELb0EEEvPK6__halfPS1_i",
        "_ZN3e4723rotate_rows_fp16_kernelILb1ELb1ELb0EEEvPK6__halfPS1_i",
        "_ZN3e4723rotate_rows_fp16_kernelILb1ELb1ELb1EEEvPK6__halfPS1_i",
        "_ZN3e4724fill_zero_mean_w4_kernelEPjmj",
        "_ZN3e4726quantize_rows_batch_kernelILb0ELb0ELi0EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb0ELb0ELi1EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb0ELb0ELi2EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb0ELb0ELi3EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb0ELb0ELi4EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb0ELb0ELi5EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb1ELb1ELi0EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb1ELb1ELi1EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb1ELb1ELi2EEEvPK6__halfPvPS1_i",
        "_ZN3e4726quantize_rows_batch_kernelILb1ELb1ELi3EEEvPK6__halfPvPS1_i",
        "_ZN3e4727unpack_i2_lop3_probe_kernelEP6__half",
        "_ZN3e4727unpack_i2_tile_probe_kernelEPK5uint2P6__half",
        "_ZN3e4727unpack_i3_lop3_probe_kernelEP6__half",
        "_ZN3e4727unpack_i3_tile_probe_kernelEPK5uint4P6__half",
        "_ZN3e4728dequant_i3_tiled_rows_kernelEPK5uint4PK6__halfPfi",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi1ELi4ELi2ELb0ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi1ELi4ELi2ELb0ELb1EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi1ELi4ELi2ELb1ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi1ELi4ELi3ELb0ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi1ELi4ELi3ELb0ELb1EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi1ELi4ELi3ELb1ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi2ELi2ELi2ELb0ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi2ELi2ELi2ELb0ELb1EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi2ELi2ELi2ELb1ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi2ELi2ELi3ELb0ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi2ELi2ELi3ELb0ELb1EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi2ELi2ELi3ELb1ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi4ELi1ELi2ELb0ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi4ELi1ELi2ELb0ELb1EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4728gqa_sym_kv_mma_stage1_kernelILi4ELi1ELi2ELb1ELb0EEEvPK6__halfPKvS3_S5_S3_PfS6_S6_iiiif",
        "_ZN3e4733sign_fwht128_sym_qkv_1warp_kernelILb0ELb0EEEvPK6__halfPS1_PvS4_S5_S4_i",
        "_ZN3e4733sign_fwht128_sym_qkv_1warp_kernelILb0ELb1EEEvPK6__halfPS1_PvS4_S5_S4_i",
        "_ZN3e4733sign_fwht128_sym_qkv_1warp_kernelILb1ELb0EEEvPK6__halfPS1_PvS4_S5_S4_i",
    }
)

_EXPECTED_RUNTIME_GROUPS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "e47_k3v2_attn_kernels": frozenset(
            {
                "e47_k3v2<1,4> 3/SM",
                "e47_k3v2<1,4> 2/SM",
                "e47_k3v2<2,2> 3/SM",
                "e47_k3v2<2,2> 2/SM",
                "e47_k3v2<4,1> 2/SM",
            }
        ),
        "e41_k2v3_attn_kernels": frozenset(
            {
                "e41_k2v3<1,4> 3/SM",
                "e41_k2v3<1,4> 2/SM",
                "e41_k2v3<2,2> 3/SM",
                "e41_k2v3<2,2> 2/SM",
                "e41_k2v3<4,1> 2/SM",
            }
        ),
        "e41_k2v2_attn_kernels": frozenset(
            {
                "e41_k2v2<1,4> 3/SM",
                "e41_k2v2<1,4> 2/SM",
                "e41_k2v2<2,2> 3/SM",
                "e41_k2v2<2,2> 2/SM",
                "e41_k2v2<4,1> 2/SM",
            }
        ),
        "aux_and_layer_kernels": frozenset(
            {
                "reduce_splitk_attn_fp16",
                "e38_reduce_splitk_attn_zero_rms",
                "e47_sign_fwht128_k3v2_1warp",
                "e41_sign_fwht128_k2v3_1warp",
                "e41_sign_fwht128_k2v2_1warp",
                "e47_quantize_rows_k3_uip",
                "e47_quantize_rows_v3_mmse",
                "e47_quantize_rows_k2_uip",
                "e47_quantize_rows_v2_mmse",
                "e47_rotate_rows_sign_fwht",
                "e47_rotate_rows_alt_seed",
                "e47_dequant_i3_tiled_rows",
                "e47_dequant_i2_rows",
                "e38_simt_rmsnorm_qkv_m1",
                "e38_mma_rmsnorm_qkv_s2",
                "e38_simt_proj_res_rmssq_m1",
                "e37_mma_linear_pipe_sk2",
                "e38_reduce_sk2_res_rmssq",
                "e38_simt_rmsnorm_swiglu_m1",
                "e38_mma_rmsnorm_swiglu_s1",
                "e37_simt_down_m1_k14336_res",
                "e37_reduce_sk2_res",
                "e47_unpack_i3_lop3_probe",
                "e47_unpack_i3_tile_probe",
                "e47_fill_zero_mean_w4",
            }
        ),
    }
)

_ARM_TO_RUNTIME_GROUP: Mapping[str, str] = MappingProxyType(
    {
        "e47_k3v2_pack": "e47_k3v2_attn_kernels",
        "e41_k2v3_pack": "e41_k2v3_attn_kernels",
        "e41_k2v2_pack": "e41_k2v2_attn_kernels",
    }
)

_CROSS_DOMAIN_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E47_SIMULATION_ONLY",
        "E47_STATUS_NOT_COMPLETE",
        "E47_VERDICT_NOT_VERIFIED",
        "E47_QUANTIZER_CONSTANTS_MISMATCH",
        "E47_HW_NOT_TESLA_T4",
        "E47_NOT_SM75",
        "E47_HW_POWER_LIMIT_NOT_70W",
        "E47_HW_VRAM_MISMATCH",
    }
)

_SUITE0_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E47_SUITE0_PTXAS_SPILLS_DETECTED",
        "E47_SUITE0_RUNTIME_LOCAL_BYTES_NONZERO",
        "E47_SUITE0_PLAN_NOT_SPILL_FREE",
        "E47_SUITE0_FAILED",
    }
)

_SUITE1_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E47_SUITE1_HARDWARE_PROBES_FAILED",
        "E47_SUITE1_EXACTNESS_GRID_FAILED",
        "E47_SUITE1_FULL_LAYER_NONFINITE",
        "E47_SUITE1_NEGATIVE_CONTROLS_FAILED",
    }
)

_SUITE2A_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E47_SUITE2A_NONFINITE",
        "E47_SUITE2A_WALL_EVENT_GAP_HIGH",
        "E47_SUITE2A_K3V2_VS_K2V3_NOT_16_OF_16",
    }
)

_SUITE2B_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E47_SUITE2B_LIVE_512K_FAILED",
        "E47_SUITE2B_K2V2_FAILED",
        "E47_SUITE2B_84B_VRAM_PARITY_MISMATCH",
        "E47_SUITE2B_VRAM_LEAK",
    }
)

_SUITE3_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E47_SUITE3_MODEL_MISMATCH",
        "E47_SUITE3_DATASET_MISMATCH",
        "E47_SUITE3_WINDOWS_OVERLAP",
        "E47_SUITE3_CAPTURE_PARITY_FAILED",
        "E47_SUITE3_S0R0_K3V2_QUALITY_WIN_FAILED",
        "E47_SUITE3_S4R64_K3V2_QUALITY_WIN_FAILED",
        "E47_SUITE3_S0R0_PYSIM_PARITY_FAILED",
        "E47_SUITE3_S4R64_PYSIM_PARITY_FAILED",
    }
)

ALL_HOLD_CODES: frozenset[str] = (
    _CROSS_DOMAIN_HOLD_CODES
    | _SUITE0_HOLD_CODES
    | _SUITE1_HOLD_CODES
    | _SUITE2A_HOLD_CODES
    | _SUITE2B_HOLD_CODES
    | _SUITE3_HOLD_CODES
)

# ---------------------------------------------------------------- exact key sets
_TOP_FIELDS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "started_utc",
        "simulation_only",
        "status",
        "verdict",
        "script_sha256",
        "script_sha256_source",
        "cuda_source_sha256",
        "rademacher_mask_u32",
        "quantizer_constants",
        "arms",
        "hardware",
        "suite0_ptxas_and_runtime_spill_proof",
        "suite1_exactness_and_negative_controls",
        "suite2_speed_and_live_512k_residency",
        "suite3_real_llm_compiled_kernel_quality",
        "total_wall_s",
        "hardware_end",
        "finished_utc",
        "receipt_sha256",
    }
)

_QUANT_CONST_FIELDS = frozenset(
    {
        "opt_delta_3bit",
        "opt_delta_2bit",
        "k3_levels",
        "v2_levels",
        "k3_scale_mode",
        "v2_scale_mode",
        "k3_bytes_per_row",
        "v2_bytes_per_row",
        "total_bytes_per_kv",
        "byte_iso_with_e41_k2v3",
    }
)

_HW_FIELDS = frozenset(
    {
        "gpu_name",
        "driver_version",
        "gpu_uuid_sha8",
        "memory_total_mib",
        "power_limit_w",
        "temp_c_at_start",
        "sm_clock_mhz_at_start",
        "compute_capability",
        "cuda_version_torch",
        "torch_version",
        "nvcc_version",
        "python_version",
    }
)

_HW_END_FIELDS = frozenset({"temp_c", "sm_clock_mhz", "memory"})

_MEM_SNAP_FIELDS = frozenset(
    {
        "nvml",
        "cuda_mem_get_info",
        "torch_allocated_mib",
        "torch_reserved_mib",
    }
)

_MEM_TRIPLE_FIELDS = frozenset({"used_mib", "free_mib", "total_mib"})

_S0_FIELDS = frozenset({"nvcc_build", "runtime_attributes", "pass"})

_NVCC_BUILD_FIELDS = frozenset(
    {
        "flags",
        "seconds",
        "num_ptxas_kernels",
        "total_stack_bytes",
        "total_spill_store_bytes",
        "total_spill_load_bytes",
        "total_spill_bytes",
        "zero_register_spills",
        "ptxas",
    }
)

_PTXAS_ENTRY_FIELDS = frozenset(
    {
        "stack_bytes",
        "spill_store_bytes",
        "spill_load_bytes",
        "registers",
        "smem_bytes",
    }
)

_RT_ATTRS_FIELDS = frozenset(
    {
        "num_sm",
        "num_runtime_kernels_audited",
        "all_kernels_local_bytes_zero",
        "e47_k3v2_attn_kernels",
        "e41_k2v3_attn_kernels",
        "e41_k2v2_attn_kernels",
        "aux_and_layer_kernels",
        "plan",
    }
)

_RT_KERNEL_FIELDS = frozenset(
    {"registers", "shared_bytes", "local_bytes", "max_blocks_per_sm"}
)

_PLAN_M_KEYS = frozenset({"1", "2", "4", "8", "16"})
_PLAN_ENTRY_FIELDS = frozenset(
    {"attn_kernel", "num_splits", "ctas", "waves", "spill_free"}
)

_S1_FIELDS = frozenset(
    {
        "hardware_probes",
        "exactness_grid",
        "full_layer_k3v2_sanity",
        "negative_controls",
        "num_negative_controls",
        "all_negative_controls_rejected",
        "pass",
    }
)

_S1_PROBES_FIELDS = frozenset(
    {
        "sign_hadamard_orthogonality_err",
        "i2_lop3_unpack_exact",
        "i2_lop3_wrong_bias_exact",
        "i3_lop3_unpack_exact",
        "i3_lop3_wrong_bias_exact",
        "i2_tile_4096_exact",
        "i3_tile_4096_exact",
        "k3_bytes_per_row",
        "v2_bytes_per_row",
        "k3v2_total_bytes_per_kv",
        "kv_512k_32l_8h_gib",
        "k3_uip_cuda_vs_pytorch_ref",
        "v2_mmse_cuda_vs_pytorch_ref",
        "sign_fwht_1warp_q_rot",
        "sign_fwht_1warp_k3_uip_vs_py",
        "sign_fwht_1warp_v2_l2_vs_py",
        "pass",
    }
)

_TENSOR_CMP_FIELDS = frozenset({"finite", "cosine", "max_abs_err", "mse", "rel_l2_err"})

_S1_GRID_CELLS: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "L1024_M1": (1024, 1),
        "L1024_M16": (1024, 16),
        "L8192_M1": (8192, 1),
        "L8192_M16": (8192, 16),
        "L32768_M1": (32768, 1),
        "L32768_M16": (32768, 16),
    }
)

_S1_GRID_CELL_FIELDS = frozenset(
    {
        "seq_len",
        "M",
        "pass",
        "e47_k3v2_vs_deq_fp32_ref",
        "e41_k2v3_vs_deq_fp32_ref",
        "e41_k2v2_vs_deq_fp32_ref",
        "e47_k3v2_vs_unquant_fp32",
        "e41_k2v3_vs_unquant_fp32",
        "e41_k2v2_vs_unquant_fp32",
    }
)

_S1_SANITY_CELLS = frozenset({"L8192_M1", "L8192_M16"})
_S1_SANITY_ENTRY_FIELDS = frozenset({"finite", "output_rms"})

_S1_NEG_FIELDS = frozenset(
    {"cell", "control", "metrics_vs_ref", "failed_accuracy_check_as_expected"}
)
_S1_NEG_CELLS: tuple[str, ...] = ("L8192_M1", "L8192_M16", "L32768_M1", "L32768_M16")
_S1_NEG_CONTROLS: tuple[str, ...] = (
    "corrupt_k3_bitplane2_only",
    "zero_k3_scale",
    "zero_v2_scale",
    "wrong_rademacher_sign_seed",
    "negated_v2_scale",
)

_S2_FIELDS = frozenset({"single_layer_sweep", "live_32layer_512k_residency", "pass"})
_S2A_FIELDS = frozenset({"burn_in", "sweep"})
_S2A_BURN_FIELDS = frozenset(
    {
        "seconds",
        "temp_c_start",
        "temp_c_end",
        "sm_clock_mhz",
        "energy_counter",
        "use_energy_counter",
    }
)
_S2A_KINDS: tuple[str, ...] = ("attn", "layer")
_S2A_SEQ_TAGS: Mapping[str, int] = MappingProxyType(
    {
        "32k": 32768,
        "128k": 131072,
        "256k": 262144,
        "512k": 524288,
    }
)
_S2A_M_TAGS: Mapping[str, int] = MappingProxyType({"M1": 1, "M16": 16})
_S2A_CELL_FIELDS = frozenset({"seq_len", "M", "schedule", "arms", "comparisons"})
_S2A_ARM_FIELDS = frozenset(
    {
        "n",
        "median_ms",
        "iqr_ms",
        "p25_ms",
        "p75_ms",
        "p95_ms",
        "mean_ms",
        "min_ms",
        "max_ms",
        "wall_ms",
        "event_ms",
        "wall_vs_event_gap_pct",
        "tok_s_1L_x32_projected_median",
        "tok_s_1L_x32_projected_wall",
        "effective_bw_gb_s",
        "pct_t4_peak_bw",
        "sm_clock_mhz",
        "temp_c_max",
        "avg_power_w",
        "mj_per_tok_32L",
        "all_finite",
    }
)
_S2A_CMP_KEYS = frozenset({"k3v2_vs_k2v3_speedup", "k3v2_vs_k2v2_speedup"})
_S2A_CMP_ENTRY_FIELDS = frozenset({"ratio_median", "ci95"})

_S2B_FIELDS = frozenset(
    {
        "seq_len",
        "num_layers",
        "stage_0_baseline",
        "stage_1_weights_32l_allocated",
        "arms",
        "stage_6_post_free_all",
    }
)
_S2B_ARM_FIELDS = frozenset(
    {
        "fits_live_16gb_t4",
        "all_finite",
        "bytes_per_kv",
        "kv_cache_32L_exact_bytes",
        "kv_cache_32L_exact_gib",
        "memory_stages",
        "live_32L_decode_512k",
    }
)
_S2B_MEM_STAGE_KEYS = frozenset(
    {
        "pre_arm",
        "post_alloc_kv_512k",
        "peak_decode_M1",
        "peak_decode_M16",
        "post_free_kv",
    }
)
_S2B_RUN_FIELDS = frozenset(
    {
        "n",
        "median_ms",
        "iqr_ms",
        "p25_ms",
        "p75_ms",
        "p95_ms",
        "mean_ms",
        "min_ms",
        "max_ms",
        "wall_ms_32L_live",
        "tok_s_32L_live_median",
        "tok_s_32L_live_wall",
        "output_finite",
        "output_rms",
        "sm_clock_mhz",
        "temp_c_max",
        "avg_power_w",
    }
)

_S3_FIELDS = frozenset(
    {
        "model",
        "dataset",
        "num_windows",
        "window_starts",
        "seq_len_quantized",
        "capture_verification_window0",
        "regimes",
        "pass",
    }
)
_S3_MODEL_FIELDS = frozenset(
    {
        "model_id",
        "revision_sha",
        "num_parameters",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "target_layers",
    }
)
_S3_DATASET_FIELDS = frozenset(
    {"dataset_id", "dataset_file", "dataset_sha", "text_sha256"}
)
_S3_CAPTURE_FIELDS = frozenset({"min_cosine_vs_live_sdpa", "per_layer"})
_S3_CAPTURE_ROW_FIELDS = frozenset(
    {"layer", "finite", "cosine", "max_abs_err", "mse", "rel_l2_err"}
)
_S3_REGIME_KEYS: tuple[str, ...] = ("s0r0_pure_kernel", "s4r64_hybrid_kernel")
_S3_REGIME_FIELDS = frozenset({"per_layer", "aggregate", "k3v2_vs_k2v3_head_to_head"})
_S3_LAYER_METRICS: tuple[str, ...] = (
    "logit_mae",
    "logit_rmse",
    "softmax_kl",
    "softmax_l1",
    "attn_out_cosine",
    "attn_out_mse",
    "attn_out_rel_l2",
    "kernel_vs_deq_fp32_cosine",
    "kernel_vs_deq_fp32_max_abs_err",
    "kernel_vs_pysim_cosine",
    "kernel_vs_pysim_max_abs_err",
    "kernel_vs_pysim_rel_l2",
)
_S3_LAYER_METRIC_FIELDS = frozenset(_S3_LAYER_METRICS)
_S3_AGG_METRIC_FIELDS = _S3_LAYER_METRIC_FIELDS | frozenset(
    {"worst_kernel_vs_pysim_cosine", "max_kernel_vs_pysim_abs_err"}
)
_S3_H2H_FIELDS = frozenset(
    {
        "total_layer_window_pairs",
        "k3v2_wins_softmax_kl",
        "k3v2_wins_logit_rmse",
        "k3v2_wins_attn_out_cosine",
        "k3v2_wins_attn_out_mse",
        "kl_reduction_ratio_k2v3_over_k3v2",
        "mse_reduction_ratio_k2v3_over_k3v2",
        "delta_cosine_k3v2_minus_k2v3",
        "k3v2_strictly_beats_k2v3_on_kl_cos_mse",
    }
)

_README_DOC_FIELDS = frozenset({"filename", "bundled_path", "bytes", "sha256"})
_MANIFEST_QUANT_FIELDS = frozenset(
    {
        "opt_delta_3bit",
        "opt_delta_2bit",
        "k3_bytes_per_row",
        "v2_bytes_per_row",
        "total_bytes_per_kv",
        "byte_iso_with_e41_k2v3",
    }
)
_COMPANION_ANALYZER_FIELDS = frozenset(
    {
        "filename",
        "repo_relative_path",
        "bytes",
        "sha256",
        "role",
        "evidence_class",
        "test_suite",
        "test_suite_bytes",
        "test_suite_sha256",
        "notes",
    }
)

_SHA_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_HEX8_RE = re.compile(r"[0-9a-f]{8}", re.ASCII)
_HEX_U32_RE = re.compile(r"0[xX][0-9a-fA-F]{1,8}", re.ASCII)
_UTC_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", re.ASCII
)
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_RFC1918_RE = re.compile(
    r"(?<![0-9.])(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")(?![0-9.])"
)
_TAILSCALE_RE = re.compile(
    r"(?<![0-9.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![0-9.])"
)

_LAYER_W4_PARAMS = (
    N_QKV * D_MODEL + D_MODEL * D_MODEL + 2 * D_FF * D_MODEL + D_MODEL * D_FF
)
_LAYER_WEIGHT_BYTES = (
    _LAYER_W4_PARAMS // 2 + (_LAYER_W4_PARAMS // GROUP_SIZE) * 2 + 2 * D_MODEL * 2
)


def default_bundle_dir(repo_root: str | os.PathLike[str] | None = None) -> Path:
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    return root / BUNDLED_DIR_REL


def default_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_RECEIPT_NAME


def default_manifest_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / BUNDLED_MANIFEST_NAME


class ValidationError(ValueError):
    """Refused/malformed/tampered/contradictory input or output path (CLI exit 2)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _fail(code: str, detail: str) -> NoReturn:
    raise ValidationError(code, detail)


def logical_bytes_1l(suite_kind: str, seq_len: int, arm_name: str) -> int:
    """Exact logical bytes read per single layer for Suite 2a roofline BW checks."""
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        _fail("BAD_RANGE", f"seq_len must be a positive int, got {seq_len!r}")
    if arm_name not in ARM_BYTES_PER_KV:
        _fail("BAD_ARM", f"unknown arm {arm_name!r}")
    kv = H_KV * seq_len * ARM_BYTES_PER_KV[arm_name]
    if suite_kind == "attn":
        return kv
    if suite_kind == "layer":
        return kv + _LAYER_WEIGHT_BYTES
    _fail("BAD_KIND", f"unknown Suite 2a kind {suite_kind!r}")


# ---------------------------------------------------------------- canonical
def canonical_json(doc: Mapping[str, Any], exclude_key: str | None = None) -> bytes:
    """Deterministic ASCII JSON representation used for ``receipt_sha256`` self-seals."""
    payload = {k: v for k, v in doc.items() if k != exclude_key}
    try:
        text = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        _fail("BAD_JSON", f"cannot canonically serialize: {exc}")
    return text.encode("ascii")


def canonical_sha256(doc: Mapping[str, Any], exclude_key: str | None = None) -> str:
    return hashlib.sha256(canonical_json(doc, exclude_key=exclude_key)).hexdigest()


# ---------------------------------------------------------------- strict I/O
def _read_regular_file(path: str | os.PathLike[str]) -> tuple[bytes, tuple[int, int]]:
    """Read a regular, non-symlink file up to MAX_BYTES; return (bytes, (st_dev, st_ino))."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                _fail("NOT_REGULAR_FILE", str(path))
            chunks: list[bytes] = []
            size = 0
            while size <= MAX_BYTES and (chunk := os.read(fd, 65536)):
                chunks.append(chunk)
                size += len(chunk)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            _fail("SYMLINK_REFUSED", str(path))
        _fail("UNREADABLE", f"{path}: {exc.strerror}")
    except ValueError as exc:
        if isinstance(exc, ValidationError):
            raise
        _fail("UNREADABLE", f"{path!r}: {exc}")
    raw = b"".join(chunks)
    if len(raw) > MAX_BYTES:
        _fail("TOO_LARGE", f"{path} exceeds {MAX_BYTES} bytes")
    return raw, (info.st_dev, info.st_ino)


def check_regular_directory(path: str | os.PathLike[str]) -> Path:
    """Confirm ``path`` is a real, non-symlink directory."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
        os.close(fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            _fail("SYMLINK_REFUSED", str(path))
        if exc.errno == errno.ENOTDIR:
            try:
                if stat.S_ISLNK(os.lstat(path).st_mode):
                    _fail("SYMLINK_REFUSED", str(path))
            except OSError:
                pass
        _fail("UNREADABLE", f"{path}: {exc.strerror}")
    except ValueError as exc:
        _fail("UNREADABLE", f"{path!r}: {exc}")
    return Path(path)


def _check_depth(text: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                _fail("TOO_DEEP", f"nesting exceeds {MAX_DEPTH}")
        elif char in "]}":
            depth -= 1


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            _fail("DUPLICATE_KEY", repr(key[:MAX_STRING]))
        out[key] = value
    return out


def _parse_int(token: str) -> int:
    if (
        len(token.lstrip("-")) > 19
        or not INT64_MIN <= (value := int(token)) <= INT64_MAX
    ):
        _fail("INT_OUT_OF_RANGE", "integer outside int64")
    return value


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        _fail("NON_FINITE", f"non-finite float token {token!r}")
    return value


def _parse_constant(token: str) -> NoReturn:
    _fail("NON_FINITE", f"{token} is not valid JSON")


def parse_receipt(raw: bytes) -> dict[str, Any]:
    """Parse JSON bytes strictly without admitting NaN/Inf, surrogates, or dup keys."""
    if len(raw) > MAX_BYTES:
        _fail("TOO_LARGE", f"receipt exceeds {MAX_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_UTF8", "receipt is not valid UTF-8")
    _check_depth(text)
    try:
        doc = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_int,
            parse_float=_parse_float,
            parse_constant=_parse_constant,
        )
    except json.JSONDecodeError as exc:
        _fail("BAD_JSON", str(exc))
    if not isinstance(doc, dict):
        _fail("NOT_OBJECT", "top level must be a JSON object")
    return doc


def load_receipt(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], str, int, tuple[int, int]]:
    """Read and strictly parse a JSON file; return (doc, file_sha256, nbytes, (dev, ino))."""
    raw, identity = _read_regular_file(path)
    return parse_receipt(raw), hashlib.sha256(raw).hexdigest(), len(raw), identity


def _hash_archived_file(root: Path, rel: Path) -> tuple[str, Path, tuple[int, int]]:
    """Read and SHA-256 hash a required archived Bundle 17 file under ``root``."""
    fpath = root / rel
    try:
        os.lstat(fpath)
    except FileNotFoundError:
        _fail(
            "MANIFEST_MISMATCH",
            f"missing required archived Bundle 17 file: {rel.as_posix()}",
        )
    except OSError as exc:
        _fail("UNREADABLE", f"{fpath}: {exc.strerror}")
    raw, identity = _read_regular_file(fpath)
    return hashlib.sha256(raw).hexdigest(), fpath, identity


def _verify_root_sha256sums(
    root: Path,
    expected_digests: Mapping[str, str],
) -> tuple[bool, Path, tuple[int, int]]:
    """Verify root ``SHA256SUMS.txt`` strictly; fail closed if missing, symlinked, or malformed."""
    sums_path = root / "SHA256SUMS.txt"
    try:
        os.lstat(sums_path)
    except FileNotFoundError:
        _fail("MANIFEST_MISMATCH", f"missing required root manifest: {sums_path}")
    except OSError as exc:
        _fail("UNREADABLE", f"{sums_path}: {exc.strerror}")
    raw, sums_id = _read_regular_file(sums_path)
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        _fail("MANIFEST_MISMATCH", "SHA256SUMS.txt must be pure ASCII")
    if "\r" in text:
        _fail("MANIFEST_MISMATCH", "SHA256SUMS.txt must use LF (\\n) line endings only")
    all_seen: set[str] = set()
    found: dict[str, str] = {}
    for line_no, line in enumerate(text.split("\n"), start=1):
        if not line:
            continue
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in line):
            _fail(
                "MANIFEST_MISMATCH",
                f"SHA256SUMS.txt line {line_no}: control character not allowed",
            )
        parts = line.split("  ", 1)
        if len(parts) != 2 or not parts[1] or parts[1] != parts[1].strip():
            _fail(
                "MANIFEST_MISMATCH",
                f"SHA256SUMS.txt line {line_no}: malformed entry",
            )
        digest, rel = parts
        if _SHA_RE.fullmatch(digest) is None:
            _fail(
                "MANIFEST_MISMATCH",
                f"SHA256SUMS.txt line {line_no} ({rel}): digest must be 64 lowercase ASCII hex",
            )
        if (
            rel.startswith("/")
            or "\\" in rel
            or rel in (".", "..")
            or ".." in rel.split("/")
            or posixpath.normpath(rel) != rel
        ):
            _fail(
                "MANIFEST_MISMATCH",
                f"SHA256SUMS.txt line {line_no} ({rel}): absolute, traversal, or non-canonical path",
            )
        if rel in all_seen:
            _fail("BAD_MANIFEST", f"duplicate entry in SHA256SUMS.txt: {rel}")
        all_seen.add(rel)
        if rel in expected_digests:
            found[rel] = digest
    for rel, digest in found.items():
        exp = expected_digests[rel]
        if _SHA_RE.fullmatch(exp) is None or not hmac.compare_digest(digest, exp):
            _fail(
                "MANIFEST_MISMATCH",
                f"{rel}: SHA256SUMS.txt has {digest}, actual {exp}",
            )
    missing = sorted(set(expected_digests) - set(found))
    if missing:
        _fail(
            "MANIFEST_MISMATCH",
            f"SHA256SUMS.txt missing expected Bundle 17 entries: {', '.join(missing)}",
        )
    return True, sums_path, sums_id


def _verify_archived_bundle17_root(
    root: Path,
    *,
    receipt_fsha: str,
    manifest_fsha: str,
) -> tuple[bool, Path, Path, Path, list[Path], list[tuple[int, int]]]:
    """Verify root ``SHA256SUMS.txt`` covers all 5 archived Bundle 17 files."""
    bdir = check_regular_directory(root / BUNDLED_DIR_REL)
    check_regular_directory(bdir / "receipts")
    check_regular_directory(root / "src")
    check_regular_directory(root / "src" / "silicon_research")
    check_regular_directory(root / "tests")
    readme_fsha, readme_path, readme_id = _hash_archived_file(root, BUNDLED_README_REL)
    analyzer_fsha, analyzer_path, analyzer_id = _hash_archived_file(
        root, COMPANION_ANALYZER_REL
    )
    test_fsha, test_path, test_id = _hash_archived_file(root, COMPANION_TEST_SUITE_REL)
    root_ok, sums_path, sums_id = _verify_root_sha256sums(
        root,
        {
            BUNDLED_RECEIPT_REL.as_posix(): receipt_fsha,
            BUNDLED_MANIFEST_REL.as_posix(): manifest_fsha,
            BUNDLED_README_REL.as_posix(): readme_fsha,
            COMPANION_ANALYZER_REL.as_posix(): analyzer_fsha,
            COMPANION_TEST_SUITE_REL.as_posix(): test_fsha,
        },
    )
    extra_paths = [sums_path, readme_path, analyzer_path, test_path]
    extra_ids = [sums_id, readme_id, analyzer_id, test_id]
    return root_ok, readme_path, analyzer_path, test_path, extra_paths, extra_ids


# ---------------------------------------------------------------- OPSEC / scan
def _format_scan_path(path_parts: tuple[str | int, ...]) -> str:
    out = str(path_parts[0])
    for part in path_parts[1:]:
        if isinstance(part, int):
            out = f"{out}[{part}]"
        else:
            out = f"{out}.{part}"
    return out


def _check_string_opsec(text: str, path_tuple: tuple[str | int, ...]) -> None:
    if _RFC1918_RE.search(text) is not None or _TAILSCALE_RE.search(text) is not None:
        _fail(
            "PRIVATE_IP_DETECTED",
            f"{_format_scan_path(path_tuple)}: private/CGNAT IP address detected",
        )


def _scan_doc(obj: Any, where: str = "$e47") -> None:
    """Reject non-finite floats, surrogates, depth overflow, private IPs, & credits."""
    stack: list[tuple[Any, tuple[str | int, ...], int]] = [(obj, (where,), 1)]
    while stack:
        cur, path_tuple, depth = stack.pop()
        if depth > MAX_DEPTH:
            _fail(
                "TOO_DEEP",
                f"{_format_scan_path(path_tuple)}: nesting exceeds {MAX_DEPTH}",
            )
        if isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    _fail(
                        "BAD_TYPE",
                        f"{_format_scan_path(path_tuple)}: non-string key",
                    )
                if len(k) > MAX_STRING or _SURROGATE_RE.search(k):
                    _fail(
                        "BAD_STRING",
                        f"{_format_scan_path(path_tuple)}: invalid key {k[:64]!r}",
                    )
                key_path_tuple = (*path_tuple, k)
                _check_string_opsec(k, key_path_tuple)
                if "credit" in k.lower():
                    key_path = _format_scan_path(key_path_tuple)
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        _fail("UNEXPECTED_CREDIT", f"{key_path}: non-numeric credit")
                    fv = float(v)
                    if not math.isfinite(fv) or fv != 0.0:
                        _fail("WATT_CREDIT_NONZERO", f"{key_path}={v!r}")
                stack.append((v, key_path_tuple, depth + 1))
        elif isinstance(cur, list):
            for idx, item in enumerate(cur):
                stack.append((item, (*path_tuple, idx), depth + 1))
        elif isinstance(cur, bool) or cur is None:
            continue
        elif isinstance(cur, int):
            if not (INT64_MIN <= cur <= INT64_MAX):
                _fail("INT_OUT_OF_RANGE", f"{_format_scan_path(path_tuple)}: {cur}")
        elif isinstance(cur, float):
            if not math.isfinite(cur):
                _fail("NON_FINITE", f"{_format_scan_path(path_tuple)}: {cur!r}")
        elif isinstance(cur, str):
            if len(cur) > MAX_STRING or _SURROGATE_RE.search(cur):
                _fail("BAD_STRING", f"{_format_scan_path(path_tuple)}: invalid string")
            _check_string_opsec(cur, path_tuple)
        else:
            _fail(
                "BAD_TYPE",
                f"{_format_scan_path(path_tuple)}: "
                f"unsupported type {type(cur).__name__}",
            )


# ---------------------------------------------------------------- typed helpers
def _req_dict(obj: Mapping[str, Any], key: str, where: str) -> dict[str, Any]:
    val = obj.get(key)
    if not isinstance(val, dict):
        _fail("BAD_TYPE", f"{where}.{key}: expected object")
    return val


def _req_exact_keys(
    obj: Mapping[str, Any], expected: frozenset[str], where: str
) -> None:
    keys = set(obj.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        _fail("SCHEMA_KEYS", f"{where}: missing={missing} extra={extra}")


def _req_list(obj: Mapping[str, Any], key: str, where: str) -> list[Any]:
    val = obj.get(key)
    if not isinstance(val, list):
        _fail("BAD_TYPE", f"{where}.{key}: expected list")
    return val


def _req_str(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val:
        _fail("BAD_TYPE", f"{where}.{key}: expected non-empty string")
    return val


def _req_bool(obj: Mapping[str, Any], key: str, where: str) -> bool:
    val = obj.get(key)
    if not isinstance(val, bool):
        _fail("BAD_TYPE", f"{where}.{key}: expected bool")
    return val


def _req_int(
    obj: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: int = INT64_MIN,
    hi: int = INT64_MAX,
) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        _fail("BAD_TYPE", f"{where}.{key}: expected int (not bool/float)")
    if not (lo <= val <= hi):
        _fail("BAD_RANGE", f"{where}.{key}={val} outside [{lo}, {hi}]")
    return val


def _req_float(
    obj: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: float = -1e30,
    hi: float = 1e30,
) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        _fail("BAD_TYPE", f"{where}.{key}: expected number (not bool)")
    fv = float(val)
    if not math.isfinite(fv):
        _fail("NON_FINITE", f"{where}.{key}: non-finite")
    if not (lo <= fv <= hi):
        _fail("BAD_RANGE", f"{where}.{key}={fv} outside [{lo}, {hi}]")
    return fv


def _req_sha256(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(obj, key, where)
    if _SHA_RE.fullmatch(val) is None:
        _fail("BAD_DIGEST", f"{where}.{key}: not 64 lowercase ASCII hex")
    return val


def _req_utc(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(obj, key, where)
    if _UTC_RE.fullmatch(val) is None:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: invalid UTC timestamp {val!r}")
    try:
        datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: invalid calendar UTC timestamp {val!r}")
    return val


def _check_pin(label: str, actual: str, expected: str | None) -> None:
    if expected is None:
        return
    if not isinstance(expected, str) or _SHA_RE.fullmatch(expected) is None:
        _fail("BAD_PIN", f"{label}: pin must be 64 lowercase ASCII hex")
    if not isinstance(actual, str) or _SHA_RE.fullmatch(actual) is None:
        _fail("BAD_DIGEST", f"{label}: digest must be 64 lowercase ASCII hex")
    if not hmac.compare_digest(actual, expected):
        _fail("DIGEST_MISMATCH", f"{label}: expected {expected}, got {actual}")


def _check_close(
    label: str, actual: float, expected: float, *, abs_tol: float, rel_tol: float = 0.0
) -> None:
    tol = max(abs_tol, rel_tol * max(abs(actual), abs(expected)))
    if abs(actual - expected) > tol:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{label}: actual={actual} expected={expected} (tol={tol})",
        )


def _check_ci_pair(val: Any, where: str) -> tuple[float, float]:
    if not isinstance(val, list) or len(val) != 2:
        _fail("BAD_TYPE", f"{where}: expected [lo, hi]")
    lo_raw, hi_raw = val[0], val[1]
    if isinstance(lo_raw, bool) or not isinstance(lo_raw, (int, float)):
        _fail("BAD_TYPE", f"{where}[0]: expected number")
    if isinstance(hi_raw, bool) or not isinstance(hi_raw, (int, float)):
        _fail("BAD_TYPE", f"{where}[1]: expected number")
    lo, hi = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        _fail("NON_FINITE", f"{where}: non-finite CI bound")
    if lo > hi:
        _fail("BAD_CI", f"{where}: lo={lo} > hi={hi}")
    return lo, hi


def _check_rad_mask(val: Any, where: str) -> None:
    if (
        not isinstance(val, list)
        or len(val) != 4
        or not all(isinstance(x, str) for x in val)
    ):
        _fail("RADEMACHER_MASK_MISMATCH", f"{where}={val!r}")
    parsed: list[str] = []
    for item in val:
        if _HEX_U32_RE.fullmatch(item) is None:
            _fail("RADEMACHER_MASK_MISMATCH", f"{where}: invalid hex {item!r}")
        parsed.append(hex(int(item, 16)))
    if tuple(parsed) != EXPECTED_RADEMACHER_MASK_U32:
        _fail("RADEMACHER_MASK_MISMATCH", f"{where}={val!r}")


def _validate_tensor_cmp(obj: Mapping[str, Any], where: str) -> dict[str, Any]:
    _req_exact_keys(obj, _TENSOR_CMP_FIELDS, where)
    fin = _req_bool(obj, "finite", where)
    if not fin:
        for k in ("cosine", "max_abs_err", "mse", "rel_l2_err"):
            if obj.get(k) is not None:
                _fail("BAD_TYPE", f"{where}.{k}: expected null when finite=false")
        return {
            "finite": False,
            "cosine": None,
            "max_abs_err": None,
            "mse": None,
            "rel_l2_err": None,
        }
    cos = _req_float(obj, "cosine", where, lo=-1.0001, hi=1.0001)
    max_err = _req_float(obj, "max_abs_err", where, lo=0.0, hi=1e6)
    mse = _req_float(obj, "mse", where, lo=0.0, hi=1e9)
    rel = _req_float(obj, "rel_l2_err", where, lo=0.0, hi=1e6)
    if mse > max_err * max_err + 1e-12:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: mse={mse} exceeds max_abs_err**2={max_err * max_err}",
        )
    return {
        "finite": True,
        "cosine": cos,
        "max_abs_err": max_err,
        "mse": mse,
        "rel_l2_err": rel,
    }


def _validate_mem_snapshot(
    snap: Mapping[str, Any],
    where: str,
    expected_nvml_total: float,
) -> dict[str, Any]:
    _req_exact_keys(snap, _MEM_SNAP_FIELDS, where)
    nvml = _req_dict(snap, "nvml", where)
    _req_exact_keys(nvml, _MEM_TRIPLE_FIELDS, f"{where}.nvml")
    n_used = _req_float(nvml, "used_mib", f"{where}.nvml", lo=0.0, hi=1e7)
    n_free = _req_float(nvml, "free_mib", f"{where}.nvml", lo=0.0, hi=1e7)
    n_tot = _req_float(nvml, "total_mib", f"{where}.nvml", lo=1.0, hi=1e7)
    _check_close(f"{where}.nvml.sum", n_used + n_free, n_tot, abs_tol=0.05)
    _check_close(f"{where}.nvml.total", n_tot, expected_nvml_total, abs_tol=1.0)

    cmi = _req_dict(snap, "cuda_mem_get_info", where)
    _req_exact_keys(cmi, _MEM_TRIPLE_FIELDS, f"{where}.cuda_mem_get_info")
    c_used = _req_float(cmi, "used_mib", f"{where}.cuda_mem_get_info", lo=0.0, hi=1e7)
    c_free = _req_float(cmi, "free_mib", f"{where}.cuda_mem_get_info", lo=0.0, hi=1e7)
    c_tot = _req_float(cmi, "total_mib", f"{where}.cuda_mem_get_info", lo=1.0, hi=1e7)
    _check_close(f"{where}.cuda_mem_get_info.sum", c_used + c_free, c_tot, abs_tol=0.05)
    if c_tot > n_tot + 1.0:
        _fail(
            "BAD_RANGE",
            f"{where}: cuda_mem_get_info.total_mib={c_tot} > nvml.total_mib={n_tot}",
        )

    t_alloc = _req_float(snap, "torch_allocated_mib", where, lo=0.0, hi=n_tot + 10.0)
    t_res = _req_float(snap, "torch_reserved_mib", where, lo=0.0, hi=n_tot + 10.0)
    if t_alloc > t_res + 0.05:
        _fail(
            "BAD_RANGE",
            f"{where}: torch_allocated_mib={t_alloc} > torch_reserved_mib={t_res}",
        )
    if n_used < t_alloc:
        _fail(
            "BAD_RANGE",
            f"{where}: nvml.used_mib={n_used} < torch_allocated_mib={t_alloc}",
        )
    if c_used < t_alloc:
        _fail(
            "BAD_RANGE",
            f"{where}: cuda_mem_get_info.used_mib={c_used} < "
            f"torch_allocated_mib={t_alloc}",
        )
    if t_res > n_used + 0.05:
        _fail(
            "BAD_RANGE",
            f"{where}: torch_reserved_mib={t_res} > nvml.used_mib={n_used}",
        )
    if t_res > c_used + 0.05:
        _fail(
            "BAD_RANGE",
            f"{where}: torch_reserved_mib={t_res} > "
            f"cuda_mem_get_info.used_mib={c_used}",
        )
    nvml_derived_used = n_tot - n_free
    if t_res > nvml_derived_used + 0.05:
        _fail(
            "BAD_RANGE",
            f"{where}: torch_reserved_mib={t_res} > "
            f"nvml.total_mib - nvml.free_mib={nvml_derived_used}",
        )
    cuda_derived_used = c_tot - c_free
    if t_res > cuda_derived_used + 0.05:
        _fail(
            "BAD_RANGE",
            f"{where}: torch_reserved_mib={t_res} > "
            f"cuda_mem_get_info.total_mib - free_mib={cuda_derived_used}",
        )
    return {
        "nvml_used_mib": n_used,
        "nvml_free_mib": n_free,
        "nvml_total_mib": n_tot,
        "cuda_used_mib": c_used,
        "cuda_free_mib": c_free,
        "cuda_total_mib": c_tot,
        "torch_allocated_mib": t_alloc,
        "torch_reserved_mib": t_res,
    }


# ---------------------------------------------------------------- section validators
def _validate_quantizer_constants(
    qc: Mapping[str, Any], where: str, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(qc, _QUANT_CONST_FIELDS, where)
    d3 = _req_float(qc, "opt_delta_3bit", where, lo=0.001, hi=10.0)
    d2 = _req_float(qc, "opt_delta_2bit", where, lo=0.001, hi=10.0)
    k3_lv = _req_list(qc, "k3_levels", where)
    v2_lv = _req_list(qc, "v2_levels", where)
    if any(isinstance(x, bool) or not isinstance(x, int) for x in k3_lv):
        _fail("BAD_TYPE", f"{where}.k3_levels: expected list[int]")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in v2_lv):
        _fail("BAD_TYPE", f"{where}.v2_levels: expected list[int]")
    k3_mode = _req_str(qc, "k3_scale_mode", where)
    v2_mode = _req_str(qc, "v2_scale_mode", where)
    k3_b = _req_int(qc, "k3_bytes_per_row", where, lo=1, hi=4096)
    v2_b = _req_int(qc, "v2_bytes_per_row", where, lo=1, hi=4096)
    tot_b = _req_int(qc, "total_bytes_per_kv", where, lo=1, hi=8192)
    if k3_b + v2_b != tot_b:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: k3_bytes_per_row({k3_b}) + v2_bytes_per_row({v2_b}) != {tot_b}",
        )
    iso = _req_bool(qc, "byte_iso_with_e41_k2v3", where)
    if (
        abs(d3 - _QUANT_SPEC.opt_delta_3bit) > 1e-6
        or abs(d2 - _QUANT_SPEC.opt_delta_2bit) > 1e-6
        or tuple(k3_lv) != _QUANT_SPEC.k3_levels
        or tuple(v2_lv) != _QUANT_SPEC.v2_levels
        or k3_b != _QUANT_SPEC.k3_bytes_per_row
        or v2_b != _QUANT_SPEC.v2_bytes_per_row
        or tot_b != _QUANT_SPEC.total_bytes_per_kv
        or not iso
    ):
        holds.append("E47_QUANTIZER_CONSTANTS_MISMATCH")
    return {
        "opt_delta_3bit": d3,
        "opt_delta_2bit": d2,
        "k3_scale_mode": k3_mode,
        "v2_scale_mode": v2_mode,
        "k3_bytes_per_row": k3_b,
        "v2_bytes_per_row": v2_b,
        "total_bytes_per_kv": tot_b,
        "byte_iso_with_e41_k2v3": iso,
    }


def _validate_hardware(
    hw: Mapping[str, Any], where: str, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(hw, _HW_FIELDS, where)
    gpu_name = _req_str(hw, "gpu_name", where)
    driver = _req_str(hw, "driver_version", where)
    uuid8 = _req_str(hw, "gpu_uuid_sha8", where)
    if _HEX8_RE.fullmatch(uuid8) is None:
        _fail("BAD_DIGEST", f"{where}.gpu_uuid_sha8: expected 8 lowercase ASCII hex")
    mem_mib = _req_int(hw, "memory_total_mib", where, lo=100, hi=10_000_000)
    pwr = _req_float(hw, "power_limit_w", where, lo=1.0, hi=1000.0)
    temp_start = _req_int(hw, "temp_c_at_start", where, lo=-20, hi=150)
    clk_start = _req_float(hw, "sm_clock_mhz_at_start", where, lo=1.0, hi=5000.0)
    cc = _req_list(hw, "compute_capability", where)
    if len(cc) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in cc):
        _fail("BAD_TYPE", f"{where}.compute_capability: expected [int, int]")
    cc_tuple = (cc[0], cc[1])
    cuda_v = _req_str(hw, "cuda_version_torch", where)
    torch_v = _req_str(hw, "torch_version", where)
    nvcc_v = _req_str(hw, "nvcc_version", where)
    py_v = _req_str(hw, "python_version", where)

    if gpu_name != GPU_NAME:
        holds.append("E47_HW_NOT_TESLA_T4")
    if cc_tuple != COMPUTE_CAPABILITY:
        holds.append("E47_NOT_SM75")
    if abs(pwr - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.append("E47_HW_POWER_LIMIT_NOT_70W")
    if mem_mib != T4_MEMORY_TOTAL_MIB:
        holds.append("E47_HW_VRAM_MISMATCH")

    return {
        "gpu_name": gpu_name,
        "driver_version": driver,
        "gpu_uuid_sha8": uuid8,
        "memory_total_mib": mem_mib,
        "power_limit_w": pwr,
        "temp_c_at_start": temp_start,
        "sm_clock_mhz_at_start": clk_start,
        "compute_capability": list(cc_tuple),
        "cuda_version_torch": cuda_v,
        "torch_version": torch_v,
        "nvcc_version": nvcc_v,
        "python_version": py_v,
    }


def _validate_suite0(s0: Mapping[str, Any], holds: list[str]) -> dict[str, Any]:
    where = "$e47.suite0_ptxas_and_runtime_spill_proof"
    _req_exact_keys(s0, _S0_FIELDS, where)

    build = _req_dict(s0, "nvcc_build", where)
    bw = f"{where}.nvcc_build"
    _req_exact_keys(build, _NVCC_BUILD_FIELDS, bw)
    flags = _req_list(build, "flags", bw)
    if not flags or any(not isinstance(f, str) or not f for f in flags):
        _fail("BAD_TYPE", f"{bw}.flags: expected non-empty list[str]")
    if "-arch=sm_75" not in flags or "-Xptxas" not in flags or "-v" not in flags:
        _fail("BAD_FLAGS", f"{bw}.flags missing sm_75/-Xptxas/-v")
    build_s = _req_float(build, "seconds", bw, lo=0.01, hi=3600.0)
    num_ptxas = _req_int(build, "num_ptxas_kernels", bw, lo=1, hi=10000)
    tot_stack = _req_int(build, "total_stack_bytes", bw, lo=0)
    tot_st = _req_int(build, "total_spill_store_bytes", bw, lo=0)
    tot_ld = _req_int(build, "total_spill_load_bytes", bw, lo=0)
    tot_sp = _req_int(build, "total_spill_bytes", bw, lo=0)
    zero_spills = _req_bool(build, "zero_register_spills", bw)

    ptxas = _req_dict(build, "ptxas", bw)
    _req_exact_keys(ptxas, EXPECTED_PTXAS_KERNELS, f"{bw}.ptxas")
    if len(ptxas) != num_ptxas:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{bw}.num_ptxas_kernels={num_ptxas} != len(ptxas)={len(ptxas)}",
        )

    sum_stack = 0
    sum_st = 0
    sum_ld = 0
    zero_ptxas_count = 0
    for sym, entry in ptxas.items():
        ew = f"{bw}.ptxas.{sym}"
        if not isinstance(entry, dict):
            _fail("BAD_TYPE", f"{ew}: expected object")
        _req_exact_keys(entry, _PTXAS_ENTRY_FIELDS, ew)
        sb = _req_int(entry, "stack_bytes", ew, lo=0)
        ss = _req_int(entry, "spill_store_bytes", ew, lo=0)
        sl = _req_int(entry, "spill_load_bytes", ew, lo=0)
        _req_int(entry, "registers", ew, lo=1, hi=255)
        _req_int(entry, "smem_bytes", ew, lo=0, hi=131072)
        sum_stack += sb
        sum_st += ss
        sum_ld += sl
        if sb == 0 and ss == 0 and sl == 0:
            zero_ptxas_count += 1

    if (
        sum_stack != tot_stack
        or sum_st != tot_st
        or sum_ld != tot_ld
        or (sum_st + sum_ld) != tot_sp
    ):
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{bw}: PTXAS spill totals mismatch "
            f"(stack={sum_stack}/{tot_stack}, st={sum_st}/{tot_st}, "
            f"ld={sum_ld}/{tot_ld}, sp={sum_st + sum_ld}/{tot_sp})",
        )
    computed_zero_spills = sum_stack == 0 and (sum_st + sum_ld) == 0
    if zero_spills != computed_zero_spills:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{bw}.zero_register_spills={zero_spills} != {computed_zero_spills}",
        )
    if not computed_zero_spills:
        holds.append("E47_SUITE0_PTXAS_SPILLS_DETECTED")

    ra = _req_dict(s0, "runtime_attributes", where)
    rw = f"{where}.runtime_attributes"
    _req_exact_keys(ra, _RT_ATTRS_FIELDS, rw)
    num_sm = _req_int(ra, "num_sm", rw, lo=1, hi=1024)
    if num_sm != T4_NUM_SM:
        holds.append("E47_HW_NOT_TESLA_T4")
    num_rt = _req_int(ra, "num_runtime_kernels_audited", rw, lo=1, hi=10000)
    all_local_zero = _req_bool(ra, "all_kernels_local_bytes_zero", rw)

    rt_lookup: dict[str, dict[str, dict[str, int]]] = {}
    rt_total = 0
    rt_zero_count = 0
    for gname, exp_keys in _EXPECTED_RUNTIME_GROUPS.items():
        grp = _req_dict(ra, gname, rw)
        gw = f"{rw}.{gname}"
        _req_exact_keys(grp, exp_keys, gw)
        rt_lookup[gname] = {}
        for kname, kobj in grp.items():
            kw = f"{gw}.{kname}"
            if not isinstance(kobj, dict):
                _fail("BAD_TYPE", f"{kw}: expected object")
            _req_exact_keys(kobj, _RT_KERNEL_FIELDS, kw)
            regs = _req_int(kobj, "registers", kw, lo=1, hi=255)
            smem = _req_int(kobj, "shared_bytes", kw, lo=0, hi=131072)
            lmem = _req_int(kobj, "local_bytes", kw, lo=0)
            mbps = _req_int(kobj, "max_blocks_per_sm", kw, lo=1, hi=64)
            rt_lookup[gname][kname] = {
                "registers": regs,
                "shared_bytes": smem,
                "local_bytes": lmem,
                "max_blocks_per_sm": mbps,
            }
            rt_total += 1
            if lmem == 0:
                rt_zero_count += 1

    if rt_total != num_rt:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{rw}.num_runtime_kernels_audited={num_rt} != {rt_total}",
        )
    computed_local_zero = rt_zero_count == rt_total
    if all_local_zero != computed_local_zero:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{rw}.all_kernels_local_bytes_zero={all_local_zero} != "
            f"{computed_local_zero}",
        )
    if not computed_local_zero:
        holds.append("E47_SUITE0_RUNTIME_LOCAL_BYTES_NONZERO")

    plan = _req_dict(ra, "plan", rw)
    pw = f"{rw}.plan"
    _req_exact_keys(plan, frozenset(ARM_ORDER), pw)
    for arm in ARM_ORDER:
        ap = _req_dict(plan, arm, pw)
        apw = f"{pw}.{arm}"
        _req_exact_keys(ap, _PLAN_M_KEYS, apw)
        arm_grp = rt_lookup[_ARM_TO_RUNTIME_GROUP[arm]]
        for mk in sorted(_PLAN_M_KEYS, key=int):
            pe = _req_dict(ap, mk, apw)
            pew = f"{apw}.{mk}"
            _req_exact_keys(pe, _PLAN_ENTRY_FIELDS, pew)
            ak = _req_str(pe, "attn_kernel", pew)
            if ak not in arm_grp:
                _fail("BAD_ARM", f"{pew}.attn_kernel={ak!r} not in runtime table")
            ns = _req_int(pe, "num_splits", pew, lo=1, hi=1024)
            ctas = _req_int(pe, "ctas", pew, lo=1, hi=65536)
            if ctas != H_KV * ns:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{pew}.ctas={ctas} != H_KV({H_KV}) * num_splits({ns})",
                )
            waves = _req_float(pe, "waves", pew, lo=0.001, hi=1024.0)
            exp_waves = float(ctas) / float(num_sm * arm_grp[ak]["max_blocks_per_sm"])
            _check_close(f"{pew}.waves", waves, exp_waves, abs_tol=1e-4, rel_tol=1e-4)
            sf = _req_bool(pe, "spill_free", pew)
            exp_sf = arm_grp[ak]["local_bytes"] == 0
            if sf != exp_sf:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{pew}.spill_free={sf} != {exp_sf}",
                )
            if not sf:
                holds.append("E47_SUITE0_PLAN_NOT_SPILL_FREE")

    s0_pass = _req_bool(s0, "pass", where)
    exp_s0_pass = computed_zero_spills and computed_local_zero
    if s0_pass != exp_s0_pass:
        _fail("ARITHMETIC_MISMATCH", f"{where}.pass={s0_pass} != {exp_s0_pass}")
    if not s0_pass:
        holds.append("E47_SUITE0_FAILED")

    return {
        "ptxas_build_seconds": build_s,
        "ptxas_zero_spill_kernels": zero_ptxas_count,
        "ptxas_total_kernels": num_ptxas,
        "ptxas_total_stack_bytes": sum_stack,
        "ptxas_total_spill_bytes": sum_st + sum_ld,
        "runtime_zero_local_kernels": rt_zero_count,
        "runtime_total_kernels": rt_total,
        "suite0_pass": s0_pass,
    }


def _validate_suite1(s1: Mapping[str, Any], holds: list[str]) -> dict[str, Any]:
    where = "$e47.suite1_exactness_and_negative_controls"
    _req_exact_keys(s1, _S1_FIELDS, where)

    pr = _req_dict(s1, "hardware_probes", where)
    pw = f"{where}.hardware_probes"
    _req_exact_keys(pr, _S1_PROBES_FIELDS, pw)
    ortho_err = _req_float(pr, "sign_hadamard_orthogonality_err", pw, lo=0.0, hi=10.0)
    i2_ok = _req_int(pr, "i2_lop3_unpack_exact", pw, lo=0, hi=64)
    i2_bad = _req_int(pr, "i2_lop3_wrong_bias_exact", pw, lo=0, hi=64)
    i3_ok = _req_int(pr, "i3_lop3_unpack_exact", pw, lo=0, hi=128)
    i3_bad = _req_int(pr, "i3_lop3_wrong_bias_exact", pw, lo=0, hi=128)
    i2_tile = _req_int(pr, "i2_tile_4096_exact", pw, lo=0, hi=4096)
    i3_tile = _req_int(pr, "i3_tile_4096_exact", pw, lo=0, hi=4096)
    k3_b = _req_int(pr, "k3_bytes_per_row", pw, lo=1, hi=4096)
    v2_b = _req_int(pr, "v2_bytes_per_row", pw, lo=1, hi=4096)
    tot_b = _req_int(pr, "k3v2_total_bytes_per_kv", pw, lo=1, hi=8192)
    if k3_b + v2_b != tot_b:
        _fail("ARITHMETIC_MISMATCH", f"{pw}: {k3_b} + {v2_b} != {tot_b}")
    kv_gib = _req_float(pr, "kv_512k_32l_8h_gib", pw, lo=0.01, hi=1024.0)
    exp_gib = (N_LAYERS * H_KV * SEQ_LEN_512K * tot_b) / float(1 << 30)
    _check_close(f"{pw}.kv_512k_32l_8h_gib", kv_gib, exp_gib, abs_tol=1e-5)

    p_k3 = _validate_tensor_cmp(
        _req_dict(pr, "k3_uip_cuda_vs_pytorch_ref", pw),
        f"{pw}.k3_uip_cuda_vs_pytorch_ref",
    )
    p_v2 = _validate_tensor_cmp(
        _req_dict(pr, "v2_mmse_cuda_vs_pytorch_ref", pw),
        f"{pw}.v2_mmse_cuda_vs_pytorch_ref",
    )
    p_qrot = _validate_tensor_cmp(
        _req_dict(pr, "sign_fwht_1warp_q_rot", pw),
        f"{pw}.sign_fwht_1warp_q_rot",
    )
    p_1wk = _validate_tensor_cmp(
        _req_dict(pr, "sign_fwht_1warp_k3_uip_vs_py", pw),
        f"{pw}.sign_fwht_1warp_k3_uip_vs_py",
    )
    p_1wv = _validate_tensor_cmp(
        _req_dict(pr, "sign_fwht_1warp_v2_l2_vs_py", pw),
        f"{pw}.sign_fwht_1warp_v2_l2_vs_py",
    )
    probes_pass = _req_bool(pr, "pass", pw)
    exp_probes_pass = bool(
        ortho_err < 1e-5
        and i2_ok == 64
        and i2_bad == 0
        and i3_ok == 128
        and i3_bad == 0
        and i2_tile == 4096
        and i3_tile == 4096
        and k3_b == _QUANT_SPEC.k3_bytes_per_row
        and v2_b == _QUANT_SPEC.v2_bytes_per_row
        and all(
            c["finite"]
            and c["cosine"] is not None
            and float(c["cosine"]) >= 0.99999
            and c["max_abs_err"] is not None
            and float(c["max_abs_err"]) <= 0.01
            and c["rel_l2_err"] is not None
            and float(c["rel_l2_err"]) <= 0.01
            for c in (p_k3, p_v2, p_qrot, p_1wk, p_1wv)
        )
    )
    if probes_pass != exp_probes_pass:
        _fail("ARITHMETIC_MISMATCH", f"{pw}.pass={probes_pass} != {exp_probes_pass}")
    if not probes_pass:
        holds.append("E47_SUITE1_HARDWARE_PROBES_FAILED")

    grid = _req_dict(s1, "exactness_grid", where)
    gw = f"{where}.exactness_grid"
    _req_exact_keys(grid, frozenset(_S1_GRID_CELLS.keys()), gw)
    grid_pass_count = 0
    k3v2_deq_max_errs: list[float] = []
    k3v2_deq_cosines: list[float] = []
    for ckey, (exp_l, exp_m) in _S1_GRID_CELLS.items():
        cobj = _req_dict(grid, ckey, gw)
        cw = f"{gw}.{ckey}"
        _req_exact_keys(cobj, _S1_GRID_CELL_FIELDS, cw)
        if _req_int(cobj, "seq_len", cw, lo=1) != exp_l:
            _fail("BAD_RANGE", f"{cw}.seq_len != {exp_l}")
        if _req_int(cobj, "M", cw, lo=1) != exp_m:
            _fail("BAD_RANGE", f"{cw}.M != {exp_m}")
        c_k3v2 = _validate_tensor_cmp(
            _req_dict(cobj, "e47_k3v2_vs_deq_fp32_ref", cw),
            f"{cw}.e47_k3v2_vs_deq_fp32_ref",
        )
        c_k2v3 = _validate_tensor_cmp(
            _req_dict(cobj, "e41_k2v3_vs_deq_fp32_ref", cw),
            f"{cw}.e41_k2v3_vs_deq_fp32_ref",
        )
        c_k2v2 = _validate_tensor_cmp(
            _req_dict(cobj, "e41_k2v2_vs_deq_fp32_ref", cw),
            f"{cw}.e41_k2v2_vs_deq_fp32_ref",
        )
        u_k3v2 = _validate_tensor_cmp(
            _req_dict(cobj, "e47_k3v2_vs_unquant_fp32", cw),
            f"{cw}.e47_k3v2_vs_unquant_fp32",
        )
        u_k2v3 = _validate_tensor_cmp(
            _req_dict(cobj, "e41_k2v3_vs_unquant_fp32", cw),
            f"{cw}.e41_k2v3_vs_unquant_fp32",
        )
        u_k2v2 = _validate_tensor_cmp(
            _req_dict(cobj, "e41_k2v2_vs_unquant_fp32", cw),
            f"{cw}.e41_k2v2_vs_unquant_fp32",
        )
        cell_pass = _req_bool(cobj, "pass", cw)
        exp_cell_pass = all(
            c["finite"]
            and c["cosine"] is not None
            and float(c["cosine"]) >= 0.9999
            and c["max_abs_err"] is not None
            and float(c["max_abs_err"]) <= 0.025
            and c["rel_l2_err"] is not None
            and float(c["rel_l2_err"]) <= 0.025
            for c in (c_k3v2, c_k2v3, c_k2v2)
        ) and all(
            u["finite"]
            and u["cosine"] is not None
            and float(u["cosine"]) >= 0.80
            and u["max_abs_err"] is not None
            and float(u["max_abs_err"]) <= 5.0
            and u["rel_l2_err"] is not None
            and float(u["rel_l2_err"]) <= 0.75
            for u in (u_k3v2, u_k2v3, u_k2v2)
        )
        if cell_pass != exp_cell_pass:
            _fail("ARITHMETIC_MISMATCH", f"{cw}.pass={cell_pass} != {exp_cell_pass}")
        if cell_pass:
            grid_pass_count += 1
        if c_k3v2["finite"] and c_k3v2["max_abs_err"] is not None:
            k3v2_deq_max_errs.append(float(c_k3v2["max_abs_err"]))
        if c_k3v2["finite"] and c_k3v2["cosine"] is not None:
            k3v2_deq_cosines.append(float(c_k3v2["cosine"]))

    k3v2_deq_min_cos: float | None = min(k3v2_deq_cosines) if k3v2_deq_cosines else None
    k3v2_deq_max_err: float | None = (
        max(k3v2_deq_max_errs) if k3v2_deq_max_errs else None
    )
    grid_all_pass = grid_pass_count == len(_S1_GRID_CELLS)
    if not grid_all_pass:
        holds.append("E47_SUITE1_EXACTNESS_GRID_FAILED")

    fl = _req_dict(s1, "full_layer_k3v2_sanity", where)
    flw = f"{where}.full_layer_k3v2_sanity"
    _req_exact_keys(fl, _S1_SANITY_CELLS, flw)
    fl_all_finite = True
    for ckey in sorted(_S1_SANITY_CELLS):
        entry = _req_dict(fl, ckey, flw)
        ew = f"{flw}.{ckey}"
        _req_exact_keys(entry, _S1_SANITY_ENTRY_FIELDS, ew)
        fin = _req_bool(entry, "finite", ew)
        if fin:
            _req_float(entry, "output_rms", ew, lo=1e-6, hi=1e6)
        else:
            if entry.get("output_rms") is not None:
                _fail("BAD_TYPE", f"{ew}.output_rms: expected null when finite=false")
            fl_all_finite = False
    if not fl_all_finite:
        holds.append("E47_SUITE1_FULL_LAYER_NONFINITE")

    neg_list = _req_list(s1, "negative_controls", where)
    num_neg = _req_int(s1, "num_negative_controls", where, lo=0, hi=1000)
    if num_neg != len(neg_list):
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}.num_negative_controls={num_neg} != len={len(neg_list)}",
        )
    expected_neg_pairs = {(c, k) for c in _S1_NEG_CELLS for k in _S1_NEG_CONTROLS}
    seen_neg_pairs: set[tuple[str, str]] = set()
    neg_rejected_count = 0
    for idx, item in enumerate(neg_list):
        nw = f"{where}.negative_controls[{idx}]"
        if not isinstance(item, dict):
            _fail("BAD_TYPE", f"{nw}: expected object")
        _req_exact_keys(item, _S1_NEG_FIELDS, nw)
        cell = _req_str(item, "cell", nw)
        ctrl = _req_str(item, "control", nw)
        pair = (cell, ctrl)
        if pair not in expected_neg_pairs:
            _fail("BAD_CONTROL", f"{nw}: unexpected control {pair!r}")
        if pair in seen_neg_pairs:
            _fail("DUPLICATE_KEY", f"{nw}: duplicate control {pair!r}")
        seen_neg_pairs.add(pair)
        mcmp = _validate_tensor_cmp(
            _req_dict(item, "metrics_vs_ref", nw), f"{nw}.metrics_vs_ref"
        )
        flagged = _req_bool(item, "failed_accuracy_check_as_expected", nw)
        if not mcmp["finite"]:
            _fail(
                "BAD_CONTROL",
                f"{nw}.metrics_vs_ref.finite must be true (spoofed non-finite control)",
            )
        cos = float(mcmp["cosine"])
        rel = float(mcmp["rel_l2_err"])
        if ctrl in ("corrupt_k3_bitplane2_only", "zero_k3_scale"):
            exp_flagged = cos < 0.90
        elif ctrl == "zero_v2_scale":
            exp_flagged = cos < 0.10 or rel > 0.99
        elif ctrl == "wrong_rademacher_sign_seed":
            exp_flagged = cos < 0.50
        else:  # negated_v2_scale
            exp_flagged = cos < -0.95
        if flagged != exp_flagged:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{nw}.failed_accuracy_check_as_expected={flagged} != {exp_flagged}",
            )
        if flagged:
            neg_rejected_count += 1

    if seen_neg_pairs != expected_neg_pairs:
        _fail(
            "SCHEMA_KEYS",
            f"{where}.negative_controls missing="
            f"{sorted(expected_neg_pairs - seen_neg_pairs)}",
        )
    all_neg_rej = _req_bool(s1, "all_negative_controls_rejected", where)
    exp_all_neg = neg_rejected_count == len(expected_neg_pairs)
    if all_neg_rej != exp_all_neg:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}.all_negative_controls_rejected={all_neg_rej} != {exp_all_neg}",
        )
    if not all_neg_rej:
        holds.append("E47_SUITE1_NEGATIVE_CONTROLS_FAILED")

    s1_pass = _req_bool(s1, "pass", where)
    exp_s1_pass = probes_pass and grid_all_pass and fl_all_finite and all_neg_rej
    if s1_pass != exp_s1_pass:
        _fail("ARITHMETIC_MISMATCH", f"{where}.pass={s1_pass} != {exp_s1_pass}")

    return {
        "suite1_probes_pass": probes_pass,
        "suite1_i3_lop3_exact": i3_ok,
        "suite1_i3_tile_exact": i3_tile,
        "suite1_grid_pass_cells": grid_pass_count,
        "suite1_grid_total_cells": len(_S1_GRID_CELLS),
        "suite1_k3v2_deq_min_cosine": k3v2_deq_min_cos,
        "suite1_k3v2_deq_max_abs_err": k3v2_deq_max_err,
        "suite1_neg_controls_rejected": neg_rejected_count,
        "suite1_neg_controls_total": len(expected_neg_pairs),
        "suite1_pass": s1_pass,
    }


def _solve_lp_min(
    c: Sequence[float],
    a_ub: Sequence[Sequence[float]],
    b_ub: Sequence[float],
) -> tuple[bool, float]:
    """Minimize ``c^T z`` subject to ``a_ub z <= b_ub, z >= 0`` (2-phase simplex, Bland rule)."""
    m = len(b_ub)
    n = len(c)
    rows: list[tuple[list[float], float]] = []
    basis: list[int] = []
    art_map: dict[int, int] = {}
    next_col = n + m
    for i in range(m):
        if b_ub[i] >= -1e-14:
            row = list(a_ub[i]) + [0.0] * m
            row[n + i] = 1.0
            rows.append((row, max(0.0, b_ub[i])))
            basis.append(n + i)
        else:
            row = [-v for v in a_ub[i]] + [0.0] * m
            row[n + i] = -1.0
            rows.append((row, -b_ub[i]))
            art_map[i] = next_col
            basis.append(next_col)
            next_col += 1
    total_vars = next_col
    art_set = set(art_map.values())
    tab: list[list[float]] = []
    for i, (row, rhs) in enumerate(rows):
        full = row + [0.0] * (total_vars - len(row))
        if i in art_map:
            full[art_map[i]] = 1.0
        full.append(rhs)
        tab.append(full)

    def _pivot(pr: int, pc: int) -> None:
        inv = 1.0 / tab[pr][pc]
        prow = tab[pr]
        for j in range(len(prow)):
            prow[j] *= inv
        prow[pc] = 1.0
        for i in range(len(tab)):
            if i == pr:
                continue
            r = tab[i]
            f = r[pc]
            if f != 0.0:
                for j in range(len(r)):
                    r[j] -= f * prow[j]
                r[pc] = 0.0
        basis[pr] = pc

    def _run_simplex(cost_row: list[float], max_col: int) -> tuple[bool, float]:
        cr = list(cost_row)
        for i, bcol in enumerate(basis):
            f = cr[bcol]
            if f != 0.0:
                prow = tab[i]
                for j in range(len(cr)):
                    cr[j] -= f * prow[j]
                cr[bcol] = 0.0
        eps = 1e-12
        for _ in range(1000):
            pc = -1
            for j in range(max_col):
                if cr[j] < -eps:
                    pc = j
                    break
            if pc == -1:
                return True, -cr[-1]
            pr = -1
            best_ratio = float("inf")
            for i in range(len(tab)):
                a = tab[i][pc]
                if a > eps:
                    ratio = max(0.0, tab[i][-1]) / a
                    if ratio < best_ratio - 1e-13 or (
                        abs(ratio - best_ratio) <= 1e-13
                        and (pr == -1 or basis[i] < basis[pr])
                    ):
                        best_ratio = ratio
                        pr = i
            if pr == -1:
                return False, float("-inf")
            _pivot(pr, pc)
            f = cr[pc]
            if f != 0.0:
                prow = tab[pr]
                for j in range(len(cr)):
                    cr[j] -= f * prow[j]
                cr[pc] = 0.0
        return False, float("nan")

    if art_set:
        p1_cost = [1.0 if j in art_set else 0.0 for j in range(total_vars)] + [0.0]
        ok_p1, p1_val = _run_simplex(p1_cost, total_vars)
        if not ok_p1 or p1_val > 1e-12:
            return False, float("nan")
        for i, bcol in enumerate(list(basis)):
            if bcol in art_set:
                if abs(tab[i][-1]) > 1e-12:
                    return False, float("nan")
                for j in range(n + m):
                    if abs(tab[i][j]) > 1e-10:
                        _pivot(i, j)
                        break
    p2_cost = list(c) + [0.0] * (total_vars - n) + [0.0]
    ok_p2, opt_p2 = _run_simplex(p2_cost, n + m)
    if not ok_p2:
        return False, opt_p2
    x_sol = [0.0] * n
    for i, bcol in enumerate(basis):
        if bcol < n:
            val_i = tab[i][-1]
            if val_i < -1e-11:
                return False, float("nan")
            x_sol[bcol] = max(0.0, val_i)
    for i in range(m):
        lhs = sum(a_ub[i][j] * x_sol[j] for j in range(n))
        if lhs > b_ub[i] + 1e-11:
            return False, float("nan")
    return True, sum(c[j] * x_sol[j] for j in range(n))


def _fmt7_eps(val: float) -> float:
    """Per-value ``%.7g`` decimal rounding half-ULP tolerance (``<= 5e-7 * |val|``)."""
    return max(1e-12, 6e-7 * abs(val))


def _exact_r7_mean_bounds(
    n: int,
    min_ms: float,
    quantiles: Sequence[tuple[float, float]],
    max_ms: float,
    mono_tol: float = 0.0,
) -> tuple[bool, float, float]:
    """Compute exact tight R-7 linear-quantile feasibility and ``[mean_lo, mean_hi]``.

    Reduces the ``n`` sorted order statistics ``x_0 <= ... <= x_{n-1}`` exactly onto the
    ``m <= 2 + 2*len(quantiles)`` active indices referenced by ``{0, n-1}`` and each
    quantile pair ``(floor(q*(n-1)), ceil(q*(n-1)))``, using per-value ``%.7g``
    serialization rounding slack decoupled from coarse monotonicity tolerances.
    """
    _ = mono_tol
    eps_mn = _fmt7_eps(min_ms)
    eps_mx = _fmt7_eps(max_ms)
    if n == 1:
        lo_1 = max(min_ms - eps_mn, max_ms - eps_mx)
        hi_1 = min(min_ms + eps_mn, max_ms + eps_mx)
        for _, val in quantiles:
            eps_q1 = _fmt7_eps(val)
            lo_1 = max(lo_1, val - eps_q1)
            hi_1 = min(hi_1, val + eps_q1)
        if lo_1 > hi_1 + 1e-12 * max(1.0, abs(max_ms)):
            return False, 0.0, 0.0
        if lo_1 > hi_1:
            mid_1 = 0.5 * (lo_1 + hi_1)
            return True, mid_1, mid_1
        return True, lo_1, hi_1
    idx_set: set[int] = {0, n - 1}
    q_specs: list[tuple[int, int, float, float]] = []
    for q, val in quantiles:
        h = q * float(n - 1)
        k = math.floor(h)
        f = h - float(k)
        if f < 1e-12:
            idx_set.add(k)
            q_specs.append((k, k, 0.0, val))
        elif 1.0 - f < 1e-12:
            idx_set.add(k + 1)
            q_specs.append((k + 1, k + 1, 0.0, val))
        else:
            idx_set.add(k)
            idx_set.add(k + 1)
            q_specs.append((k, k + 1, f, val))
    active = sorted(idx_set)
    m = len(active)
    pos = {idx: r for r, idx in enumerate(active)}

    base = min_ms - eps_mn
    span = max(max_ms - min_ms, eps_mn + eps_mx, 1e-9)

    # Parameterize active values y_r = base + span * sum_{t=0..r} d_t with d_t >= 0,
    # guaranteeing monotonicity y_0 <= y_1 <= ... <= y_{m-1} identically.
    a_ub: list[list[float]] = []
    b_ub: list[float] = []
    r0 = [0.0] * m
    r0[0] = 1.0
    a_ub.append(r0)
    b_ub.append((2.0 * eps_mn) / span)
    a_ub.append([1.0] * m)
    b_ub.append((max_ms + eps_mx - base) / span)
    a_ub.append([-1.0] * m)
    b_ub.append(-(max_ms - eps_mx - base) / span)

    for k1, k2, f, val in q_specs:
        eps_q = _fmt7_eps(val)
        ra = pos[k1]
        rb = pos[k2]
        row = [1.0 if t <= ra else (f if t <= rb else 0.0) for t in range(m)]
        a_ub.append(row)
        b_ub.append((val + eps_q - base) / span)
        a_ub.append([-v for v in row])
        b_ub.append(-(val - eps_q - base) / span)

    c_min = [float(n - active[t]) / float(n) for t in range(m)]
    c_max = [
        -(float(n) if t == 0 else float(n - 1 - active[t - 1])) / float(n)
        for t in range(m)
    ]
    ok_min, opt_min = _solve_lp_min(c_min, a_ub, b_ub)
    if not ok_min or not math.isfinite(opt_min):
        return False, 0.0, 0.0
    ok_max, opt_neg_max = _solve_lp_min(c_max, a_ub, b_ub)
    if not ok_max or not math.isfinite(opt_neg_max):
        return False, 0.0, 0.0
    mean_lo = base + span * opt_min
    mean_hi = base - span * opt_neg_max
    if mean_lo > mean_hi + 1e-11 * span:
        return False, 0.0, 0.0
    if mean_lo > mean_hi:
        mid = 0.5 * (mean_lo + mean_hi)
        return True, mid, mid
    return True, mean_lo, mean_hi


def _check_timing_summary_geometry(
    where: str,
    n: int,
    min_ms: float,
    p25: float,
    med: float,
    p75: float,
    p95: float,
    max_ms: float,
    mean_ms: float,
    mono_tol: float,
) -> None:
    if not (
        min_ms <= p25 + mono_tol
        and p25 <= med + mono_tol
        and med <= p75 + mono_tol
        and p75 <= p95 + mono_tol
        and p95 <= max_ms + mono_tol
        and min_ms <= mean_ms + mono_tol
        and mean_ms <= max_ms + mono_tol
    ):
        _fail("BAD_RANGE", f"{where}: non-monotonic quantiles")
    feasible, mean_lo, mean_hi = _exact_r7_mean_bounds(
        n,
        min_ms,
        ((0.25, p25), (0.50, med), (0.75, p75), (0.95, p95)),
        max_ms,
        mono_tol,
    )
    if not feasible:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: infeasible Type-7 quantile tuple for n={n}",
        )
    # _exact_r7_mean_bounds already embeds %.7g rounding slack for min/max/quantiles,
    # so only mean_ms's own %.7g rounding interval (~5e-7 half-ULP) is added here.
    mean_tol = _fmt7_eps(mean_ms)
    if mean_ms < mean_lo - mean_tol or mean_ms > mean_hi + mean_tol:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: mean_ms={mean_ms} outside exact R-7 quantile-implied "
            f"bounds [{mean_lo:.6g}, {mean_hi:.6g}] for n={n}",
        )


def _validate_suite2(
    s2: Mapping[str, Any],
    nvml_total_mib: float,
    holds: list[str],
) -> dict[str, Any]:
    where = "$e47.suite2_speed_and_live_512k_residency"
    _req_exact_keys(s2, _S2_FIELDS, where)

    # ---- Suite 2a: Single-layer paired ABBA speed sweep ----
    s2a = _req_dict(s2, "single_layer_sweep", where)
    sw_where = f"{where}.single_layer_sweep"
    _req_exact_keys(s2a, _S2A_FIELDS, sw_where)

    burn = _req_dict(s2a, "burn_in", sw_where)
    bw = f"{sw_where}.burn_in"
    _req_exact_keys(burn, _S2A_BURN_FIELDS, bw)
    _req_float(burn, "seconds", bw, lo=0.0, hi=3600.0)
    _req_int(burn, "temp_c_start", bw, lo=-20, hi=150)
    _req_int(burn, "temp_c_end", bw, lo=-20, hi=150)
    _req_float(burn, "sm_clock_mhz", bw, lo=1.0, hi=5000.0)
    _req_str(burn, "energy_counter", bw)
    _req_bool(burn, "use_energy_counter", bw)

    sweep = _req_dict(s2a, "sweep", sw_where)
    _req_exact_keys(sweep, frozenset(_S2A_KINDS), f"{sw_where}.sweep")

    s2a_total_cells = 0
    s2a_wins = 0
    s2a_clock_matched_wins = 0
    s2a_lower_clock_wins = 0
    s2a_higher_clock_wins = 0
    s2a_mean_wins = 0
    s2a_wall_wins = 0
    s2a_event_wins = 0
    s2a_wall_reversals: list[str] = []
    s2a_min_sp = 1e9
    s2a_max_sp = 0.0
    s2a_min_ci_lo = 1e9
    s2a_max_gap = 0.0
    s2a_any_nonfinite = False
    s2a_any_high_gap = False

    for kind in _S2A_KINDS:
        kobj = _req_dict(sweep, kind, f"{sw_where}.sweep")
        kw = f"{sw_where}.sweep.{kind}"
        _req_exact_keys(kobj, frozenset(_S2A_SEQ_TAGS.keys()), kw)
        for tag, exp_l in _S2A_SEQ_TAGS.items():
            tobj = _req_dict(kobj, tag, kw)
            tw = f"{kw}.{tag}"
            _req_exact_keys(tobj, frozenset(_S2A_M_TAGS.keys()), tw)
            for mtag, exp_m in _S2A_M_TAGS.items():
                cell = _req_dict(tobj, mtag, tw)
                cw = f"{tw}.{mtag}"
                _req_exact_keys(cell, _S2A_CELL_FIELDS, cw)
                if _req_int(cell, "seq_len", cw, lo=1) != exp_l:
                    _fail("BAD_RANGE", f"{cw}.seq_len != {exp_l}")
                if _req_int(cell, "M", cw, lo=1) != exp_m:
                    _fail("BAD_RANGE", f"{cw}.M != {exp_m}")

                sched = _req_list(cell, "schedule", cw)
                if (
                    len(sched) != 6
                    or any(not isinstance(x, str) for x in sched)
                    or set(sched[:3]) != set(ARM_ORDER)
                    or sched[3:] != list(reversed(sched[:3]))
                ):
                    _fail(
                        "BAD_SCHEDULE", f"{cw}.schedule={sched!r} not ABBA palindrome"
                    )

                arms_obj = _req_dict(cell, "arms", cw)
                _req_exact_keys(arms_obj, frozenset(ARM_ORDER), f"{cw}.arms")
                med_by_arm: dict[str, float] = {}
                min_by_arm: dict[str, float] = {}
                max_by_arm: dict[str, float] = {}
                mean_by_arm: dict[str, float] = {}
                wall_by_arm: dict[str, float] = {}
                ev_by_arm: dict[str, float] = {}
                clk_by_arm: dict[str, float] = {}
                for arm in ARM_ORDER:
                    aobj = _req_dict(arms_obj, arm, f"{cw}.arms")
                    aw = f"{cw}.arms.{arm}"
                    _req_exact_keys(aobj, _S2A_ARM_FIELDS, aw)
                    n_samples = _req_int(aobj, "n", aw, lo=50, hi=100000)
                    med = _req_float(aobj, "median_ms", aw, lo=1e-4, hi=1e6)
                    iqr = _req_float(aobj, "iqr_ms", aw, lo=0.0, hi=1e6)
                    p25 = _req_float(aobj, "p25_ms", aw, lo=1e-4, hi=1e6)
                    p75 = _req_float(aobj, "p75_ms", aw, lo=1e-4, hi=1e6)
                    p95 = _req_float(aobj, "p95_ms", aw, lo=1e-4, hi=1e6)
                    mean_ms = _req_float(aobj, "mean_ms", aw, lo=1e-4, hi=1e6)
                    min_ms = _req_float(aobj, "min_ms", aw, lo=1e-4, hi=1e6)
                    max_ms = _req_float(aobj, "max_ms", aw, lo=1e-4, hi=1e6)
                    _check_timing_summary_geometry(
                        aw,
                        n_samples,
                        min_ms,
                        p25,
                        med,
                        p75,
                        p95,
                        max_ms,
                        mean_ms,
                        mono_tol=1e-6,
                    )
                    _check_close(f"{aw}.iqr_ms", iqr, p75 - p25, abs_tol=1e-4)

                    wall_ms = _req_float(aobj, "wall_ms", aw, lo=1e-4, hi=1e6)
                    ev_ms = _req_float(aobj, "event_ms", aw, lo=1e-4, hi=1e6)
                    gap = _req_float(
                        aobj, "wall_vs_event_gap_pct", aw, lo=0.0, hi=100.0
                    )
                    exp_gap = 100.0 * abs(wall_ms - ev_ms) / ev_ms
                    _check_close(
                        f"{aw}.wall_vs_event_gap_pct",
                        gap,
                        exp_gap,
                        abs_tol=1e-3,
                        rel_tol=1e-4,
                    )
                    s2a_max_gap = max(s2a_max_gap, gap)
                    if gap > 2.0:
                        s2a_any_high_gap = True

                    tok_med = _req_float(
                        aobj, "tok_s_1L_x32_projected_median", aw, lo=1e-4, hi=1e7
                    )
                    exp_tok_med = float(exp_m) / (float(N_LAYERS) * med / 1000.0)
                    _check_close(
                        f"{aw}.tok_s_med",
                        tok_med,
                        exp_tok_med,
                        abs_tol=1e-3,
                        rel_tol=1e-4,
                    )
                    tok_wall = _req_float(
                        aobj, "tok_s_1L_x32_projected_wall", aw, lo=1e-4, hi=1e7
                    )
                    exp_tok_wall = float(exp_m) / (float(N_LAYERS) * wall_ms / 1000.0)
                    _check_close(
                        f"{aw}.tok_s_wall",
                        tok_wall,
                        exp_tok_wall,
                        abs_tol=1e-3,
                        rel_tol=1e-4,
                    )

                    bw_gb = _req_float(aobj, "effective_bw_gb_s", aw, lo=1e-4, hi=1e5)
                    lbytes = logical_bytes_1l(kind, exp_l, arm)
                    exp_bw = float(lbytes) / 1e9 / (med / 1000.0)
                    _check_close(
                        f"{aw}.effective_bw_gb_s",
                        bw_gb,
                        exp_bw,
                        abs_tol=1e-3,
                        rel_tol=1e-4,
                    )
                    pct_bw = _req_float(aobj, "pct_t4_peak_bw", aw, lo=1e-4, hi=1000.0)
                    exp_pct_bw = 100.0 * exp_bw / T4_PEAK_GB_S
                    _check_close(
                        f"{aw}.pct_t4_peak_bw",
                        pct_bw,
                        exp_pct_bw,
                        abs_tol=1e-3,
                        rel_tol=1e-4,
                    )

                    clk = _req_float(aobj, "sm_clock_mhz", aw, lo=100.0, hi=5000.0)
                    _req_int(aobj, "temp_c_max", aw, lo=-20, hi=150)
                    pwr = _req_float(aobj, "avg_power_w", aw, lo=1.0, hi=500.0)
                    mj = _req_float(aobj, "mj_per_tok_32L", aw, lo=0.01, hi=1e7)
                    exp_mj = pwr * wall_ms * float(N_LAYERS) / float(exp_m)
                    _check_close(
                        f"{aw}.mj_per_tok_32L",
                        mj,
                        exp_mj,
                        abs_tol=1e-2,
                        rel_tol=1e-4,
                    )
                    if not _req_bool(aobj, "all_finite", aw):
                        s2a_any_nonfinite = True
                    med_by_arm[arm] = med
                    min_by_arm[arm] = min_ms
                    max_by_arm[arm] = max_ms
                    mean_by_arm[arm] = mean_ms
                    wall_by_arm[arm] = wall_ms
                    ev_by_arm[arm] = ev_ms
                    clk_by_arm[arm] = clk

                cmps = _req_dict(cell, "comparisons", cw)
                _req_exact_keys(cmps, _S2A_CMP_KEYS, f"{cw}.comparisons")
                for cname, rival in (
                    ("k3v2_vs_k2v3_speedup", "e41_k2v3_pack"),
                    ("k3v2_vs_k2v2_speedup", "e41_k2v2_pack"),
                ):
                    co = _req_dict(cmps, cname, f"{cw}.comparisons")
                    cow = f"{cw}.comparisons.{cname}"
                    _req_exact_keys(co, _S2A_CMP_ENTRY_FIELDS, cow)
                    rat = _req_float(co, "ratio_median", cow, lo=0.01, hi=100.0)
                    exp_rat = med_by_arm[rival] / med_by_arm["e47_k3v2_pack"]
                    _check_close(
                        f"{cow}.ratio_median",
                        rat,
                        exp_rat,
                        abs_tol=1e-5,
                        rel_tol=1e-5,
                    )
                    lo, hi = _check_ci_pair(co.get("ci95"), f"{cow}.ci95")
                    if not (0.0 < lo and hi <= 100.0):
                        _fail(
                            "BAD_CI",
                            f"{cow}: ci95=[{lo}, {hi}] outside (0.0, 100.0]",
                        )
                    ci_tol = 1e-12
                    if not (lo - ci_tol <= rat <= hi + ci_tol):
                        _fail(
                            "BAD_CI",
                            f"{cow}: ratio_median={rat} outside ci95=[{lo}, {hi}]",
                        )
                    exp_ci_tol = 1.5e-6 * max(1.0, abs(exp_rat))
                    if not (lo - exp_ci_tol <= exp_rat <= hi + exp_ci_tol):
                        _fail(
                            "BAD_CI",
                            f"{cow}: recomputed ratio_median={exp_rat:.9g} "
                            f"outside ci95=[{lo}, {hi}]",
                        )
                    min_poss_rat = min_by_arm[rival] / max_by_arm["e47_k3v2_pack"]
                    max_poss_rat = max_by_arm[rival] / min_by_arm["e47_k3v2_pack"]
                    poss_tol = 1e-5 * max(1.0, max_poss_rat)
                    if lo < min_poss_rat - poss_tol or hi > max_poss_rat + poss_tol:
                        _fail(
                            "BAD_CI",
                            f"{cow}: ci95=[{lo}, {hi}] outside observed resample "
                            f"bounds [{min_poss_rat:.6g}, {max_poss_rat:.6g}]",
                        )
                    if cname == "k3v2_vs_k2v3_speedup":
                        s2a_total_cells += 1
                        s2a_min_sp = min(s2a_min_sp, exp_rat)
                        s2a_max_sp = max(s2a_max_sp, exp_rat)
                        s2a_min_ci_lo = min(s2a_min_ci_lo, lo)
                        if exp_rat > 1.0 and lo > 1.0:
                            s2a_wins += 1
                            clk_delta = (
                                clk_by_arm["e47_k3v2_pack"]
                                - clk_by_arm["e41_k2v3_pack"]
                            )
                            clk_bound = (
                                S2A_CLOCK_MATCH_TOL_MHZ + S2A_CLOCK_MATCH_EPS_MHZ
                            )
                            if abs(clk_delta) <= clk_bound:
                                s2a_clock_matched_wins += 1
                            elif clk_delta < -clk_bound:
                                s2a_lower_clock_wins += 1
                            else:
                                s2a_higher_clock_wins += 1
                        if mean_by_arm["e41_k2v3_pack"] > mean_by_arm["e47_k3v2_pack"]:
                            s2a_mean_wins += 1
                        wall_rat = (
                            wall_by_arm["e41_k2v3_pack"] / wall_by_arm["e47_k3v2_pack"]
                        )
                        if wall_rat > 1.0:
                            s2a_wall_wins += 1
                        else:
                            s2a_wall_reversals.append(
                                f"{kind} {tag} {mtag} wall {wall_rat:.4f}x"
                            )
                        if ev_by_arm["e41_k2v3_pack"] > ev_by_arm["e47_k3v2_pack"]:
                            s2a_event_wins += 1

    if s2a_any_nonfinite:
        holds.append("E47_SUITE2A_NONFINITE")
    if s2a_any_high_gap:
        holds.append("E47_SUITE2A_WALL_EVENT_GAP_HIGH")
    if s2a_wins != s2a_total_cells:
        holds.append("E47_SUITE2A_K3V2_VS_K2V3_NOT_16_OF_16")

    # ---- Suite 2b: Physical live 32-layer 512K residency proof ----
    s2b = _req_dict(s2, "live_32layer_512k_residency", where)
    rw = f"{where}.live_32layer_512k_residency"
    _req_exact_keys(s2b, _S2B_FIELDS, rw)
    if _req_int(s2b, "seq_len", rw, lo=1) != SEQ_LEN_512K:
        _fail("BAD_RANGE", f"{rw}.seq_len != {SEQ_LEN_512K}")
    if _req_int(s2b, "num_layers", rw, lo=1) != N_LAYERS:
        _fail("BAD_RANGE", f"{rw}.num_layers != {N_LAYERS}")

    st0 = _validate_mem_snapshot(
        _req_dict(s2b, "stage_0_baseline", rw),
        f"{rw}.stage_0_baseline",
        nvml_total_mib,
    )
    st1 = _validate_mem_snapshot(
        _req_dict(s2b, "stage_1_weights_32l_allocated", rw),
        f"{rw}.stage_1_weights_32l_allocated",
        nvml_total_mib,
    )
    st6 = _validate_mem_snapshot(
        _req_dict(s2b, "stage_6_post_free_all", rw),
        f"{rw}.stage_6_post_free_all",
        nvml_total_mib,
    )
    exp_weights_32l_mib = float(N_LAYERS * _LAYER_WEIGHT_BYTES) / float(1 << 20)
    wt_delta_mib = float(st1["torch_allocated_mib"]) - float(st0["torch_allocated_mib"])
    _check_close(
        f"{rw}.stage_1_weights_32l_delta_mib",
        wt_delta_mib,
        exp_weights_32l_mib,
        abs_tol=2.0,
    )

    s2b_arms = _req_dict(s2b, "arms", rw)
    _req_exact_keys(s2b_arms, frozenset(ARM_ORDER), f"{rw}.arms")

    arm_peak_m1_nvml: dict[str, float] = {}
    arm_peak_m1_cuda: dict[str, float] = {}
    arm_peak_nvml: dict[str, float] = {}
    arm_peak_cuda: dict[str, float] = {}
    arm_peak_free: dict[str, float] = {}
    arm_fits_finite: dict[str, bool] = {}
    arm_live_runs: dict[str, dict[str, dict[str, Any]]] = {}

    for arm in ARM_ORDER:
        aobj = _req_dict(s2b_arms, arm, f"{rw}.arms")
        aw = f"{rw}.arms.{arm}"
        _req_exact_keys(aobj, _S2B_ARM_FIELDS, aw)
        fits = _req_bool(aobj, "fits_live_16gb_t4", aw)
        all_fin = _req_bool(aobj, "all_finite", aw)
        bpkv = _req_int(aobj, "bytes_per_kv", aw, lo=1, hi=4096)
        if bpkv != ARM_BYTES_PER_KV[arm]:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{aw}.bytes_per_kv={bpkv} != {ARM_BYTES_PER_KV[arm]}",
            )
        kv_bytes = _req_int(aobj, "kv_cache_32L_exact_bytes", aw, lo=1)
        exp_kv_bytes = N_LAYERS * H_KV * SEQ_LEN_512K * bpkv
        if kv_bytes != exp_kv_bytes:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{aw}.kv_cache_32L_exact_bytes={kv_bytes} != {exp_kv_bytes}",
            )
        kv_gib = _req_float(aobj, "kv_cache_32L_exact_gib", aw, lo=0.01, hi=1024.0)
        _check_close(
            f"{aw}.kv_cache_32L_exact_gib",
            kv_gib,
            float(exp_kv_bytes) / float(1 << 30),
            abs_tol=1e-5,
        )

        mstages = _req_dict(aobj, "memory_stages", aw)
        _req_exact_keys(mstages, _S2B_MEM_STAGE_KEYS, f"{aw}.memory_stages")
        snaps: dict[str, dict[str, Any]] = {}
        for sk in sorted(_S2B_MEM_STAGE_KEYS):
            snaps[sk] = _validate_mem_snapshot(
                _req_dict(mstages, sk, f"{aw}.memory_stages"),
                f"{aw}.memory_stages.{sk}",
                nvml_total_mib,
            )
        exp_kv_mib = float(exp_kv_bytes) / float(1 << 20)
        pre_torch = float(snaps["pre_arm"]["torch_allocated_mib"])
        if abs(pre_torch - float(st1["torch_allocated_mib"])) > 32.0:
            _fail(
                "BAD_RANGE",
                f"{aw}.memory_stages.pre_arm.torch_allocated_mib={pre_torch} "
                f"diverges from stage_1_weights_32l_allocated={st1['torch_allocated_mib']}",
            )
        alloc_delta_mib = (
            float(snaps["post_alloc_kv_512k"]["torch_allocated_mib"]) - pre_torch
        )
        _check_close(
            f"{aw}.post_alloc_kv_delta_mib",
            alloc_delta_mib,
            exp_kv_mib,
            abs_tol=2.0,
        )
        if (
            float(snaps["post_alloc_kv_512k"]["nvml_used_mib"]) < exp_kv_mib - 20.0
            or float(snaps["post_alloc_kv_512k"]["cuda_used_mib"]) < exp_kv_mib - 20.0
        ):
            _fail(
                "BAD_RANGE",
                f"{aw}.memory_stages.post_alloc_kv_512k below expected KV footprint "
                f"{exp_kv_mib:.2f} MiB",
            )
        for pk_stage in ("peak_decode_M1", "peak_decode_M16"):
            pk = snaps[pk_stage]
            pk_torch = float(pk["torch_allocated_mib"])
            pk_nvml = float(pk["nvml_used_mib"])
            pk_cuda = float(pk["cuda_used_mib"])
            if pk_torch - pre_torch < exp_kv_mib - 2.0:
                _fail(
                    "BAD_RANGE",
                    f"{aw}.memory_stages.{pk_stage}: torch_allocated delta "
                    f"{pk_torch - pre_torch:.2f} MiB < expected KV {exp_kv_mib:.2f} MiB",
                )
            if pk_nvml < pk_torch or pk_cuda < pk_torch:
                _fail(
                    "BAD_RANGE",
                    f"{aw}.memory_stages.{pk_stage}: physical VRAM below torch_allocated",
                )
            if pk_nvml < exp_kv_mib - 20.0 or pk_cuda < exp_kv_mib - 20.0:
                _fail(
                    "BAD_RANGE",
                    f"{aw}.memory_stages.{pk_stage}: physical VRAM "
                    f"(nvml={pk_nvml:.2f}, cuda={pk_cuda:.2f}) below expected KV "
                    f"{exp_kv_mib:.2f} MiB",
                )
        if (
            float(snaps["post_free_kv"]["nvml_used_mib"])
            - float(snaps["pre_arm"]["nvml_used_mib"])
            > 32.0
            or float(snaps["post_free_kv"]["cuda_used_mib"])
            - float(snaps["pre_arm"]["cuda_used_mib"])
            > 32.0
            or float(snaps["post_free_kv"]["torch_allocated_mib"]) - pre_torch > 32.0
            or float(snaps["post_free_kv"]["torch_reserved_mib"])
            - float(snaps["pre_arm"]["torch_reserved_mib"])
            > 32.0
        ):
            holds.append("E47_SUITE2B_VRAM_LEAK")
        arm_peak_m1_nvml[arm] = float(snaps["peak_decode_M1"]["nvml_used_mib"])
        arm_peak_m1_cuda[arm] = float(snaps["peak_decode_M1"]["cuda_used_mib"])
        arm_peak_nvml[arm] = float(snaps["peak_decode_M16"]["nvml_used_mib"])
        arm_peak_cuda[arm] = float(snaps["peak_decode_M16"]["cuda_used_mib"])
        arm_peak_free[arm] = float(snaps["peak_decode_M16"]["nvml_free_mib"])

        runs = _req_dict(aobj, "live_32L_decode_512k", aw)
        _req_exact_keys(
            runs, frozenset(_S2A_M_TAGS.keys()), f"{aw}.live_32L_decode_512k"
        )
        arm_live_runs[arm] = {}
        run_fin_flags: list[bool] = []
        for mtag, exp_m in _S2A_M_TAGS.items():
            ro = _req_dict(runs, mtag, f"{aw}.live_32L_decode_512k")
            row_w = f"{aw}.live_32L_decode_512k.{mtag}"
            _req_exact_keys(ro, _S2B_RUN_FIELDS, row_w)
            n_live = _req_int(ro, "n", row_w, lo=1, hi=10000)
            med = _req_float(ro, "median_ms", row_w, lo=0.01, hi=1e6)
            iqr = _req_float(ro, "iqr_ms", row_w, lo=0.0, hi=1e6)
            p25 = _req_float(ro, "p25_ms", row_w, lo=0.01, hi=1e6)
            p75 = _req_float(ro, "p75_ms", row_w, lo=0.01, hi=1e6)
            p95 = _req_float(ro, "p95_ms", row_w, lo=0.01, hi=1e6)
            mean_ms = _req_float(ro, "mean_ms", row_w, lo=0.01, hi=1e6)
            min_ms = _req_float(ro, "min_ms", row_w, lo=0.01, hi=1e6)
            max_ms = _req_float(ro, "max_ms", row_w, lo=0.01, hi=1e6)
            _check_timing_summary_geometry(
                row_w,
                n_live,
                min_ms,
                p25,
                med,
                p75,
                p95,
                max_ms,
                mean_ms,
                mono_tol=1e-5,
            )
            _check_close(f"{row_w}.iqr_ms", iqr, p75 - p25, abs_tol=1e-3)

            wall = _req_float(ro, "wall_ms_32L_live", row_w, lo=0.01, hi=1e6)
            tok_m = _req_float(ro, "tok_s_32L_live_median", row_w, lo=1e-4, hi=1e6)
            _check_close(
                f"{row_w}.tok_s_median",
                tok_m,
                float(exp_m) / (med / 1000.0),
                abs_tol=1e-3,
                rel_tol=1e-4,
            )
            tok_w = _req_float(ro, "tok_s_32L_live_wall", row_w, lo=1e-4, hi=1e6)
            _check_close(
                f"{row_w}.tok_s_wall",
                tok_w,
                float(exp_m) / (wall / 1000.0),
                abs_tol=1e-3,
                rel_tol=1e-4,
            )
            ofin = _req_bool(ro, "output_finite", row_w)
            if ofin:
                _req_float(ro, "output_rms", row_w, lo=1e-6, hi=1e6)
            elif ro.get("output_rms") is not None:
                _fail("BAD_TYPE", f"{row_w}.output_rms: expected null when not finite")
            clk = _req_float(ro, "sm_clock_mhz", row_w, lo=100.0, hi=5000.0)
            temp_c = _req_int(ro, "temp_c_max", row_w, lo=-20, hi=150)
            pwr = _req_float(ro, "avg_power_w", row_w, lo=1.0, hi=500.0)
            run_fin_flags.append(ofin)
            arm_live_runs[arm][mtag] = {
                "median_ms": med,
                "tok_s_median": tok_m,
                "sm_clock_mhz": clk,
                "temp_c_max": temp_c,
                "avg_power_w": pwr,
                "output_finite": ofin,
            }

        if all_fin != all(run_fin_flags):
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{aw}.all_finite={all_fin} != {all(run_fin_flags)}",
            )
        arm_fits_finite[arm] = fits and all_fin

    if not (arm_fits_finite["e47_k3v2_pack"] and arm_fits_finite["e41_k2v3_pack"]):
        holds.append("E47_SUITE2B_LIVE_512K_FAILED")
    if not arm_fits_finite["e41_k2v2_pack"]:
        holds.append("E47_SUITE2B_K2V2_FAILED")
    if (
        abs(arm_peak_m1_nvml["e47_k3v2_pack"] - arm_peak_m1_nvml["e41_k2v3_pack"]) > 4.0
        or abs(arm_peak_m1_cuda["e47_k3v2_pack"] - arm_peak_m1_cuda["e41_k2v3_pack"])
        > 4.0
        or abs(arm_peak_nvml["e47_k3v2_pack"] - arm_peak_nvml["e41_k2v3_pack"]) > 4.0
        or abs(arm_peak_cuda["e47_k3v2_pack"] - arm_peak_cuda["e41_k2v3_pack"]) > 4.0
    ):
        holds.append("E47_SUITE2B_84B_VRAM_PARITY_MISMATCH")
    if (
        float(st6["nvml_used_mib"]) - float(st0["nvml_used_mib"]) > 32.0
        or float(st6["cuda_used_mib"]) - float(st0["cuda_used_mib"]) > 32.0
        or float(st6["torch_allocated_mib"]) - float(st0["torch_allocated_mib"]) > 32.0
        or float(st6["torch_reserved_mib"]) - float(st0["torch_reserved_mib"]) > 32.0
    ):
        holds.append("E47_SUITE2B_VRAM_LEAK")

    s2_pass = _req_bool(s2, "pass", where)
    exp_s2_pass = arm_fits_finite["e47_k3v2_pack"] and arm_fits_finite["e41_k2v3_pack"]
    if s2_pass != exp_s2_pass:
        _fail("ARITHMETIC_MISMATCH", f"{where}.pass={s2_pass} != {exp_s2_pass}")

    return {
        "suite2a_k3v2_vs_k2v3_wins": s2a_wins,
        "suite2a_total_cells": s2a_total_cells,
        "suite2a_clock_matched_wins": s2a_clock_matched_wins,
        "suite2a_lower_clock_wins": s2a_lower_clock_wins,
        "suite2a_higher_clock_wins": s2a_higher_clock_wins,
        "suite2a_mean_wins": s2a_mean_wins,
        "suite2a_wall_wins": s2a_wall_wins,
        "suite2a_event_wins": s2a_event_wins,
        "suite2a_wall_reversals": s2a_wall_reversals,
        "suite2a_min_speedup": round(s2a_min_sp, 6),
        "suite2a_max_speedup": round(s2a_max_sp, 6),
        "suite2a_min_ci95_lo": round(s2a_min_ci_lo, 6),
        "suite2a_max_wall_event_gap_pct": round(s2a_max_gap, 6),
        "suite2b_weights_32l_torch_mib": float(st1["torch_allocated_mib"]),
        "suite2b_k3v2_peak_nvml_mib": arm_peak_nvml["e47_k3v2_pack"],
        "suite2b_k3v2_peak_cuda_mib": arm_peak_cuda["e47_k3v2_pack"],
        "suite2b_k3v2_peak_free_mib": arm_peak_free["e47_k3v2_pack"],
        "suite2b_k2v3_peak_nvml_mib": arm_peak_nvml["e41_k2v3_pack"],
        "suite2b_k2v2_peak_nvml_mib": arm_peak_nvml["e41_k2v2_pack"],
        "suite2b_k3v2_m1_median_ms": float(
            arm_live_runs["e47_k3v2_pack"]["M1"]["median_ms"]
        ),
        "suite2b_k3v2_m1_tok_s": float(
            arm_live_runs["e47_k3v2_pack"]["M1"]["tok_s_median"]
        ),
        "suite2b_k3v2_m16_median_ms": float(
            arm_live_runs["e47_k3v2_pack"]["M16"]["median_ms"]
        ),
        "suite2b_k3v2_m16_tok_s": float(
            arm_live_runs["e47_k3v2_pack"]["M16"]["tok_s_median"]
        ),
        "suite2b_k3v2_m16_sm_clock_mhz": float(
            arm_live_runs["e47_k3v2_pack"]["M16"]["sm_clock_mhz"]
        ),
        "suite2b_k3v2_m16_temp_c": int(
            arm_live_runs["e47_k3v2_pack"]["M16"]["temp_c_max"]
        ),
        "suite2b_k2v3_m16_median_ms": float(
            arm_live_runs["e41_k2v3_pack"]["M16"]["median_ms"]
        ),
        "suite2b_k2v3_m16_sm_clock_mhz": float(
            arm_live_runs["e41_k2v3_pack"]["M16"]["sm_clock_mhz"]
        ),
        "suite2b_k2v3_m16_temp_c": int(
            arm_live_runs["e41_k2v3_pack"]["M16"]["temp_c_max"]
        ),
        "suite2_pass": s2_pass,
    }


def _validate_suite3(
    s3: Mapping[str, Any], holds: list[str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    where = "$e47.suite3_real_llm_compiled_kernel_quality"
    _req_exact_keys(s3, _S3_FIELDS, where)

    model = _req_dict(s3, "model", where)
    mw = f"{where}.model"
    _req_exact_keys(model, _S3_MODEL_FIELDS, mw)
    m_id = _req_str(model, "model_id", mw)
    m_rev = _req_str(model, "revision_sha", mw)
    m_params = _req_int(model, "num_parameters", mw, lo=1)
    m_layers = _req_int(model, "num_hidden_layers", mw, lo=1)
    m_qh = _req_int(model, "num_attention_heads", mw, lo=1)
    m_kvh = _req_int(model, "num_key_value_heads", mw, lo=1)
    m_hd = _req_int(model, "head_dim", mw, lo=1)
    t_layers = _req_list(model, "target_layers", mw)
    if any(isinstance(x, bool) or not isinstance(x, int) for x in t_layers):
        _fail("BAD_TYPE", f"{mw}.target_layers: expected list[int]")
    if (
        m_id != _SUITE3_SPEC.model_id
        or m_rev != _SUITE3_SPEC.revision_sha
        or m_params != _SUITE3_SPEC.num_parameters
        or m_layers != _SUITE3_SPEC.num_hidden_layers
        or m_qh != _SUITE3_SPEC.num_attention_heads
        or m_kvh != _SUITE3_SPEC.num_key_value_heads
        or m_hd != _SUITE3_SPEC.head_dim
        or tuple(t_layers) != _SUITE3_SPEC.target_layers
    ):
        holds.append("E47_SUITE3_MODEL_MISMATCH")

    ds = _req_dict(s3, "dataset", where)
    dw = f"{where}.dataset"
    _req_exact_keys(ds, _S3_DATASET_FIELDS, dw)
    ds_id = _req_str(ds, "dataset_id", dw)
    ds_file = _req_str(ds, "dataset_file", dw)
    ds_sha = _req_str(ds, "dataset_sha", dw)
    ds_txt = _req_sha256(ds, "text_sha256", dw)
    if (
        ds_id != _SUITE3_SPEC.dataset_id
        or ds_file != _SUITE3_SPEC.dataset_file
        or ds_sha != _SUITE3_SPEC.dataset_sha
        or ds_txt != _SUITE3_SPEC.dataset_text_sha256
    ):
        holds.append("E47_SUITE3_DATASET_MISMATCH")

    n_win = _req_int(s3, "num_windows", where, lo=1)
    seq_q = _req_int(s3, "seq_len_quantized", where, lo=1)
    if n_win != _SUITE3_SPEC.num_windows or seq_q != _SUITE3_SPEC.seq_len:
        _fail("BAD_COUNT", f"{where}: num_windows={n_win}, seq_len={seq_q}")
    wstarts = _req_list(s3, "window_starts", where)
    if len(wstarts) != _SUITE3_SPEC.num_windows or any(
        isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in wstarts
    ):
        _fail("BAD_TYPE", f"{where}.window_starts invalid")
    if any(
        wstarts[i + 1] - wstarts[i] < _SUITE3_SPEC.prefill_total
        for i in range(len(wstarts) - 1)
    ):
        holds.append("E47_SUITE3_WINDOWS_OVERLAP")

    cap = _req_dict(s3, "capture_verification_window0", where)
    cw = f"{where}.capture_verification_window0"
    _req_exact_keys(cap, _S3_CAPTURE_FIELDS, cw)
    min_cap_cos = _req_float(cap, "min_cosine_vs_live_sdpa", cw, lo=-1.0001, hi=1.0001)
    cap_rows = _req_list(cap, "per_layer", cw)
    if len(cap_rows) != len(_SUITE3_SPEC.target_layers):
        _fail("BAD_COUNT", f"{cw}.per_layer length={len(cap_rows)}")
    cap_cosines: list[float] = []
    cap_max_abs_vals: list[float] = []
    cap_rel_l2_vals: list[float] = []
    cap_all_fin = True
    seen_cap_layers: list[int] = []
    for idx, row in enumerate(cap_rows):
        rw = f"{cw}.per_layer[{idx}]"
        if not isinstance(row, dict):
            _fail("BAD_TYPE", f"{rw}: expected object")
        _req_exact_keys(row, _S3_CAPTURE_ROW_FIELDS, rw)
        li = _req_int(row, "layer", rw, lo=0, hi=1024)
        seen_cap_layers.append(li)
        fin = _req_bool(row, "finite", rw)
        if not fin:
            for k in ("cosine", "max_abs_err", "mse", "rel_l2_err"):
                if row.get(k) is not None:
                    _fail("BAD_TYPE", f"{rw}.{k}: expected null when finite=false")
            cap_all_fin = False
        else:
            cos = _req_float(row, "cosine", rw, lo=-1.0001, hi=1.0001)
            max_err = _req_float(row, "max_abs_err", rw, lo=0.0, hi=1e6)
            mse = _req_float(row, "mse", rw, lo=0.0, hi=1e9)
            rel_l2 = _req_float(row, "rel_l2_err", rw, lo=0.0, hi=1e6)
            if mse > max_err * max_err + 1e-12:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{rw}: mse={mse} exceeds max_abs_err**2={max_err * max_err}",
                )
            cap_cosines.append(cos)
            cap_max_abs_vals.append(max_err)
            cap_rel_l2_vals.append(rel_l2)
    if tuple(seen_cap_layers) != _SUITE3_SPEC.target_layers:
        _fail("BAD_RANGE", f"{cw}.per_layer layers={seen_cap_layers!r}")
    if cap_all_fin:
        _check_close(
            f"{cw}.min_cosine_vs_live_sdpa",
            min_cap_cos,
            min(cap_cosines),
            abs_tol=1e-6,
        )
    if (
        not cap_all_fin
        or min_cap_cos < 0.9999
        or max(cap_max_abs_vals) > 0.05
        or max(cap_rel_l2_vals) > 0.01
    ):
        holds.append("E47_SUITE3_CAPTURE_PARITY_FAILED")

    regimes = _req_dict(s3, "regimes", where)
    _req_exact_keys(regimes, frozenset(_S3_REGIME_KEYS), f"{where}.regimes")

    reg_summary: dict[str, dict[str, Any]] = {}
    for rg_key, rg_tag in (
        ("s0r0_pure_kernel", "S0R0"),
        ("s4r64_hybrid_kernel", "S4R64"),
    ):
        robj = _req_dict(regimes, rg_key, f"{where}.regimes")
        rw = f"{where}.regimes.{rg_key}"
        _req_exact_keys(robj, _S3_REGIME_FIELDS, rw)

        pl = _req_dict(robj, "per_layer", rw)
        _req_exact_keys(pl, frozenset(_SUITE3_SPEC.layer_keys), f"{rw}.per_layer")
        pl_vals: dict[str, dict[str, dict[str, float]]] = {}
        for lkey in _SUITE3_SPEC.layer_keys:
            lobj = _req_dict(pl, lkey, f"{rw}.per_layer")
            lw = f"{rw}.per_layer.{lkey}"
            _req_exact_keys(lobj, frozenset(ARM_ORDER), lw)
            pl_vals[lkey] = {}
            for arm in ARM_ORDER:
                aobj = _req_dict(lobj, arm, lw)
                aw = f"{lw}.{arm}"
                _req_exact_keys(aobj, _S3_LAYER_METRIC_FIELDS, aw)
                pl_vals[lkey][arm] = {
                    mk: _req_float(
                        aobj,
                        mk,
                        aw,
                        lo=-1.0001 if "cosine" in mk else 0.0,
                        hi=1.0001 if "cosine" in mk else 1e6,
                    )
                    for mk in _S3_LAYER_METRICS
                }
                if (
                    pl_vals[lkey][arm]["logit_mae"]
                    > pl_vals[lkey][arm]["logit_rmse"] + 1e-12
                ):
                    _fail(
                        "ARITHMETIC_MISMATCH",
                        f"{aw}: logit_mae={pl_vals[lkey][arm]['logit_mae']} > "
                        f"logit_rmse={pl_vals[lkey][arm]['logit_rmse']}",
                    )
            # Exact algebraic key-kernel identity: K2V3 and K2V2 share 2-bit K
            for kmet in ("logit_mae", "logit_rmse", "softmax_kl", "softmax_l1"):
                _check_close(
                    f"{lw}.k2v3_vs_k2v2.{kmet}",
                    pl_vals[lkey]["e41_k2v3_pack"][kmet],
                    pl_vals[lkey]["e41_k2v2_pack"][kmet],
                    abs_tol=1e-6,
                    rel_tol=1e-6,
                )

        agg = _req_dict(robj, "aggregate", rw)
        _req_exact_keys(agg, frozenset(ARM_ORDER), f"{rw}.aggregate")
        agg_vals: dict[str, dict[str, float]] = {}
        for arm in ARM_ORDER:
            aobj = _req_dict(agg, arm, f"{rw}.aggregate")
            aw = f"{rw}.aggregate.{arm}"
            _req_exact_keys(aobj, _S3_AGG_METRIC_FIELDS, aw)
            parsed_a: dict[str, float] = {}
            for mk in _S3_LAYER_METRICS:
                val = _req_float(
                    aobj,
                    mk,
                    aw,
                    lo=-1.0001 if "cosine" in mk else 0.0,
                    hi=1.0001 if "cosine" in mk else 1e6,
                )
                exp_mean = statistics.fmean(
                    pl_vals[lk][arm][mk] for lk in _SUITE3_SPEC.layer_keys
                )
                _check_close(f"{aw}.{mk}", val, exp_mean, abs_tol=1e-5, rel_tol=1e-5)
                parsed_a[mk] = val
            if parsed_a["logit_mae"] > parsed_a["logit_rmse"] + 1e-12:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{aw}: logit_mae={parsed_a['logit_mae']} > "
                    f"logit_rmse={parsed_a['logit_rmse']}",
                )
            worst_cos = _req_float(
                aobj, "worst_kernel_vs_pysim_cosine", aw, lo=-1.0001, hi=1.0001
            )
            max_abs = _req_float(
                aobj, "max_kernel_vs_pysim_abs_err", aw, lo=0.0, hi=1e6
            )
            min_layer_cos = min(
                pl_vals[lk][arm]["kernel_vs_pysim_cosine"]
                for lk in _SUITE3_SPEC.layer_keys
            )
            max_layer_abs = max(
                pl_vals[lk][arm]["kernel_vs_pysim_max_abs_err"]
                for lk in _SUITE3_SPEC.layer_keys
            )
            if worst_cos > min_layer_cos + 5e-8:
                _fail(
                    "BAD_RANGE",
                    f"{aw}.worst_kernel_vs_pysim_cosine={worst_cos} > "
                    f"min_layer={min_layer_cos}",
                )
            if max_abs + 1e-6 < max_layer_abs:
                _fail(
                    "BAD_RANGE",
                    f"{aw}.max_kernel_vs_pysim_abs_err={max_abs} < "
                    f"max_layer={max_layer_abs}",
                )
            parsed_a["worst_kernel_vs_pysim_cosine"] = worst_cos
            parsed_a["max_kernel_vs_pysim_abs_err"] = max_abs
            agg_vals[arm] = parsed_a

        for kmet in ("logit_mae", "logit_rmse", "softmax_kl", "softmax_l1"):
            _check_close(
                f"{rw}.aggregate.k2v3_vs_k2v2.{kmet}",
                agg_vals["e41_k2v3_pack"][kmet],
                agg_vals["e41_k2v2_pack"][kmet],
                abs_tol=1e-6,
                rel_tol=1e-6,
            )

        h2h = _req_dict(robj, "k3v2_vs_k2v3_head_to_head", rw)
        hw = f"{rw}.k3v2_vs_k2v3_head_to_head"
        _req_exact_keys(h2h, _S3_H2H_FIELDS, hw)
        tot_pairs = _req_int(h2h, "total_layer_window_pairs", hw, lo=1)
        if tot_pairs != _SUITE3_SPEC.total_pairs:
            _fail(
                "BAD_COUNT",
                f"{hw}.total_layer_window_pairs={tot_pairs} != "
                f"{_SUITE3_SPEC.total_pairs}",
            )
        w_kl = _req_int(h2h, "k3v2_wins_softmax_kl", hw, lo=0, hi=tot_pairs)
        w_lrmse = _req_int(h2h, "k3v2_wins_logit_rmse", hw, lo=0, hi=tot_pairs)
        w_cos = _req_int(h2h, "k3v2_wins_attn_out_cosine", hw, lo=0, hi=tot_pairs)
        w_mse = _req_int(h2h, "k3v2_wins_attn_out_mse", hw, lo=0, hi=tot_pairs)
        kl_red = _req_float(
            h2h, "kl_reduction_ratio_k2v3_over_k3v2", hw, lo=1e-6, hi=1e6
        )
        mse_red = _req_float(
            h2h, "mse_reduction_ratio_k2v3_over_k3v2", hw, lo=1e-6, hi=1e6
        )
        d_cos = _req_float(h2h, "delta_cosine_k3v2_minus_k2v3", hw, lo=-2.0, hi=2.0)
        strict_beat = _req_bool(h2h, "k3v2_strictly_beats_k2v3_on_kl_cos_mse", hw)

        k32, k23 = agg_vals["e47_k3v2_pack"], agg_vals["e41_k2v3_pack"]
        if k32["softmax_kl"] <= 0.0:
            _fail(
                "BAD_RANGE",
                f"{hw}: e47_k3v2_pack.softmax_kl={k32['softmax_kl']} must be > 0",
            )
        if k32["attn_out_mse"] <= 0.0:
            _fail(
                "BAD_RANGE",
                f"{hw}: e47_k3v2_pack.attn_out_mse={k32['attn_out_mse']} must be > 0",
            )
        _check_close(
            f"{hw}.kl_reduction_ratio",
            kl_red,
            k23["softmax_kl"] / k32["softmax_kl"],
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
        _check_close(
            f"{hw}.mse_reduction_ratio",
            mse_red,
            k23["attn_out_mse"] / k32["attn_out_mse"],
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
        _check_close(
            f"{hw}.delta_cosine",
            d_cos,
            k32["attn_out_cosine"] - k23["attn_out_cosine"],
            abs_tol=1e-5,
        )
        exp_strict = (
            k32["softmax_kl"] < k23["softmax_kl"]
            and k32["attn_out_cosine"] > k23["attn_out_cosine"]
            and k32["attn_out_mse"] < k23["attn_out_mse"]
        )
        if strict_beat != exp_strict:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{hw}.k3v2_strictly_beats={strict_beat} != {exp_strict}",
            )

        cos_non_win_layers: list[str] = []
        mse_non_win_layers: list[str] = []
        for hkey, w_val, mkey, higher_better in (
            ("k3v2_wins_softmax_kl", w_kl, "softmax_kl", False),
            ("k3v2_wins_logit_rmse", w_lrmse, "logit_rmse", False),
            ("k3v2_wins_attn_out_cosine", w_cos, "attn_out_cosine", True),
            ("k3v2_wins_attn_out_mse", w_mse, "attn_out_mse", False),
        ):
            strict_win_layers = [
                lk
                for lk in _SUITE3_SPEC.layer_keys
                if (
                    pl_vals[lk]["e47_k3v2_pack"][mkey]
                    > pl_vals[lk]["e41_k2v3_pack"][mkey]
                    if higher_better
                    else pl_vals[lk]["e47_k3v2_pack"][mkey]
                    < pl_vals[lk]["e41_k2v3_pack"][mkey]
                )
            ]
            non_win_layers = [
                lk for lk in _SUITE3_SPEC.layer_keys if lk not in strict_win_layers
            ]
            if mkey == "attn_out_cosine":
                cos_non_win_layers = non_win_layers
            elif mkey == "attn_out_mse":
                mse_non_win_layers = non_win_layers
            lo_bound = len(strict_win_layers)
            hi_bound = tot_pairs - len(non_win_layers)
            if not (lo_bound <= w_val <= hi_bound):
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{hw}.{hkey}={w_val} outside per-layer pigeonhole bounds "
                    f"[{lo_bound}, {hi_bound}]",
                )

        if not strict_beat or w_kl != tot_pairs or w_lrmse != tot_pairs:
            holds.append(f"E47_SUITE3_{rg_tag}_K3V2_QUALITY_WIN_FAILED")
        pysim_parity_ok = all(
            agg_vals[a]["worst_kernel_vs_pysim_cosine"] >= 0.999
            and agg_vals[a]["max_kernel_vs_pysim_abs_err"] <= 0.05
            and agg_vals[a]["kernel_vs_deq_fp32_cosine"] >= 0.999
            and agg_vals[a]["kernel_vs_deq_fp32_max_abs_err"] <= 0.05
            and agg_vals[a]["kernel_vs_pysim_cosine"] >= 0.999
            and agg_vals[a]["kernel_vs_pysim_max_abs_err"] <= 0.05
            and agg_vals[a]["kernel_vs_pysim_rel_l2"] <= 0.025
            and all(
                pl_vals[lk][a]["kernel_vs_deq_fp32_cosine"] >= 0.999
                and pl_vals[lk][a]["kernel_vs_deq_fp32_max_abs_err"] <= 0.05
                and pl_vals[lk][a]["kernel_vs_pysim_cosine"] >= 0.999
                and pl_vals[lk][a]["kernel_vs_pysim_max_abs_err"] <= 0.05
                and pl_vals[lk][a]["kernel_vs_pysim_rel_l2"] <= 0.025
                for lk in _SUITE3_SPEC.layer_keys
            )
            for a in ARM_ORDER
        )
        if not pysim_parity_ok:
            holds.append(f"E47_SUITE3_{rg_tag}_PYSIM_PARITY_FAILED")

        reg_summary[rg_key] = {
            "k3v2_kl": k32["softmax_kl"],
            "k2v3_kl": k23["softmax_kl"],
            "kl_reduction_x": kl_red,
            "k3v2_cos": k32["attn_out_cosine"],
            "k2v3_cos": k23["attn_out_cosine"],
            "delta_cos": d_cos,
            "k3v2_mse": k32["attn_out_mse"],
            "k2v3_mse": k23["attn_out_mse"],
            "mse_reduction_x": mse_red,
            "wins_kl": w_kl,
            "wins_logit_rmse": w_lrmse,
            "wins_cos": w_cos,
            "wins_mse": w_mse,
            "cos_non_win_layers": cos_non_win_layers,
            "mse_non_win_layers": mse_non_win_layers,
            "total_pairs": tot_pairs,
            "k3v2_worst_pysim_cos": k32["worst_kernel_vs_pysim_cosine"],
            "k3v2_strict_beat": strict_beat,
            "l0_k3v2_cos": pl_vals["L0"]["e47_k3v2_pack"]["attn_out_cosine"],
            "l0_k2v3_cos": pl_vals["L0"]["e41_k2v3_pack"]["attn_out_cosine"],
            "l27_k3v2_mse": pl_vals["L27"]["e47_k3v2_pack"]["attn_out_mse"],
            "l27_k2v3_mse": pl_vals["L27"]["e41_k2v3_pack"]["attn_out_mse"],
        }

    s3_pass = _req_bool(s3, "pass", where)
    exp_s3_pass = bool(
        min_cap_cos >= 0.9999
        and cap_all_fin
        and reg_summary["s0r0_pure_kernel"]["k3v2_strict_beat"]
        and reg_summary["s4r64_hybrid_kernel"]["k3v2_strict_beat"]
        and reg_summary["s0r0_pure_kernel"]["k3v2_worst_pysim_cos"] >= 0.999
        and reg_summary["s4r64_hybrid_kernel"]["k3v2_worst_pysim_cos"] >= 0.999
    )
    if s3_pass != exp_s3_pass:
        _fail("ARITHMETIC_MISMATCH", f"{where}.pass={s3_pass} != {exp_s3_pass}")

    model_out = {
        "model_id": m_id,
        "revision_sha": m_rev,
        "num_parameters": m_params,
        "num_hidden_layers": m_layers,
        "num_attention_heads": m_qh,
        "num_key_value_heads": m_kvh,
        "head_dim": m_hd,
        "target_layers": list(t_layers),
    }
    ds_out = {
        "dataset_id": ds_id,
        "dataset_file": ds_file,
        "dataset_sha": ds_sha,
        "text_sha256": ds_txt,
    }
    s3_metrics = {
        "suite3_num_windows": n_win,
        "suite3_total_heads": _SUITE3_SPEC.total_heads,
        "suite3_capture_min_cos": min_cap_cos,
        "suite3_s0r0_k3v2_kl": float(reg_summary["s0r0_pure_kernel"]["k3v2_kl"]),
        "suite3_s0r0_k2v3_kl": float(reg_summary["s0r0_pure_kernel"]["k2v3_kl"]),
        "suite3_s0r0_kl_reduction_x": float(
            reg_summary["s0r0_pure_kernel"]["kl_reduction_x"]
        ),
        "suite3_s0r0_wins_kl": int(reg_summary["s0r0_pure_kernel"]["wins_kl"]),
        "suite3_s0r0_wins_logit_rmse": int(
            reg_summary["s0r0_pure_kernel"]["wins_logit_rmse"]
        ),
        "suite3_s0r0_wins_cos": int(reg_summary["s0r0_pure_kernel"]["wins_cos"]),
        "suite3_s0r0_wins_mse": int(reg_summary["s0r0_pure_kernel"]["wins_mse"]),
        "suite3_s0r0_cos_non_win_layers": list(
            reg_summary["s0r0_pure_kernel"]["cos_non_win_layers"]
        ),
        "suite3_s0r0_mse_non_win_layers": list(
            reg_summary["s0r0_pure_kernel"]["mse_non_win_layers"]
        ),
        "suite3_s0r0_k3v2_cos": float(reg_summary["s0r0_pure_kernel"]["k3v2_cos"]),
        "suite3_s0r0_k2v3_cos": float(reg_summary["s0r0_pure_kernel"]["k2v3_cos"]),
        "suite3_s0r0_mse_reduction_x": float(
            reg_summary["s0r0_pure_kernel"]["mse_reduction_x"]
        ),
        "suite3_s0r0_k3v2_worst_pysim_cos": float(
            reg_summary["s0r0_pure_kernel"]["k3v2_worst_pysim_cos"]
        ),
        "suite3_s0r0_l0_k3v2_cos": float(
            reg_summary["s0r0_pure_kernel"]["l0_k3v2_cos"]
        ),
        "suite3_s0r0_l0_k2v3_cos": float(
            reg_summary["s0r0_pure_kernel"]["l0_k2v3_cos"]
        ),
        "suite3_s4r64_k3v2_kl": float(reg_summary["s4r64_hybrid_kernel"]["k3v2_kl"]),
        "suite3_s4r64_k2v3_kl": float(reg_summary["s4r64_hybrid_kernel"]["k2v3_kl"]),
        "suite3_s4r64_kl_reduction_x": float(
            reg_summary["s4r64_hybrid_kernel"]["kl_reduction_x"]
        ),
        "suite3_s4r64_wins_kl": int(reg_summary["s4r64_hybrid_kernel"]["wins_kl"]),
        "suite3_s4r64_wins_logit_rmse": int(
            reg_summary["s4r64_hybrid_kernel"]["wins_logit_rmse"]
        ),
        "suite3_s4r64_wins_cos": int(reg_summary["s4r64_hybrid_kernel"]["wins_cos"]),
        "suite3_s4r64_wins_mse": int(reg_summary["s4r64_hybrid_kernel"]["wins_mse"]),
        "suite3_s4r64_cos_non_win_layers": list(
            reg_summary["s4r64_hybrid_kernel"]["cos_non_win_layers"]
        ),
        "suite3_s4r64_mse_non_win_layers": list(
            reg_summary["s4r64_hybrid_kernel"]["mse_non_win_layers"]
        ),
        "suite3_s4r64_k3v2_cos": float(reg_summary["s4r64_hybrid_kernel"]["k3v2_cos"]),
        "suite3_s4r64_k2v3_cos": float(reg_summary["s4r64_hybrid_kernel"]["k2v3_cos"]),
        "suite3_s4r64_mse_reduction_x": float(
            reg_summary["s4r64_hybrid_kernel"]["mse_reduction_x"]
        ),
        "suite3_s4r64_k3v2_worst_pysim_cos": float(
            reg_summary["s4r64_hybrid_kernel"]["k3v2_worst_pysim_cos"]
        ),
        "suite3_s4r64_l0_k3v2_cos": float(
            reg_summary["s4r64_hybrid_kernel"]["l0_k3v2_cos"]
        ),
        "suite3_s4r64_l0_k2v3_cos": float(
            reg_summary["s4r64_hybrid_kernel"]["l0_k2v3_cos"]
        ),
        "suite3_s4r64_l27_k3v2_mse": float(
            reg_summary["s4r64_hybrid_kernel"]["l27_k3v2_mse"]
        ),
        "suite3_s4r64_l27_k2v3_mse": float(
            reg_summary["s4r64_hybrid_kernel"]["l27_k2v3_mse"]
        ),
        "suite3_pass": s3_pass,
    }
    return s3_metrics, model_out, ds_out


# ---------------------------------------------------------------- manifest check
def validate_bundle_manifest(
    manifest: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    receipt_file_bytes: int | None = None,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
) -> None:
    """Cross-check ``BUNDLE_MANIFEST.json`` against validated E47 report and on-disk files."""
    where = "BUNDLE_MANIFEST"
    if not isinstance(manifest, Mapping):
        _fail("BAD_MANIFEST", f"{where}: expected JSON object")
    _scan_doc(manifest, where)
    if _req_str(manifest, "schema", where) != MANIFEST_SCHEMA:
        _fail("BAD_MANIFEST", f"{where}.schema mismatch")
    if _req_str(manifest, "bundle_id", where) != EXPECTED_BUNDLE_ID:
        _fail("BAD_MANIFEST", f"{where}.bundle_id mismatch")
    _req_utc(manifest, "generated_utc", where)
    policy = _req_dict(manifest, "policy", where)
    if (
        _req_str(policy, "classification", f"{where}.policy")
        != "PUBLIC_REPRODUCIBILITY_BUNDLE"
    ):
        _fail("BAD_MANIFEST", f"{where}.policy.classification mismatch")
    if _req_str(policy, "license", f"{where}.policy") != "Apache-2.0":
        _fail("BAD_MANIFEST", f"{where}.policy.license mismatch")

    bdocs = _req_list(manifest, "bundle_documents", where)
    if (
        len(bdocs) != 2
        or any(not isinstance(x, str) for x in bdocs)
        or set(bdocs) != {BUNDLED_MANIFEST_NAME, BUNDLED_README_NAME}
    ):
        _fail("MANIFEST_MISMATCH", f"{where}.bundle_documents mismatch: {bdocs!r}")

    hws = _req_dict(manifest, "hardware_and_software", where)
    hwsw = f"{where}.hardware_and_software"
    rep_hw = report["hardware"]
    if _req_str(hws, "driver", hwsw) != rep_hw["driver_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.driver")
    if _req_str(hws, "cuda", hwsw) != rep_hw["cuda_version_torch"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.cuda")
    if _req_str(hws, "torch", hwsw) != rep_hw["torch_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.torch")
    if _req_str(hws, "nvcc", hwsw) != rep_hw["nvcc_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.nvcc")
    if _req_str(hws, "python", hwsw) != rep_hw["python_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.python")
    if _req_str(hws, "provenance", hwsw) != "MEASURED_CLOUD_COLAB_HARDWARE":
        _fail("MANIFEST_MISMATCH", f"{hwsw}.provenance")
    _check_rad_mask(hws.get("rademacher_mask_u32"), f"{hwsw}.rademacher_mask_u32")

    mqc = _req_dict(hws, "quantizer_constants", hwsw)
    mqcw = f"{hwsw}.quantizer_constants"
    _req_exact_keys(mqc, _MANIFEST_QUANT_FIELDS, mqcw)
    rep_qc = report["quantizer_constants"]
    _check_close(
        f"{mqcw}.opt_delta_3bit",
        _req_float(mqc, "opt_delta_3bit", mqcw, lo=0.001, hi=10.0),
        float(rep_qc["opt_delta_3bit"]),
        abs_tol=1e-6,
    )
    _check_close(
        f"{mqcw}.opt_delta_2bit",
        _req_float(mqc, "opt_delta_2bit", mqcw, lo=0.001, hi=10.0),
        float(rep_qc["opt_delta_2bit"]),
        abs_tol=1e-6,
    )
    for qkey in ("k3_bytes_per_row", "v2_bytes_per_row", "total_bytes_per_kv"):
        if _req_int(mqc, qkey, mqcw, lo=1, hi=8192) != int(rep_qc[qkey]):
            _fail("MANIFEST_MISMATCH", f"{mqcw}.{qkey}")
    if _req_bool(mqc, "byte_iso_with_e41_k2v3", mqcw) != bool(
        rep_qc["byte_iso_with_e41_k2v3"]
    ):
        _fail("MANIFEST_MISMATCH", f"{mqcw}.byte_iso_with_e41_k2v3")

    ms3m = _req_dict(hws, "suite3_model", hwsw)
    ms3mw = f"{hwsw}.suite3_model"
    _req_exact_keys(ms3m, _S3_MODEL_FIELDS, ms3mw)
    rep_m = report["model"]
    for smkey in ("model_id", "revision_sha"):
        if _req_str(ms3m, smkey, ms3mw) != rep_m[smkey]:
            _fail("MANIFEST_MISMATCH", f"{ms3mw}.{smkey}")
    for imkey in (
        "num_parameters",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    ):
        if _req_int(ms3m, imkey, ms3mw, lo=1) != int(rep_m[imkey]):
            _fail("MANIFEST_MISMATCH", f"{ms3mw}.{imkey}")
    mt_layers = _req_list(ms3m, "target_layers", ms3mw)
    if any(isinstance(x, bool) or not isinstance(x, int) for x in mt_layers):
        _fail("BAD_TYPE", f"{ms3mw}.target_layers: expected list[int]")
    if mt_layers != rep_m["target_layers"]:
        _fail("MANIFEST_MISMATCH", f"{ms3mw}.target_layers")

    ms3d = _req_dict(hws, "suite3_dataset", hwsw)
    ms3dw = f"{hwsw}.suite3_dataset"
    _req_exact_keys(ms3d, _S3_DATASET_FIELDS, ms3dw)
    rep_d = report["dataset"]
    for sdkey in ("dataset_id", "dataset_file", "dataset_sha"):
        if _req_str(ms3d, sdkey, ms3dw) != rep_d[sdkey]:
            _fail("MANIFEST_MISMATCH", f"{ms3dw}.{sdkey}")
    if not hmac.compare_digest(
        _req_sha256(ms3d, "text_sha256", ms3dw), str(rep_d["text_sha256"])
    ):
        _fail("MANIFEST_MISMATCH", f"{ms3dw}.text_sha256")

    raw_receipts = _req_list(manifest, "raw_receipts", where)
    if len(raw_receipts) != 1 or not isinstance(raw_receipts[0], dict):
        _fail("BAD_MANIFEST", f"{where}.raw_receipts must contain exactly 1 object")
    entry = raw_receipts[0]
    ew = f"{where}.raw_receipts[0]"
    if _req_str(entry, "filename", ew) != BUNDLED_RECEIPT_NAME:
        _fail("MANIFEST_MISMATCH", f"{ew}.filename")
    if _req_str(entry, "bundled_path", ew) != f"receipts/{BUNDLED_RECEIPT_NAME}":
        _fail("MANIFEST_MISMATCH", f"{ew}.bundled_path")
    rec_bytes = _req_int(entry, "bytes", ew, lo=1)
    orig_bytes = _req_int(entry, "original_verbatim_bytes", ew, lo=1)
    if orig_bytes != rec_bytes:
        _fail("MANIFEST_MISMATCH", f"{ew}.original_verbatim_bytes != bytes")
    if receipt_file_bytes is not None and rec_bytes != receipt_file_bytes:
        _fail("MANIFEST_MISMATCH", f"{ew}.bytes={rec_bytes} != {receipt_file_bytes}")
    m_sha = _req_sha256(entry, "sha256", ew)
    m_orig = _req_sha256(entry, "original_verbatim_file_sha256", ew)
    m_priv = _req_sha256(entry, "original_private_archive_sha256", ew)
    if not (hmac.compare_digest(m_orig, m_sha) and hmac.compare_digest(m_priv, m_sha)):
        _fail("MANIFEST_MISMATCH", f"{ew}: verbatim archive sha256 mismatch")
    if report["receipt_file_sha256"] is not None and not hmac.compare_digest(
        m_sha, str(report["receipt_file_sha256"])
    ):
        _fail("MANIFEST_MISMATCH", f"{ew}.sha256")
    if not hmac.compare_digest(
        _req_sha256(entry, "embedded_receipt_sha256", ew), str(report["receipt_sha256"])
    ):
        _fail("MANIFEST_MISMATCH", f"{ew}.embedded_receipt_sha256")
    if not hmac.compare_digest(
        _req_sha256(entry, "recorded_script_sha256", ew), str(report["script_sha256"])
    ):
        _fail("MANIFEST_MISMATCH", f"{ew}.recorded_script_sha256")
    if not hmac.compare_digest(
        _req_sha256(entry, "recorded_cuda_source_sha256", ew),
        str(report["cuda_source_sha256"]),
    ):
        _fail("MANIFEST_MISMATCH", f"{ew}.recorded_cuda_source_sha256")
    redacted_fields = _req_list(entry, "redacted_fields", ew)
    if redacted_fields != []:
        _fail(
            "MANIFEST_MISMATCH",
            f"{ew}.redacted_fields must be empty, got {redacted_fields!r}",
        )
    if _req_utc(entry, "started_utc", ew) != report["started_utc"]:
        _fail("MANIFEST_MISMATCH", f"{ew}.started_utc")
    if _req_utc(entry, "finished_utc", ew) != report["finished_utc"]:
        _fail("MANIFEST_MISMATCH", f"{ew}.finished_utc")
    _check_close(
        f"{ew}.total_wall_s",
        _req_float(entry, "total_wall_s", ew, lo=0.0),
        float(report["total_wall_s"]),
        abs_tol=0.02,
    )

    readme_doc = _req_dict(manifest, "readme_document", where)
    rdw = f"{where}.readme_document"
    _req_exact_keys(readme_doc, _README_DOC_FIELDS, rdw)
    if _req_str(readme_doc, "filename", rdw) != BUNDLED_README_NAME:
        _fail("MANIFEST_MISMATCH", f"{rdw}.filename")
    if _req_str(readme_doc, "bundled_path", rdw) != BUNDLED_README_NAME:
        _fail("MANIFEST_MISMATCH", f"{rdw}.bundled_path")
    rd_bytes = _req_int(readme_doc, "bytes", rdw, lo=1)
    rd_sha = _req_sha256(readme_doc, "sha256", rdw)
    if readme_path is not None:
        raw_rd, _ = _read_regular_file(readme_path)
        if len(raw_rd) != rd_bytes:
            _fail("MANIFEST_MISMATCH", f"{rdw}.bytes={rd_bytes} != {len(raw_rd)}")
        actual_rd_sha = hashlib.sha256(raw_rd).hexdigest()
        if not hmac.compare_digest(rd_sha, actual_rd_sha):
            _fail("MANIFEST_MISMATCH", f"{rdw}.sha256={rd_sha} != {actual_rd_sha}")

    comp = _req_dict(manifest, "companion_analyzer", where)
    cw = f"{where}.companion_analyzer"
    _req_exact_keys(comp, _COMPANION_ANALYZER_FIELDS, cw)
    if _req_str(comp, "filename", cw) != COMPANION_ANALYZER_NAME:
        _fail("MANIFEST_MISMATCH", f"{cw}.filename mismatch")
    if _req_str(comp, "repo_relative_path", cw) != COMPANION_ANALYZER_REL.as_posix():
        _fail("MANIFEST_MISMATCH", f"{cw}.repo_relative_path mismatch")
    comp_bytes = _req_int(comp, "bytes", cw, lo=1)
    comp_sha = _req_sha256(comp, "sha256", cw)
    _req_str(comp, "role", cw)
    if _req_str(comp, "evidence_class", cw) != "OFFLINE_VALIDATOR":
        _fail("MANIFEST_MISMATCH", f"{cw}.evidence_class mismatch")
    if _req_str(comp, "test_suite", cw) != COMPANION_TEST_SUITE_REL.as_posix():
        _fail("MANIFEST_MISMATCH", f"{cw}.test_suite mismatch")
    ts_bytes = _req_int(comp, "test_suite_bytes", cw, lo=1)
    ts_sha = _req_sha256(comp, "test_suite_sha256", cw)
    _req_str(comp, "notes", cw)

    target_analyzer = (
        Path(analyzer_path) if analyzer_path is not None else Path(__file__).resolve()
    )
    raw_analyzer, _ = _read_regular_file(target_analyzer)
    if len(raw_analyzer) != comp_bytes:
        _fail(
            "MANIFEST_MISMATCH",
            f"{cw}.bytes={comp_bytes} != actual {len(raw_analyzer)}",
        )
    actual_analyzer_sha = hashlib.sha256(raw_analyzer).hexdigest()
    if not hmac.compare_digest(comp_sha, actual_analyzer_sha):
        _fail(
            "MANIFEST_MISMATCH",
            f"{cw}.sha256={comp_sha} != actual {actual_analyzer_sha}",
        )

    if test_suite_path is not None:
        raw_ts, _ = _read_regular_file(test_suite_path)
        if len(raw_ts) != ts_bytes:
            _fail(
                "MANIFEST_MISMATCH",
                f"{cw}.test_suite_bytes={ts_bytes} != actual {len(raw_ts)}",
            )
        actual_ts_sha = hashlib.sha256(raw_ts).hexdigest()
        if not hmac.compare_digest(ts_sha, actual_ts_sha):
            _fail(
                "MANIFEST_MISMATCH",
                f"{cw}.test_suite_sha256={ts_sha} != actual {actual_ts_sha}",
            )

    hm = _req_dict(manifest, "headline_verified_metrics", where)
    m = report["metrics"]
    qc = report["quantizer_constants"]
    exact_int_checks: tuple[tuple[str, int], ...] = (
        ("k3_bytes_per_row", int(qc["k3_bytes_per_row"])),
        ("v2_bytes_per_row", int(qc["v2_bytes_per_row"])),
        ("total_bytes_per_kv", int(qc["total_bytes_per_kv"])),
        ("ptxas_zero_spill_kernels", int(m["ptxas_zero_spill_kernels"])),
        ("ptxas_total_kernels", int(m["ptxas_total_kernels"])),
        ("ptxas_total_stack_bytes", int(m["ptxas_total_stack_bytes"])),
        ("ptxas_total_spill_bytes", int(m["ptxas_total_spill_bytes"])),
        ("runtime_zero_local_kernels", int(m["runtime_zero_local_kernels"])),
        ("runtime_total_kernels", int(m["runtime_total_kernels"])),
        ("suite1_i3_lop3_exact", int(m["suite1_i3_lop3_exact"])),
        ("suite1_i3_tile_exact", int(m["suite1_i3_tile_exact"])),
        ("suite1_grid_pass_cells", int(m["suite1_grid_pass_cells"])),
        ("suite1_grid_total_cells", int(m["suite1_grid_total_cells"])),
        ("suite1_neg_controls_rejected", int(m["suite1_neg_controls_rejected"])),
        ("suite1_neg_controls_total", int(m["suite1_neg_controls_total"])),
        ("suite2a_k3v2_vs_k2v3_wins", int(m["suite2a_k3v2_vs_k2v3_wins"])),
        ("suite2a_total_cells", int(m["suite2a_total_cells"])),
        ("suite2a_clock_matched_wins", int(m["suite2a_clock_matched_wins"])),
        ("suite2a_lower_clock_wins", int(m["suite2a_lower_clock_wins"])),
        ("suite2a_higher_clock_wins", int(m["suite2a_higher_clock_wins"])),
        ("suite2b_k3v2_m16_temp_c", int(m["suite2b_k3v2_m16_temp_c"])),
        ("suite2b_k2v3_m16_temp_c", int(m["suite2b_k2v3_m16_temp_c"])),
        ("suite3_num_windows", int(m["suite3_num_windows"])),
        ("suite3_total_heads", int(m["suite3_total_heads"])),
        ("suite3_s0r0_wins_kl", int(m["suite3_s0r0_wins_kl"])),
        ("suite3_s0r0_wins_logit_rmse", int(m["suite3_s0r0_wins_logit_rmse"])),
        ("suite3_s4r64_wins_kl", int(m["suite3_s4r64_wins_kl"])),
        ("suite3_s4r64_wins_logit_rmse", int(m["suite3_s4r64_wins_logit_rmse"])),
    )
    if (
        m["suite1_k3v2_deq_min_cosine"] is None
        or m["suite1_k3v2_deq_max_abs_err"] is None
    ):
        _fail(
            "MANIFEST_MISMATCH",
            f"{where}.hm: Suite 1 exactness metrics are null (0 finite cells)",
        )
    float_checks: tuple[tuple[str, float, float], ...] = (
        ("suite1_k3v2_deq_min_cosine", float(m["suite1_k3v2_deq_min_cosine"]), 1e-6),
        ("suite1_k3v2_deq_max_abs_err", float(m["suite1_k3v2_deq_max_abs_err"]), 1e-6),
        ("suite2a_min_speedup", float(m["suite2a_min_speedup"]), 1e-5),
        ("suite2a_max_speedup", float(m["suite2a_max_speedup"]), 1e-5),
        ("suite2a_min_ci95_lo", float(m["suite2a_min_ci95_lo"]), 1e-5),
        (
            "suite2a_max_wall_event_gap_pct",
            float(m["suite2a_max_wall_event_gap_pct"]),
            1e-4,
        ),
        (
            "suite2b_weights_32l_torch_mib",
            float(m["suite2b_weights_32l_torch_mib"]),
            1e-2,
        ),
        ("suite2b_k3v2_peak_nvml_mib", float(m["suite2b_k3v2_peak_nvml_mib"]), 1e-2),
        ("suite2b_k3v2_peak_cuda_mib", float(m["suite2b_k3v2_peak_cuda_mib"]), 1e-2),
        ("suite2b_k3v2_peak_free_mib", float(m["suite2b_k3v2_peak_free_mib"]), 1e-2),
        ("suite2b_k2v3_peak_nvml_mib", float(m["suite2b_k2v3_peak_nvml_mib"]), 1e-2),
        ("suite2b_k2v2_peak_nvml_mib", float(m["suite2b_k2v2_peak_nvml_mib"]), 1e-2),
        ("suite2b_k3v2_m1_median_ms", float(m["suite2b_k3v2_m1_median_ms"]), 1e-3),
        ("suite2b_k3v2_m1_tok_s", float(m["suite2b_k3v2_m1_tok_s"]), 1e-4),
        ("suite2b_k3v2_m16_median_ms", float(m["suite2b_k3v2_m16_median_ms"]), 1e-3),
        ("suite2b_k3v2_m16_tok_s", float(m["suite2b_k3v2_m16_tok_s"]), 1e-3),
        (
            "suite2b_k2v3_m16_median_ms",
            float(m["suite2b_k2v3_m16_median_ms"]),
            1e-3,
        ),
        (
            "suite2b_k2v3_m16_sm_clock_mhz",
            float(m["suite2b_k2v3_m16_sm_clock_mhz"]),
            1e-2,
        ),
        ("suite3_capture_min_cos", float(m["suite3_capture_min_cos"]), 1e-6),
        ("suite3_s0r0_k3v2_kl", float(m["suite3_s0r0_k3v2_kl"]), 1e-5),
        ("suite3_s0r0_k2v3_kl", float(m["suite3_s0r0_k2v3_kl"]), 1e-5),
        ("suite3_s0r0_kl_reduction_x", float(m["suite3_s0r0_kl_reduction_x"]), 1e-4),
        ("suite3_s0r0_k3v2_cos", float(m["suite3_s0r0_k3v2_cos"]), 1e-5),
        ("suite3_s0r0_k2v3_cos", float(m["suite3_s0r0_k2v3_cos"]), 1e-5),
        ("suite3_s0r0_mse_reduction_x", float(m["suite3_s0r0_mse_reduction_x"]), 1e-4),
        (
            "suite3_s0r0_k3v2_worst_pysim_cos",
            float(m["suite3_s0r0_k3v2_worst_pysim_cos"]),
            1e-7,
        ),
        ("suite3_s4r64_k3v2_kl", float(m["suite3_s4r64_k3v2_kl"]), 1e-5),
        ("suite3_s4r64_k2v3_kl", float(m["suite3_s4r64_k2v3_kl"]), 1e-5),
        ("suite3_s4r64_kl_reduction_x", float(m["suite3_s4r64_kl_reduction_x"]), 1e-4),
        ("suite3_s4r64_k3v2_cos", float(m["suite3_s4r64_k3v2_cos"]), 1e-5),
        ("suite3_s4r64_k2v3_cos", float(m["suite3_s4r64_k2v3_cos"]), 1e-5),
        (
            "suite3_s4r64_mse_reduction_x",
            float(m["suite3_s4r64_mse_reduction_x"]),
            1e-4,
        ),
        (
            "suite3_s4r64_k3v2_worst_pysim_cos",
            float(m["suite3_s4r64_k3v2_worst_pysim_cos"]),
            1e-7,
        ),
    )
    expected_hm_keys = frozenset(
        {
            "status",
            "verdict",
            "fleet_watt_credit_w",
            "speculative_watt_credit_w",
            *(k for k, _ in exact_int_checks),
            *(k for k, _, _ in float_checks),
        }
    )
    _req_exact_keys(hm, expected_hm_keys, f"{where}.headline_verified_metrics")

    if (
        _req_str(hm, "status", f"{where}.hm") != "COMPLETE"
        or report["status"] != "COMPLETE"
    ):
        _fail("MANIFEST_MISMATCH", f"{where}.hm.status != COMPLETE")
    if (
        _req_str(hm, "verdict", f"{where}.hm") != EXPECTED_VERDICT
        or report["receipt_verdict"] != EXPECTED_VERDICT
    ):
        _fail("MANIFEST_MISMATCH", f"{where}.hm.verdict != {EXPECTED_VERDICT}")
    if _req_float(hm, "fleet_watt_credit_w", f"{where}.hm") != 0.0:
        _fail("WATT_CREDIT_NONZERO", f"{where}.hm.fleet_watt_credit_w")
    if _req_float(hm, "speculative_watt_credit_w", f"{where}.hm") != 0.0:
        _fail("WATT_CREDIT_NONZERO", f"{where}.hm.speculative_watt_credit_w")

    for key, expected_int in exact_int_checks:
        if _req_int(hm, key, f"{where}.hm", lo=0) != expected_int:
            _fail("MANIFEST_MISMATCH", f"{where}.hm.{key} != {expected_int}")

    for key, expected_val, tol in float_checks:
        _check_close(
            f"{where}.hm.{key}",
            _req_float(hm, key, f"{where}.hm"),
            expected_val,
            abs_tol=tol,
        )


# ---------------------------------------------------------------- dynamic caveats
def _ascii_safe(text: str) -> str:
    """Escape any non-ASCII characters so rendered reports and caveats stay pure ASCII."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _fmt_opt(val: Any, spec: str) -> str:
    """Format an optional float without crashing or emitting fake sentinel numbers."""
    return "n/a" if val is None else format(float(val), spec)


def _build_caveats(
    verdict: str,
    result: Mapping[str, Any],
    holds: Sequence[str],
) -> list[str]:
    """Build dynamic, strictly hold-conditioned pure-ASCII scientific caveats.

    Every hold in ``ALL_HOLD_CODES`` suppresses ``"PASS certifies"`` and explicitly
    conditions every affected domain caveat so no claim is ever made on a held receipt.
    """
    hold_set = set(holds)
    hw = result["hardware"]
    m = result["metrics"]
    gpu_name_safe = _ascii_safe(str(hw["gpu_name"]))
    pwr_w = float(hw["power_limit_w"])
    model_id_safe = _ascii_safe(str(result["model"]["model_id"]))

    cross_holds = sorted(h for h in hold_set if h in _CROSS_DOMAIN_HOLD_CODES)
    s0_holds = sorted(h for h in hold_set if h in _SUITE0_HOLD_CODES)
    s1_holds = sorted(h for h in hold_set if h in _SUITE1_HOLD_CODES)
    s2a_holds = sorted(h for h in hold_set if h in _SUITE2A_HOLD_CODES)
    s2b_holds = sorted(h for h in hold_set if h in _SUITE2B_HOLD_CODES)
    s3_holds = sorted(h for h in hold_set if h in _SUITE3_HOLD_CODES)

    if verdict == "PASS":
        opening = (
            f"PASS certifies offline receipt integrity, {gpu_name_safe} "
            f"{pwr_w:.1f} W power cap, "
            f"{m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} zero-spill "
            f"PTXAS + {m['runtime_zero_local_kernels']}/{m['runtime_total_kernels']} "
            f"zero-local runtime kernels, {m['suite1_grid_pass_cells']}/"
            f"{m['suite1_grid_total_cells']} kernel-vs-FP32 exactness cells and "
            f"{m['suite1_neg_controls_rejected']}/{m['suite1_neg_controls_total']} "
            f"rejected negative controls, {m['suite2a_k3v2_vs_k2v3_wins']}/"
            f"{m['suite2a_total_cells']} paired ABBA K3V2 median wins over byte-iso "
            f"K2V3 ({m['suite2a_mean_wins']}/{m['suite2a_total_cells']} mean, "
            f"{m['suite2a_wall_wins']}/{m['suite2a_total_cells']} wall, "
            f"{m['suite2a_event_wins']}/{m['suite2a_total_cells']} event), "
            f"physical 32L 512K VRAM residency parity ({m['suite2b_k3v2_peak_nvml_mib']:.2f} "
            f"MiB NVML / {m['suite2b_k3v2_peak_free_mib']:.2f} MiB free), and "
            f"compiled-kernel real {model_id_safe} quality "
            f"({m['suite3_s0r0_kl_reduction_x']:.2f}x/"
            f"{m['suite3_s4r64_kl_reduction_x']:.2f}x lower KL, "
            f"{m['suite3_s0r0_wins_kl']}/{_SUITE3_SPEC.total_pairs} wins). "
            "It is not a production deployment approval and grants 0.0 W fleet watt "
            "credit."
        )
    else:
        hold_list = ", ".join(holds) if holds else "unknown"
        opening = (
            f"HOLD: validation failed -- {len(holds)} gate(s) not met ({hold_list}). "
            f"Observed GPU={gpu_name_safe} ({pwr_w:.1f} W cap). "
            "Offline receipt schema and self-seal parsed cleanly, but this receipt is "
            "NOT certified; it is not a production deployment approval and grants "
            "0.0 W fleet watt credit."
        )

    s0_all = sorted(set(s0_holds + cross_holds))
    if s0_all:
        s0_caveat = (
            "Suite 0 zero-spill PTXAS / runtime verification NOT certified "
            f"(HOLD: {', '.join(s0_all)})."
        )
    else:
        s0_caveat = (
            f"Suite 0 reports {m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} "
            f"PTXAS kernels ({m['ptxas_total_stack_bytes']} B stack, "
            f"{m['ptxas_total_spill_bytes']} B spills) and "
            f"{m['runtime_zero_local_kernels']}/{m['runtime_total_kernels']} runtime "
            "kernels with 0 B local memory."
        )

    s1_all = sorted(set(s1_holds + s0_holds + cross_holds))
    if s1_all:
        s1_caveat = (
            "Suite 1 hardware probes, numerical parity, or negative-control checks NOT "
            f"certified (HOLD: {', '.join(s1_all)})."
        )
    else:
        s1_caveat = (
            f"Suite 1 confirms {m['suite1_grid_pass_cells']}/{m['suite1_grid_total_cells']} "
            f"kernel-vs-dequant-FP32 parity cells (min cos="
            f"{_fmt_opt(m['suite1_k3v2_deq_min_cosine'], '.6f')}, max abs err="
            f"{_fmt_opt(m['suite1_k3v2_deq_max_abs_err'], '.7g')}) and "
            f"{m['suite1_neg_controls_rejected']}/{m['suite1_neg_controls_total']} "
            "negative controls rejected (including corrupt_k3_bitplane2_only); "
            "Suite 1 unquantized synthetic comparisons use anisotropic "
            "outlier-channel Gaussian K/V with planted needles "
            "(real-LLM routing quality is evaluated in Suite 3)."
        )

    s2a_all = sorted(set(s2a_holds + s1_holds + s0_holds + cross_holds))
    if s2a_all:
        s2a_caveat = (
            "Suite 2a single-layer paired ABBA latency comparison NOT certified "
            f"(HOLD: {', '.join(s2a_all)})."
        )
    else:
        min_pct = (float(m["suite2a_min_speedup"]) - 1.0) * 100.0
        max_pct = (float(m["suite2a_max_speedup"]) - 1.0) * 100.0
        revs = m["suite2a_wall_reversals"]
        rev_note = f" (reversing on {', '.join(str(r) for r in revs)})" if revs else ""
        clk_matched = int(m["suite2a_clock_matched_wins"])
        clk_lower = int(m["suite2a_lower_clock_wins"])
        clk_higher = int(m["suite2a_higher_clock_wins"])
        tol_mhz = int(S2A_CLOCK_MATCH_TOL_MHZ)
        clk_split = (
            f"{clk_matched} clock-matched (|dclk| <= {tol_mhz} MHz), "
            f"{clk_lower} lower-clock (dclk < -{tol_mhz} MHz), "
            f"{clk_higher} higher-clock (dclk > +{tol_mhz} MHz)"
        )
        if clk_higher > 0:
            clk_note = (
                f"{clk_higher} winning cell(s) coincide with higher K3V2 SM clocks "
                f"(> +{tol_mhz} MHz) under the {pwr_w:.1f} W cap"
            )
            if clk_lower > 0:
                clk_note += f", while {clk_lower} ran at lower K3V2 SM clocks (< -{tol_mhz} MHz)"
        elif clk_lower > 0:
            clk_note = (
                f"0 winning cells ran at higher K3V2 SM clocks; "
                f"{clk_lower} ran at lower K3V2 SM clocks (< -{tol_mhz} MHz)"
            )
        else:
            clk_note = (
                f"all {clk_matched} winning cells were clock-matched "
                f"(|dclk| <= {tol_mhz} MHz)"
            )
        s2a_caveat = (
            f"Suite 2a uses synthetic weights and uniform 0x55AA55AA KV payloads "
            f"(omitting RoPE and KV append); K3V2 beats byte-iso K2V3 in "
            f"{m['suite2a_k3v2_vs_k2v3_wins']}/{m['suite2a_total_cells']} paired ABBA "
            f"cells on median time ({min_pct:+.2f}% to {max_pct:+.2f}%, min 95% CI lo="
            f"{m['suite2a_min_ci95_lo']:.4f}x; SM clock split: {clk_split}), while "
            f"mean/wall/event time wins {m['suite2a_mean_wins']}/"
            f"{m['suite2a_total_cells']} mean, {m['suite2a_wall_wins']}/"
            f"{m['suite2a_total_cells']} wall, {m['suite2a_event_wins']}/"
            f"{m['suite2a_total_cells']} event{rev_note}; {clk_note} "
            "(short ~0.26 s blocks also show NVML energy polling quantization)."
        )

    s2b_all = sorted(set(s2b_holds + s1_holds + s0_holds + cross_holds))
    if s2b_all:
        s2b_caveat = (
            "Suite 2b live 32-layer 512K physical residency NOT certified "
            f"(HOLD: {', '.join(s2b_all)})."
        )
    else:
        s2b_caveat = (
            f"Suite 2b proves physical 32L 512K VRAM parity for 84 B/kv K3V2 & K2V3 "
            f"({m['suite2b_k3v2_peak_nvml_mib']:.2f} MiB NVML, "
            f"{m['suite2b_k3v2_peak_cuda_mib']:.2f} MiB cudaMemGetInfo, "
            f"{m['suite2b_k3v2_peak_free_mib']:.2f} MiB free), BUT: (1) arms ran "
            f"sequentially and e41_k2v3_pack hit {m['suite2b_k2v3_m16_temp_c']} C "
            f"thermal throttling at {m['suite2b_k2v3_m16_sm_clock_mhz']:.1f} MHz at "
            "M=16 -- Suite 2b MUST NOT be cited for relative speed claims; "
            f"(2) Suite 2b excludes {FP16_UNTIED_EMB_LM_MIB:.1f} MiB of untied FP16 "
            "embed_tokens + lm_head (requires W4 embeddings or CPU lookup to fit in "
            "16 GB); (3) weights and 0x55AA55AA KV payloads are synthetic."
        )

    s3_all = sorted(set(s3_holds + s1_holds + s0_holds + cross_holds))
    if s3_all:
        s3_caveat = (
            "Suite 3 compiled-kernel real-LLM quality proof NOT certified "
            f"(HOLD: {', '.join(s3_all)})."
        )
    else:

        def _regime_layer_note(
            tag: str,
            w_cos: int,
            w_mse: int,
            cos_non_win: Sequence[str],
            mse_non_win: Sequence[str],
            l0_k32: float,
            l0_k23: float,
            l27_mse_pair: tuple[float, float] | None = None,
        ) -> str:
            tot = _SUITE3_SPEC.total_pairs
            if cos_non_win:
                cos_detail = f"K2V3 leads mean at {'/'.join(cos_non_win)}"
                if "L0" in cos_non_win:
                    cos_detail += f"; L0 {l0_k23:.5f} vs {l0_k32:.5f}"
            else:
                cos_detail = "K3V2 leads mean at all layers"
            if mse_non_win:
                mse_detail = f"K2V3 leads mean at {'/'.join(mse_non_win)}"
                if l27_mse_pair is not None and "L27" in mse_non_win:
                    mse_detail += (
                        f"; L27 MSE {l27_mse_pair[1]:.5f} vs {l27_mse_pair[0]:.5f}"
                    )
            else:
                mse_detail = "K3V2 leads mean at all layers"
            return (
                f"{tag} cos {w_cos}/{tot} ({cos_detail}), "
                f"MSE {w_mse}/{tot} ({mse_detail})"
            )

        s0_note = _regime_layer_note(
            "s0r0",
            int(m["suite3_s0r0_wins_cos"]),
            int(m["suite3_s0r0_wins_mse"]),
            m["suite3_s0r0_cos_non_win_layers"],
            m["suite3_s0r0_mse_non_win_layers"],
            float(m["suite3_s0r0_l0_k3v2_cos"]),
            float(m["suite3_s0r0_l0_k2v3_cos"]),
        )
        s4_note = _regime_layer_note(
            "s4r64",
            int(m["suite3_s4r64_wins_cos"]),
            int(m["suite3_s4r64_wins_mse"]),
            m["suite3_s4r64_cos_non_win_layers"],
            m["suite3_s4r64_mse_non_win_layers"],
            float(m["suite3_s4r64_l0_k3v2_cos"]),
            float(m["suite3_s4r64_l0_k2v3_cos"]),
            (
                float(m["suite3_s4r64_l27_k3v2_mse"]),
                float(m["suite3_s4r64_l27_k2v3_mse"]),
            ),
        )
        s3_caveat = (
            f"Suite 3 evaluates {m['suite3_total_heads']} real {model_id_safe} "
            "attention heads directly through compiled sm_75 CUDA kernels (worst "
            f"kernel-vs-pysim cos={m['suite3_s0r0_k3v2_worst_pysim_cos']:.7f} s0r0 / "
            f"{m['suite3_s4r64_k3v2_worst_pysim_cos']:.7f} s4r64; "
            f"{m['suite3_s0r0_kl_reduction_x']:.2f}x / "
            f"{m['suite3_s4r64_kl_reduction_x']:.2f}x lower KL, "
            f"{m['suite3_s0r0_wins_kl']}/{_SUITE3_SPEC.total_pairs} & "
            f"{m['suite3_s4r64_wins_kl']}/{_SUITE3_SPEC.total_pairs} KL wins); "
            f"per-layer trade-offs: {s0_note}; {s4_note}."
        )

    seal_caveat = (
        "Receipt floats are serialized at 7 significant digits (%.7g); bottom-up "
        "arithmetic checks use tight rounding tolerances. The internal receipt_sha256 "
        "self-seal proves canonical consistency, not cryptographic GPU hardware "
        "attestation."
    )

    caveats = [
        opening,
        s0_caveat,
        s1_caveat,
        s2a_caveat,
        s2b_caveat,
        s3_caveat,
        seal_caveat,
    ]
    if "E47_HW_POWER_LIMIT_NOT_70W" in hold_set:
        caveats.append(
            f"Telemetry power-cap anomaly detected (E47_HW_POWER_LIMIT_NOT_70W): "
            f"observed board power limit {pwr_w:.1f} W is outside the pinned Tesla T4 "
            f"{T4_POWER_LIMIT_W:.1f} W +- {T4_POWER_LIMIT_TOL_W:.1f} W board limit."
        )
    return [_ascii_safe(c) for c in caveats]


# ---------------------------------------------------------------- top-level API
def validate_e47_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    receipt_file_bytes: int | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
    expected_cuda_source_sha256: str | None = None,
    manifest_doc: Mapping[str, Any] | None = None,
    root_sha256sums_verified: bool = False,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate an E47 K3V2 512K sm_75 receipt independently and fail closed."""
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "E47 receipt must be a mapping")
    _scan_doc(doc, "$e47")
    _req_exact_keys(doc, _TOP_FIELDS, "$e47")

    holds: list[str] = []

    if _req_str(doc, "schema_version", "$e47") != E47_SCHEMA_VERSION:
        _fail("BAD_SCHEMA", f"unexpected schema_version {doc['schema_version']!r}")
    if _req_str(doc, "experiment_id", "$e47") != E47_EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"unexpected experiment_id {doc['experiment_id']!r}")

    started_utc = _req_utc(doc, "started_utc", "$e47")
    finished_utc = _req_utc(doc, "finished_utc", "$e47")
    if finished_utc < started_utc:
        _fail(
            "BAD_TIMESTAMP",
            f"finished_utc ({finished_utc}) precedes started_utc ({started_utc})",
        )

    sim_only = _req_bool(doc, "simulation_only", "$e47")
    if sim_only:
        holds.append("E47_SIMULATION_ONLY")
    status = _req_str(doc, "status", "$e47")
    if status != "COMPLETE":
        holds.append("E47_STATUS_NOT_COMPLETE")
    rec_verdict = _req_str(doc, "verdict", "$e47")
    if rec_verdict != EXPECTED_VERDICT:
        holds.append("E47_VERDICT_NOT_VERIFIED")

    script_sha = _req_sha256(doc, "script_sha256", "$e47")
    _req_str(doc, "script_sha256_source", "$e47")
    cuda_sha = _req_sha256(doc, "cuda_source_sha256", "$e47")
    seal = _req_sha256(doc, "receipt_sha256", "$e47")
    computed_seal = canonical_sha256(doc, "receipt_sha256")
    if not hmac.compare_digest(computed_seal, seal):
        _fail("RECEIPT_SEAL_MISMATCH", f"E47 expected seal {computed_seal}, got {seal}")

    if receipt_file_sha256 is not None:
        if _SHA_RE.fullmatch(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", "invalid E47 receipt_file_sha256")
        _check_pin(
            "e47.receipt_file_sha256",
            receipt_file_sha256,
            expected_receipt_file_sha256,
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("MISSING_FILE_SHA256", "e47 receipt_file_sha256 required for pin check")
    _check_pin("e47.receipt_sha256", seal, expected_receipt_sha256)
    _check_pin("e47.script_sha256", script_sha, expected_script_sha256)
    _check_pin("e47.cuda_source_sha256", cuda_sha, expected_cuda_source_sha256)

    _check_rad_mask(doc.get("rademacher_mask_u32"), "$e47.rademacher_mask_u32")
    qc = _validate_quantizer_constants(
        _req_dict(doc, "quantizer_constants", "$e47"),
        "$e47.quantizer_constants",
        holds,
    )

    arms = _req_dict(doc, "arms", "$e47")
    _req_exact_keys(arms, frozenset(ARM_ORDER), "$e47.arms")
    for arm in ARM_ORDER:
        _req_str(arms, arm, "$e47.arms")

    hw = _validate_hardware(_req_dict(doc, "hardware", "$e47"), "$e47.hardware", holds)
    wall_s = _req_float(doc, "total_wall_s", "$e47", lo=0.01, hi=1e6)

    hw_end = _req_dict(doc, "hardware_end", "$e47")
    _req_exact_keys(hw_end, _HW_END_FIELDS, "$e47.hardware_end")
    end_temp = _req_int(hw_end, "temp_c", "$e47.hardware_end", lo=-20, hi=150)
    end_clk = _req_float(hw_end, "sm_clock_mhz", "$e47.hardware_end", lo=1.0, hi=5000.0)
    end_mem = _validate_mem_snapshot(
        _req_dict(hw_end, "memory", "$e47.hardware_end"),
        "$e47.hardware_end.memory",
        float(hw["memory_total_mib"]),
    )

    s0_metrics = _validate_suite0(
        _req_dict(doc, "suite0_ptxas_and_runtime_spill_proof", "$e47"), holds
    )
    s1_metrics = _validate_suite1(
        _req_dict(doc, "suite1_exactness_and_negative_controls", "$e47"), holds
    )
    s2_metrics = _validate_suite2(
        _req_dict(doc, "suite2_speed_and_live_512k_residency", "$e47"),
        float(hw["memory_total_mib"]),
        holds,
    )
    s3_metrics, model_out, ds_out = _validate_suite3(
        _req_dict(doc, "suite3_real_llm_compiled_kernel_quality", "$e47"), holds
    )

    unique_holds = sorted(set(holds))
    verdict = "PASS" if not unique_holds else "HOLD"
    body: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "bundle_id": EXPECTED_BUNDLE_ID,
        "verdict": verdict,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "manifest_verified": False,
        "root_sha256sums_verified": bool(root_sha256sums_verified),
        "holds": unique_holds,
        "experiment_id": E47_EXPERIMENT_ID,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "status": status,
        "receipt_verdict": rec_verdict,
        "total_wall_s": wall_s,
        "receipt_file_sha256": receipt_file_sha256,
        "receipt_sha256": seal,
        "script_sha256": script_sha,
        "cuda_source_sha256": cuda_sha,
        "rademacher_mask_u32": list(EXPECTED_RADEMACHER_MASK_U32),
        "quantizer_constants": qc,
        "hardware": hw,
        "hardware_end": {
            "temp_c": end_temp,
            "sm_clock_mhz": end_clk,
            "nvml_used_mib": end_mem["nvml_used_mib"],
            "nvml_free_mib": end_mem["nvml_free_mib"],
        },
        "model": model_out,
        "dataset": ds_out,
        "metrics": {**s0_metrics, **s1_metrics, **s2_metrics, **s3_metrics},
    }
    if manifest_doc is not None:
        validate_bundle_manifest(
            manifest_doc,
            body,
            receipt_file_bytes=receipt_file_bytes,
            readme_path=readme_path,
            analyzer_path=analyzer_path,
            test_suite_path=test_suite_path,
        )
        body["manifest_verified"] = True
    body["caveats"] = _build_caveats(verdict, body, unique_holds)
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    return body


def validate_bundle_dir(
    bundle_dir: str | os.PathLike[str],
    *,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
    expected_cuda_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a standalone Bundle 17 directory without requiring repo root."""
    bdir = check_regular_directory(bundle_dir)
    rdir = check_regular_directory(bdir / "receipts")
    doc, fsha, nbytes, _ = load_receipt(rdir / BUNDLED_RECEIPT_NAME)
    manifest_doc: dict[str, Any] | None = None
    readme_path: Path | None = None
    manifest_path = bdir / BUNDLED_MANIFEST_NAME
    try:
        os.lstat(manifest_path)
    except FileNotFoundError:
        manifest_doc = None
    except OSError as exc:
        _fail("UNREADABLE", f"{manifest_path}: {exc.strerror}")
    else:
        manifest_doc, _, _, _ = load_receipt(manifest_path)
        cand_readme = bdir / BUNDLED_README_NAME
        try:
            os.lstat(cand_readme)
        except FileNotFoundError:
            _fail(
                "MANIFEST_MISMATCH",
                f"missing required bundle README declared by {BUNDLED_MANIFEST_NAME}: "
                f"{cand_readme}",
            )
        except OSError as exc:
            _fail("UNREADABLE", f"{cand_readme}: {exc.strerror}")
        readme_path = cand_readme
    return validate_e47_receipt(
        doc,
        receipt_file_sha256=fsha,
        receipt_file_bytes=nbytes,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_script_sha256=expected_script_sha256,
        expected_cuda_source_sha256=expected_cuda_source_sha256,
        manifest_doc=manifest_doc,
        readme_path=readme_path,
    )


def validate_archived_bundle17(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate bundled Bundle 17 receipt, manifest, and root SHA256SUMS with locked pins."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    bdir = check_regular_directory(root / BUNDLED_DIR_REL)
    rdir = check_regular_directory(bdir / "receipts")
    doc, fsha, nbytes, _ = load_receipt(rdir / BUNDLED_RECEIPT_NAME)
    manifest_doc, manifest_fsha, _, _ = load_receipt(bdir / BUNDLED_MANIFEST_NAME)
    root_ok, readme_path, analyzer_path, test_path, _, _ = (
        _verify_archived_bundle17_root(
            root,
            receipt_fsha=fsha,
            manifest_fsha=manifest_fsha,
        )
    )
    return validate_e47_receipt(
        doc,
        receipt_file_sha256=fsha,
        receipt_file_bytes=nbytes,
        expected_receipt_file_sha256=EXPECTED_E47_RECEIPT_FILE_SHA256,
        expected_receipt_sha256=EXPECTED_E47_RECEIPT_SHA256,
        expected_script_sha256=EXPECTED_E47_SCRIPT_SHA256,
        expected_cuda_source_sha256=EXPECTED_CUDA_SOURCE_SHA256,
        manifest_doc=manifest_doc,
        root_sha256sums_verified=root_ok,
        readme_path=readme_path,
        analyzer_path=analyzer_path,
        test_suite_path=test_path,
    )


# ---------------------------------------------------------------- rendering
def render_summary(report: Mapping[str, Any]) -> str:
    """Compact human-readable pure-ASCII summary of an E47 validation report."""
    m = report["metrics"]
    hw = report["hardware"]
    qc = report["quantizer_constants"]
    kv_gib = (N_LAYERS * H_KV * SEQ_LEN_512K * int(qc["total_bytes_per_kv"])) / float(
        1 << 30
    )
    min_pct = (float(m["suite2a_min_speedup"]) - 1.0) * 100.0
    max_pct = (float(m["suite2a_max_speedup"]) - 1.0) * 100.0
    gpu_safe = _ascii_safe(str(hw["gpu_name"]))
    drv_safe = _ascii_safe(str(hw["driver_version"]))
    model_safe = _ascii_safe(str(report["model"]["model_id"]))
    lines = [
        f"SILICON E47 K3V2-512K-SM75 {report['verdict']} [{report['mode']}]",
        (
            f"  holds={len(report['holds'])} "
            f"manifest_verified={report['manifest_verified']} "
            f"root_sha256sums_verified={report['root_sha256sums_verified']}"
        ),
        (
            f"GPU: {gpu_safe} sm_{hw['compute_capability'][0]}"
            f"{hw['compute_capability'][1]} ({float(hw['power_limit_w']):.1f} W, "
            f"{hw['memory_total_mib']} MiB, driver {drv_safe}) | "
            f"Format: K3({qc['k3_bytes_per_row']} B UIP)+"
            f"V2({qc['v2_bytes_per_row']} B L2)={qc['total_bytes_per_kv']} B/kv "
            f"({kv_gib:.3f} GiB @ 512K 32L)"
        ),
        (
            f"Suite 0: PTXAS {m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} "
            f"zero-spill ({m['ptxas_total_stack_bytes']} B stack, "
            f"{m['ptxas_total_spill_bytes']} B spills) | "
            f"Runtime {m['runtime_zero_local_kernels']}/{m['runtime_total_kernels']} "
            "zero-local"
        ),
        (
            f"Suite 1: probes={m['suite1_probes_pass']} "
            f"(i3_lop3={m['suite1_i3_lop3_exact']}/128, "
            f"i3_tile={m['suite1_i3_tile_exact']}/4096) | "
            f"parity {m['suite1_grid_pass_cells']}/{m['suite1_grid_total_cells']} "
            f"(min cos={_fmt_opt(m['suite1_k3v2_deq_min_cosine'], '.6f')}, "
            f"max abs={_fmt_opt(m['suite1_k3v2_deq_max_abs_err'], '.7g')}) | "
            f"neg_ctrl {m['suite1_neg_controls_rejected']}/"
            f"{m['suite1_neg_controls_total']}"
        ),
        (
            f"Suite 2a: K3V2 vs K2V3 {m['suite2a_k3v2_vs_k2v3_wins']}/"
            f"{m['suite2a_total_cells']} ABBA median wins ({min_pct:+.2f}% to "
            f"{max_pct:+.2f}%, min CI lo={m['suite2a_min_ci95_lo']:.4f}x, "
            f"{m['suite2a_clock_matched_wins']} matched / "
            f"{m['suite2a_lower_clock_wins']} lower / "
            f"{m['suite2a_higher_clock_wins']} higher clock on median; "
            f"mean/wall/event {m['suite2a_mean_wins']}/{m['suite2a_wall_wins']}/"
            f"{m['suite2a_event_wins']} of {m['suite2a_total_cells']}) | "
            f"Suite 2b 32L 512K: NVML {m['suite2b_k3v2_peak_nvml_mib']:.2f} MiB "
            f"(cudaMemGetInfo {m['suite2b_k3v2_peak_cuda_mib']:.2f} MiB, "
            f"free {m['suite2b_k3v2_peak_free_mib']:.2f} MiB), "
            f"M1={m['suite2b_k3v2_m1_tok_s']:.2f} tok/s, "
            f"M16={m['suite2b_k3v2_m16_tok_s']:.2f} tok/s"
        ),
        (
            f"Suite 3 ({model_safe}, {m['suite3_total_heads']} heads): "
            f"s0r0 K2V3/K3V2 KL={m['suite3_s0r0_kl_reduction_x']:.2f}x "
            f"({m['suite3_s0r0_wins_kl']}/{_SUITE3_SPEC.total_pairs}), "
            f"cos {m['suite3_s0r0_k3v2_cos']:.5f} vs {m['suite3_s0r0_k2v3_cos']:.5f}, "
            f"pySim>={m['suite3_s0r0_k3v2_worst_pysim_cos']:.7f} | "
            f"s4r64 K2V3/K3V2 KL={m['suite3_s4r64_kl_reduction_x']:.2f}x "
            f"({m['suite3_s4r64_wins_kl']}/{_SUITE3_SPEC.total_pairs}), "
            f"cos {m['suite3_s4r64_k3v2_cos']:.5f} vs {m['suite3_s4r64_k2v3_cos']:.5f}, "
            f"pySim>={m['suite3_s4r64_k3v2_worst_pysim_cos']:.7f}"
        ),
        (
            f"Digests: seal={report['receipt_sha256']} "
            f"script={report['script_sha256']} "
            f"cuda={report['cuda_source_sha256']}"
        ),
        f"Holds: {', '.join(report['holds']) or 'none'}",
        (
            f"Watt credit: fleet {report['fleet_watt_credit_w']} W, "
            f"speculative {report['speculative_watt_credit_w']} W; "
            "live GPU activation: none"
        ),
    ]
    lines.extend(f"Caveat: {_ascii_safe(str(text))}" for text in report["caveats"])
    lines.append(f"Report SHA-256: {report['report_sha256']}")
    return "\n".join(_ascii_safe(line) for line in lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Pure-ASCII Markdown summary of a Bundle 17 E47 validation report."""
    m = report["metrics"]
    hw = report["hardware"]
    qc = report["quantizer_constants"]
    gpu_safe = _ascii_safe(str(hw["gpu_name"]))
    model_safe = _ascii_safe(str(report["model"]["model_id"]))
    ds_safe = _ascii_safe(str(report["dataset"]["dataset_id"]))
    ds_sha_safe = _ascii_safe(str(report["dataset"]["dataset_sha"]))
    lines = [
        f"# SILICON E47 K3V2 512K SM75 Validation ({report['verdict']})",
        "",
        f"- **Mode:** `{report['mode']}`",
        (
            f"- **Hardware:** `{gpu_safe}` "
            f"(`sm_{hw['compute_capability'][0]}{hw['compute_capability'][1]}`, "
            f"`{float(hw['power_limit_w']):.1f} W` cap, "
            f"`{hw['memory_total_mib']} MiB` VRAM)"
        ),
        f"- **Format:** `K3 ({qc['k3_bytes_per_row']} B UIP) + V2 ({qc['v2_bytes_per_row']} B L2) = {qc['total_bytes_per_kv']} B/kv`",
        f"- **Suite 3 Model & Dataset:** `{model_safe}` on `{ds_safe}` (`{ds_sha_safe}`)",
        (
            f"- **Manifest & Root Checksums:** "
            f"`manifest_verified={report['manifest_verified']}`, "
            f"`root_sha256sums_verified={report['root_sha256sums_verified']}`"
        ),
        f"- **Holds:** `{', '.join(report['holds']) or 'none'}`",
        (
            f"- **Watt Credit:** `fleet_watt_credit_w = {report['fleet_watt_credit_w']}`, "
            f"`speculative_watt_credit_w = {report['speculative_watt_credit_w']}`"
        ),
        "",
        "| Suite | Verified Metric | Result |",
        "|---|---|---|",
        (
            f"| Suite 0 | PTXAS / Runtime zero-spill | "
            f"`{m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']}` PTXAS "
            f"(`{m['ptxas_total_stack_bytes']} B` stack, "
            f"`{m['ptxas_total_spill_bytes']} B` spills) & "
            f"`{m['runtime_zero_local_kernels']}/{m['runtime_total_kernels']}` runtime |"
        ),
        (
            f"| Suite 1 | Exactness & Negative Controls | "
            f"`{m['suite1_grid_pass_cells']}/{m['suite1_grid_total_cells']}` grid "
            f"(min cos `{_fmt_opt(m['suite1_k3v2_deq_min_cosine'], '.6f')}`), "
            f"`{m['suite1_neg_controls_rejected']}/{m['suite1_neg_controls_total']}` "
            "controls rejected |"
        ),
        (
            f"| Suite 2a | Paired ABBA K3V2 vs K2V3 | "
            f"`{m['suite2a_k3v2_vs_k2v3_wins']}/{m['suite2a_total_cells']}` median wins "
            f"(`{m['suite2a_min_speedup']:.4f}x` to `{m['suite2a_max_speedup']:.4f}x`, "
            f"`{m['suite2a_clock_matched_wins']}` matched / "
            f"`{m['suite2a_lower_clock_wins']}` lower / "
            f"`{m['suite2a_higher_clock_wins']}` higher clock on median; "
            f"mean/wall/event `{m['suite2a_mean_wins']}/{m['suite2a_wall_wins']}/"
            f"{m['suite2a_event_wins']}` of `{m['suite2a_total_cells']}`) |"
        ),
        (
            f"| Suite 2b | Live 32L 512K VRAM Parity | "
            f"`{m['suite2b_k3v2_peak_nvml_mib']:.2f} MiB` NVML / "
            f"`{m['suite2b_k3v2_peak_cuda_mib']:.2f} MiB` cudaMemGetInfo "
            f"(`{m['suite2b_k3v2_peak_free_mib']:.2f} MiB` free) |"
        ),
        (
            f"| Suite 3 | Compiled-Kernel Real LLM (`{m['suite3_total_heads']}` heads) | "
            f"`s0r0`: `{m['suite3_s0r0_kl_reduction_x']:.2f}x` KL cut "
            f"(`{m['suite3_s0r0_wins_kl']}/{_SUITE3_SPEC.total_pairs}`), "
            f"`s4r64`: `{m['suite3_s4r64_kl_reduction_x']:.2f}x` KL cut "
            f"(`{m['suite3_s4r64_wins_kl']}/{_SUITE3_SPEC.total_pairs}`) |"
        ),
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {_ascii_safe(str(text))}" for text in report["caveats"])
    lines.append("")
    lines.append(f"Report SHA-256: `{report['report_sha256']}`")
    return "\n".join(_ascii_safe(line) for line in lines)


# ---------------------------------------------------------------- atomic output
def write_report(
    path: str | os.PathLike[str],
    report: Mapping[str, Any],
    inputs: Sequence[str | os.PathLike[str]] = (),
    input_ids: Sequence[tuple[int, int]] = (),
) -> tuple[int, int]:
    """Atomically replace ``path``; refuse symlinks, non-files, and any input file."""
    if os.path.basename(os.fspath(path)) in ("", ".", ".."):
        _fail("BAD_OUTPUT", f"not a file path: {path}")
    target = Path(path)
    temp = f".silicon-e47-{secrets.token_hex(12)}.tmp"
    try:
        payload = (
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode(
                "ascii"
            )
            + b"\n"
        )
        protected = set(input_ids)
        with contextlib.suppress(OSError):
            self_stat = os.stat(Path(__file__).resolve())
            protected.add((self_stat.st_dev, self_stat.st_ino))
        for source in inputs:
            info = os.stat(source)
            protected.add((info.st_dev, info.st_ino))
        dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            try:
                current = os.stat(target.name, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(current.st_mode):
                    _fail(
                        "BAD_OUTPUT",
                        f"output is a symlink or not a regular file: {path}",
                    )
                if (current.st_dev, current.st_ino) in protected:
                    _fail("OUTPUT_CLOBBERS_INPUT", str(path))
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(temp, flags, 0o644, dir_fd=dir_fd)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                    written = os.fstat(handle.fileno())
                os.replace(temp, target.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            except BaseException:
                os.unlink(temp, dir_fd=dir_fd)
                raise
            with contextlib.suppress(OSError):
                os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except (OSError, TypeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        _fail("WRITE_FAILED", f"{path}: {exc}")
    return (written.st_dev, written.st_ino)


def retract_report(path: str | os.PathLike[str], identity: tuple[int, int]) -> bool:
    """Unlink ``path`` only if it is still the file ``write_report`` published."""
    try:
        current = os.lstat(path)
        if (current.st_dev, current.st_ino) != identity:
            return False
        os.unlink(path)
    except OSError:
        return False
    return True


# ---------------------------------------------------------------- strict CLI I/O
EXIT_PASS = 0
EXIT_HOLD = 1
EXIT_ERROR = 2


class _ByteWritable(Protocol):
    def write(self, b: memoryview, /) -> int | None: ...
    def flush(self) -> None: ...


def _discard(stream: TextIO) -> None:
    try:
        fd = stream.fileno()
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            if null != fd:
                os.dup2(null, fd)
        finally:
            if null != fd:
                os.close(null)
    except (OSError, ValueError):
        pass


def _write_all_bytes(stream: _ByteWritable, encoded: bytes) -> None:
    view = memoryview(encoded)
    offset = 0
    try:
        while offset < len(view):
            written = stream.write(view[offset:])
            if type(written) is not int or written <= 0:
                raise OSError("stdout write failed or would block")
            offset += written
        stream.flush()
    except (BlockingIOError, OSError, ValueError) as exc:
        raise OSError("stdout write failed or would block") from exc
    finally:
        view.release()


def _write(stream: TextIO | None, text: str) -> bool:
    if stream is None:
        return False
    try:
        raw: _ByteWritable | None = getattr(stream, "buffer", None)
        if raw is not None:
            stream.flush()
            encoding = getattr(stream, "encoding", None) or "utf-8"
            errors = getattr(stream, "errors", None) or "strict"
            _write_all_bytes(raw, text.encode(encoding, errors))
            stream.flush()
        else:
            offset = 0
            while offset < len(text):
                written = stream.write(text[offset:])
                if type(written) is not int or written <= 0:
                    raise OSError("stdout write failed or would block")
                offset += written
            stream.flush()
    except (OSError, ValueError):
        _discard(stream)
        return False
    return True


def _refuse(code: str, detail: str, as_json: bool) -> int:
    _write(sys.stderr, f"ERROR {code}: {detail}\n")
    if as_json:
        failure = {
            "schema_version": REPORT_SCHEMA,
            "verdict": "FAIL",
            "mode": MODE,
            "live_gpu_activation": False,
            "fleet_watt_credit_w": 0.0,
            "speculative_watt_credit_w": 0.0,
            "error_code": code,
            "detail": detail,
        }
        _write(sys.stdout, json.dumps(failure, indent=2, sort_keys=True) + "\n")
    return EXIT_ERROR


def _run_cli(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate SILICON E47 symmetric 2+1-bitplane K3V2 (84 B/kv) 512K sm_75 "
            "CUDA receipt offline."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help=(
            "validate bundled Bundle 17 E47 receipt, BUNDLE_MANIFEST.json, and root "
            "SHA256SUMS.txt with all canonical SHA-256 digests immutably locked"
        ),
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="path to a Bundle 17 directory containing receipts/ and optional BUNDLE_MANIFEST.json",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to a standalone E47 JSON receipt",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="optional BUNDLE_MANIFEST.json path (for --receipt mode)",
    )
    parser.add_argument("--expected-receipt-file-sha256", default=None)
    parser.add_argument("--expected-receipt-sha256", default=None)
    parser.add_argument("--expected-script-sha256", default=None)
    parser.add_argument("--expected-cuda-source-sha256", default=None)
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("summary", "markdown", "json"),
        default="summary",
        help="stdout output format (default: summary)",
    )
    parser.add_argument(
        "--json",
        dest="json_flag",
        action="store_true",
        help="shorthand for --format json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="atomically write the JSON report to this path",
    )
    args = parser.parse_args(argv)
    if args.json_flag and args.fmt not in ("summary", "json"):
        parser.error("--json cannot be combined with --format " + str(args.fmt))
    fmt = "json" if args.json_flag else str(args.fmt)

    modes_selected = (
        int(bool(args.archived))
        + int(args.bundle_dir is not None)
        + int(args.receipt is not None)
    )
    if modes_selected == 0:
        parser.error(
            "give one of --archived/--pinned, --bundle-dir DIR, or --receipt PATH"
        )
    if modes_selected > 1:
        parser.error(
            "--archived/--pinned, --bundle-dir, and --receipt are mutually exclusive"
        )
    if args.receipt is None and args.manifest is not None:
        parser.error("--manifest can only be used with --receipt")
    expected_flags = (
        args.expected_receipt_file_sha256,
        args.expected_receipt_sha256,
        args.expected_script_sha256,
        args.expected_cuda_source_sha256,
    )
    if args.archived and any(flag is not None for flag in expected_flags):
        parser.error(
            "--expected-* digest flags cannot be combined with --archived/--pinned "
            "(canonical archive digests are immutably locked)"
        )

    as_json = fmt == "json"
    published: tuple[int, int] | None = None
    repo_root = Path(__file__).resolve().parents[2]

    try:
        input_paths: list[Path] = []
        input_ids: list[tuple[int, int]] = []
        manifest_path: Path | None = None
        readme_path: Path | None = None
        analyzer_path: Path | None = None
        test_suite_path: Path | None = None
        check_root_manifest = False

        if args.archived:
            bdir = check_regular_directory(repo_root / BUNDLED_DIR_REL)
            rdir = check_regular_directory(bdir / "receipts")
            receipt_path = rdir / BUNDLED_RECEIPT_NAME
            manifest_path = bdir / BUNDLED_MANIFEST_NAME
            exp_file: str | None = EXPECTED_E47_RECEIPT_FILE_SHA256
            exp_seal: str | None = EXPECTED_E47_RECEIPT_SHA256
            exp_script: str | None = EXPECTED_E47_SCRIPT_SHA256
            exp_cuda: str | None = EXPECTED_CUDA_SOURCE_SHA256
            check_root_manifest = True
        elif args.bundle_dir is not None:
            bdir = check_regular_directory(args.bundle_dir)
            rdir = check_regular_directory(bdir / "receipts")
            receipt_path = rdir / BUNDLED_RECEIPT_NAME
            cand = bdir / BUNDLED_MANIFEST_NAME
            try:
                os.lstat(cand)
            except FileNotFoundError:
                manifest_path = None
            except OSError as exc:
                raise ValidationError("UNREADABLE", f"{cand}: {exc.strerror}") from exc
            else:
                manifest_path = cand
            exp_file = args.expected_receipt_file_sha256
            exp_seal = args.expected_receipt_sha256
            exp_script = args.expected_script_sha256
            exp_cuda = args.expected_cuda_source_sha256
        else:
            receipt_path = Path(args.receipt)
            manifest_path = Path(args.manifest) if args.manifest is not None else None
            exp_file = args.expected_receipt_file_sha256
            exp_seal = args.expected_receipt_sha256
            exp_script = args.expected_script_sha256
            exp_cuda = args.expected_cuda_source_sha256

        input_paths.append(receipt_path)
        doc, fsha, nbytes, rec_id = load_receipt(receipt_path)
        input_ids.append(rec_id)

        manifest_doc: dict[str, Any] | None = None
        manifest_fsha: str | None = None
        if manifest_path is not None:
            input_paths.append(manifest_path)
            manifest_doc, manifest_fsha, _, m_id = load_receipt(manifest_path)
            input_ids.append(m_id)
            if args.bundle_dir is not None:
                cand_rd = manifest_path.parent / BUNDLED_README_NAME
                try:
                    os.lstat(cand_rd)
                except FileNotFoundError:
                    _fail(
                        "MANIFEST_MISMATCH",
                        f"missing required bundle README declared by "
                        f"{BUNDLED_MANIFEST_NAME}: {cand_rd}",
                    )
                except OSError as exc:
                    raise ValidationError(
                        "UNREADABLE", f"{cand_rd}: {exc.strerror}"
                    ) from exc
                readme_path = cand_rd

        self_analyzer = Path(__file__).resolve()
        _, self_id = _read_regular_file(self_analyzer)
        input_paths.append(self_analyzer)
        input_ids.append(self_id)

        root_sums_ok = False
        if check_root_manifest:
            if manifest_fsha is None:
                _fail(
                    "MANIFEST_MISMATCH", "archived mode requires BUNDLE_MANIFEST.json"
                )
            (
                root_sums_ok,
                readme_path,
                analyzer_path,
                test_suite_path,
                extra_paths,
                extra_ids,
            ) = _verify_archived_bundle17_root(
                repo_root,
                receipt_fsha=fsha,
                manifest_fsha=manifest_fsha,
            )
            input_paths.extend(extra_paths)
            input_ids.extend(extra_ids)
        elif manifest_path is not None and readme_path is not None:
            _, rd_id = _read_regular_file(readme_path)
            input_paths.append(readme_path)
            input_ids.append(rd_id)

        report = validate_e47_receipt(
            doc,
            receipt_file_sha256=fsha,
            receipt_file_bytes=nbytes,
            expected_receipt_file_sha256=exp_file,
            expected_receipt_sha256=exp_seal,
            expected_script_sha256=exp_script,
            expected_cuda_source_sha256=exp_cuda,
            manifest_doc=manifest_doc,
            root_sha256sums_verified=root_sums_ok,
            readme_path=readme_path,
            analyzer_path=analyzer_path,
            test_suite_path=test_suite_path,
        )
        if fmt == "markdown":
            text = render_markdown(report)
        elif fmt == "summary":
            text = render_summary(report)
        else:
            text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if args.out is not None:
            published = write_report(args.out, report, input_paths, input_ids)
    except ValidationError as exc:
        return _refuse(exc.code, exc.detail, as_json)
    except Exception as exc:  # noqa: BLE001 -- fail closed on unexpected fault
        return _refuse("INTERNAL", f"{type(exc).__name__}: {exc}", as_json)

    payload = text if text.endswith("\n") else text + "\n"
    if not _write(sys.stdout, payload):
        if published is not None:
            retract_report(args.out, published)
        _write(sys.stderr, "ERROR STDOUT: the report could not be written to stdout\n")
        return EXIT_ERROR
    return EXIT_PASS if report["verdict"] == "PASS" else EXIT_HOLD


def main(argv: Sequence[str] | None = None) -> int:
    try:
        code = _run_cli(argv)
    except SystemExit as exc:
        code = exc.code if type(exc.code) is int else EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 -- fail closed on unexpected fault
        _write(sys.stderr, f"ERROR INTERNAL: {type(exc).__name__}: {exc}\n")
        code = EXIT_ERROR
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.flush()
        except (OSError, ValueError):
            _discard(stream)
            if stream is sys.stdout:
                code = EXIT_ERROR
    return code


if __name__ == "__main__":
    sys.exit(main())
