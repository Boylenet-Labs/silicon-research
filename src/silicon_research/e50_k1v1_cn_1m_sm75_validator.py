"""SILICON E50: Compiled sm_75 1-Bit 1M-Token Single-L2-Norm (s_cn) CUDA Validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe, ``mypy --strict`` clean) validator for the Operation SILICON
E50 live cloud Tesla T4 (``sm_75``) receipt packaged in Bundle 19
(``19_colab_t4_k1v1_cn_1m_sm75_e50/``):

  * **Single-L2-norm constant-norm 1-bit key scaling (``s_cn``):** Turing ``sm_75``
    CUDA realization of ``s_cn = gamma * sqrt(pi/2) * ||k_mc||_2 / sqrt(D)`` on E42's
    exact ``36 B/kv`` SoA layout (``16 B`` K sign + ``2 B`` K FP16 scale + ``16 B`` V
    sign + ``2 B`` V FP16 scale = ``36 B/kv`` exact; ``0`` extra bytes, ``0`` extra
    bits, ``0`` decode overhead).
  * **Build, zero-spill & SASS reduction:** ``19/19`` PTXAS kernels (``0 B`` spill
    stores/loads), ``19/19`` runtime kernels (``local_size_bytes == 0``), and
    disassembled ``sm_75`` SASS stripping ``-104`` instructions, ``-5`` ``SHFL``,
    ``3 -> 1`` ``MUFU``, and ``2 -> 0`` ``RCP`` in both K+V and K-only pack kernels.
  * **Suite 1 (exactness, stability & paired ABBA):** ``lop3`` unpack probe
    (``0.0`` error), ``6 x 2`` exactness cells (``cos >= 0.99999``), adversarial
    1-sparse post-FWHT blowup reduction (``10.03x``), ``3/3`` degraded negative
    controls, paired ABBA pack wins (``29/30`` K+V & ``30/30`` K-only, every 95% CI
    lower bound ``> 1.0``), and paired ABBA decode (``6/6`` zero-overhead cells,
    ``uip_raw_ms / s_cn_ms`` speedup ratio ``0.9994x-1.0237x``, where ``> 1.0`` means
    ``s_cn`` is faster, plus continuous-Q MMA vs secondary POPC Q1).
  * **Suite 2 (live 32L 1M single-T4 synthetic residency):** physical allocation of
    32 distinct ``1,048,576``-token ``e50_k1v1_cn`` layers (``9.000 GiB``) plus
    synthetic W4 weights and 4K FP16 hot window (``13,880.19 / 15,360.0 MiB`` NVML
    post-alloc, ``13,882.19 MiB`` peak, ``622.19 MiB`` post-free), finite ``M=1`` and
    ``M=16`` live outputs reconciled against Suite 1 ``1L x 32`` projections, and
    mandatory disclosure of ``2,004.0 MiB`` excluded untied FP16 ``embed_tokens`` +
    ``lm_head`` (projected ``15,884.2 MiB > 15,360.0 MiB``).
  * **Suite 3 (64 real Qwen2.5 layers & E2E compiled-kernel PPL rescue):** pinned
    ``Salesforce/wikitext`` and ``Qwen2.5-1.5B`` (28L) / ``Qwen2.5-3B`` (36L) metadata,
    Suite 3A CUDA-vs-Python parity (global min ``cos = 0.99999803 >= 0.99999``) with
    exact upper-bound mean checking, and Suite 3B end-to-end 4K & 2K WikiText-2 PPL
    bottom-up re-derivation with exact ``1/5000`` bootstrap p-value grid, exact
    support bracketing, unanimous-sign locks, CI-vs-p consistency, exact
    ``100 * k / 2048`` top-1 agreement grid, and ``8/8`` window wins for ``cn_g90``
    over ``uip_raw`` on both models and both contexts.

What this module additionally enforces:
  * Pure structural OPSEC scanning on both keys and string values (RFC1918, Tailscale
    CGNAT, partial octets, home/credential paths, UUIDs, real emails, serial/MAC
    patterns, internal host aliases, and secret prefixes -- zero private literals).
  * Recursively immutable module containers (``tuple``, ``frozenset``,
    ``MappingProxyType``), default ``rel_tol=0.0`` in ``_check_close``, exact
    ``(n, min, med, p95, max)`` order-statistic mean polytope bounds, strict JSON
    admission, calendar-valid UTC timestamps, and ``0.0 W`` watt credit enforcement.
  * Full ``_verify_report_seal`` (invoked at entry of ``render_summary``,
    ``render_markdown``, ``write_report``, and ``validate_bundle_manifest``),
    NFKC + Unicode-aware ``BUNDLE_MANIFEST.json`` prose verification rejecting
    contradictory duplicates, strict root ``SHA256SUMS.txt`` verification, and an
    embedded CLI with unconditional self-clobber protection and atomic retraction.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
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
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, NoReturn, Protocol, TextIO

__all__: tuple[str, ...] = (
    "ALL_HOLD_CODES",
    "BUNDLED_DIR_REL",
    "BUNDLED_MANIFEST_NAME",
    "BUNDLED_MANIFEST_REL",
    "BUNDLED_README_NAME",
    "BUNDLED_README_REL",
    "BUNDLED_RECEIPT_NAME",
    "BUNDLED_RECEIPT_REL",
    "BYTES_PER_KV_E42_ISO",
    "BYTES_PER_K_ONLY",
    "COMPANION_ANALYZER_NAME",
    "COMPANION_ANALYZER_REL",
    "COMPANION_TEST_SUITE_NAME",
    "COMPANION_TEST_SUITE_REL",
    "DATASET_FILE",
    "DATASET_ID",
    "DATASET_SHA",
    "DATASET_TEXT_SHA256",
    "E50_EXPERIMENT_ID",
    "EXIT_ERROR",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXPECTED_BUNDLE_ID",
    "EXPECTED_CUDA_SOURCE_SHA256",
    "EXPECTED_MODELS",
    "EXPECTED_PTXAS_KERNELS",
    "EXPECTED_RECEIPT_FILE_SHA256",
    "EXPECTED_RECEIPT_SHA256",
    "EXPECTED_RUNTIME_KERNELS",
    "EXPECTED_UNBUNDLED_SCRIPT_SHA256",
    "MANIFEST_SCHEMA",
    "MODE",
    "REPORT_SCHEMA",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "check_regular_directory",
    "default_bundle_dir",
    "default_manifest_path",
    "default_receipt_path",
    "extract_cuda_source_sha256",
    "load_file_sha256",
    "load_receipt",
    "load_script_info",
    "main",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_archived_bundle19",
    "validate_bundle_dir",
    "validate_bundle_manifest",
    "validate_e50_receipt",
    "write_report",
)

REPORT_SCHEMA = "boylenet.silicon.e50.k1v1_cn_1m_sm75_validator_report.v1"
MANIFEST_SCHEMA = "boylenet.silicon.bundle_manifest.v1"
EXPECTED_BUNDLE_ID = "BUNDLE-19-CLOUD-T4-E50-K1V1-CN-1M-SM75"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

E50_EXPERIMENT_ID = "SILICON_E50_K1V1_CN_1M_SM75_T4"

BUNDLED_DIR_REL = Path("19_colab_t4_k1v1_cn_1m_sm75_e50")
BUNDLED_MANIFEST_NAME = "BUNDLE_MANIFEST.json"
BUNDLED_README_NAME = "README.md"
BUNDLED_RECEIPT_NAME = "e50_k1v1_cn_1m_sm75_t4_receipt.json"
BUNDLED_MANIFEST_REL = BUNDLED_DIR_REL / BUNDLED_MANIFEST_NAME
BUNDLED_README_REL = BUNDLED_DIR_REL / BUNDLED_README_NAME
BUNDLED_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_RECEIPT_NAME
COMPANION_ANALYZER_NAME = "e50_k1v1_cn_1m_sm75_validator.py"
COMPANION_ANALYZER_REL = Path("src/silicon_research") / COMPANION_ANALYZER_NAME
COMPANION_TEST_SUITE_NAME = "test_bundle19_e50_validator.py"
COMPANION_TEST_SUITE_REL = Path("tests") / COMPANION_TEST_SUITE_NAME

EXPECTED_UNBUNDLED_SCRIPT_SHA256 = (
    "04bcd7b958e0083bfe17dd6f5fdbba8c4296e939274aebce0d151fb83ed2026f"
)
EXPECTED_RECEIPT_FILE_SHA256 = (
    "9c5dfd9f41df48f43c916d2efd3f6cd976312443b3028064151a136edb6a17bb"
)
EXPECTED_RECEIPT_SHA256 = (
    "83c2d45561087371eb3c10ebfec15e3f40df8bdd11593d7f66d236b9d9e461fa"
)
EXPECTED_CUDA_SOURCE_SHA256 = (
    "9b96f0772ca20e28afde1b7956aa9bb167689df6ca59e6be8385b3b9d5992e57"
)

MAX_BYTES = 4 << 20  # 4 MiB ceiling
MAX_DEPTH = 64
MAX_STRING = 8192
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

GPU_NAME = "Tesla T4"
T4_MEMORY_TOTAL_MIB = 15360.0
T4_NUM_SM = 40
T4_POWER_LIMIT_W = 70.0
T4_POWER_LIMIT_TOL_W = 0.5
T4_PEAK_GB_S = 320.0

HEAD_DIM = 128
SQRT_HEAD_DIM = math.sqrt(float(HEAD_DIM))
SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)

BYTES_PER_KV_E42_ISO = 36
BYTES_PER_K_ONLY = 18
LLAMA3_LAYERS = 32
LLAMA3_Q_HEADS = 32
LLAMA3_KV_HEADS = 8
LLAMA3_GQA_GROUP = 4
SEQ_LEN_1M = 1048576
HOT_WINDOW_4K = 4096
FP16_UNTIED_EMB_MIB = 1002.0
FP16_UNTIED_LM_HEAD_MIB = 1002.0
FP16_UNTIED_COMBINED_MIB = 2004.0

PACK_SEQ_LENS: tuple[int, ...] = (4096, 32768, 131072, 524288, 1048576)
DECODE_SEQ_LENS: tuple[int, ...] = (131072, 524288, 1048576)
DECODE_BATCHES: tuple[str, ...] = ("M1", "M16")

DATASET_ID = "Salesforce/wikitext"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
DATASET_SHA = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_TEXT_SHA256 = "430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9"
DATASET_NUM_NONEMPTY_LINES = 2891
DATASET_NUM_CHARS = 1288512

EXPECTED_MODELS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "qwen25_1p5b": MappingProxyType(
            {
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "revision_sha": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                "num_parameters": 1543714304,
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "head_dim": 128,
            }
        ),
        "qwen25_3b": MappingProxyType(
            {
                "model_id": "Qwen/Qwen2.5-3B-Instruct",
                "revision_sha": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
                "num_parameters": 3085938688,
                "num_hidden_layers": 36,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
            }
        ),
    }
)
EXPECTED_TOTAL_REAL_LAYERS = 64

EXPECTED_PTXAS_KERNELS: frozenset[str] = frozenset(
    {
        "_Z12e50_fill_u32Pjlj",
        "_Z14e50_k1_cn_packPK6__halfPKfP5uint4PS_if",
        "_Z15e50_q_pack_1bitPK6__halfP5uint4Pfii",
        "_Z16e50_fill_kv_1bitP5uint4P6__halfS0_S2_ljff",
        "_Z16e50_k1v1_cn_packPK6__halfS1_PKfP5uint4PS_S5_S6_if",
        "_Z17e50_q_signfwht128ILb0EEvPK6__halfPS0_iiii",
        "_Z17e50_q_signfwht128ILb1EEvPK6__halfPS0_iiii",
        "_Z19e50_fill_half_gaussP6__halfljf",
        "_Z19e50_k1_uip_raw_packPK6__halfPKfP5uint4PS_i",
        "_Z19e50_unpack_i1_probeP6__half",
        "_Z21e50_k1v1_uip_raw_packPK6__halfS1_PKfP5uint4PS_S5_S6_i",
        "_Z22e50_k1v1_decode_stage1ILi1ELi4ELi3ELb0EEvPK6__halfPK5uint4S2_S5_S2_PfS6_S6_iiiiiif",
        "_Z22e50_k1v1_decode_stage1ILi1ELi4ELi3ELb1EEvPK6__halfPK5uint4S2_S5_S2_PfS6_S6_iiiiiif",
        "_Z22e50_k1v1_decode_stage1ILi4ELi1ELi2ELb0EEvPK6__halfPK5uint4S2_S5_S2_PfS6_S6_iiiiiif",
        "_Z22e50_k1v1_decode_stage1ILi4ELi1ELi2ELb1EEvPK6__halfPK5uint4S2_S5_S2_PfS6_S6_iiiiiif",
        "_Z23e50_k1v1_decode_popc_q1ILi16EEvPK5uint4PKfS2_PK6__halfS2_S7_PfS8_S8_iiiif",
        "_Z23e50_k1v1_decode_popc_q1ILi1EEvPK5uint4PKfS2_PK6__halfS2_S7_PfS8_S8_iiiif",
        "_Z29e50_splitk_reduce_inv_fwht128ILb0EEvPKfS1_S1_PvPfS3_iiii",
        "_Z29e50_splitk_reduce_inv_fwht128ILb1EEvPKfS1_S1_PvPfS3_iiii",
    }
)

EXPECTED_RUNTIME_KERNELS: frozenset[str] = frozenset(
    {
        "e50_k1v1_uip_raw_pack",
        "e50_k1v1_cn_pack",
        "e50_k1_uip_raw_pack",
        "e50_k1_cn_pack",
        "e50_q_signfwht128<false>",
        "e50_q_signfwht128<true>",
        "e50_q_pack_1bit",
        "e50_k1v1_decode_stage1<1,4,3,false>",
        "e50_k1v1_decode_stage1<4,1,2,false>",
        "e50_k1v1_decode_stage1<1,4,3,true>",
        "e50_k1v1_decode_stage1<4,1,2,true>",
        "e50_splitk_reduce_inv_fwht128<false>",
        "e50_splitk_reduce_inv_fwht128<true>",
        "e50_k1v1_decode_popc_q1<1>",
        "e50_k1v1_decode_popc_q1<16>",
        "e50_unpack_i1_probe",
        "e50_fill_kv_1bit",
        "e50_fill_u32",
        "e50_fill_half_gauss",
    }
)

_SASS_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "e50_k1v1_uip_raw_pack",
        "e50_k1v1_cn_pack",
        "e50_k1_uip_raw_pack",
        "e50_k1_cn_pack",
    }
)

_EXACTNESS_CASE_KEYS: frozenset[str] = frozenset(
    {
        "llama_gqa4_S1024_M1",
        "llama_gqa4_S4096_M16",
        "llama_gqa4_S1791_M1",
        "qwen15b_gqa6_S4096_M1",
        "qwen3b_gqa8_S4096_M1",
        "qwen15b_gqa6_causal_M64",
    }
)

_SUITE3A_ARMS: tuple[str, ...] = ("uip_raw", "cn_g100", "cn_g095", "cn_g090", "cn_g080")
_SUITE3B_METHOD_SPECS: Mapping[str, tuple[str, float | None]] = MappingProxyType(
    {
        "fp16_ref": ("fp16", None),
        "neg_ctrl_zero_cold": ("zero", None),
        "e50_k1v1_uip_raw": ("uip_raw", 1.0),
        "e50_k1v1_cn_g100": ("cn", 1.0),
        "e50_k1v1_cn_g95": ("cn", 0.95),
        "e50_k1v1_cn_g90": ("cn", 0.9),
        "e50_k1v1_cn_g80": ("cn", 0.8),
    }
)
_SUITE3B_CONTRAST_SPECS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "cn_g90_vs_uip_raw": ("e50_k1v1_cn_g90", "e50_k1v1_uip_raw"),
        "cn_g95_vs_uip_raw": ("e50_k1v1_cn_g95", "e50_k1v1_uip_raw"),
        "cn_g80_vs_uip_raw": ("e50_k1v1_cn_g80", "e50_k1v1_uip_raw"),
        "cn_g100_vs_uip_raw": ("e50_k1v1_cn_g100", "e50_k1v1_uip_raw"),
    }
)

_VALID_SCRIPT_SHA_SOURCES: frozenset[str] = frozenset(
    {"file", "module_source_marker", "module_source", "cuda_src_fallback"}
)

_SUITE3B_NUM_WINDOWS = 8
_SUITE3B_EVAL_TOKENS_PER_WINDOW = 256
_SUITE3B_TOTAL_EVAL_TOKENS = _SUITE3B_NUM_WINDOWS * _SUITE3B_EVAL_TOKENS_PER_WINDOW
_SUITE3B_BOOTSTRAP_RESAMPLES = 10000
_SUITE3B_P_GRID_DENOM = _SUITE3B_BOOTSTRAP_RESAMPLES // 2  # 5000 (2*k / 10000)

# ---------------------------------------------------------------- hold codes
_CROSS_DOMAIN_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E50_SIMULATION_ONLY",
        "E50_STATUS_NOT_OK",
        "E50_HW_NOT_TESLA_T4",
        "E50_HW_POWER_CAP_NOT_70W",
        "E50_HW_VRAM_MISMATCH",
        "E50_HW_SM_COUNT_MISMATCH",
    }
)
_BUILD_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E50_PTXAS_SPILLS_DETECTED",
        "E50_RUNTIME_LOCAL_MEM_NONZERO",
        "E50_SASS_REDUCTION_FAILED",
    }
)
_SUITE1_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E50_E42_BYTE_ISO_FAILED",
        "E50_LOP3_PROBE_NONZERO_ERR",
        "E50_SUITE1_EXACTNESS_FAILED",
        "E50_SUITE1_BLOWUP_STABILITY_FAILED",
        "E50_SUITE1_NEGATIVE_CONTROLS_FAILED",
        "E50_SUITE1_PACK_ABBA_WINS_FAILED",
        "E50_SUITE1_DECODE_ZERO_OVERHEAD_FAILED",
    }
)
_SUITE2_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E50_SUITE2_RESIDENCY_NOT_FITTING",
        "E50_SUITE2_LIVE_DECODE_NONFINITE",
        "E50_SUITE2_VRAM_LEAK",
        "E50_SUITE2_EXCLUDED_EMBEDDINGS_NOT_DISCLOSED",
    }
)
_SUITE3_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E50_SUITE3_DATASET_OR_MODEL_MISMATCH",
        "E50_SUITE3A_CAPTURE_OR_PARITY_FAILED",
        "E50_SUITE3A_QUALITY_GAINS_FAILED",
        "E50_SUITE3B_HOOK_OR_PARITY_FAILED",
        "E50_SUITE3B_PPL_RESCUE_FAILED",
    }
)

ALL_HOLD_CODES: frozenset[str] = (
    _CROSS_DOMAIN_HOLD_CODES
    | _BUILD_HOLD_CODES
    | _SUITE1_HOLD_CODES
    | _SUITE2_HOLD_CODES
    | _SUITE3_HOLD_CODES
)

# ---------------------------------------------------------------- exact key sets
_TOP_FIELDS: frozenset[str] = frozenset(
    {
        "experiment",
        "timestamp_utc",
        "simulation_only",
        "fleet_watt_credit_w",
        "script_sha256",
        "script_sha256_source",
        "software",
        "hardware_start",
        "cuda_build_and_spill_proof",
        "suite1_kernels_and_paired_abba",
        "suite2_live_32l_1m_residency",
        "suite3_real_llm_compiled_kernel_rescue",
        "verdict_summary",
        "hardware_end",
        "total_wall_s",
        "status",
        "receipt_sha256",
    }
)
_SOFTWARE_FIELDS: frozenset[str] = frozenset({"python", "torch", "cuda_runtime"})
_TELEMETRY_BASE_FIELDS: frozenset[str] = frozenset(
    {
        "gpu_name",
        "driver_version",
        "nvml_vram_used_mib",
        "nvml_vram_free_mib",
        "nvml_vram_total_mib",
        "cuda_mem_get_info_used_mib",
        "cuda_mem_get_info_free_mib",
        "cuda_mem_get_info_total_mib",
        "torch_allocated_mib",
        "torch_reserved_mib",
        "torch_max_allocated_mib",
        "power_draw_w",
        "enforced_power_cap_w",
        "power_cap_70w_ok",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)
_TELEMETRY_NATIVE_FIELDS: frozenset[str] = _TELEMETRY_BASE_FIELDS | frozenset(
    {"native_cudaMemGetInfo_used_mib", "native_cudaMemGetInfo_free_mib"}
)
_NVIDIA_SMI_FIELDS: frozenset[str] = frozenset(
    {
        "raw_csv",
        "name",
        "driver_version",
        "memory_total_mib",
        "memory_used_mib",
        "memory_free_mib",
        "power_draw_w",
        "power_limit_w",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)
_BUILD_FIELDS: frozenset[str] = frozenset(
    {
        "compile_wall_s",
        "nvcc_version",
        "nvcc_cmd",
        "cuda_src_sha256",
        "num_sm",
        "ptxas_total_kernels",
        "ptxas_zero_spill_kernels",
        "ptxas_all_zero_spill",
        "runtime_total_kernels",
        "runtime_zero_local_mem_kernels",
        "runtime_all_zero_local_mem",
        "ptxas_kernels",
        "runtime_kernels",
        "sass_audit",
    }
)
_PTXAS_ENTRY_BASE: frozenset[str] = frozenset(
    {"spill_stores_b", "spill_loads_b", "registers"}
)
_PTXAS_ENTRY_SMEM: frozenset[str] = _PTXAS_ENTRY_BASE | frozenset({"smem_bytes"})
_RUNTIME_ENTRY_FIELDS: frozenset[str] = frozenset(
    {"num_regs", "shared_bytes", "local_size_bytes", "max_active_blocks_per_sm"}
)
_SASS_ENTRY_FIELDS: frozenset[str] = frozenset(
    {"total_sass_insns", "shfl_insns", "mufu_insns", "rcp_insns"}
)
_SUITE1_FIELDS: frozenset[str] = frozenset(
    {
        "e42_byte_iso_verified",
        "lop3_1bit_unpack_probe_max_err",
        "exactness_cases",
        "uip_raw_blowup_vs_cn_stability",
        "negative_controls",
        "paired_abba_pack_kv_36b",
        "paired_abba_pack_k_only_18b",
        "paired_abba_decode_36b",
        "telemetry_end",
    }
)
_E42_ISO_FIELDS: frozenset[str] = frozenset(
    {
        "e42_actual_bytes_per_kv",
        "layout_breakdown",
        "extra_bytes_vs_e42",
        "extra_bits_vs_e42",
        "note",
    }
)
_EXACTNESS_ARM_FIELDS: frozenset[str] = frozenset(
    {
        "k_word_mismatches",
        "v_word_mismatches",
        "k_scale_max_abs_err",
        "v_scale_max_abs_err",
        "cosine",
        "max_abs_err",
        "mean_abs_err",
        "mse",
        "rel_l2_err",
        "all_finite",
    }
)
_BLOWUP_FIELDS: frozenset[str] = frozenset(
    {
        "adversarial_1sparse_post_fwht_true_norm",
        "uip_raw_fp16_scale",
        "uip_raw_reconstructed_norm",
        "uip_raw_norm_inflation_ratio",
        "cn_g90_fp16_scale",
        "cn_g90_reconstructed_norm",
        "cn_g90_norm_ratio_exact",
        "blowup_reduction_factor",
        "nearzero_uip_raw_scale",
        "nearzero_cn_g90_scale",
    }
)
_NEG_CTRL_FIELDS: frozenset[str] = frozenset(
    {
        "wrong_rademacher_seed_cos",
        "zero_k_scales_cos",
        "flipped_k_bits_cos",
        "all_negative_controls_degraded",
    }
)
_PACK_CELL_FIELDS: frozenset[str] = frozenset(
    {
        "seq_len",
        "H_kv",
        "total_dram_bytes",
        "abba_rounds",
        "blocks_per_arm",
        "cn_block_wins",
        "cn_pack",
        "uip_raw_pack",
        "speedup_cn_over_uip_raw",
    }
)
_PACK_TIMING_FIELDS: frozenset[str] = frozenset(
    {
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "wall_ms_median",
        "wall_vs_event_gap_pct",
        "effective_bw_gb_s",
    }
)
_BOOT_RATIO_FIELDS: frozenset[str] = frozenset({"ratio_median", "ci95", "n_a", "n_b"})
_DECODE_CELL_FIELDS: frozenset[str] = frozenset(
    {
        "seq_len",
        "M",
        "kv_bytes_1layer",
        "mma_splits",
        "s_cn_mma",
        "uip_raw_mma",
        "s_cn_vs_uip_raw_ratio",
        "zero_decode_overhead_verified",
        "s_cn_popc_q1_secondary",
    }
)
_DECODE_SCN_FIELDS: frozenset[str] = frozenset(
    {
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "wall_ms_median",
        "effective_bw_gb_s",
        "pct_t4_320gbs_peak",
        "projected_32l_1layer_x32_ms",
        "projected_32l_1layer_x32_tok_s",
    }
)
_DECODE_UIP_FIELDS: frozenset[str] = frozenset(
    {
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "wall_ms_median",
        "effective_bw_gb_s",
        "projected_32l_1layer_x32_tok_s",
    }
)
_DECODE_POPC_FIELDS: frozenset[str] = frozenset(
    {
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "wall_ms",
        "effective_bw_gb_s",
        "projected_32l_1layer_x32_tok_s",
        "mma_speedup_over_popc_q1",
    }
)
_SUITE2_FIELDS: frozenset[str] = frozenset(
    {
        "residency_label",
        "fits_live_16gb_t4",
        "zero_host_swap_verified",
        "llama3_8b_geometry",
        "vram_accounting",
        "memory_stages",
        "live_32l_decode",
    }
)
_LLAMA_GEOM_FIELDS: frozenset[str] = frozenset(
    {
        "layers",
        "q_heads",
        "kv_heads",
        "gqa_group",
        "head_dim",
        "seq_len_1m",
        "bytes_per_kv",
    }
)
_VRAM_ACCT_FIELDS: frozenset[str] = frozenset(
    {
        "kv_cold_1m_32l_bytes",
        "kv_cold_1m_32l_mib",
        "kv_cold_1m_32l_gib",
        "w4_32l_linear_plus_norm_bytes",
        "w4_32l_linear_plus_norm_mib",
        "hot_4k_fp16_32l_bytes",
        "hot_4k_fp16_32l_mib",
        "total_resident_tensors_bytes",
        "total_resident_tensors_mib",
        "in_place_gpu_fill_ms",
        "excluded_fp16_embeddings_disclosure",
    }
)
_EXCL_EMB_FIELDS: frozenset[str] = frozenset(
    {
        "excluded_embed_tokens_fp16_mib",
        "excluded_lm_head_fp16_mib",
        "excluded_combined_untied_fp16_mib",
        "projected_with_fp16_embeddings_mib",
        "would_exceed_t4_15360_mib",
        "honest_note",
    }
)
_MEM_STAGES_FIELDS: frozenset[str] = frozenset(
    {
        "baseline_nvml_cuda",
        "baseline_nvidia_smi",
        "post_alloc_nvml_cuda",
        "post_alloc_nvidia_smi",
        "peak_nvidia_smi",
        "post_free_nvml_cuda",
    }
)
_LIVE_32L_FIELDS: frozenset[str] = frozenset(
    {
        "mode_label",
        "M",
        "num_layers_physical",
        "seq_len",
        "mma_splits",
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "wall_ms_32l_live",
        "per_layer_ms_live",
        "live_32l_synthetic_residency_tok_s",
        "live_32l_synthetic_residency_wall_tok_s",
        "projected_32l_1layer_x32_ms",
        "projected_32l_1layer_x32_tok_s",
        "live_vs_projected_ratio",
        "bytes_read_32l_gb",
        "achieved_dram_gb_s",
        "pct_t4_320gbs_peak",
        "output_finite",
        "last_layer_out_sha256_prefix",
        "telemetry_peak",
    }
)
_SUITE3_FIELDS: frozenset[str] = frozenset({"dataset", "models"})
_DATASET_FIELDS: frozenset[str] = frozenset(
    {
        "dataset_id",
        "dataset_file",
        "dataset_sha",
        "num_nonempty_lines",
        "num_chars",
        "text_sha256",
    }
)
_MODEL_BLOCK_FIELDS: frozenset[str] = frozenset(
    {
        "model_meta",
        "suite3a_all_layers_4k_qkv",
        "suite3b_compiled_kernel_ppl_4k",
        "suite3b_compiled_kernel_ppl_2k_e49_aligned",
        "model_wall_s",
        "telemetry_after_model",
    }
)
_MODEL_META_FIELDS: frozenset[str] = frozenset(
    {
        "model_id",
        "revision_sha",
        "num_parameters",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "load_s",
    }
)
_SUITE3A_FIELDS: frozenset[str] = frozenset(
    {
        "num_layers_audited",
        "seq_len",
        "tail_queries_per_layer",
        "needle_span",
        "needle_active_heads_across_layers",
        "capture_verify_cos_min",
        "s0r0_pure_compiled_kernel",
        "s4r64_hybrid_compiled_kernel",
    }
)
_SUITE3A_ARM_FIELDS: frozenset[str] = frozenset(
    {
        "cuda_vs_py_parity_cos_mean",
        "cuda_vs_py_parity_cos_min",
        "cuda_vs_py_parity_max_abs_err",
        "softmax_kl_mean",
        "top1_attn_recovery_mean",
        "attn_out_cos_vs_fp32_mean",
        "needle_cold_argmax_recovery_mean",
    }
)
_SUITE3B_FIELDS: frozenset[str] = frozenset(
    {
        "context_label",
        "num_windows",
        "prefill_len",
        "eval_tokens_per_window",
        "total_eval_tokens",
        "sink",
        "recent",
        "elapsed_s",
        "window0_e2e_cuda_vs_pysim_parity",
        "methods",
        "paired_contrasts",
    }
)
_W0_PARITY_FIELDS: frozenset[str] = frozenset(
    {
        "arm",
        "logits_cosine",
        "logits_top1_exact_agree_pct",
        "cuda_window0_nll",
        "pysim_window0_nll",
        "abs_nll_diff",
    }
)
_SUITE3B_METHOD_FIELDS: frozenset[str] = frozenset(
    {
        "mode",
        "gamma",
        "compiled_kernel_hook_calls",
        "nll_mean",
        "ppl",
        "delta_ppl_vs_fp16",
        "delta_nll_vs_fp16",
        "delta_nll_vs_fp16_ci95",
        "kl_div_mean",
        "top1_agree_pct",
        "per_window_nll",
    }
)
_SUITE3B_CONTRAST_FIELDS: frozenset[str] = frozenset(
    {
        "arm_a",
        "arm_b",
        "delta_nll_a_minus_b",
        "ci95",
        "p_boot_two_sided",
        "verdict",
        "window_wins_a",
        "num_windows",
    }
)
_VERDICT_SUMMARY_FIELDS: frozenset[str] = frozenset(
    {
        "ptxas_zero_spill_ok",
        "runtime_zero_local_mem_ok",
        "e42_exact_36b_kv_byte_iso_ok",
        "live_32l_1m_fits_single_t4_ok",
        "min_real_llm_cuda_vs_python_parity_cos",
        "parity_ge_0p99999_ok",
        "qwen25_1p5b_4k_ppl_uip_raw",
        "qwen25_1p5b_4k_ppl_cn_g90",
        "qwen25_1p5b_4k_ppl_fp16",
        "qwen25_1p5b_cn_g90_beats_uip_raw_ci95",
        "qwen25_3b_4k_ppl_uip_raw",
        "qwen25_3b_4k_ppl_cn_g90",
        "qwen25_3b_4k_ppl_fp16",
        "qwen25_3b_cn_g90_beats_uip_raw_ci95",
    }
)

# ---------------------------------------------------------------- regexes (pure structural OPSEC)
_SHA_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_HEX16_RE = re.compile(r"[0-9a-f]{16}", re.ASCII)
_UTC_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", re.ASCII
)
_SURROGATE_RE = re.compile("[\ud800-\udfff]")

_OPSEC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SECRET_DETECTED", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("SECRET_DETECTED", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("SECRET_DETECTED", re.compile(r"\bgh[pous]_[A-Za-z0-9]{20,}\b")),
    ("SECRET_DETECTED", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("SECRET_DETECTED", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("SECRET_DETECTED", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("SECRET_DETECTED", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "PRIVATE_IP_DETECTED",
        re.compile(
            r"(?<![0-9])(?<!\d\.)(?:"
            r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
            r")(?![0-9])(?!\.\d)"
        ),
    ),
    (
        "PRIVATE_IP_DETECTED",
        re.compile(
            r"(?<![0-9])(?<!\d\.)100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
            r"(?![0-9])(?!\.\d)"
        ),
    ),
    (
        "PARTIAL_OCTET_DETECTED",
        re.compile(r"""(?:^|[\s(`"'])\.(?:[1-9]\d{0,2})(?=[\s)`"',;:]|$)"""),
    ),
    (
        "HOME_PATH_DETECTED",
        re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+", re.IGNORECASE),
    ),
    (
        "HOME_PATH_DETECTED",
        re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+", re.IGNORECASE),
    ),
    ("HOME_PATH_DETECTED", re.compile(r"/mnt/[a-z]/Users\b", re.IGNORECASE)),
    ("HOME_PATH_DETECTED", re.compile(r"~/\.(?:ssh|aws|config|gnupg)\b")),
    (
        "HOME_PATH_DETECTED",
        re.compile(r"/\.[a-z0-9_-]+/brain/[0-9a-f-]{8,}", re.IGNORECASE),
    ),
    (
        "UUID_DETECTED",
        re.compile(
            r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "EMAIL_DETECTED",
        re.compile(
            r"[A-Za-z0-9._%+-]+@(?!boylenet-labs\.example\b|example\.(?:com|org|net)\b)"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        ),
    ),
    (
        "SERIAL_OR_MAC_DETECTED",
        re.compile(r"\b[a-z]+_hash\d+:[0-9a-f]+\b", re.IGNORECASE),
    ),
    (
        "SERIAL_OR_MAC_DETECTED",
        re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b"),
    ),
    ("SERIAL_OR_MAC_DETECTED", re.compile(r"\benx[0-9a-fA-F]{12}\b")),
    (
        "SERIAL_OR_MAC_DETECTED",
        re.compile(r"\b[a-z]{2}-\d{4}-[a-z0-9]{7}\b", re.IGNORECASE),
    ),
    (
        "INTERNAL_ALIAS_DETECTED",
        re.compile(
            r"\b(?:bm-[a-z0-9-]+|esx[a-z]*\d+|hub-[a-z0-9-]+\d+|"
            r"wrk-[a-z0-9-]+\d+|gpu-t4-[a-z]+\d+|el-browser-\d+)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INTERNAL_ALIAS_DETECTED",
        re.compile(r"\bPRIVATE_(?:REPRODUCIBILITY|DRAFT|INTERNAL)_[A-Z0-9_]+\b"),
    ),
)

_MANIFEST_TITLE_FORBIDDEN_RE = re.compile(
    r"\bproduction[- ]ready\b|\buniversal pareto\b|\bzero[- ]loss\b|"
    r"\blossless\b|\bguaranteed\b|\bfull[- ]model 1m fp16\b",
    re.IGNORECASE,
)
_MANIFEST_INVERTED_RATIO_RE = re.compile(
    r"\bs_cn(?:_ms)?\s*/\s*uip_raw(?:_ms)?\b", re.IGNORECASE
)
_MANIFEST_ZERO_WIDTH_SET: frozenset[str] = frozenset("\u200b\u200c\u200d\u2060\ufeff")
_MANIFEST_INLINE_WS_SET: frozenset[str] = frozenset(
    " \t\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007"
    "\u2008\u2009\u200a\u202f\u205f\u3000"
)
_MANIFEST_NB_SPACE_SET: frozenset[str] = frozenset(
    "\u00a0\u2007\u2009\u200a\u202f\u205f\u3000"
)
_MANIFEST_GROUP_SEP_SET: frozenset[str] = frozenset(",\u060c\u066c\u2019'")
_MANIFEST_SIGN_SET: frozenset[str] = frozenset(
    "+-\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\uff0d\ufe62\uff0b"
)
_MANIFEST_NEG_SIGN_SET: frozenset[str] = frozenset(
    "-\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\uff0d"
)
_MANIFEST_PCT_SCALES: Mapping[str, float] = MappingProxyType(
    {
        "%": 1.0,
        "\uff05": 1.0,
        "\ufe6a": 1.0,
        "\u2030": 0.1,
        "\u2031": 0.01,
    }
)
_VALID_SUITE3B_VERDICTS: frozenset[str] = frozenset(
    {"A_BETTER", "B_BETTER", "CI_CROSSES_ZERO"}
)
_REPORT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "caveats",
        "cuda_source_sha256",
        "cuda_source_verified_on_disk",
        "dataset",
        "experiment",
        "fleet_watt_credit_w",
        "hardware_end",
        "hardware_start",
        "holds",
        "live_gpu_activation",
        "manifest_verified",
        "metrics",
        "mode",
        "models",
        "readme_sha256",
        "receipt_file_sha256",
        "receipt_sha256",
        "report_sha256",
        "root_sha256sums_verified",
        "schema_version",
        "script_file_sha256",
        "script_sha256",
        "script_sha256_source",
        "script_verified_on_disk",
        "software",
        "speculative_watt_credit_w",
        "status",
        "timestamp_utc",
        "total_wall_s",
        "verdict",
    }
)
_HW_START_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "cuda_mem_get_info_free_mib",
        "cuda_mem_get_info_total_mib",
        "cuda_mem_get_info_used_mib",
        "driver_version",
        "enforced_power_cap_w",
        "gpu_name",
        "mem_clock_mhz",
        "nvml_vram_free_mib",
        "nvml_vram_total_mib",
        "nvml_vram_used_mib",
        "power_draw_w",
        "sm_clock_mhz",
        "temp_c",
        "torch_allocated_mib",
        "torch_max_allocated_mib",
        "torch_reserved_mib",
    }
)
_METRICS_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "e42_byte_iso_ok",
        "ptxas_all_zero_spill",
        "runtime_all_zero_local_mem",
        "suite1_neg_controls_degraded",
        "suite2_fits_live_16gb_t4",
        "suite2_zero_host_swap_verified",
    }
)
_METRICS_STR_KEYS: frozenset[str] = frozenset(
    {"nvcc_version", "suite2_residency_label"}
)
_METRICS_VERDICT_KEYS: frozenset[str] = frozenset(
    {
        "suite3_qwen25_1p5b_4k_cn_g100_verdict",
        "suite3_qwen25_1p5b_4k_cn_g90_verdict",
        "suite3_qwen25_3b_4k_cn_g100_verdict",
        "suite3_qwen25_3b_4k_cn_g90_verdict",
    }
)
_METRICS_INT_BOUNDS: tuple[tuple[str, int, int], ...] = (
    ("num_sm", 1, 1024),
    ("ptxas_total_kernels", 1, 1024),
    ("ptxas_zero_spill_kernels", 0, 1024),
    ("ptxas_total_spill_bytes", 0, INT64_MAX),
    ("runtime_total_kernels", 1, 1024),
    ("runtime_zero_local_mem_kernels", 0, 1024),
    ("runtime_total_local_bytes", 0, INT64_MAX),
    ("sass_kv_insn_delta", -10000, 10000),
    ("sass_k_insn_delta", -10000, 10000),
    ("sass_kv_rcp_uip", 0, 1000),
    ("sass_kv_rcp_cn", 0, 1000),
    ("sass_k_rcp_uip", 0, 1000),
    ("sass_k_rcp_cn", 0, 1000),
    ("e42_actual_bytes_per_kv", 1, 4096),
    ("suite1_exactness_pass_cells", 0, 1024),
    ("suite1_exactness_total_cells", 1, 1024),
    ("suite1_pack_kv_wins", 0, 1024),
    ("suite1_pack_kv_total_blocks", 1, 1024),
    ("suite1_pack_k_only_wins", 0, 1024),
    ("suite1_pack_k_only_total_blocks", 1, 1024),
    ("suite1_decode_zero_overhead_cells", 0, 1024),
    ("suite1_decode_total_cells", 1, 1024),
    ("suite3_total_real_layers", 1, 1024),
    ("suite3_qwen25_1p5b_4k_cn_g90_wins", 0, _SUITE3B_NUM_WINDOWS),
    ("suite3_qwen25_3b_4k_cn_g90_wins", 0, _SUITE3B_NUM_WINDOWS),
    ("suite3_qwen25_1p5b_2k_cn_g90_wins", 0, _SUITE3B_NUM_WINDOWS),
    ("suite3_qwen25_3b_2k_cn_g90_wins", 0, _SUITE3B_NUM_WINDOWS),
)
_METRICS_FLOAT_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("compile_wall_s", 0.0, 1e6),
    ("lop3_1bit_unpack_probe_max_err", 0.0, 1e6),
    ("suite1_exactness_min_cosine", -1.0001, 1.0001),
    ("suite1_exactness_max_abs_err", 0.0, 1e6),
    ("suite1_uip_raw_blowup_ratio", 0.0, 1e9),
    ("suite1_cn_g90_norm_ratio", 0.0, 1e9),
    ("suite1_blowup_reduction_factor", 0.0, 1e9),
    ("suite1_pack_kv_min_ratio", 1e-6, 1e6),
    ("suite1_pack_kv_max_ratio", 1e-6, 1e6),
    ("suite1_pack_k_only_min_ratio", 1e-6, 1e6),
    ("suite1_pack_k_only_max_ratio", 1e-6, 1e6),
    ("suite1_decode_min_speedup_ratio", 1e-6, 1e6),
    ("suite1_decode_max_speedup_ratio", 1e-6, 1e6),
    ("suite1_mma_vs_popc_m1_min_x", 1e-6, 1e6),
    ("suite1_mma_vs_popc_m16_min_x", 1e-6, 1e6),
    ("suite2_kv_cold_1m_32l_gib", 0.0, 1e6),
    ("suite2_post_alloc_nvml_used_mib", 0.0, 1e7),
    ("suite2_post_alloc_nvml_free_mib", 0.0, 1e7),
    ("suite2_peak_nvml_used_mib", 0.0, 1e7),
    ("suite2_peak_nvml_free_mib", 0.0, 1e7),
    ("suite2_peak_cuda_used_mib", 0.0, 1e7),
    ("suite2_peak_nvidia_smi_used_mib", 0.0, 1e7),
    ("suite2_vram_leak_mib", -1e7, 1e7),
    ("suite2_post_alloc_power_draw_w", 0.0, 1e4),
    ("suite2_excluded_fp16_embeddings_mib", 0.0, 1e7),
    ("suite2_projected_with_fp16_embeddings_mib", 0.0, 1e7),
    ("suite2_m1_live_ms", 1e-6, 1e7),
    ("suite2_m1_live_tok_s", 1e-6, 1e9),
    ("suite2_m1_projected_tok_s", 1e-6, 1e9),
    ("suite2_m1_live_vs_projected", 1e-6, 1e6),
    ("suite2_m16_live_ms", 1e-6, 1e7),
    ("suite2_m16_live_tok_s", 1e-6, 1e9),
    ("suite2_m16_projected_tok_s", 1e-6, 1e9),
    ("suite2_m16_live_vs_projected", 1e-6, 1e6),
    ("suite3_global_min_cuda_vs_py_parity_cos", -1.0001, 1.0001),
    ("suite3_qwen25_1p5b_3a_min_parity_cos", -1.0001, 1.0001),
    ("suite3_qwen25_1p5b_3a_s4r64_uip_kl", 0.0, 1e6),
    ("suite3_qwen25_1p5b_3a_s4r64_uip_top1", 0.0, 1.0001),
    ("suite3_qwen25_1p5b_3a_s4r64_cn90_kl", 0.0, 1e6),
    ("suite3_qwen25_1p5b_3a_s4r64_cn90_top1", 0.0, 1.0001),
    ("suite3_qwen25_1p5b_4k_fp16_ppl", 1.0, 1e12),
    ("suite3_qwen25_1p5b_4k_zero_cold_ppl", 1.0, 1e12),
    ("suite3_qwen25_1p5b_4k_uip_raw_ppl", 1.0, 1e12),
    ("suite3_qwen25_1p5b_4k_cn_g90_ppl", 1.0, 1e12),
    ("suite3_qwen25_1p5b_4k_delta_ppl", -1e12, 1e12),
    ("suite3_qwen25_1p5b_4k_w0_cos", -1.0001, 1.0001),
    ("suite3_qwen25_1p5b_2k_fp16_ppl", 1.0, 1e12),
    ("suite3_qwen25_1p5b_2k_uip_raw_ppl", 1.0, 1e12),
    ("suite3_qwen25_1p5b_2k_cn_g90_ppl", 1.0, 1e12),
    ("suite3_qwen25_1p5b_2k_delta_ppl", -1e12, 1e12),
    ("suite3_qwen25_1p5b_2k_w0_cos", -1.0001, 1.0001),
    ("suite3_qwen25_3b_3a_min_parity_cos", -1.0001, 1.0001),
    ("suite3_qwen25_3b_3a_s4r64_uip_kl", 0.0, 1e6),
    ("suite3_qwen25_3b_3a_s4r64_uip_top1", 0.0, 1.0001),
    ("suite3_qwen25_3b_3a_s4r64_cn90_kl", 0.0, 1e6),
    ("suite3_qwen25_3b_3a_s4r64_cn90_top1", 0.0, 1.0001),
    ("suite3_qwen25_3b_4k_fp16_ppl", 1.0, 1e12),
    ("suite3_qwen25_3b_4k_zero_cold_ppl", 1.0, 1e12),
    ("suite3_qwen25_3b_4k_uip_raw_ppl", 1.0, 1e12),
    ("suite3_qwen25_3b_4k_cn_g90_ppl", 1.0, 1e12),
    ("suite3_qwen25_3b_4k_delta_ppl", -1e12, 1e12),
    ("suite3_qwen25_3b_4k_w0_cos", -1.0001, 1.0001),
    ("suite3_qwen25_3b_2k_fp16_ppl", 1.0, 1e12),
    ("suite3_qwen25_3b_2k_uip_raw_ppl", 1.0, 1e12),
    ("suite3_qwen25_3b_2k_cn_g90_ppl", 1.0, 1e12),
    ("suite3_qwen25_3b_2k_delta_ppl", -1e12, 1e12),
    ("suite3_qwen25_3b_2k_w0_cos", -1.0001, 1.0001),
)
_METRICS_REQUIRED_KEYS: frozenset[str] = (
    frozenset({"cuda_src_sha256"})
    | _METRICS_BOOL_KEYS
    | _METRICS_STR_KEYS
    | _METRICS_VERDICT_KEYS
    | frozenset(k for k, _, _ in _METRICS_INT_BOUNDS)
    | frozenset(k for k, _, _ in _METRICS_FLOAT_BOUNDS)
)


# ---------------------------------------------------------------- default paths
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


# ---------------------------------------------------------------- canonical
def canonical_json(doc: Mapping[str, Any], exclude_key: str | None = None) -> bytes:
    """Deterministic compact ASCII JSON used for ``receipt_sha256`` and ``report_sha256``."""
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
            with contextlib.suppress(OSError):
                if stat.S_ISLNK(os.lstat(path).st_mode):
                    _fail("SYMLINK_REFUSED", str(path))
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
    """Parse receipt bytes strictly without admitting NaN/Inf, surrogates, or dup keys."""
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
    """Read and strictly parse JSON; return (doc, sha256, byte_len, (st_dev, st_ino))."""
    raw, identity = _read_regular_file(path)
    return parse_receipt(raw), hashlib.sha256(raw).hexdigest(), len(raw), identity


def load_file_sha256(
    path: str | os.PathLike[str],
) -> tuple[str, int, tuple[int, int]]:
    """Read a regular file and return (file_sha256, byte_len, (st_dev, st_ino))."""
    raw, identity = _read_regular_file(path)
    return hashlib.sha256(raw).hexdigest(), len(raw), identity


def extract_cuda_source_sha256(raw_script: bytes) -> str:
    """Extract top-level string literal ``CUDA_SRC`` via AST and return its SHA-256."""
    try:
        text = raw_script.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError) as exc:
        _fail("BAD_SCRIPT", f"cannot parse script AST: {exc}")
    found: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "CUDA_SRC":
                    if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str
                    ):
                        found.append(node.value.value)
                    else:
                        _fail(
                            "BAD_SCRIPT",
                            "CUDA_SRC assignment is not a constant string literal",
                        )
    if len(found) != 1:
        _fail("BAD_SCRIPT", f"expected exactly 1 top-level CUDA_SRC, got {len(found)}")
    return hashlib.sha256(found[0].encode("utf-8")).hexdigest()


def load_script_info(
    path: str | os.PathLike[str],
) -> tuple[str, str, tuple[int, int]]:
    """Read a regular E50 script and return (file_sha256, cuda_src_sha256, (dev, ino))."""
    raw, identity = _read_regular_file(path)
    return (
        hashlib.sha256(raw).hexdigest(),
        extract_cuda_source_sha256(raw),
        identity,
    )


def _hash_archived_file(
    root: Path, rel: Path
) -> tuple[str, int, Path, tuple[int, int]]:
    fpath = root / rel
    raw, identity = _read_regular_file(fpath)
    return hashlib.sha256(raw).hexdigest(), len(raw), fpath, identity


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
            f"SHA256SUMS.txt missing expected Bundle 19 entries: {', '.join(missing)}",
        )
    return True, sums_path, sums_id


def _verify_archived_bundle19_root(
    root: Path,
    *,
    receipt_fsha: str,
    manifest_fsha: str,
) -> tuple[bool, Path, Path, Path, list[Path], list[tuple[int, int]]]:
    """Verify root ``SHA256SUMS.txt`` covers all 5 archived Bundle 19 files."""
    bdir = check_regular_directory(root / BUNDLED_DIR_REL)
    check_regular_directory(bdir / "receipts")
    check_regular_directory(root / "src")
    check_regular_directory(root / "src" / "silicon_research")
    check_regular_directory(root / "tests")
    readme_fsha, _, readme_path, readme_id = _hash_archived_file(
        root, BUNDLED_README_REL
    )
    analyzer_fsha, _, analyzer_path, analyzer_id = _hash_archived_file(
        root, COMPANION_ANALYZER_REL
    )
    test_fsha, _, test_path, test_id = _hash_archived_file(
        root, COMPANION_TEST_SUITE_REL
    )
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
def _is_exact_zero_number(val: Any) -> bool:
    """Return True iff ``val`` is non-bool int 0 or finite float 0.0 (never overflows)."""
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return val == 0
    if isinstance(val, float):
        return math.isfinite(val) and val == 0.0
    return False


def _format_scan_path(path_parts: tuple[str | int, ...]) -> str:
    out = str(path_parts[0])
    for part in path_parts[1:]:
        if isinstance(part, int):
            out = f"{out}[{part}]"
        else:
            out = f"{out}.{part}"
    return out


def _check_string_opsec(text: str, path_tuple: tuple[str | int, ...]) -> None:
    """Reject structural OPSEC pattern matches anywhere in a string (keys or values)."""
    for code, pat in _OPSEC_PATTERNS:
        if pat.search(text) is not None:
            _fail(code, f"{_format_scan_path(path_tuple)}: OPSEC pattern rejected")


def _scan_doc(obj: Any, where: str = "$e50") -> None:
    """Reject non-finite floats, surrogates, depth overflow, OPSEC matches, & credits."""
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
                    if not _is_exact_zero_number(v):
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
                f"{_format_scan_path(path_tuple)}: unsupported type {type(cur).__name__}",
            )


# ---------------------------------------------------------------- typed getters
def _req_exact_keys(
    mapping: Mapping[str, Any], expected: frozenset[str], where: str
) -> None:
    actual = set(mapping.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        _fail("BAD_KEYS", f"{where}: missing={missing} extra={extra}")


def _req_dict(mapping: Mapping[str, Any], key: str, where: str) -> Mapping[str, Any]:
    val = mapping.get(key)
    if not isinstance(val, Mapping):
        _fail("BAD_TYPE", f"{where}.{key}: expected object")
    return val


def _req_list(mapping: Mapping[str, Any], key: str, where: str) -> list[Any]:
    val = mapping.get(key)
    if not isinstance(val, list):
        _fail("BAD_TYPE", f"{where}.{key}: expected array")
    return val


def _req_bool(mapping: Mapping[str, Any], key: str, where: str) -> bool:
    val = mapping.get(key)
    if not isinstance(val, bool):
        _fail("BAD_TYPE", f"{where}.{key}: expected bool")
    return val


def _req_str(
    mapping: Mapping[str, Any], key: str, where: str, *, allow_empty: bool = False
) -> str:
    val = mapping.get(key)
    if not isinstance(val, str):
        _fail("BAD_TYPE", f"{where}.{key}: expected string")
    if not allow_empty and not val.strip():
        _fail("EMPTY_STRING", f"{where}.{key}: empty string")
    return val


def _req_int(
    mapping: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        _fail("BAD_TYPE", f"{where}.{key}: expected int")
    if lo is not None and val < lo:
        _fail("OUT_OF_RANGE", f"{where}.{key}={val} < {lo}")
    if hi is not None and val > hi:
        _fail("OUT_OF_RANGE", f"{where}.{key}={val} > {hi}")
    return val


def _req_float(
    mapping: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        _fail("BAD_TYPE", f"{where}.{key}: expected number")
    try:
        fv = float(val)
    except OverflowError:
        _fail("NON_FINITE", f"{where}.{key}: float overflow")
    if not math.isfinite(fv):
        _fail("NON_FINITE", f"{where}.{key}={val!r}")
    if lo is not None and fv < lo:
        _fail("OUT_OF_RANGE", f"{where}.{key}={fv} < {lo}")
    if hi is not None and fv > hi:
        _fail("OUT_OF_RANGE", f"{where}.{key}={fv} > {hi}")
    return fv


def _req_sha256(mapping: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(mapping, key, where)
    if _SHA_RE.fullmatch(val) is None:
        _fail("BAD_DIGEST", f"{where}.{key}: invalid SHA-256")
    return val


def _req_utc(mapping: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(mapping, key, where)
    if _UTC_RE.fullmatch(val) is None:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: invalid UTC timestamp {val!r}")
    try:
        datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: non-calendar UTC timestamp {val!r}")
    return val


def _req_ci95(mapping: Mapping[str, Any], key: str, where: str) -> tuple[float, float]:
    raw = _req_list(mapping, key, where)
    if len(raw) != 2:
        _fail("BAD_CI95", f"{where}.{key}: expected 2 floats, got {len(raw)}")
    out: list[float] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            _fail("BAD_TYPE", f"{where}.{key}[{idx}]: expected number")
        try:
            fv = float(item)
        except OverflowError:
            _fail("NON_FINITE", f"{where}.{key}[{idx}]: float overflow")
        if not math.isfinite(fv):
            _fail("NON_FINITE", f"{where}.{key}[{idx}]={item!r}")
        out.append(fv)
    if out[0] > out[1] + 1e-12:
        _fail("BAD_CI95", f"{where}.{key}: inverted CI {out}")
    return out[0], out[1]


def _check_pin(label: str, actual: str, expected: str | None) -> None:
    if expected is None:
        return
    if _SHA_RE.fullmatch(expected) is None:
        _fail("BAD_DIGEST", f"{label}: invalid expected SHA-256 pin")
    if not hmac.compare_digest(actual, expected):
        _fail("DIGEST_MISMATCH", f"{label}: expected {expected}, got {actual}")


def _check_close(
    label: str,
    actual: float,
    expected: float,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 0.0,
) -> None:
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        _fail(
            "CONTRADICTORY_MATH",
            f"{label}: stored={actual!r} vs computed={expected!r}",
        )


def _is_finite_number(
    val: Any, *, lo: float | None = None, hi: float | None = None
) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        fv = float(val)
    except OverflowError:
        return False
    if not math.isfinite(fv):
        return False
    if lo is not None and fv < lo:
        return False
    return not (hi is not None and fv > hi)


def _is_bounded_int(val: Any, *, lo: int | None = None, hi: int | None = None) -> bool:
    if isinstance(val, bool) or not isinstance(val, int):
        return False
    if lo is not None and val < lo:
        return False
    return not (hi is not None and val > hi)


# ---------------------------------------------------------------- telemetry
def _validate_telemetry_snapshot(
    snap: Mapping[str, Any],
    where: str,
    holds: list[str],
    *,
    expect_native: bool,
) -> dict[str, Any]:
    expected_keys = (
        _TELEMETRY_NATIVE_FIELDS if expect_native else _TELEMETRY_BASE_FIELDS
    )
    _req_exact_keys(snap, expected_keys, where)

    gpu_name = _req_str(snap, "gpu_name", where)
    driver_version = _req_str(snap, "driver_version", where)
    if gpu_name != GPU_NAME:
        holds.append("E50_HW_NOT_TESLA_T4")

    nvml_used = _req_float(snap, "nvml_vram_used_mib", where, lo=0.0, hi=1e6)
    nvml_free = _req_float(snap, "nvml_vram_free_mib", where, lo=0.0, hi=1e6)
    nvml_total = _req_float(snap, "nvml_vram_total_mib", where, lo=1.0, hi=1e6)
    _check_close(
        f"{where}.nvml_vram_sum", nvml_used + nvml_free, nvml_total, abs_tol=0.15
    )
    if not math.isclose(nvml_total, T4_MEMORY_TOTAL_MIB, abs_tol=1.0, rel_tol=0.0):
        holds.append("E50_HW_VRAM_MISMATCH")

    cuda_used = _req_float(snap, "cuda_mem_get_info_used_mib", where, lo=0.0, hi=1e6)
    cuda_free = _req_float(snap, "cuda_mem_get_info_free_mib", where, lo=0.0, hi=1e6)
    cuda_total = _req_float(snap, "cuda_mem_get_info_total_mib", where, lo=1.0, hi=1e6)
    _check_close(
        f"{where}.cuda_mem_sum", cuda_used + cuda_free, cuda_total, abs_tol=0.15
    )
    if cuda_total > nvml_total + 1.0:
        holds.append("E50_HW_VRAM_MISMATCH")

    torch_alloc = _req_float(snap, "torch_allocated_mib", where, lo=0.0, hi=1e6)
    torch_res = _req_float(snap, "torch_reserved_mib", where, lo=0.0, hi=1e6)
    torch_max = _req_float(snap, "torch_max_allocated_mib", where, lo=0.0, hi=1e6)
    if torch_alloc > torch_res + 1.0:
        _fail(
            "CONTRADICTORY_VRAM",
            f"{where}: torch_allocated_mib ({torch_alloc}) > torch_reserved_mib ({torch_res})",
        )
    if torch_alloc > torch_max + 1.0:
        _fail(
            "CONTRADICTORY_VRAM",
            f"{where}: torch_allocated_mib ({torch_alloc}) > torch_max_allocated_mib ({torch_max})",
        )

    if expect_native:
        nat_used = _req_float(
            snap, "native_cudaMemGetInfo_used_mib", where, lo=0.0, hi=1e6
        )
        nat_free = _req_float(
            snap, "native_cudaMemGetInfo_free_mib", where, lo=0.0, hi=1e6
        )
        _check_close(f"{where}.native_cuda_used", nat_used, cuda_used, abs_tol=0.15)
        _check_close(f"{where}.native_cuda_free", nat_free, cuda_free, abs_tol=0.15)

    power_draw = _req_float(snap, "power_draw_w", where, lo=0.0, hi=500.0)
    power_cap = _req_float(snap, "enforced_power_cap_w", where, lo=1.0, hi=500.0)
    cap_ok = _req_bool(snap, "power_cap_70w_ok", where)
    expected_cap_ok = abs(power_cap - T4_POWER_LIMIT_W) <= T4_POWER_LIMIT_TOL_W
    if cap_ok != expected_cap_ok:
        _fail(
            "CONTRADICTORY_POWER_CAP",
            f"{where}: power_cap_70w_ok={cap_ok} vs enforced_power_cap_w={power_cap}",
        )
    if not cap_ok:
        holds.append("E50_HW_POWER_CAP_NOT_70W")

    temp_c = _req_int(snap, "temp_c", where, lo=-20, hi=150)
    sm_clk = _req_int(snap, "sm_clock_mhz", where, lo=1, hi=5000)
    mem_clk = _req_int(snap, "mem_clock_mhz", where, lo=1, hi=20000)

    return {
        "gpu_name": gpu_name,
        "driver_version": driver_version,
        "nvml_vram_used_mib": nvml_used,
        "nvml_vram_free_mib": nvml_free,
        "nvml_vram_total_mib": nvml_total,
        "cuda_mem_get_info_used_mib": cuda_used,
        "cuda_mem_get_info_free_mib": cuda_free,
        "cuda_mem_get_info_total_mib": cuda_total,
        "torch_allocated_mib": torch_alloc,
        "torch_reserved_mib": torch_res,
        "torch_max_allocated_mib": torch_max,
        "power_draw_w": power_draw,
        "enforced_power_cap_w": power_cap,
        "temp_c": temp_c,
        "sm_clock_mhz": sm_clk,
        "mem_clock_mhz": mem_clk,
    }


def _validate_nvidia_smi(
    smi: Mapping[str, Any], where: str, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(smi, _NVIDIA_SMI_FIELDS, where)
    raw_csv = _req_str(smi, "raw_csv", where)
    name = _req_str(smi, "name", where)
    driver = _req_str(smi, "driver_version", where)
    mem_tot = _req_float(smi, "memory_total_mib", where, lo=1.0, hi=1e6)
    mem_used = _req_float(smi, "memory_used_mib", where, lo=0.0, hi=1e6)
    mem_free = _req_float(smi, "memory_free_mib", where, lo=0.0, hi=1e6)
    pwr_draw = _req_float(smi, "power_draw_w", where, lo=0.0, hi=500.0)
    pwr_lim = _req_float(smi, "power_limit_w", where, lo=1.0, hi=500.0)
    temp_c = _req_int(smi, "temp_c", where, lo=-20, hi=150)
    sm_clk = _req_int(smi, "sm_clock_mhz", where, lo=1, hi=5000)
    mem_clk = _req_int(smi, "mem_clock_mhz", where, lo=1, hi=20000)

    parts = [p.strip() for p in raw_csv.split(",")]
    if len(parts) != 10:
        _fail(
            "BAD_NVIDIA_SMI_CSV",
            f"{where}.raw_csv: expected 10 columns, got {len(parts)}",
        )
    if parts[0] != name or parts[1] != driver:
        _fail("CONTRADICTORY_NVIDIA_SMI", f"{where}: CSV name/driver mismatch")
    try:
        csv_floats = [float(parts[i]) for i in (2, 3, 4, 5, 6)]
        csv_ints = [int(parts[i]) for i in (7, 8, 9)]
    except ValueError as exc:
        _fail("BAD_NVIDIA_SMI_CSV", f"{where}.raw_csv: numeric parse error: {exc}")
    if any(not math.isfinite(x) for x in csv_floats):
        _fail("BAD_NVIDIA_SMI_CSV", f"{where}.raw_csv: non-finite value")
    _check_close(f"{where}.csv.mem_tot", csv_floats[0], mem_tot)
    _check_close(f"{where}.csv.mem_used", csv_floats[1], mem_used)
    _check_close(f"{where}.csv.mem_free", csv_floats[2], mem_free)
    _check_close(f"{where}.csv.pwr_draw", csv_floats[3], pwr_draw)
    _check_close(f"{where}.csv.pwr_lim", csv_floats[4], pwr_lim)
    if csv_ints != [temp_c, sm_clk, mem_clk]:
        _fail("CONTRADICTORY_NVIDIA_SMI", f"{where}: CSV temp/clocks mismatch")

    if name != GPU_NAME:
        holds.append("E50_HW_NOT_TESLA_T4")
    if abs(pwr_lim - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.append("E50_HW_POWER_CAP_NOT_70W")
    if not math.isclose(mem_tot, T4_MEMORY_TOTAL_MIB, abs_tol=1.0, rel_tol=0.0):
        holds.append("E50_HW_VRAM_MISMATCH")

    return {
        "memory_total_mib": mem_tot,
        "memory_used_mib": mem_used,
        "memory_free_mib": mem_free,
        "power_draw_w": pwr_draw,
        "power_limit_w": pwr_lim,
        "temp_c": temp_c,
        "sm_clock_mhz": sm_clk,
        "mem_clock_mhz": mem_clk,
    }


# ---------------------------------------------------------------- build & SASS
def _validate_build_and_spill(
    build: Mapping[str, Any], holds: list[str]
) -> dict[str, Any]:
    where = "$e50.cuda_build_and_spill_proof"
    _req_exact_keys(build, _BUILD_FIELDS, where)

    compile_wall_s = _req_float(build, "compile_wall_s", where, lo=0.01, hi=3600.0)
    nvcc_version = _req_str(build, "nvcc_version", where)
    nvcc_cmd = _req_str(build, "nvcc_cmd", where)
    if "-arch=sm_75" not in nvcc_cmd:
        _fail("BAD_NVCC_CMD", f"{where}.nvcc_cmd missing -arch=sm_75")
    cuda_src_sha = _req_sha256(build, "cuda_src_sha256", where)
    num_sm = _req_int(build, "num_sm", where, lo=1, hi=1024)
    if num_sm != T4_NUM_SM:
        holds.append("E50_HW_SM_COUNT_MISMATCH")

    # PTXAS 19/19 zero-spill check
    ptxas = _req_dict(build, "ptxas_kernels", where)
    _req_exact_keys(ptxas, EXPECTED_PTXAS_KERNELS, f"{where}.ptxas_kernels")
    ptxas_zero = 0
    total_spill_stores = 0
    total_spill_loads = 0
    for sym, entry_raw in ptxas.items():
        if not isinstance(entry_raw, Mapping):
            _fail("BAD_TYPE", f"{where}.ptxas_kernels.{sym}: expected object")
        ekeys = frozenset(entry_raw.keys())
        if ekeys not in (_PTXAS_ENTRY_BASE, _PTXAS_ENTRY_SMEM):
            _fail(
                "BAD_KEYS",
                f"{where}.ptxas_kernels.{sym}: unexpected keys {sorted(ekeys)}",
            )
        st = _req_int(entry_raw, "spill_stores_b", f"{where}.ptxas.{sym}", lo=0)
        ld = _req_int(entry_raw, "spill_loads_b", f"{where}.ptxas.{sym}", lo=0)
        _req_int(entry_raw, "registers", f"{where}.ptxas.{sym}", lo=1, hi=255)
        if "smem_bytes" in entry_raw:
            _req_int(entry_raw, "smem_bytes", f"{where}.ptxas.{sym}", lo=0, hi=131072)
        total_spill_stores += st
        total_spill_loads += ld
        if st == 0 and ld == 0:
            ptxas_zero += 1

    ptxas_tot_stored = _req_int(build, "ptxas_total_kernels", where, lo=1)
    ptxas_zero_stored = _req_int(build, "ptxas_zero_spill_kernels", where, lo=0)
    ptxas_all_stored = _req_bool(build, "ptxas_all_zero_spill", where)
    if ptxas_tot_stored != len(ptxas):
        _fail(
            "CONTRADICTORY_PTXAS",
            f"ptxas_total_kernels={ptxas_tot_stored} != {len(ptxas)}",
        )
    if ptxas_zero_stored != ptxas_zero:
        _fail(
            "CONTRADICTORY_PTXAS",
            f"ptxas_zero_spill_kernels={ptxas_zero_stored} != {ptxas_zero}",
        )
    if ptxas_all_stored != (ptxas_zero == len(ptxas)):
        _fail(
            "CONTRADICTORY_PTXAS",
            f"ptxas_all_zero_spill={ptxas_all_stored} vs {ptxas_zero}/{len(ptxas)}",
        )
    if not ptxas_all_stored or total_spill_stores > 0 or total_spill_loads > 0:
        holds.append("E50_PTXAS_SPILLS_DETECTED")

    # Runtime 19/19 zero-local-mem check
    rt = _req_dict(build, "runtime_kernels", where)
    _req_exact_keys(rt, EXPECTED_RUNTIME_KERNELS, f"{where}.runtime_kernels")
    rt_zero = 0
    total_local_bytes = 0
    for kname, entry_raw in rt.items():
        if not isinstance(entry_raw, Mapping):
            _fail("BAD_TYPE", f"{where}.runtime_kernels.{kname}: expected object")
        _req_exact_keys(entry_raw, _RUNTIME_ENTRY_FIELDS, f"{where}.runtime.{kname}")
        _req_int(entry_raw, "num_regs", f"{where}.runtime.{kname}", lo=1, hi=255)
        _req_int(entry_raw, "shared_bytes", f"{where}.runtime.{kname}", lo=0, hi=131072)
        loc = _req_int(entry_raw, "local_size_bytes", f"{where}.runtime.{kname}", lo=0)
        _req_int(
            entry_raw,
            "max_active_blocks_per_sm",
            f"{where}.runtime.{kname}",
            lo=1,
            hi=64,
        )
        total_local_bytes += loc
        if loc == 0:
            rt_zero += 1

    rt_tot_stored = _req_int(build, "runtime_total_kernels", where, lo=1)
    rt_zero_stored = _req_int(build, "runtime_zero_local_mem_kernels", where, lo=0)
    rt_all_stored = _req_bool(build, "runtime_all_zero_local_mem", where)
    if rt_tot_stored != len(rt):
        _fail(
            "CONTRADICTORY_RUNTIME",
            f"runtime_total_kernels={rt_tot_stored} != {len(rt)}",
        )
    if rt_zero_stored != rt_zero:
        _fail(
            "CONTRADICTORY_RUNTIME",
            f"runtime_zero_local_mem_kernels={rt_zero_stored} != {rt_zero}",
        )
    if rt_all_stored != (rt_zero == len(rt)):
        _fail(
            "CONTRADICTORY_RUNTIME",
            f"runtime_all_zero_local_mem={rt_all_stored} vs {rt_zero}/{len(rt)}",
        )
    if not rt_all_stored or total_local_bytes > 0:
        holds.append("E50_RUNTIME_LOCAL_MEM_NONZERO")

    # SASS audit check
    sass = _req_dict(build, "sass_audit", where)
    _req_exact_keys(sass, _SASS_AUDIT_KEYS, f"{where}.sass_audit")
    sass_parsed: dict[str, dict[str, int]] = {}
    for kname in sorted(_SASS_AUDIT_KEYS):
        entry = _req_dict(sass, kname, f"{where}.sass_audit")
        _req_exact_keys(entry, _SASS_ENTRY_FIELDS, f"{where}.sass_audit.{kname}")
        sass_parsed[kname] = {
            "total_sass_insns": _req_int(
                entry, "total_sass_insns", f"{where}.sass.{kname}", lo=1
            ),
            "shfl_insns": _req_int(entry, "shfl_insns", f"{where}.sass.{kname}", lo=0),
            "mufu_insns": _req_int(entry, "mufu_insns", f"{where}.sass.{kname}", lo=0),
            "rcp_insns": _req_int(entry, "rcp_insns", f"{where}.sass.{kname}", lo=0),
        }

    kv_uip = sass_parsed["e50_k1v1_uip_raw_pack"]
    kv_cn = sass_parsed["e50_k1v1_cn_pack"]
    k_uip = sass_parsed["e50_k1_uip_raw_pack"]
    k_cn = sass_parsed["e50_k1_cn_pack"]
    kv_insn_delta = kv_cn["total_sass_insns"] - kv_uip["total_sass_insns"]
    k_insn_delta = k_cn["total_sass_insns"] - k_uip["total_sass_insns"]
    kv_shfl_delta = kv_cn["shfl_insns"] - kv_uip["shfl_insns"]
    k_shfl_delta = k_cn["shfl_insns"] - k_uip["shfl_insns"]

    sass_ok = (
        kv_insn_delta == -104
        and k_insn_delta == -104
        and kv_shfl_delta == -5
        and k_shfl_delta == -5
        and kv_uip["mufu_insns"] == 3
        and kv_cn["mufu_insns"] == 1
        and k_uip["mufu_insns"] == 3
        and k_cn["mufu_insns"] == 1
        and kv_uip["rcp_insns"] == 2
        and kv_cn["rcp_insns"] == 0
        and k_uip["rcp_insns"] == 2
        and k_cn["rcp_insns"] == 0
    )
    if not sass_ok:
        holds.append("E50_SASS_REDUCTION_FAILED")

    return {
        "compile_wall_s": compile_wall_s,
        "nvcc_version": nvcc_version,
        "cuda_src_sha256": cuda_src_sha,
        "num_sm": num_sm,
        "ptxas_total_kernels": len(ptxas),
        "ptxas_zero_spill_kernels": ptxas_zero,
        "ptxas_total_spill_bytes": total_spill_stores + total_spill_loads,
        "ptxas_all_zero_spill": ptxas_all_stored,
        "runtime_total_kernels": len(rt),
        "runtime_zero_local_mem_kernels": rt_zero,
        "runtime_total_local_bytes": total_local_bytes,
        "runtime_all_zero_local_mem": rt_all_stored,
        "sass_kv_insn_delta": kv_insn_delta,
        "sass_k_insn_delta": k_insn_delta,
        "sass_kv_rcp_uip": kv_uip["rcp_insns"],
        "sass_kv_rcp_cn": kv_cn["rcp_insns"],
        "sass_k_rcp_uip": k_uip["rcp_insns"],
        "sass_k_rcp_cn": k_cn["rcp_insns"],
    }


# ---------------------------------------------------------------- Suite 1
def _timing_mean_bounds(
    n: int, mn: float, med: float, p95: float, mx: float, where: str
) -> tuple[float, float]:
    """Exact order-statistic mean bounds for ``(n, min, statistics.median, s[int(0.95*(n-1))], max)``."""
    eps = 1e-9
    if n == 1:
        if not (
            abs(mn - med) <= eps and abs(med - p95) <= eps and abs(p95 - mx) <= eps
        ):
            _fail(
                "CONTRADICTORY_TIMING",
                f"{where}: n=1 requires min==med==p95==max",
            )
        return mn, mn
    k95 = min(n - 1, int(0.95 * (n - 1)))
    if n % 2 == 1:
        m = (n - 1) // 2
        if k95 == m and abs(med - p95) > eps:
            _fail(
                "CONTRADICTORY_TIMING",
                f"{where}: n={n} requires med==p95 (k95==m=={m})",
            )
        lo = mn + max(0, m - 1) * mn + (med if 0 < m < n - 1 else 0.0)
        hi = mn + max(0, m - 1) * med + (med if 0 < m < n - 1 else 0.0)
        if k95 > m:
            lo += max(0, k95 - m - 1) * med
            hi += max(0, k95 - m - 1) * p95
            if k95 < n - 1:
                lo += p95 + max(0, n - 2 - k95) * p95 + mx
                hi += p95 + max(0, n - 2 - k95) * mx + mx
            else:
                lo += mx
                hi += mx
        else:
            lo += max(0, n - 2 - m) * p95 + mx
            hi += max(0, n - 2 - m) * mx + mx
        return lo / float(n), hi / float(n)
    if n == 2:
        if abs(p95 - mn) > eps or abs(med - 0.5 * (mn + mx)) > eps:
            _fail(
                "CONTRADICTORY_TIMING",
                f"{where}: n=2 requires p95==min and med==(min+max)/2",
            )
        avg = 0.5 * (mn + mx)
        return avg, avg
    if n == 4:
        x1 = 2.0 * med - p95
        if not (mn - eps <= x1 <= p95 + eps):
            _fail(
                "CONTRADICTORY_TIMING",
                f"{where}: n=4 infeasible order stats (x1={x1} outside [{mn}, {p95}])",
            )
        avg = (mn + x1 + p95 + mx) / 4.0
        return avg, avg
    m_lo = n // 2 - 1
    m_hi = n // 2
    lo = m_lo * mn + (k95 - m_lo) * med + max(0, n - 1 - k95) * p95 + mx
    hi = mn + (m_lo + 1) * med + (k95 - m_hi) * p95 + max(0, n - 1 - k95) * mx
    return lo / float(n), hi / float(n)


def _check_timing_ordering(
    t: Mapping[str, Any], where: str
) -> tuple[int, float, float, float, float, float]:
    n = _req_int(t, "n", where, lo=1)
    med = _req_float(t, "median_ms", where, lo=1e-6, hi=1e7)
    mean = _req_float(t, "mean_ms", where, lo=1e-6, hi=1e7)
    mn = _req_float(t, "min_ms", where, lo=1e-6, hi=1e7)
    p95 = _req_float(t, "p95_ms", where, lo=1e-6, hi=1e7)
    mx = _req_float(t, "max_ms", where, lo=1e-6, hi=1e7)
    if n == 2:
        if not (mn <= med + 1e-9 and med <= mx + 1e-9 and abs(p95 - mn) <= 1e-9):
            _fail(
                "CONTRADICTORY_TIMING",
                f"{where}: n=2 requires p95==min and min <= median <= max",
            )
    elif not (mn <= med + 1e-9 and med <= p95 + 1e-9 and p95 <= mx + 1e-9):
        _fail(
            "CONTRADICTORY_TIMING",
            f"{where}: requires min <= median <= p95 <= max",
        )
    lo_mean, hi_mean = _timing_mean_bounds(n, mn, med, p95, mx, where)
    if not (lo_mean - 1e-6 <= mean <= hi_mean + 1e-6):
        _fail(
            "CONTRADICTORY_TIMING",
            f"{where}: mean_ms={mean!r} outside exact quantile polytope "
            f"[{lo_mean!r}, {hi_mean!r}]",
        )
    return n, med, mean, mn, p95, mx


def _validate_pack_abba_suite(
    section: Mapping[str, Any],
    where: str,
    bytes_per_row_dram: int,
    required_min_wins: int,
    holds: list[str],
) -> dict[str, Any]:
    expected_keys = frozenset(str(s) for s in PACK_SEQ_LENS)
    _req_exact_keys(section, expected_keys, where)

    total_wins = 0
    total_blocks = 0
    min_ratio = math.inf
    max_ratio = 0.0
    min_ci_lo = math.inf
    max_gap_pct = 0.0
    pack_ok = True

    for s_val in PACK_SEQ_LENS:
        s_key = str(s_val)
        cwhere = f"{where}.{s_key}"
        cell = _req_dict(section, s_key, where)
        _req_exact_keys(cell, _PACK_CELL_FIELDS, cwhere)
        seq_len = _req_int(cell, "seq_len", cwhere, lo=1)
        h_kv = _req_int(cell, "H_kv", cwhere, lo=1)
        dram_bytes = _req_int(cell, "total_dram_bytes", cwhere, lo=1)
        abba_rounds = _req_int(cell, "abba_rounds", cwhere, lo=1)
        blocks_per_arm = _req_int(cell, "blocks_per_arm", cwhere, lo=1)
        cn_wins = _req_int(cell, "cn_block_wins", cwhere, lo=0)

        if seq_len != s_val:
            _fail("CONTRADICTORY_SEQ_LEN", f"{cwhere}: seq_len={seq_len} != {s_val}")
        if h_kv != LLAMA3_KV_HEADS:
            _fail(
                "CONTRADICTORY_GEOMETRY", f"{cwhere}: H_kv={h_kv} != {LLAMA3_KV_HEADS}"
            )
        exp_bytes = LLAMA3_KV_HEADS * s_val * bytes_per_row_dram
        if dram_bytes != exp_bytes:
            _fail(
                "CONTRADICTORY_BYTES",
                f"{cwhere}: total_dram_bytes={dram_bytes} != {exp_bytes}",
            )
        if blocks_per_arm != 2 * abba_rounds:
            _fail(
                "CONTRADICTORY_ABBA",
                f"{cwhere}: blocks_per_arm={blocks_per_arm} != 2*{abba_rounds}",
            )
        if cn_wins > blocks_per_arm:
            _fail(
                "CONTRADICTORY_ABBA",
                f"{cwhere}: cn_block_wins={cn_wins} > blocks_per_arm={blocks_per_arm}",
            )

        arms_med: dict[str, float] = {}
        arms_min: dict[str, float] = {}
        arms_max: dict[str, float] = {}
        arms_n: dict[str, int] = {}
        for arm_key in ("cn_pack", "uip_raw_pack"):
            awhere = f"{cwhere}.{arm_key}"
            arm = _req_dict(cell, arm_key, cwhere)
            _req_exact_keys(arm, _PACK_TIMING_FIELDS, awhere)
            n, med, _, mn, _, mx = _check_timing_ordering(arm, awhere)
            wall_med = _req_float(arm, "wall_ms_median", awhere, lo=1e-6, hi=1e7)
            gap_pct = _req_float(arm, "wall_vs_event_gap_pct", awhere, lo=0.0, hi=100.0)
            bw = _req_float(arm, "effective_bw_gb_s", awhere, lo=1e-6, hi=1e5)

            exp_gap = 100.0 * abs(wall_med - med) / med
            exp_bw = dram_bytes / (med * 1e6)
            _check_close(f"{awhere}.gap_pct", gap_pct, exp_gap, abs_tol=1e-4)
            _check_close(f"{awhere}.bw", bw, exp_bw, abs_tol=1e-4)
            max_gap_pct = max(max_gap_pct, gap_pct)
            arms_med[arm_key] = med
            arms_min[arm_key] = mn
            arms_max[arm_key] = mx
            arms_n[arm_key] = n

        sp = _req_dict(cell, "speedup_cn_over_uip_raw", cwhere)
        _req_exact_keys(sp, _BOOT_RATIO_FIELDS, f"{cwhere}.speedup_cn_over_uip_raw")
        ratio = _req_float(sp, "ratio_median", f"{cwhere}.speedup", lo=0.01, hi=100.0)
        ci_lo, ci_hi = _req_ci95(sp, "ci95", f"{cwhere}.speedup")
        n_a = _req_int(sp, "n_a", f"{cwhere}.speedup", lo=1)
        n_b = _req_int(sp, "n_b", f"{cwhere}.speedup", lo=1)
        if n_a != arms_n["uip_raw_pack"] or n_b != arms_n["cn_pack"]:
            _fail(
                "CONTRADICTORY_COUNTS",
                f"{cwhere}.speedup: n_a/n_b=({n_a},{n_b}) != "
                f"({arms_n['uip_raw_pack']},{arms_n['cn_pack']})",
            )
        sup_lo = arms_min["uip_raw_pack"] / arms_max["cn_pack"]
        sup_hi = arms_max["uip_raw_pack"] / arms_min["cn_pack"]
        if not (sup_lo - 1e-9 <= ci_lo and ci_hi <= sup_hi + 1e-9):
            _fail(
                "BAD_CI95",
                f"{cwhere}.speedup: ci95=[{ci_lo}, {ci_hi}] outside support "
                f"[{sup_lo}, {sup_hi}]",
            )
        if not (ci_lo - 1e-12 <= ratio <= ci_hi + 1e-12):
            _fail(
                "BAD_CI95",
                f"{cwhere}.speedup: ratio {ratio} outside [{ci_lo}, {ci_hi}]",
            )
        calc_ratio = arms_med["uip_raw_pack"] / arms_med["cn_pack"]
        # torch.median (lower median for even n) vs statistics.median differs by <= 0.001
        _check_close(
            f"{cwhere}.speedup.ratio_median",
            ratio,
            calc_ratio,
            abs_tol=1e-3,
            rel_tol=1e-3,
        )

        total_wins += cn_wins
        total_blocks += blocks_per_arm
        min_ratio = min(min_ratio, ratio)
        max_ratio = max(max_ratio, ratio)
        min_ci_lo = min(min_ci_lo, ci_lo)
        if ci_lo <= 1.0 or ratio <= 1.0:
            pack_ok = False

    if total_wins < required_min_wins or total_blocks != 30 or not pack_ok:
        holds.append("E50_SUITE1_PACK_ABBA_WINS_FAILED")

    return {
        "wins": total_wins,
        "total_blocks": total_blocks,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
        "min_ci95_lo": min_ci_lo,
        "max_wall_event_gap_pct": max_gap_pct,
    }


def _validate_suite1(
    s1: Mapping[str, Any], holds: list[str]
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    where = "$e50.suite1_kernels_and_paired_abba"
    _req_exact_keys(s1, _SUITE1_FIELDS, where)

    # 1A. E42 exact 36 B/kv byte-iso layout
    iso = _req_dict(s1, "e42_byte_iso_verified", where)
    _req_exact_keys(iso, _E42_ISO_FIELDS, f"{where}.e42_byte_iso_verified")
    bpkv = _req_int(
        iso, "e42_actual_bytes_per_kv", f"{where}.e42_byte_iso_verified", lo=1
    )
    extra_b = _req_int(iso, "extra_bytes_vs_e42", f"{where}.e42_byte_iso_verified")
    extra_bits = _req_int(iso, "extra_bits_vs_e42", f"{where}.e42_byte_iso_verified")
    _req_str(iso, "layout_breakdown", f"{where}.e42_byte_iso_verified")
    _req_str(iso, "note", f"{where}.e42_byte_iso_verified")
    byte_iso_ok = bpkv == BYTES_PER_KV_E42_ISO and extra_b == 0 and extra_bits == 0
    if not byte_iso_ok:
        holds.append("E50_E42_BYTE_ISO_FAILED")

    # 1B. Hardware lop3 1-bit unpack probe
    lop3_err = _req_float(s1, "lop3_1bit_unpack_probe_max_err", where, lo=0.0, hi=1e6)
    if lop3_err > 0.0:
        holds.append("E50_LOP3_PROBE_NONZERO_ERR")

    # 1C. 6 x 2 kernel-vs-FP32 exactness cases
    ex = _req_dict(s1, "exactness_cases", where)
    _req_exact_keys(ex, _EXACTNESS_CASE_KEYS, f"{where}.exactness_cases")
    ex_min_cos = 1.0
    ex_max_abs = 0.0
    ex_pass_cells = 0
    ex_total_cells = 0
    ex_ok = True
    for cname in sorted(_EXACTNESS_CASE_KEYS):
        cobj = _req_dict(ex, cname, f"{where}.exactness_cases")
        _req_exact_keys(
            cobj, frozenset({"uip_raw", "cn"}), f"{where}.exactness.{cname}"
        )
        for arm_name in ("uip_raw", "cn"):
            awhere = f"{where}.exactness.{cname}.{arm_name}"
            aobj = _req_dict(cobj, arm_name, f"{where}.exactness.{cname}")
            _req_exact_keys(aobj, _EXACTNESS_ARM_FIELDS, awhere)
            kw = _req_int(aobj, "k_word_mismatches", awhere, lo=0)
            vw = _req_int(aobj, "v_word_mismatches", awhere, lo=0)
            ks_err = _req_float(aobj, "k_scale_max_abs_err", awhere, lo=0.0)
            vs_err = _req_float(aobj, "v_scale_max_abs_err", awhere, lo=0.0)
            cos = _req_float(aobj, "cosine", awhere, lo=-1.0, hi=1.0001)
            max_abs = _req_float(aobj, "max_abs_err", awhere, lo=0.0)
            mean_abs = _req_float(aobj, "mean_abs_err", awhere, lo=0.0)
            mse = _req_float(aobj, "mse", awhere, lo=0.0)
            rel_l2 = _req_float(aobj, "rel_l2_err", awhere, lo=0.0)
            finite = _req_bool(aobj, "all_finite", awhere)
            if mean_abs > max_abs + 1e-12:
                _fail(
                    "CONTRADICTORY_EXACTNESS", f"{awhere}: mean_abs_err > max_abs_err"
                )
            if mse > max_abs * max_abs + 1e-12:
                _fail("CONTRADICTORY_EXACTNESS", f"{awhere}: mse > max_abs_err^2")

            ex_total_cells += 1
            ex_min_cos = min(ex_min_cos, cos)
            ex_max_abs = max(ex_max_abs, max_abs)
            cell_ok = (
                finite
                and cos >= 0.99999
                and kw == 0
                and vw <= 1
                and ks_err <= 0.001
                and vs_err <= 0.001
                and max_abs <= 1e-3
                and rel_l2 <= 0.01
            )
            if cell_ok:
                ex_pass_cells += 1
            else:
                ex_ok = False
    if not ex_ok:
        holds.append("E50_SUITE1_EXACTNESS_FAILED")

    # 1D. Adversarial 1-sparse post-FWHT blowup vs s_cn stability
    bl = _req_dict(s1, "uip_raw_blowup_vs_cn_stability", where)
    bwhere = f"{where}.uip_raw_blowup_vs_cn_stability"
    _req_exact_keys(bl, _BLOWUP_FIELDS, bwhere)
    true_n = _req_float(bl, "adversarial_1sparse_post_fwht_true_norm", bwhere, lo=1e-3)
    uip_s = _req_float(bl, "uip_raw_fp16_scale", bwhere, lo=0.0)
    uip_rn = _req_float(bl, "uip_raw_reconstructed_norm", bwhere, lo=0.0)
    uip_infl = _req_float(bl, "uip_raw_norm_inflation_ratio", bwhere, lo=0.0)
    cn_s = _req_float(bl, "cn_g90_fp16_scale", bwhere, lo=0.0)
    cn_rn = _req_float(bl, "cn_g90_reconstructed_norm", bwhere, lo=0.0)
    cn_rat = _req_float(bl, "cn_g90_norm_ratio_exact", bwhere, lo=0.0)
    red_fac = _req_float(bl, "blowup_reduction_factor", bwhere, lo=0.0)
    nz_uip = _req_float(bl, "nearzero_uip_raw_scale", bwhere, lo=0.0, hi=1.0)
    nz_cn = _req_float(bl, "nearzero_cn_g90_scale", bwhere, lo=0.0, hi=1.0)

    exp_uip_rn = uip_s * SQRT_HEAD_DIM
    exp_cn_rn = cn_s * SQRT_HEAD_DIM
    _check_close(f"{bwhere}.uip_rn", uip_rn, exp_uip_rn, abs_tol=1e-4)
    _check_close(f"{bwhere}.uip_infl", uip_infl, exp_uip_rn / true_n, abs_tol=1e-4)
    _check_close(f"{bwhere}.cn_rn", cn_rn, exp_cn_rn, abs_tol=1e-4)
    _check_close(f"{bwhere}.cn_rat", cn_rat, exp_cn_rn / true_n, abs_tol=1e-4)
    if exp_cn_rn <= 0.0 or cn_rat <= 0.0:
        _fail("CONTRADICTORY_MATH", f"{bwhere}: cn_g90_norm_ratio_exact <= 0")
    _check_close(f"{bwhere}.red_fac", red_fac, exp_uip_rn / exp_cn_rn, abs_tol=1e-4)

    exp_cn_ratio = 0.90 * SQRT_PI_OVER_2
    if (
        uip_infl <= 10.0
        or abs(cn_rat - exp_cn_ratio) > 0.02
        or red_fac < 9.5
        or nz_uip <= 0.0
        or nz_cn <= 0.0
    ):
        holds.append("E50_SUITE1_BLOWUP_STABILITY_FAILED")

    # 1E. Negative controls
    nc = _req_dict(s1, "negative_controls", where)
    nwhere = f"{where}.negative_controls"
    _req_exact_keys(nc, _NEG_CTRL_FIELDS, nwhere)
    nc_seed = _req_float(nc, "wrong_rademacher_seed_cos", nwhere, lo=-1.0, hi=1.0)
    nc_zero = _req_float(nc, "zero_k_scales_cos", nwhere, lo=-1.0, hi=1.0)
    nc_flip = _req_float(nc, "flipped_k_bits_cos", nwhere, lo=-1.0, hi=1.0)
    nc_flag = _req_bool(nc, "all_negative_controls_degraded", nwhere)
    nc_expected = nc_seed < 0.6 and nc_zero < 0.6 and nc_flip < 0.2
    if nc_flag != nc_expected:
        _fail(
            "CONTRADICTORY_NEG_CTRL",
            f"{nwhere}: all_negative_controls_degraded={nc_flag} vs "
            f"cosines=({nc_seed},{nc_zero},{nc_flip})",
        )
    if not nc_flag:
        holds.append("E50_SUITE1_NEGATIVE_CONTROLS_FAILED")

    # 1F. Paired ABBA pack (K+V 36 B/kv & K-only 18 B/k)
    kv_pack = _validate_pack_abba_suite(
        _req_dict(s1, "paired_abba_pack_kv_36b", where),
        f"{where}.paired_abba_pack_kv_36b",
        512 + BYTES_PER_KV_E42_ISO,
        29,
        holds,
    )
    k_pack = _validate_pack_abba_suite(
        _req_dict(s1, "paired_abba_pack_k_only_18b", where),
        f"{where}.paired_abba_pack_k_only_18b",
        256 + BYTES_PER_K_ONLY,
        30,
        holds,
    )

    # 1G. Paired ABBA decode (36 B/kv)
    dec = _req_dict(s1, "paired_abba_decode_36b", where)
    dwhere = f"{where}.paired_abba_decode_36b"
    _req_exact_keys(dec, frozenset(str(s) for s in DECODE_SEQ_LENS), dwhere)
    decode_zero_overhead_count = 0
    decode_total_cells = 0
    decode_ok = True
    min_mma_vs_popc_m1 = math.inf
    min_mma_vs_popc_m16 = math.inf
    min_decode_ratio = math.inf
    max_decode_ratio = 0.0
    proj_1m: dict[str, dict[str, float]] = {}

    for s_val in DECODE_SEQ_LENS:
        s_key = str(s_val)
        s_obj = _req_dict(dec, s_key, dwhere)
        _req_exact_keys(s_obj, frozenset(DECODE_BATCHES), f"{dwhere}.{s_key}")
        for bname in DECODE_BATCHES:
            cwhere = f"{dwhere}.{s_key}.{bname}"
            cell = _req_dict(s_obj, bname, f"{dwhere}.{s_key}")
            _req_exact_keys(cell, _DECODE_CELL_FIELDS, cwhere)
            seq_len = _req_int(cell, "seq_len", cwhere, lo=1)
            m_val = _req_int(cell, "M", cwhere, lo=1)
            kv_b = _req_int(cell, "kv_bytes_1layer", cwhere, lo=1)
            _req_int(cell, "mma_splits", cwhere, lo=1, hi=256)
            if seq_len != s_val or m_val != int(bname[1:]):
                _fail("CONTRADICTORY_DECODE_KEY", f"{cwhere}: seq_len/M mismatch")
            exp_kv_b = LLAMA3_KV_HEADS * s_val * BYTES_PER_KV_E42_ISO
            if kv_b != exp_kv_b:
                _fail(
                    "CONTRADICTORY_BYTES",
                    f"{cwhere}: kv_bytes_1layer={kv_b} != {exp_kv_b}",
                )

            cn_m = _req_dict(cell, "s_cn_mma", cwhere)
            _req_exact_keys(cn_m, _DECODE_SCN_FIELDS, f"{cwhere}.s_cn_mma")
            cn_n, cn_med, _, cn_min, _, cn_max = _check_timing_ordering(
                cn_m, f"{cwhere}.s_cn_mma"
            )
            _req_float(cn_m, "wall_ms_median", f"{cwhere}.s_cn_mma", lo=1e-6, hi=1e7)
            cn_bw = _req_float(cn_m, "effective_bw_gb_s", f"{cwhere}.s_cn_mma", lo=1e-6)
            cn_pct = _req_float(
                cn_m, "pct_t4_320gbs_peak", f"{cwhere}.s_cn_mma", lo=0.0, hi=100.0
            )
            cn_pms = _req_float(
                cn_m, "projected_32l_1layer_x32_ms", f"{cwhere}.s_cn_mma", lo=1e-6
            )
            cn_ptok = _req_float(
                cn_m, "projected_32l_1layer_x32_tok_s", f"{cwhere}.s_cn_mma", lo=1e-6
            )
            exp_cn_bw = kv_b / (cn_med * 1e6)
            _check_close(f"{cwhere}.s_cn_mma.bw", cn_bw, exp_cn_bw, abs_tol=1e-4)
            _check_close(
                f"{cwhere}.s_cn_mma.pct",
                cn_pct,
                100.0 * exp_cn_bw / T4_PEAK_GB_S,
                abs_tol=1e-4,
            )
            _check_close(
                f"{cwhere}.s_cn_mma.proj_ms",
                cn_pms,
                LLAMA3_LAYERS * cn_med,
                abs_tol=1e-4,
            )
            _check_close(
                f"{cwhere}.s_cn_mma.proj_tok",
                cn_ptok,
                m_val * 1000.0 / (LLAMA3_LAYERS * cn_med),
                abs_tol=1e-4,
            )

            uip_m = _req_dict(cell, "uip_raw_mma", cwhere)
            _req_exact_keys(uip_m, _DECODE_UIP_FIELDS, f"{cwhere}.uip_raw_mma")
            uip_n, uip_med, _, uip_min, _, uip_max = _check_timing_ordering(
                uip_m, f"{cwhere}.uip_raw_mma"
            )
            _req_float(
                uip_m, "wall_ms_median", f"{cwhere}.uip_raw_mma", lo=1e-6, hi=1e7
            )
            uip_bw = _req_float(
                uip_m, "effective_bw_gb_s", f"{cwhere}.uip_raw_mma", lo=1e-6
            )
            uip_ptok = _req_float(
                uip_m,
                "projected_32l_1layer_x32_tok_s",
                f"{cwhere}.uip_raw_mma",
                lo=1e-6,
            )
            _check_close(
                f"{cwhere}.uip_raw_mma.bw",
                uip_bw,
                kv_b / (uip_med * 1e6),
                abs_tol=1e-4,
            )
            _check_close(
                f"{cwhere}.uip_raw_mma.proj_tok",
                uip_ptok,
                m_val * 1000.0 / (LLAMA3_LAYERS * uip_med),
                abs_tol=1e-4,
            )

            rat = _req_dict(cell, "s_cn_vs_uip_raw_ratio", cwhere)
            _req_exact_keys(rat, _BOOT_RATIO_FIELDS, f"{cwhere}.ratio")
            r_med = _req_float(
                rat, "ratio_median", f"{cwhere}.ratio", lo=0.01, hi=100.0
            )
            ci_lo, ci_hi = _req_ci95(rat, "ci95", f"{cwhere}.ratio")
            n_a = _req_int(rat, "n_a", f"{cwhere}.ratio", lo=1)
            n_b = _req_int(rat, "n_b", f"{cwhere}.ratio", lo=1)
            if n_a != uip_n or n_b != cn_n:
                _fail("CONTRADICTORY_COUNTS", f"{cwhere}.ratio: n_a/n_b mismatch")
            sup_lo = uip_min / cn_max
            sup_hi = uip_max / cn_min
            if not (sup_lo - 1e-9 <= ci_lo and ci_hi <= sup_hi + 1e-9):
                _fail(
                    "BAD_CI95",
                    f"{cwhere}.ratio: ci95=[{ci_lo}, {ci_hi}] outside support "
                    f"[{sup_lo}, {sup_hi}]",
                )
            if not (ci_lo - 1e-12 <= r_med <= ci_hi + 1e-12):
                _fail("BAD_CI95", f"{cwhere}.ratio: {r_med} outside [{ci_lo}, {ci_hi}]")
            _check_close(
                f"{cwhere}.ratio_median",
                r_med,
                uip_med / cn_med,
                abs_tol=1e-3,
                rel_tol=1e-3,
            )
            min_decode_ratio = min(min_decode_ratio, r_med)
            max_decode_ratio = max(max_decode_ratio, r_med)

            zoh = _req_bool(cell, "zero_decode_overhead_verified", cwhere)
            if zoh != (abs(r_med - 1.0) < 0.03):
                _fail(
                    "CONTRADICTORY_ZERO_OVERHEAD",
                    f"{cwhere}: zero_decode_overhead_verified={zoh} vs ratio={r_med}",
                )

            popc = _req_dict(cell, "s_cn_popc_q1_secondary", cwhere)
            _req_exact_keys(popc, _DECODE_POPC_FIELDS, f"{cwhere}.popc")
            _, popc_med, _, _, _, _ = _check_timing_ordering(popc, f"{cwhere}.popc")
            _req_float(popc, "wall_ms", f"{cwhere}.popc", lo=1e-6, hi=1e7)
            popc_bw = _req_float(popc, "effective_bw_gb_s", f"{cwhere}.popc", lo=1e-6)
            popc_ptok = _req_float(
                popc, "projected_32l_1layer_x32_tok_s", f"{cwhere}.popc", lo=1e-6
            )
            popc_sp = _req_float(
                popc, "mma_speedup_over_popc_q1", f"{cwhere}.popc", lo=0.01
            )
            _check_close(
                f"{cwhere}.popc.bw", popc_bw, kv_b / (popc_med * 1e6), abs_tol=1e-4
            )
            _check_close(
                f"{cwhere}.popc.proj_tok",
                popc_ptok,
                m_val * 1000.0 / (LLAMA3_LAYERS * popc_med),
                abs_tol=1e-4,
            )
            _check_close(
                f"{cwhere}.popc.speedup", popc_sp, popc_med / cn_med, abs_tol=1e-4
            )

            decode_total_cells += 1
            if zoh:
                decode_zero_overhead_count += 1
            else:
                decode_ok = False
            if popc_sp <= 1.0:
                decode_ok = False
            if bname == "M1":
                min_mma_vs_popc_m1 = min(min_mma_vs_popc_m1, popc_sp)
            else:
                min_mma_vs_popc_m16 = min(min_mma_vs_popc_m16, popc_sp)
            if s_val == SEQ_LEN_1M:
                proj_1m[bname] = {
                    "cn_med_ms": cn_med,
                    "projected_32l_1layer_x32_ms": LLAMA3_LAYERS * cn_med,
                    "projected_32l_1layer_x32_tok_s": m_val
                    * 1000.0
                    / (LLAMA3_LAYERS * cn_med),
                }

    if not decode_ok:
        holds.append("E50_SUITE1_DECODE_ZERO_OVERHEAD_FAILED")

    _validate_telemetry_snapshot(
        _req_dict(s1, "telemetry_end", where),
        f"{where}.telemetry_end",
        holds,
        expect_native=True,
    )

    return (
        {
            "e42_actual_bytes_per_kv": bpkv,
            "e42_byte_iso_ok": byte_iso_ok,
            "lop3_1bit_unpack_probe_max_err": lop3_err,
            "suite1_exactness_pass_cells": ex_pass_cells,
            "suite1_exactness_total_cells": ex_total_cells,
            "suite1_exactness_min_cosine": ex_min_cos,
            "suite1_exactness_max_abs_err": ex_max_abs,
            "suite1_uip_raw_blowup_ratio": uip_infl,
            "suite1_cn_g90_norm_ratio": cn_rat,
            "suite1_blowup_reduction_factor": red_fac,
            "suite1_neg_controls_degraded": nc_flag,
            "suite1_pack_kv_wins": kv_pack["wins"],
            "suite1_pack_kv_total_blocks": kv_pack["total_blocks"],
            "suite1_pack_kv_min_ratio": kv_pack["min_ratio"],
            "suite1_pack_kv_max_ratio": kv_pack["max_ratio"],
            "suite1_pack_k_only_wins": k_pack["wins"],
            "suite1_pack_k_only_total_blocks": k_pack["total_blocks"],
            "suite1_pack_k_only_min_ratio": k_pack["min_ratio"],
            "suite1_pack_k_only_max_ratio": k_pack["max_ratio"],
            "suite1_decode_zero_overhead_cells": decode_zero_overhead_count,
            "suite1_decode_total_cells": decode_total_cells,
            "suite1_decode_min_speedup_ratio": min_decode_ratio,
            "suite1_decode_max_speedup_ratio": max_decode_ratio,
            "suite1_mma_vs_popc_m1_min_x": min_mma_vs_popc_m1,
            "suite1_mma_vs_popc_m16_min_x": min_mma_vs_popc_m16,
        },
        proj_1m,
    )


# ---------------------------------------------------------------- Suite 2
def _validate_suite2(
    s2: Mapping[str, Any],
    proj_1m: Mapping[str, Mapping[str, float]],
    holds: list[str],
) -> dict[str, Any]:
    where = "$e50.suite2_live_32l_1m_residency"
    _req_exact_keys(s2, _SUITE2_FIELDS, where)

    res_label = _req_str(s2, "residency_label", where)
    fits_t4 = _req_bool(s2, "fits_live_16gb_t4", where)
    zero_swap = _req_bool(s2, "zero_host_swap_verified", where)

    geom = _req_dict(s2, "llama3_8b_geometry", where)
    gwhere = f"{where}.llama3_8b_geometry"
    _req_exact_keys(geom, _LLAMA_GEOM_FIELDS, gwhere)
    layers = _req_int(geom, "layers", gwhere, lo=1)
    q_heads = _req_int(geom, "q_heads", gwhere, lo=1)
    kv_heads = _req_int(geom, "kv_heads", gwhere, lo=1)
    gqa_group = _req_int(geom, "gqa_group", gwhere, lo=1)
    head_dim = _req_int(geom, "head_dim", gwhere, lo=1)
    seq_1m = _req_int(geom, "seq_len_1m", gwhere, lo=1)
    bpkv = _req_int(geom, "bytes_per_kv", gwhere, lo=1)
    if (
        layers != LLAMA3_LAYERS
        or q_heads != LLAMA3_Q_HEADS
        or kv_heads != LLAMA3_KV_HEADS
        or gqa_group != LLAMA3_GQA_GROUP
        or q_heads != kv_heads * gqa_group
        or head_dim != HEAD_DIM
        or seq_1m != SEQ_LEN_1M
        or bpkv != BYTES_PER_KV_E42_ISO
    ):
        _fail("CONTRADICTORY_GEOMETRY", f"{gwhere}: unexpected Llama-3-8B 1M geometry")

    stages = _req_dict(s2, "memory_stages", where)
    swhere = f"{where}.memory_stages"
    _req_exact_keys(stages, _MEM_STAGES_FIELDS, swhere)
    base_nvml = _validate_telemetry_snapshot(
        _req_dict(stages, "baseline_nvml_cuda", swhere),
        f"{swhere}.baseline_nvml_cuda",
        holds,
        expect_native=True,
    )
    _validate_nvidia_smi(
        _req_dict(stages, "baseline_nvidia_smi", swhere),
        f"{swhere}.baseline_nvidia_smi",
        holds,
    )
    post_nvml = _validate_telemetry_snapshot(
        _req_dict(stages, "post_alloc_nvml_cuda", swhere),
        f"{swhere}.post_alloc_nvml_cuda",
        holds,
        expect_native=True,
    )
    _validate_nvidia_smi(
        _req_dict(stages, "post_alloc_nvidia_smi", swhere),
        f"{swhere}.post_alloc_nvidia_smi",
        holds,
    )
    peak_smi = _validate_nvidia_smi(
        _req_dict(stages, "peak_nvidia_smi", swhere),
        f"{swhere}.peak_nvidia_smi",
        holds,
    )
    free_nvml = _validate_telemetry_snapshot(
        _req_dict(stages, "post_free_nvml_cuda", swhere),
        f"{swhere}.post_free_nvml_cuda",
        holds,
        expect_native=True,
    )

    va = _req_dict(s2, "vram_accounting", where)
    vwhere = f"{where}.vram_accounting"
    _req_exact_keys(va, _VRAM_ACCT_FIELDS, vwhere)
    kv_bytes = _req_int(va, "kv_cold_1m_32l_bytes", vwhere, lo=1)
    kv_mib = _req_float(va, "kv_cold_1m_32l_mib", vwhere, lo=1.0)
    kv_gib = _req_float(va, "kv_cold_1m_32l_gib", vwhere, lo=0.1)
    w4_bytes = _req_int(va, "w4_32l_linear_plus_norm_bytes", vwhere, lo=1)
    w4_mib = _req_float(va, "w4_32l_linear_plus_norm_mib", vwhere, lo=1.0)
    hot_bytes = _req_int(va, "hot_4k_fp16_32l_bytes", vwhere, lo=1)
    hot_mib = _req_float(va, "hot_4k_fp16_32l_mib", vwhere, lo=1.0)
    tot_bytes = _req_int(va, "total_resident_tensors_bytes", vwhere, lo=1)
    tot_mib = _req_float(va, "total_resident_tensors_mib", vwhere, lo=1.0)
    _req_float(va, "in_place_gpu_fill_ms", vwhere, lo=0.01, hi=1e6)

    exp_kv_bytes = LLAMA3_LAYERS * LLAMA3_KV_HEADS * SEQ_LEN_1M * BYTES_PER_KV_E42_ISO
    exp_hot_bytes = LLAMA3_LAYERS * LLAMA3_KV_HEADS * HOT_WINDOW_4K * HEAD_DIM * 2 * 2
    if kv_bytes != exp_kv_bytes:
        _fail(
            "CONTRADICTORY_BYTES",
            f"{vwhere}.kv_cold_1m_32l_bytes={kv_bytes} != {exp_kv_bytes}",
        )
    if hot_bytes != exp_hot_bytes:
        _fail(
            "CONTRADICTORY_BYTES",
            f"{vwhere}.hot_4k_fp16_32l_bytes={hot_bytes} != {exp_hot_bytes}",
        )
    if tot_bytes != kv_bytes + w4_bytes + hot_bytes:
        _fail(
            "CONTRADICTORY_BYTES", f"{vwhere}.total_resident_tensors_bytes sum mismatch"
        )
    _check_close(f"{vwhere}.kv_mib", kv_mib, kv_bytes / float(1 << 20), abs_tol=0.02)
    _check_close(f"{vwhere}.kv_gib", kv_gib, kv_bytes / float(1 << 30), abs_tol=1e-4)
    _check_close(f"{vwhere}.w4_mib", w4_mib, w4_bytes / float(1 << 20), abs_tol=0.02)
    _check_close(f"{vwhere}.hot_mib", hot_mib, hot_bytes / float(1 << 20), abs_tol=0.02)
    _check_close(f"{vwhere}.tot_mib", tot_mib, tot_bytes / float(1 << 20), abs_tol=0.02)

    excl = _req_dict(va, "excluded_fp16_embeddings_disclosure", vwhere)
    ewhere = f"{vwhere}.excluded_fp16_embeddings_disclosure"
    _req_exact_keys(excl, _EXCL_EMB_FIELDS, ewhere)
    excl_emb = _req_float(excl, "excluded_embed_tokens_fp16_mib", ewhere, lo=0.0)
    excl_lm = _req_float(excl, "excluded_lm_head_fp16_mib", ewhere, lo=0.0)
    excl_comb = _req_float(excl, "excluded_combined_untied_fp16_mib", ewhere, lo=0.0)
    proj_fp16 = _req_float(excl, "projected_with_fp16_embeddings_mib", ewhere, lo=0.0)
    would_exc = _req_bool(excl, "would_exceed_t4_15360_mib", ewhere)
    _req_str(excl, "honest_note", ewhere)
    _check_close(f"{ewhere}.combined", excl_comb, excl_emb + excl_lm, abs_tol=0.05)
    _check_close(
        f"{ewhere}.proj_fp16",
        proj_fp16,
        float(post_nvml["nvml_vram_used_mib"]) + excl_comb,
        abs_tol=0.15,
    )
    if would_exc != (proj_fp16 > float(post_nvml["nvml_vram_total_mib"])):
        _fail(
            "CONTRADICTORY_DISCLOSURE",
            f"{ewhere}: would_exceed_t4_15360_mib={would_exc} vs projected={proj_fp16}",
        )
    if (
        res_label != "live_32l_synthetic_residency"
        or not math.isclose(excl_emb, FP16_UNTIED_EMB_MIB, abs_tol=0.5, rel_tol=0.0)
        or not math.isclose(excl_lm, FP16_UNTIED_LM_HEAD_MIB, abs_tol=0.5, rel_tol=0.0)
        or not math.isclose(
            excl_comb, FP16_UNTIED_COMBINED_MIB, abs_tol=0.5, rel_tol=0.0
        )
        or not would_exc
    ):
        holds.append("E50_SUITE2_EXCLUDED_EMBEDDINGS_NOT_DISCLOSED")

    # Live 32L decode runs (M1 & M16)
    live = _req_dict(s2, "live_32l_decode", where)
    lwhere = f"{where}.live_32l_decode"
    _req_exact_keys(live, frozenset(DECODE_BATCHES), lwhere)
    live_out: dict[str, dict[str, Any]] = {}
    peak_nvml_used = float(post_nvml["nvml_vram_used_mib"])
    min_nvml_free = float(post_nvml["nvml_vram_free_mib"])
    peak_cuda_used = float(post_nvml["cuda_mem_get_info_used_mib"])

    for bname in DECODE_BATCHES:
        bwhere = f"{lwhere}.{bname}"
        row = _req_dict(live, bname, lwhere)
        _req_exact_keys(row, _LIVE_32L_FIELDS, bwhere)
        mlabel = _req_str(row, "mode_label", bwhere)
        if mlabel != res_label:
            _fail(
                "CONTRADICTORY_LABEL",
                f"{bwhere}.mode_label={mlabel!r} != {res_label!r}",
            )
        m_val = _req_int(row, "M", bwhere, lo=1)
        if m_val != int(bname[1:]):
            _fail("CONTRADICTORY_BATCH", f"{bwhere}.M={m_val} != {bname}")
        n_layers_phys = _req_int(row, "num_layers_physical", bwhere, lo=1)
        seq_len = _req_int(row, "seq_len", bwhere, lo=1)
        if n_layers_phys != LLAMA3_LAYERS or seq_len != SEQ_LEN_1M:
            _fail(
                "CONTRADICTORY_GEOMETRY", f"{bwhere}: physical layers/seq_len mismatch"
            )
        _req_int(row, "mma_splits", bwhere, lo=1, hi=256)
        _, med_ms, _, _, _, _ = _check_timing_ordering(row, bwhere)
        wall_ms = _req_float(row, "wall_ms_32l_live", bwhere, lo=1e-6, hi=1e7)
        per_l_ms = _req_float(row, "per_layer_ms_live", bwhere, lo=1e-6, hi=1e7)
        live_tok = _req_float(
            row, "live_32l_synthetic_residency_tok_s", bwhere, lo=1e-6
        )
        live_wtok = _req_float(
            row, "live_32l_synthetic_residency_wall_tok_s", bwhere, lo=1e-6
        )
        proj_ms = _req_float(row, "projected_32l_1layer_x32_ms", bwhere, lo=1e-6)
        proj_tok = _req_float(row, "projected_32l_1layer_x32_tok_s", bwhere, lo=1e-6)
        lvp = _req_float(row, "live_vs_projected_ratio", bwhere, lo=1e-6)
        bytes_gb = _req_float(row, "bytes_read_32l_gb", bwhere, lo=1e-6)
        dram_gbs = _req_float(row, "achieved_dram_gb_s", bwhere, lo=1e-6)
        pct_peak = _req_float(row, "pct_t4_320gbs_peak", bwhere, lo=0.0, hi=100.0)
        finite = _req_bool(row, "output_finite", bwhere)
        sha_pref = _req_str(row, "last_layer_out_sha256_prefix", bwhere)
        if _HEX16_RE.fullmatch(sha_pref) is None:
            _fail("BAD_DIGEST", f"{bwhere}.last_layer_out_sha256_prefix invalid hex16")

        exp_proj_ms = proj_1m[bname]["projected_32l_1layer_x32_ms"]
        exp_proj_tok = proj_1m[bname]["projected_32l_1layer_x32_tok_s"]
        _check_close(
            f"{bwhere}.per_layer_ms", per_l_ms, med_ms / LLAMA3_LAYERS, abs_tol=1e-4
        )
        _check_close(
            f"{bwhere}.live_tok", live_tok, m_val * 1000.0 / med_ms, abs_tol=1e-4
        )
        _check_close(
            f"{bwhere}.live_wtok", live_wtok, m_val * 1000.0 / wall_ms, abs_tol=1e-4
        )
        _check_close(f"{bwhere}.proj_ms_vs_suite1", proj_ms, exp_proj_ms, abs_tol=1e-4)
        _check_close(
            f"{bwhere}.proj_tok_vs_suite1", proj_tok, exp_proj_tok, abs_tol=1e-4
        )
        # Re-derive live_vs_projected_ratio directly from proj_ms / med_ms (zero chained drift)
        _check_close(f"{bwhere}.lvp", lvp, exp_proj_ms / med_ms, abs_tol=1e-6)
        _check_close(f"{bwhere}.bytes_gb", bytes_gb, kv_bytes / 1e9, abs_tol=1e-3)
        _check_close(
            f"{bwhere}.dram_gbs", dram_gbs, kv_bytes / (med_ms * 1e6), abs_tol=1e-3
        )
        _check_close(
            f"{bwhere}.pct_peak",
            pct_peak,
            100.0 * (kv_bytes / (med_ms * 1e6)) / T4_PEAK_GB_S,
            abs_tol=1e-3,
        )

        t_peak = _validate_telemetry_snapshot(
            _req_dict(row, "telemetry_peak", bwhere),
            f"{bwhere}.telemetry_peak",
            holds,
            expect_native=True,
        )
        peak_nvml_used = max(peak_nvml_used, float(t_peak["nvml_vram_used_mib"]))
        min_nvml_free = min(min_nvml_free, float(t_peak["nvml_vram_free_mib"]))
        peak_cuda_used = max(
            peak_cuda_used, float(t_peak["cuda_mem_get_info_used_mib"])
        )

        if not finite:
            holds.append("E50_SUITE2_LIVE_DECODE_NONFINITE")

        live_out[bname] = {
            "median_ms": med_ms,
            "live_tok_s": live_tok,
            "projected_tok_s": proj_tok,
            "live_vs_projected_ratio": lvp,
            "achieved_dram_gb_s": dram_gbs,
            "output_finite": finite,
        }

    if (
        not fits_t4
        or not zero_swap
        or peak_nvml_used >= T4_MEMORY_TOTAL_MIB
        or peak_cuda_used >= float(post_nvml["cuda_mem_get_info_total_mib"])
    ):
        holds.append("E50_SUITE2_RESIDENCY_NOT_FITTING")

    vram_leak_mib = float(free_nvml["nvml_vram_used_mib"]) - float(
        base_nvml["nvml_vram_used_mib"]
    )
    if vram_leak_mib > 32.0:
        holds.append("E50_SUITE2_VRAM_LEAK")

    return {
        "suite2_residency_label": res_label,
        "suite2_fits_live_16gb_t4": fits_t4,
        "suite2_zero_host_swap_verified": zero_swap,
        "suite2_kv_cold_1m_32l_gib": kv_gib,
        "suite2_post_alloc_nvml_used_mib": float(post_nvml["nvml_vram_used_mib"]),
        "suite2_post_alloc_nvml_free_mib": float(post_nvml["nvml_vram_free_mib"]),
        "suite2_post_alloc_power_draw_w": float(post_nvml["power_draw_w"]),
        "suite2_peak_nvml_used_mib": peak_nvml_used,
        "suite2_peak_nvml_free_mib": min_nvml_free,
        "suite2_peak_cuda_used_mib": peak_cuda_used,
        "suite2_peak_nvidia_smi_used_mib": float(peak_smi["memory_used_mib"]),
        "suite2_vram_leak_mib": vram_leak_mib,
        "suite2_excluded_fp16_embeddings_mib": excl_comb,
        "suite2_projected_with_fp16_embeddings_mib": proj_fp16,
        "suite2_m1_live_ms": float(live_out["M1"]["median_ms"]),
        "suite2_m1_live_tok_s": float(live_out["M1"]["live_tok_s"]),
        "suite2_m1_projected_tok_s": float(live_out["M1"]["projected_tok_s"]),
        "suite2_m1_live_vs_projected": float(live_out["M1"]["live_vs_projected_ratio"]),
        "suite2_m16_live_ms": float(live_out["M16"]["median_ms"]),
        "suite2_m16_live_tok_s": float(live_out["M16"]["live_tok_s"]),
        "suite2_m16_projected_tok_s": float(live_out["M16"]["projected_tok_s"]),
        "suite2_m16_live_vs_projected": float(
            live_out["M16"]["live_vs_projected_ratio"]
        ),
    }


# ---------------------------------------------------------------- Suite 3
def _validate_suite3a(
    s3a: Mapping[str, Any],
    where: str,
    expected_layers: int,
    holds: list[str],
) -> tuple[float, float, dict[str, Any]]:
    _req_exact_keys(s3a, _SUITE3A_FIELDS, where)
    n_layers = _req_int(s3a, "num_layers_audited", where, lo=1)
    seq_len = _req_int(s3a, "seq_len", where, lo=1)
    tail_q = _req_int(s3a, "tail_queries_per_layer", where, lo=1)
    if n_layers != expected_layers:
        _fail(
            "CONTRADICTORY_LAYERS",
            f"{where}: num_layers_audited={n_layers} != {expected_layers}",
        )
    if seq_len != 4096 or tail_q != 32:
        _fail(
            "CONTRADICTORY_SUITE3A",
            f"{where}: unexpected seq_len/tail_q ({seq_len}, {tail_q})",
        )

    nspan = _req_list(s3a, "needle_span", where)
    if len(nspan) != 2 or any(
        isinstance(x, bool) or not isinstance(x, int) for x in nspan
    ):
        _fail("BAD_NEEDLE_SPAN", f"{where}.needle_span: expected [int, int]")
    if not (0 <= int(nspan[0]) < int(nspan[1]) <= seq_len):
        _fail("BAD_NEEDLE_SPAN", f"{where}.needle_span: out of bounds {nspan}")
    _req_int(s3a, "needle_active_heads_across_layers", where, lo=1)

    cap_cos = _req_float(s3a, "capture_verify_cos_min", where, lo=-1.0, hi=1.0001)
    if cap_cos < 0.99999:
        holds.append("E50_SUITE3A_CAPTURE_OR_PARITY_FAILED")

    min_parity_cos = 1.0
    reg_summary: dict[str, Any] = {}
    for reg_key in ("s0r0_pure_compiled_kernel", "s4r64_hybrid_compiled_kernel"):
        rwhere = f"{where}.{reg_key}"
        reg = _req_dict(s3a, reg_key, where)
        _req_exact_keys(reg, frozenset(_SUITE3A_ARMS), rwhere)
        parsed: dict[str, dict[str, float]] = {}
        for arm in _SUITE3A_ARMS:
            awhere = f"{rwhere}.{arm}"
            aobj = _req_dict(reg, arm, rwhere)
            _req_exact_keys(aobj, _SUITE3A_ARM_FIELDS, awhere)
            p_mean = _req_float(
                aobj, "cuda_vs_py_parity_cos_mean", awhere, lo=-1.0, hi=1.0001
            )
            p_min = _req_float(
                aobj, "cuda_vs_py_parity_cos_min", awhere, lo=-1.0, hi=1.0001
            )
            p_max = _req_float(aobj, "cuda_vs_py_parity_max_abs_err", awhere, lo=0.0)
            kl = _req_float(aobj, "softmax_kl_mean", awhere, lo=0.0)
            top1 = _req_float(aobj, "top1_attn_recovery_mean", awhere, lo=0.0, hi=1.0)
            acos = _req_float(
                aobj, "attn_out_cos_vs_fp32_mean", awhere, lo=-1.0, hi=1.0001
            )
            needle = _req_float(
                aobj, "needle_cold_argmax_recovery_mean", awhere, lo=0.0, hi=1.0
            )
            if p_min > p_mean + 1e-9:
                _fail(
                    "CONTRADICTORY_PARITY",
                    f"{awhere}: parity_cos_min > parity_cos_mean",
                )
            p_mean_ub = (p_min + (n_layers - 1) * 1.0001) / float(n_layers)
            if p_mean > p_mean_ub + 1e-9:
                _fail(
                    "CONTRADICTORY_PARITY",
                    f"{awhere}: parity_cos_mean={p_mean} > upper bound {p_mean_ub}",
                )
            min_parity_cos = min(min_parity_cos, p_min)
            parsed[arm] = {
                "parity_min": p_min,
                "parity_max_abs": p_max,
                "kl": kl,
                "top1": top1,
                "cos": acos,
                "needle": needle,
            }

        uip = parsed["uip_raw"]
        cn90 = parsed["cn_g090"]
        if not (
            cn90["kl"] < uip["kl"]
            and cn90["top1"] > uip["top1"]
            and cn90["cos"] > uip["cos"]
            and cn90["needle"] > uip["needle"]
        ):
            holds.append("E50_SUITE3A_QUALITY_GAINS_FAILED")
        reg_summary[reg_key] = {
            "uip_kl": uip["kl"],
            "cn90_kl": cn90["kl"],
            "uip_top1": uip["top1"],
            "cn90_top1": cn90["top1"],
            "uip_cos": uip["cos"],
            "cn90_cos": cn90["cos"],
            "uip_needle": uip["needle"],
            "cn90_needle": cn90["needle"],
        }

    if min_parity_cos < 0.99999:
        holds.append("E50_SUITE3A_CAPTURE_OR_PARITY_FAILED")

    return min_parity_cos, cap_cos, reg_summary


def _validate_pct_grid(val: float, denom: int, label: str) -> None:
    k = round(val * float(denom) / 100.0)
    if not (0 <= k <= denom) or abs(val - 100.0 * float(k) / float(denom)) > 1e-9:
        _fail(
            "CONTRADICTORY_GRID",
            f"{label}={val!r} is not on exact 100*k/{denom} grid",
        )


def _validate_suite3b(
    s3b: Mapping[str, Any],
    where: str,
    *,
    expected_context_label: str,
    expected_prefill_len: int,
    expected_layers: int,
    holds: list[str],
) -> dict[str, Any]:
    _req_exact_keys(s3b, _SUITE3B_FIELDS, where)
    ctx = _req_str(s3b, "context_label", where)
    n_win = _req_int(s3b, "num_windows", where, lo=1)
    prefill = _req_int(s3b, "prefill_len", where, lo=1)
    eval_tok = _req_int(s3b, "eval_tokens_per_window", where, lo=1)
    tot_tok = _req_int(s3b, "total_eval_tokens", where, lo=1)
    sink = _req_int(s3b, "sink", where, lo=0)
    recent = _req_int(s3b, "recent", where, lo=0)
    _req_float(s3b, "elapsed_s", where, lo=0.01, hi=1e5)

    if ctx != expected_context_label or prefill != expected_prefill_len:
        _fail(
            "CONTRADICTORY_SUITE3B",
            f"{where}: unexpected context/prefill ({ctx!r}, {prefill})",
        )
    if (
        n_win != _SUITE3B_NUM_WINDOWS
        or eval_tok != _SUITE3B_EVAL_TOKENS_PER_WINDOW
        or tot_tok != _SUITE3B_TOTAL_EVAL_TOKENS
    ):
        _fail("CONTRADICTORY_SUITE3B", f"{where}: unexpected window/token counts")
    if sink != 4 or recent != 64:
        _fail(
            "CONTRADICTORY_SUITE3B",
            f"{where}: unexpected sink/recent ({sink}, {recent})",
        )

    methods = _req_dict(s3b, "methods", where)
    mwhere = f"{where}.methods"
    _req_exact_keys(methods, frozenset(_SUITE3B_METHOD_SPECS), mwhere)

    parsed_methods: dict[str, dict[str, Any]] = {}
    for mname, (exp_mode, exp_gamma) in _SUITE3B_METHOD_SPECS.items():
        awhere = f"{mwhere}.{mname}"
        mobj = _req_dict(methods, mname, mwhere)
        _req_exact_keys(mobj, _SUITE3B_METHOD_FIELDS, awhere)
        mode = _req_str(mobj, "mode", awhere)
        if mode != exp_mode:
            _fail("CONTRADICTORY_METHOD", f"{awhere}.mode={mode!r} != {exp_mode!r}")
        raw_gamma = mobj.get("gamma")
        if exp_gamma is None:
            if raw_gamma is not None:
                _fail("CONTRADICTORY_METHOD", f"{awhere}.gamma expected null")
        else:
            gval = _req_float(mobj, "gamma", awhere, lo=0.0, hi=2.0)
            _check_close(f"{awhere}.gamma", gval, exp_gamma, abs_tol=1e-9)

        hooks = _req_int(mobj, "compiled_kernel_hook_calls", awhere, lo=0)
        exp_hooks = 0 if mname == "fp16_ref" else expected_layers * n_win
        if hooks != exp_hooks:
            holds.append("E50_SUITE3B_HOOK_OR_PARITY_FAILED")

        nll_mean = _req_float(mobj, "nll_mean", awhere, lo=0.0, hi=50.0)
        ppl = _req_float(mobj, "ppl", awhere, lo=1.0, hi=1e12)
        dppl = _req_float(mobj, "delta_ppl_vs_fp16", awhere)
        dnll = _req_float(mobj, "delta_nll_vs_fp16", awhere)
        ci_lo, ci_hi = _req_ci95(mobj, "delta_nll_vs_fp16_ci95", awhere)
        kl = _req_float(mobj, "kl_div_mean", awhere, lo=0.0)
        top1 = _req_float(mobj, "top1_agree_pct", awhere, lo=0.0, hi=100.0)
        _validate_pct_grid(top1, tot_tok, f"{awhere}.top1_agree_pct")

        pwn_raw = _req_list(mobj, "per_window_nll", awhere)
        if len(pwn_raw) != n_win:
            _fail(
                "CONTRADICTORY_WINDOWS",
                f"{awhere}.per_window_nll len={len(pwn_raw)} != {n_win}",
            )
        pwn: list[float] = []
        for idx, val in enumerate(pwn_raw):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                _fail("BAD_TYPE", f"{awhere}.per_window_nll[{idx}]: expected number")
            try:
                fv = float(val)
            except OverflowError:
                _fail("NON_FINITE", f"{awhere}.per_window_nll[{idx}]: overflow")
            if not math.isfinite(fv) or fv < 0.0:
                _fail("OUT_OF_RANGE", f"{awhere}.per_window_nll[{idx}]={val!r}")
            pwn.append(fv)

        # Eliminate chained drift: derive ppl directly from statistics.fmean(pwn)
        raw_mean = statistics.fmean(pwn)
        try:
            raw_ppl = math.exp(raw_mean)
        except OverflowError:
            _fail(
                "BAD_FLOAT",
                f"{awhere}.per_window_nll mean={raw_mean!r} overflows exp()",
            )
        if not math.isfinite(raw_ppl):
            _fail(
                "BAD_FLOAT",
                f"{awhere}.per_window_nll mean={raw_mean!r} yields non-finite exp()",
            )
        _check_close(f"{awhere}.nll_mean", nll_mean, raw_mean, abs_tol=1e-8)
        _check_close(f"{awhere}.ppl", ppl, raw_ppl, abs_tol=1e-6)
        if not (ci_lo - 1e-9 <= dnll <= ci_hi + 1e-9):
            _fail(
                "BAD_CI95",
                f"{awhere}.delta_nll_vs_fp16={dnll} outside [{ci_lo}, {ci_hi}]",
            )
        if mname == "fp16_ref" and (
            dppl != 0.0
            or dnll != 0.0
            or ci_lo != 0.0
            or ci_hi != 0.0
            or kl != 0.0
            or top1 != 100.0
        ):
            _fail(
                "CONTRADICTORY_FP16_REF",
                f"{awhere}: non-identity fp16_ref baseline",
            )

        parsed_methods[mname] = {
            "nll_mean": nll_mean,
            "raw_mean": raw_mean,
            "ppl": ppl,
            "raw_ppl": raw_ppl,
            "delta_ppl": dppl,
            "delta_nll": dnll,
            "ci95": (ci_lo, ci_hi),
            "kl": kl,
            "top1": top1,
            "per_window_nll": pwn,
            "hooks": hooks,
        }

    # Reconcile deltas & CI support directly against fp16_ref per-window values
    fp16 = parsed_methods["fp16_ref"]
    fp16_pwn: list[float] = fp16["per_window_nll"]
    fp16_raw_mean = float(fp16["raw_mean"])
    fp16_raw_ppl = float(fp16["raw_ppl"])
    for mname, mdata in parsed_methods.items():
        m_pwn: list[float] = mdata["per_window_nll"]
        m_raw_mean = float(mdata["raw_mean"])
        m_raw_ppl = float(mdata["raw_ppl"])
        _check_close(
            f"{mwhere}.{mname}.delta_ppl_vs_fp16",
            float(mdata["delta_ppl"]),
            m_raw_ppl - fp16_raw_ppl,
            abs_tol=1e-6,
        )
        _check_close(
            f"{mwhere}.{mname}.delta_nll_vs_fp16",
            float(mdata["delta_nll"]),
            m_raw_mean - fp16_raw_mean,
            abs_tol=1e-8,
        )
        diffs_fp16 = [x - y for x, y in zip(m_pwn, fp16_pwn, strict=True)]
        ci_lo, ci_hi = mdata["ci95"]
        if not (min(diffs_fp16) - 1e-9 <= ci_lo and ci_hi <= max(diffs_fp16) + 1e-9):
            _fail(
                "BAD_CI95",
                f"{mwhere}.{mname}.delta_nll_vs_fp16_ci95=[{ci_lo}, {ci_hi}] "
                f"outside support [{min(diffs_fp16)}, {max(diffs_fp16)}]",
            )

    # Window-0 end-to-end CUDA-vs-PySim parity
    w0 = _req_dict(s3b, "window0_e2e_cuda_vs_pysim_parity", where)
    w0where = f"{where}.window0_e2e_cuda_vs_pysim_parity"
    _req_exact_keys(w0, _W0_PARITY_FIELDS, w0where)
    w0_arm = _req_str(w0, "arm", w0where)
    if w0_arm not in parsed_methods:
        _fail("BAD_ARM", f"{w0where}.arm={w0_arm!r} unknown")
    w0_cos = _req_float(w0, "logits_cosine", w0where, lo=-1.0, hi=1.0001)
    w0_top1 = _req_float(w0, "logits_top1_exact_agree_pct", w0where, lo=0.0, hi=100.0)
    _validate_pct_grid(w0_top1, eval_tok, f"{w0where}.logits_top1_exact_agree_pct")
    w0_cuda = _req_float(w0, "cuda_window0_nll", w0where, lo=0.0, hi=50.0)
    w0_py = _req_float(w0, "pysim_window0_nll", w0where, lo=0.0, hi=50.0)
    w0_diff = _req_float(w0, "abs_nll_diff", w0where, lo=0.0)
    _check_close(
        f"{w0where}.cuda_window0_nll",
        w0_cuda,
        float(parsed_methods[w0_arm]["per_window_nll"][0]),
        abs_tol=1e-8,
    )
    _check_close(f"{w0where}.abs_nll_diff", w0_diff, abs(w0_cuda - w0_py), abs_tol=1e-8)
    if w0_cos < 0.999 or w0_diff > 0.02:
        holds.append("E50_SUITE3B_HOOK_OR_PARITY_FAILED")

    # Paired bootstrap contrasts
    contrasts = _req_dict(s3b, "paired_contrasts", where)
    cwhere = f"{where}.paired_contrasts"
    _req_exact_keys(contrasts, frozenset(_SUITE3B_CONTRAST_SPECS), cwhere)
    parsed_contrasts: dict[str, dict[str, Any]] = {}
    for cname, (exp_a, exp_b) in _SUITE3B_CONTRAST_SPECS.items():
        kwhere = f"{cwhere}.{cname}"
        cobj = _req_dict(contrasts, cname, cwhere)
        _req_exact_keys(cobj, _SUITE3B_CONTRAST_FIELDS, kwhere)
        arm_a = _req_str(cobj, "arm_a", kwhere)
        arm_b = _req_str(cobj, "arm_b", kwhere)
        if arm_a != exp_a or arm_b != exp_b:
            _fail(
                "CONTRADICTORY_CONTRAST",
                f"{kwhere}: ({arm_a}, {arm_b}) != ({exp_a}, {exp_b})",
            )
        dnll = _req_float(cobj, "delta_nll_a_minus_b", kwhere)
        ci_lo, ci_hi = _req_ci95(cobj, "ci95", kwhere)
        p_val = _req_float(cobj, "p_boot_two_sided", kwhere, lo=0.0, hi=1.0)
        verdict = _req_str(cobj, "verdict", kwhere)
        wins_a = _req_int(cobj, "window_wins_a", kwhere, lo=0, hi=n_win)
        c_nwin = _req_int(cobj, "num_windows", kwhere, lo=1)
        if c_nwin != n_win:
            _fail("CONTRADICTORY_CONTRAST", f"{kwhere}.num_windows={c_nwin} != {n_win}")

        ma = parsed_methods[arm_a]
        mb = parsed_methods[arm_b]
        diffs = [
            x - y
            for x, y in zip(ma["per_window_nll"], mb["per_window_nll"], strict=True)
        ]
        _check_close(
            f"{kwhere}.delta_nll_a_minus_b",
            dnll,
            float(ma["raw_mean"]) - float(mb["raw_mean"]),
            abs_tol=1e-8,
        )
        # Exact support bracketing
        if not (min(diffs) - 1e-9 <= ci_lo and ci_hi <= max(diffs) + 1e-9):
            _fail(
                "BAD_CI95",
                f"{kwhere}: ci95=[{ci_lo}, {ci_hi}] outside support "
                f"[{min(diffs)}, {max(diffs)}]",
            )
        if not (ci_lo - 1e-9 <= dnll <= ci_hi + 1e-9):
            _fail("BAD_CI95", f"{kwhere}: delta_nll={dnll} outside [{ci_lo}, {ci_hi}]")

        # Exact 1/5000 (2*k/10000) bootstrap p-value grid
        k_p = round(p_val * float(_SUITE3B_P_GRID_DENOM))
        if abs(p_val - float(k_p) / float(_SUITE3B_P_GRID_DENOM)) > 1e-9:
            _fail(
                "CONTRADICTORY_PVAL",
                f"{kwhere}.p_boot_two_sided={p_val!r} not on exact 1/"
                f"{_SUITE3B_P_GRID_DENOM} grid",
            )

        # Unanimous-sign lock
        if max(diffs) < 0.0 and (p_val != 0.0 or dnll >= 0.0 or ci_hi >= 0.0):
            _fail(
                "CONTRADICTORY_BOOTSTRAP",
                f"{kwhere}: all diffs < 0 requires p=0.0, dnll<0, ci_hi<0",
            )
        if min(diffs) > 0.0 and (p_val != 0.0 or dnll <= 0.0 or ci_lo <= 0.0):
            _fail(
                "CONTRADICTORY_BOOTSTRAP",
                f"{kwhere}: all diffs > 0 requires p=0.0, dnll>0, ci_lo>0",
            )

        # CI-vs-p consistency (95% CI excludes zero iff two-sided p <= 0.05)
        if (ci_hi < 0.0 or ci_lo > 0.0) and p_val > 0.05 + 1e-4:
            _fail(
                "CONTRADICTORY_BOOTSTRAP",
                f"{kwhere}: CI [{ci_lo}, {ci_hi}] excludes 0 but p={p_val}",
            )
        if (ci_lo <= 0.0 <= ci_hi) and p_val < 0.05 - 1e-4:
            _fail(
                "CONTRADICTORY_BOOTSTRAP",
                f"{kwhere}: CI [{ci_lo}, {ci_hi}] crosses 0 but p={p_val}",
            )

        calc_wins = sum(1 for d in diffs if d < 0.0)
        if wins_a != calc_wins:
            _fail(
                "CONTRADICTORY_WINS",
                f"{kwhere}.window_wins_a={wins_a} != computed {calc_wins}",
            )
        if ci_hi < 0.0:
            exp_verdict = "A_BETTER"
        elif ci_lo > 0.0:
            exp_verdict = "B_BETTER"
        else:
            exp_verdict = "CI_CROSSES_ZERO"
        if verdict != exp_verdict:
            _fail(
                "CONTRADICTORY_VERDICT",
                f"{kwhere}.verdict={verdict!r} != {exp_verdict!r} for "
                f"ci95=[{ci_lo}, {ci_hi}]",
            )
        parsed_contrasts[cname] = {
            "delta_nll": dnll,
            "ci95": [ci_lo, ci_hi],
            "p_boot_two_sided": p_val,
            "verdict": verdict,
            "window_wins_a": wins_a,
        }

    cn90_con = parsed_contrasts["cn_g90_vs_uip_raw"]
    cn90_ppl = float(parsed_methods["e50_k1v1_cn_g90"]["ppl"])
    uip_ppl = float(parsed_methods["e50_k1v1_uip_raw"]["ppl"])
    zero_ppl = float(parsed_methods["neg_ctrl_zero_cold"]["ppl"])
    fp16_ppl = float(fp16["ppl"])
    if (
        cn90_con["verdict"] != "A_BETTER"
        or int(cn90_con["window_wins_a"]) != n_win
        or float(cn90_con["p_boot_two_sided"]) >= 0.01
        or cn90_ppl >= uip_ppl
        or zero_ppl <= fp16_ppl
    ):
        holds.append("E50_SUITE3B_PPL_RESCUE_FAILED")

    return {
        "fp16_ppl": fp16_ppl,
        "zero_cold_ppl": zero_ppl,
        "uip_raw_ppl": uip_ppl,
        "cn_g100_ppl": float(parsed_methods["e50_k1v1_cn_g100"]["ppl"]),
        "cn_g95_ppl": float(parsed_methods["e50_k1v1_cn_g95"]["ppl"]),
        "cn_g90_ppl": cn90_ppl,
        "cn_g80_ppl": float(parsed_methods["e50_k1v1_cn_g80"]["ppl"]),
        "cn_g90_minus_uip_raw_ppl": cn90_ppl - uip_ppl,
        "cn_g90_vs_uip_raw_delta_nll": float(cn90_con["delta_nll"]),
        "cn_g90_vs_uip_raw_wins": int(cn90_con["window_wins_a"]),
        "cn_g90_vs_uip_raw_verdict": str(cn90_con["verdict"]),
        "cn_g100_vs_uip_raw_verdict": str(
            parsed_contrasts["cn_g100_vs_uip_raw"]["verdict"]
        ),
        "w0_logits_cosine": w0_cos,
        "w0_top1_agree_pct": w0_top1,
        "w0_abs_nll_diff": w0_diff,
    }


def _validate_suite3(
    s3: Mapping[str, Any], holds: list[str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    where = "$e50.suite3_real_llm_compiled_kernel_rescue"
    _req_exact_keys(s3, _SUITE3_FIELDS, where)

    ds = _req_dict(s3, "dataset", where)
    dwhere = f"{where}.dataset"
    _req_exact_keys(ds, _DATASET_FIELDS, dwhere)
    ds_id = _req_str(ds, "dataset_id", dwhere)
    ds_file = _req_str(ds, "dataset_file", dwhere)
    ds_sha = _req_str(ds, "dataset_sha", dwhere)
    ds_lines = _req_int(ds, "num_nonempty_lines", dwhere, lo=1)
    ds_chars = _req_int(ds, "num_chars", dwhere, lo=1)
    ds_text_sha = _req_sha256(ds, "text_sha256", dwhere)
    if (
        ds_id != DATASET_ID
        or ds_file != DATASET_FILE
        or ds_sha != DATASET_SHA
        or ds_lines != DATASET_NUM_NONEMPTY_LINES
        or ds_chars != DATASET_NUM_CHARS
        or ds_text_sha != DATASET_TEXT_SHA256
    ):
        holds.append("E50_SUITE3_DATASET_OR_MODEL_MISMATCH")

    models = _req_dict(s3, "models", where)
    mwhere = f"{where}.models"
    _req_exact_keys(models, frozenset(EXPECTED_MODELS), mwhere)

    global_min_parity_cos = 1.0
    total_real_layers = 0
    models_out: dict[str, Any] = {}
    metrics_out: dict[str, Any] = {}

    for mkey, expected_meta in EXPECTED_MODELS.items():
        bwhere = f"{mwhere}.{mkey}"
        mblock = _req_dict(models, mkey, mwhere)
        _req_exact_keys(mblock, _MODEL_BLOCK_FIELDS, bwhere)

        meta = _req_dict(mblock, "model_meta", bwhere)
        _req_exact_keys(meta, _MODEL_META_FIELDS, f"{bwhere}.model_meta")
        m_id = _req_str(meta, "model_id", f"{bwhere}.model_meta")
        m_rev = _req_str(meta, "revision_sha", f"{bwhere}.model_meta")
        m_params = _req_int(meta, "num_parameters", f"{bwhere}.model_meta", lo=1)
        m_layers = _req_int(meta, "num_hidden_layers", f"{bwhere}.model_meta", lo=1)
        m_q = _req_int(meta, "num_attention_heads", f"{bwhere}.model_meta", lo=1)
        m_kv = _req_int(meta, "num_key_value_heads", f"{bwhere}.model_meta", lo=1)
        m_hd = _req_int(meta, "head_dim", f"{bwhere}.model_meta", lo=1)
        _req_float(meta, "load_s", f"{bwhere}.model_meta", lo=0.01, hi=3600.0)
        _req_float(mblock, "model_wall_s", bwhere, lo=0.01, hi=1e5)

        if (
            m_id != expected_meta["model_id"]
            or m_rev != expected_meta["revision_sha"]
            or m_params != expected_meta["num_parameters"]
            or m_layers != expected_meta["num_hidden_layers"]
            or m_q != expected_meta["num_attention_heads"]
            or m_kv != expected_meta["num_key_value_heads"]
            or m_hd != expected_meta["head_dim"]
        ):
            holds.append("E50_SUITE3_DATASET_OR_MODEL_MISMATCH")

        total_real_layers += m_layers

        s3a_min_cos, cap_cos, s3a_sum = _validate_suite3a(
            _req_dict(mblock, "suite3a_all_layers_4k_qkv", bwhere),
            f"{bwhere}.suite3a_all_layers_4k_qkv",
            m_layers,
            holds,
        )
        global_min_parity_cos = min(global_min_parity_cos, s3a_min_cos)

        s3b_4k = _validate_suite3b(
            _req_dict(mblock, "suite3b_compiled_kernel_ppl_4k", bwhere),
            f"{bwhere}.suite3b_compiled_kernel_ppl_4k",
            expected_context_label="4k_context",
            expected_prefill_len=3840,
            expected_layers=m_layers,
            holds=holds,
        )
        s3b_2k = _validate_suite3b(
            _req_dict(mblock, "suite3b_compiled_kernel_ppl_2k_e49_aligned", bwhere),
            f"{bwhere}.suite3b_compiled_kernel_ppl_2k_e49_aligned",
            expected_context_label="2k_e49_aligned",
            expected_prefill_len=1792,
            expected_layers=m_layers,
            holds=holds,
        )

        _validate_telemetry_snapshot(
            _req_dict(mblock, "telemetry_after_model", bwhere),
            f"{bwhere}.telemetry_after_model",
            holds,
            expect_native=True,
        )

        models_out[mkey] = {
            "model_id": m_id,
            "revision_sha": m_rev,
            "num_hidden_layers": m_layers,
            "capture_verify_cos_min": cap_cos,
        }
        metrics_out[f"suite3_{mkey}_3a_min_parity_cos"] = s3a_min_cos
        metrics_out[f"suite3_{mkey}_3a_s4r64_uip_kl"] = s3a_sum[
            "s4r64_hybrid_compiled_kernel"
        ]["uip_kl"]
        metrics_out[f"suite3_{mkey}_3a_s4r64_cn90_kl"] = s3a_sum[
            "s4r64_hybrid_compiled_kernel"
        ]["cn90_kl"]
        metrics_out[f"suite3_{mkey}_3a_s4r64_uip_top1"] = s3a_sum[
            "s4r64_hybrid_compiled_kernel"
        ]["uip_top1"]
        metrics_out[f"suite3_{mkey}_3a_s4r64_cn90_top1"] = s3a_sum[
            "s4r64_hybrid_compiled_kernel"
        ]["cn90_top1"]
        metrics_out[f"suite3_{mkey}_4k_fp16_ppl"] = s3b_4k["fp16_ppl"]
        metrics_out[f"suite3_{mkey}_4k_zero_cold_ppl"] = s3b_4k["zero_cold_ppl"]
        metrics_out[f"suite3_{mkey}_4k_uip_raw_ppl"] = s3b_4k["uip_raw_ppl"]
        metrics_out[f"suite3_{mkey}_4k_cn_g90_ppl"] = s3b_4k["cn_g90_ppl"]
        metrics_out[f"suite3_{mkey}_4k_delta_ppl"] = s3b_4k["cn_g90_minus_uip_raw_ppl"]
        metrics_out[f"suite3_{mkey}_4k_cn_g90_wins"] = s3b_4k["cn_g90_vs_uip_raw_wins"]
        metrics_out[f"suite3_{mkey}_4k_cn_g90_verdict"] = s3b_4k[
            "cn_g90_vs_uip_raw_verdict"
        ]
        metrics_out[f"suite3_{mkey}_4k_cn_g100_verdict"] = s3b_4k[
            "cn_g100_vs_uip_raw_verdict"
        ]
        metrics_out[f"suite3_{mkey}_4k_w0_cos"] = s3b_4k["w0_logits_cosine"]
        metrics_out[f"suite3_{mkey}_2k_fp16_ppl"] = s3b_2k["fp16_ppl"]
        metrics_out[f"suite3_{mkey}_2k_uip_raw_ppl"] = s3b_2k["uip_raw_ppl"]
        metrics_out[f"suite3_{mkey}_2k_cn_g90_ppl"] = s3b_2k["cn_g90_ppl"]
        metrics_out[f"suite3_{mkey}_2k_delta_ppl"] = s3b_2k["cn_g90_minus_uip_raw_ppl"]
        metrics_out[f"suite3_{mkey}_2k_cn_g90_wins"] = s3b_2k["cn_g90_vs_uip_raw_wins"]
        metrics_out[f"suite3_{mkey}_2k_w0_cos"] = s3b_2k["w0_logits_cosine"]

    if total_real_layers != EXPECTED_TOTAL_REAL_LAYERS:
        holds.append("E50_SUITE3_DATASET_OR_MODEL_MISMATCH")

    metrics_out["suite3_total_real_layers"] = total_real_layers
    metrics_out["suite3_global_min_cuda_vs_py_parity_cos"] = global_min_parity_cos

    dataset_out = {
        "dataset_id": ds_id,
        "dataset_file": ds_file,
        "dataset_sha": ds_sha,
        "text_sha256": ds_text_sha,
    }
    return metrics_out, models_out, dataset_out


# ---------------------------------------------------------------- verdict summary
def _validate_verdict_summary(
    vs: Mapping[str, Any],
    build_m: Mapping[str, Any],
    s1_m: Mapping[str, Any],
    s2_m: Mapping[str, Any],
    s3_m: Mapping[str, Any],
) -> None:
    where = "$e50.verdict_summary"
    _req_exact_keys(vs, _VERDICT_SUMMARY_FIELDS, where)

    if _req_bool(vs, "ptxas_zero_spill_ok", where) != bool(
        build_m["ptxas_all_zero_spill"]
    ):
        _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{where}.ptxas_zero_spill_ok mismatch")
    if _req_bool(vs, "runtime_zero_local_mem_ok", where) != bool(
        build_m["runtime_all_zero_local_mem"]
    ):
        _fail(
            "CONTRADICTORY_VERDICT_SUMMARY",
            f"{where}.runtime_zero_local_mem_ok mismatch",
        )
    if _req_bool(vs, "e42_exact_36b_kv_byte_iso_ok", where) != bool(
        s1_m["e42_byte_iso_ok"]
    ):
        _fail(
            "CONTRADICTORY_VERDICT_SUMMARY",
            f"{where}.e42_exact_36b_kv_byte_iso_ok mismatch",
        )
    if _req_bool(vs, "live_32l_1m_fits_single_t4_ok", where) != bool(
        s2_m["suite2_fits_live_16gb_t4"]
    ):
        _fail(
            "CONTRADICTORY_VERDICT_SUMMARY",
            f"{where}.live_32l_1m_fits_single_t4_ok mismatch",
        )

    stored_min_cos = _req_float(
        vs, "min_real_llm_cuda_vs_python_parity_cos", where, lo=-1.0, hi=1.0001
    )
    actual_min_cos = float(s3_m["suite3_global_min_cuda_vs_py_parity_cos"])
    _check_close(
        f"{where}.min_real_llm_cuda_vs_python_parity_cos",
        stored_min_cos,
        actual_min_cos,
        abs_tol=1e-9,
    )
    if _req_bool(vs, "parity_ge_0p99999_ok", where) != (actual_min_cos >= 0.99999):
        _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{where}.parity_ge_0p99999_ok mismatch")

    for mkey in ("qwen25_1p5b", "qwen25_3b"):
        _check_close(
            f"{where}.{mkey}_4k_ppl_uip_raw",
            _req_float(vs, f"{mkey}_4k_ppl_uip_raw", where, lo=1.0),
            float(s3_m[f"suite3_{mkey}_4k_uip_raw_ppl"]),
            abs_tol=1e-6,
        )
        _check_close(
            f"{where}.{mkey}_4k_ppl_cn_g90",
            _req_float(vs, f"{mkey}_4k_ppl_cn_g90", where, lo=1.0),
            float(s3_m[f"suite3_{mkey}_4k_cn_g90_ppl"]),
            abs_tol=1e-6,
        )
        _check_close(
            f"{where}.{mkey}_4k_ppl_fp16",
            _req_float(vs, f"{mkey}_4k_ppl_fp16", where, lo=1.0),
            float(s3_m[f"suite3_{mkey}_4k_fp16_ppl"]),
            abs_tol=1e-6,
        )
        if _req_str(vs, f"{mkey}_cn_g90_beats_uip_raw_ci95", where) != str(
            s3_m[f"suite3_{mkey}_4k_cn_g90_verdict"]
        ):
            _fail(
                "CONTRADICTORY_VERDICT_SUMMARY",
                f"{where}.{mkey}_cn_g90_beats_uip_raw_ci95 mismatch",
            )


# ---------------------------------------------------------------- caveats & seal
def _build_caveats(
    verdict: str, report: Mapping[str, Any], holds: list[str]
) -> list[str]:
    """Build dynamic, hold-conditioned pure-ASCII caveats with ZERO orphaned hold codes."""
    hold_set = set(holds)
    cross_holds = sorted(hold_set & _CROSS_DOMAIN_HOLD_CODES)
    build_holds = sorted(hold_set & _BUILD_HOLD_CODES)
    s1_holds = sorted(hold_set & _SUITE1_HOLD_CODES)
    s2_holds = sorted(hold_set & _SUITE2_HOLD_CODES)
    s3_holds = sorted(hold_set & _SUITE3_HOLD_CODES)

    m = report["metrics"]
    hw = report["hardware_start"]

    if verdict == "PASS":
        opening = (
            f"PASS certifies offline receipt integrity, {hw['gpu_name']} "
            f"{float(hw['enforced_power_cap_w']):.1f} W power cap, "
            f"{m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} zero-spill "
            f"PTXAS + {m['runtime_zero_local_mem_kernels']}/{m['runtime_total_kernels']} "
            f"zero-local runtime kernels ({m['sass_kv_insn_delta']} SASS insns, "
            f"RCP {m['sass_kv_rcp_uip']}->{m['sass_kv_rcp_cn']}), exact "
            f"{m['e42_actual_bytes_per_kv']} B/kv E42 byte-iso layout, "
            f"{m['suite1_pack_kv_wins']}/{m['suite1_pack_kv_total_blocks']} K+V & "
            f"{m['suite1_pack_k_only_wins']}/{m['suite1_pack_k_only_total_blocks']} "
            f"K-only ABBA pack wins, {m['suite1_decode_zero_overhead_cells']}/"
            f"{m['suite1_decode_total_cells']} zero-overhead decode cells "
            f"(uip_raw_ms/s_cn_ms {m['suite1_decode_min_speedup_ratio']:.4f}x-"
            f"{m['suite1_decode_max_speedup_ratio']:.4f}x), live 32L 1M synthetic "
            f"residency ({m['suite2_post_alloc_nvml_used_mib']:.2f} / "
            f"{T4_MEMORY_TOTAL_MIB:.1f} MiB NVML), global min CUDA-vs-Python parity "
            f"cos={m['suite3_global_min_cuda_vs_py_parity_cos']:.8f} across all "
            f"{m['suite3_total_real_layers']} real layers, and end-to-end 4K WikiText-2 "
            f"PPL rescue ({m['suite3_qwen25_1p5b_4k_delta_ppl']:+.2f} Qwen2.5-1.5B, "
            f"{m['suite3_qwen25_3b_4k_delta_ppl']:+.2f} Qwen2.5-3B, 8/8 windows each). "
            "It is not a production deployment approval and grants 0.0 W fleet watt "
            "credit."
        )
    else:
        hold_list = ", ".join(holds) if holds else "unknown"
        opening = (
            f"HOLD: validation failed -- {len(holds)} gate(s) not met ({hold_list}). "
            "Offline receipt schema and self-seal parsed cleanly, but this receipt is "
            "NOT certified; it is not a production deployment approval and grants "
            "0.0 W fleet watt credit."
        )

    b_all = sorted(set(build_holds + cross_holds))
    if b_all:
        build_caveat = (
            "Compiled sm_75 zero-spill PTXAS/runtime & SASS reduction proof NOT "
            f"certified (HOLD: {', '.join(b_all)})."
        )
    else:
        build_caveat = (
            f"Build certifies {m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} "
            f"PTXAS kernels ({m['ptxas_total_spill_bytes']} B spills) and "
            f"{m['runtime_zero_local_mem_kernels']}/{m['runtime_total_kernels']} "
            f"runtime kernels ({m['runtime_total_local_bytes']} B local mem), with "
            f"{m['sass_kv_insn_delta']} SASS insns & RCP "
            f"{m['sass_kv_rcp_uip']}->{m['sass_kv_rcp_cn']} in both K+V and K-only pack."
        )

    s1_all = sorted(set(s1_holds + build_holds + cross_holds))
    if s1_all:
        s1_caveat = (
            "Suite 1 byte-iso layout, exactness, adversarial stability, or paired ABBA "
            f"pack/decode benchmarks NOT certified (HOLD: {', '.join(s1_all)})."
        )
    else:
        s1_caveat = (
            f"Suite 1 confirms {m['e42_actual_bytes_per_kv']} B/kv E42 byte-iso layout, "
            f"{m['suite1_exactness_pass_cells']}/{m['suite1_exactness_total_cells']} "
            f"exactness cells (min cos={m['suite1_exactness_min_cosine']:.8f}), "
            f"{m['suite1_blowup_reduction_factor']:.2f}x adversarial blowup reduction, "
            f"{m['suite1_pack_kv_wins']}/{m['suite1_pack_kv_total_blocks']} K+V & "
            f"{m['suite1_pack_k_only_wins']}/{m['suite1_pack_k_only_total_blocks']} "
            f"K-only pack wins, and {m['suite1_decode_zero_overhead_cells']}/"
            f"{m['suite1_decode_total_cells']} zero-decode-overhead cells; Suite 1 "
            "uses synthetic tensors for kernel timing (cross-experiment speedup vs E42 "
            "is not an in-session ABBA pair)."
        )

    s2_all = sorted(set(s2_holds + s1_holds + build_holds + cross_holds))
    if s2_all:
        s2_caveat = (
            "Suite 2 live 32-layer 1M-token single-T4 synthetic residency NOT certified "
            f"(HOLD: {', '.join(s2_all)})."
        )
    else:
        s2_caveat = (
            f"Suite 2 is explicitly labeled {m['suite2_residency_label']} "
            f"(post-alloc {m['suite2_post_alloc_nvml_used_mib']:.2f} MiB / peak "
            f"{m['suite2_peak_nvml_used_mib']:.2f} MiB NVML, "
            f"{m['suite2_peak_nvml_free_mib']:.2f} MiB free; live M1="
            f"{m['suite2_m1_live_tok_s']:.2f} tok/s vs projected "
            f"{m['suite2_m1_projected_tok_s']:.2f} tok/s, M16="
            f"{m['suite2_m16_live_tok_s']:.2f} tok/s vs projected "
            f"{m['suite2_m16_projected_tok_s']:.2f} tok/s) with synthetic weights/KV "
            f"and EXCLUDES {m['suite2_excluded_fp16_embeddings_mib']:.1f} MiB untied "
            f"FP16 embed_tokens + lm_head (projected "
            f"{m['suite2_projected_with_fp16_embeddings_mib']:.1f} MiB > 15,360.0 MiB "
            "T4 ceiling, requiring W4 embeddings or CPU lookup); post-alloc NVML "
            f"sampled a transient {m['suite2_post_alloc_power_draw_w']:.2f} W excursion "
            "under the 70 W power cap."
        )

    s3_all = sorted(set(s3_holds + s1_holds + build_holds + cross_holds))
    if s3_all:
        s3_caveat = (
            "Suite 3 compiled-kernel real-LLM parity and WikiText-2 PPL rescue NOT "
            f"certified (HOLD: {', '.join(s3_all)})."
        )
    else:
        s3_caveat = (
            f"Suite 3 evaluates {m['suite3_total_real_layers']} real Qwen2.5 layers "
            f"(min CUDA-vs-Python parity cos="
            f"{m['suite3_global_min_cuda_vs_py_parity_cos']:.8f}) and 8-window "
            "compiled-kernel WikiText-2 PPL at 4K/2K (s4r64): cn_g90 rescues 4K PPL by "
            f"{m['suite3_qwen25_1p5b_4k_delta_ppl']:+.2f} on Qwen2.5-1.5B and "
            f"{m['suite3_qwen25_3b_4k_delta_ppl']:+.2f} on Qwen2.5-3B (8/8 windows each); "
            f"undamped cn_g100 on Qwen2.5-3B 4K records "
            f"{m['suite3_qwen25_3b_4k_cn_g100_verdict']}, whereas cn_g90 and cn_g95 "
            "damping materially improves accuracy with consistent 8/8 window wins "
            "(cn_g80 won 7/8 on Qwen2.5-3B at 4K and 2K). "
            "Corpus scope is WikiText-2 at 2K/4K (not 1M real-LLM task eval)."
        )

    cuda_disk_note = (
        "AST-extracted CUDA_SRC SHA-256 verified against script on disk"
        if report["cuda_source_verified_on_disk"]
        else "script file not bundled; CUDA_SRC hash checked against receipt and manifest"
    )
    seal_caveat = (
        f"script_sha256_source={report['script_sha256_source']!r} ({cuda_disk_note}); "
        "internal receipt_sha256 self-seal proves canonical JSON consistency, not "
        "cryptographic GPU hardware attestation."
    )

    return [
        opening,
        build_caveat,
        s1_caveat,
        s2_caveat,
        s3_caveat,
        seal_caveat,
    ]


def _is_valid_ascii_nonempty(val: Any) -> bool:
    return isinstance(val, str) and bool(val) and val.isascii()


def _is_valid_sha256_str(val: Any) -> bool:
    return isinstance(val, str) and _SHA_RE.fullmatch(val) is not None


def _verify_report_seal(report: Mapping[str, Any], *, require_present: bool) -> None:
    """Authenticate report_sha256, exact schema, policy flags, bounds, holds, and caveats."""
    if not isinstance(report, Mapping):
        _fail("NOT_OBJECT", "report must be a mapping")
    try:
        if "report_sha256" in report:
            seal = _req_sha256(report, "report_sha256", "report")
            expected = canonical_sha256(report, "report_sha256")
            if not hmac.compare_digest(seal, expected):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report_sha256 mismatch: expected {expected}, got {seal}",
                )
        elif require_present:
            _fail("REPORT_SEAL_MISMATCH", "report missing report_sha256")
    except (ValidationError, TypeError, ValueError, OverflowError) as exc:
        detail = exc.detail if isinstance(exc, ValidationError) else str(exc)
        _fail("REPORT_SEAL_MISMATCH", detail)
    if not require_present:
        return

    if frozenset(report.keys()) != _REPORT_REQUIRED_KEYS:
        missing = sorted(_REPORT_REQUIRED_KEYS - frozenset(report.keys()))
        extra = sorted(frozenset(report.keys()) - _REPORT_REQUIRED_KEYS)
        _fail(
            "REPORT_SEAL_MISMATCH",
            f"report keys invalid (missing={missing}, extra={extra})",
        )

    if report.get("schema_version") != REPORT_SCHEMA:
        _fail(
            "REPORT_SEAL_MISMATCH",
            f"report.schema_version invalid: {report.get('schema_version')!r}",
        )
    if report.get("mode") != MODE:
        _fail("REPORT_SEAL_MISMATCH", f"report.mode invalid: {report.get('mode')!r}")
    if report.get("experiment") != E50_EXPERIMENT_ID:
        _fail(
            "REPORT_SEAL_MISMATCH",
            f"report.experiment invalid: {report.get('experiment')!r}",
        )
    if (
        report.get("live_gpu_activation") is not False
        or not _is_exact_zero_number(report.get("fleet_watt_credit_w"))
        or not _is_exact_zero_number(report.get("speculative_watt_credit_w"))
    ):
        _fail("REPORT_SEAL_MISMATCH", "report policy flags invalid")

    for flag in (
        "manifest_verified",
        "root_sha256sums_verified",
        "script_verified_on_disk",
        "cuda_source_verified_on_disk",
    ):
        if not isinstance(report.get(flag), bool):
            _fail("REPORT_SEAL_MISMATCH", f"report.{flag} must be a boolean")

    holds_raw = report.get("holds")
    if (
        not isinstance(holds_raw, list)
        or any(not isinstance(h, str) or h not in ALL_HOLD_CODES for h in holds_raw)
        or holds_raw != sorted(set(holds_raw))
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.holds invalid")
    exp_verdict = "PASS" if not holds_raw else "HOLD"
    if report.get("verdict") != exp_verdict:
        _fail(
            "REPORT_SEAL_MISMATCH",
            f"report.verdict={report.get('verdict')!r} != {exp_verdict!r}",
        )

    status_val = report.get("status")
    if not _is_valid_ascii_nonempty(status_val) or (
        exp_verdict == "PASS" and status_val != "OK"
    ):
        _fail("REPORT_SEAL_MISMATCH", f"report.status invalid: {status_val!r}")
    ts_val = report.get("timestamp_utc")
    if not isinstance(ts_val, str) or _UTC_RE.fullmatch(ts_val) is None:
        _fail("REPORT_SEAL_MISMATCH", "report.timestamp_utc invalid")
    if not _is_finite_number(report.get("total_wall_s"), lo=0.01, hi=1e6):
        _fail("REPORT_SEAL_MISMATCH", "report.total_wall_s out of domain")

    for sha_key in ("receipt_sha256", "script_sha256", "cuda_source_sha256"):
        if not _is_valid_sha256_str(report.get(sha_key)):
            _fail("REPORT_SEAL_MISMATCH", f"report.{sha_key} invalid")
    for opt_sha_key in ("receipt_file_sha256", "script_file_sha256", "readme_sha256"):
        opt_val = report.get(opt_sha_key)
        if opt_val is not None and not _is_valid_sha256_str(opt_val):
            _fail("REPORT_SEAL_MISMATCH", f"report.{opt_sha_key} invalid")
    script_src_val = report.get("script_sha256_source")
    if (
        not isinstance(script_src_val, str)
        or script_src_val not in _VALID_SCRIPT_SHA_SOURCES
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.script_sha256_source invalid")

    for map_key in ("software", "models", "dataset"):
        if not isinstance(report.get(map_key), Mapping):
            _fail("REPORT_SEAL_MISMATCH", f"report.{map_key} must be a mapping")

    for hw_key in ("hardware_start", "hardware_end"):
        hw_snap = report.get(hw_key)
        if (
            not isinstance(hw_snap, Mapping)
            or frozenset(hw_snap.keys()) != _HW_START_REQUIRED_KEYS
        ):
            _fail(
                "REPORT_SEAL_MISMATCH",
                f"report.{hw_key} missing or invalid keys",
            )
        if (
            not _is_valid_ascii_nonempty(hw_snap.get("gpu_name"))
            or not _is_valid_ascii_nonempty(hw_snap.get("driver_version"))
            or not _is_finite_number(
                hw_snap.get("enforced_power_cap_w"), lo=1.0, hi=500.0
            )
            or not _is_finite_number(hw_snap.get("nvml_vram_total_mib"), lo=1.0, hi=1e6)
            or not _is_finite_number(hw_snap.get("nvml_vram_used_mib"), lo=0.0, hi=1e6)
            or not _is_finite_number(hw_snap.get("nvml_vram_free_mib"), lo=0.0, hi=1e6)
            or not _is_finite_number(
                hw_snap.get("cuda_mem_get_info_total_mib"), lo=1.0, hi=1e6
            )
            or not _is_finite_number(
                hw_snap.get("cuda_mem_get_info_used_mib"), lo=0.0, hi=1e6
            )
            or not _is_finite_number(
                hw_snap.get("cuda_mem_get_info_free_mib"), lo=0.0, hi=1e6
            )
            or not _is_finite_number(hw_snap.get("torch_allocated_mib"), lo=0.0, hi=1e6)
            or not _is_finite_number(
                hw_snap.get("torch_max_allocated_mib"), lo=0.0, hi=1e6
            )
            or not _is_finite_number(hw_snap.get("torch_reserved_mib"), lo=0.0, hi=1e6)
            or not _is_finite_number(hw_snap.get("power_draw_w"), lo=0.0, hi=1e4)
            or not _is_bounded_int(hw_snap.get("temp_c"), lo=-50, hi=200)
            or not _is_bounded_int(hw_snap.get("sm_clock_mhz"), lo=0, hi=10000)
            or not _is_bounded_int(hw_snap.get("mem_clock_mhz"), lo=0, hi=30000)
        ):
            _fail("REPORT_SEAL_MISMATCH", f"report.{hw_key} invalid")
    hw = report["hardware_start"]

    m = report.get("metrics")
    if not isinstance(m, Mapping) or frozenset(m.keys()) != _METRICS_REQUIRED_KEYS:
        _fail("REPORT_SEAL_MISMATCH", "report.metrics missing or invalid keys")

    if not _is_valid_sha256_str(m.get("cuda_src_sha256")):
        _fail("REPORT_SEAL_MISMATCH", "report.metrics.cuda_src_sha256 invalid")
    for bkey in _METRICS_BOOL_KEYS:
        if not isinstance(m.get(bkey), bool):
            _fail("REPORT_SEAL_MISMATCH", f"report.metrics.{bkey} must be a boolean")
    for skey in _METRICS_STR_KEYS:
        if not _is_valid_ascii_nonempty(m.get(skey)):
            _fail("REPORT_SEAL_MISMATCH", f"report.metrics.{skey} invalid")
    for vkey in _METRICS_VERDICT_KEYS:
        vval = m.get(vkey)
        if not isinstance(vval, str) or vval not in _VALID_SUITE3B_VERDICTS:
            _fail("REPORT_SEAL_MISMATCH", f"report.metrics.{vkey} invalid")

    for key, lo, hi in _METRICS_INT_BOUNDS:
        if not _is_bounded_int(m.get(key), lo=lo, hi=hi):
            _fail("REPORT_SEAL_MISMATCH", f"report.metrics.{key} out of domain")

    if (
        int(m["ptxas_zero_spill_kernels"]) > int(m["ptxas_total_kernels"])
        or int(m["runtime_zero_local_mem_kernels"]) > int(m["runtime_total_kernels"])
        or int(m["suite1_exactness_pass_cells"])
        > int(m["suite1_exactness_total_cells"])
        or int(m["suite1_pack_kv_wins"]) > int(m["suite1_pack_kv_total_blocks"])
        or int(m["suite1_pack_k_only_wins"]) > int(m["suite1_pack_k_only_total_blocks"])
        or int(m["suite1_decode_zero_overhead_cells"])
        > int(m["suite1_decode_total_cells"])
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.metrics count exceeds total")

    for key, flo, fhi in _METRICS_FLOAT_BOUNDS:
        if not _is_finite_number(m.get(key), lo=flo, hi=fhi):
            _fail("REPORT_SEAL_MISMATCH", f"report.metrics.{key} out of domain")

    if exp_verdict == "PASS":
        for hw_key in ("hardware_start", "hardware_end"):
            hw_snap = report[hw_key]
            if (
                hw_snap["gpu_name"] != GPU_NAME
                or not math.isclose(
                    float(hw_snap["nvml_vram_total_mib"]),
                    T4_MEMORY_TOTAL_MIB,
                    abs_tol=1.0,
                    rel_tol=0.0,
                )
                or float(hw_snap["cuda_mem_get_info_total_mib"])
                > float(hw_snap["nvml_vram_total_mib"]) + 1.0
                or abs(float(hw_snap["enforced_power_cap_w"]) - T4_POWER_LIMIT_W)
                > T4_POWER_LIMIT_TOL_W
            ):
                _fail("REPORT_SEAL_MISMATCH", "PASS report violates hardware gate")
        if int(m["num_sm"]) != T4_NUM_SM:
            _fail("REPORT_SEAL_MISMATCH", "PASS report violates hardware gate")

        if (
            m["ptxas_all_zero_spill"] is not True
            or int(m["ptxas_total_kernels"]) != len(EXPECTED_PTXAS_KERNELS)
            or int(m["ptxas_zero_spill_kernels"]) != int(m["ptxas_total_kernels"])
            or int(m["ptxas_total_spill_bytes"]) != 0
            or m["runtime_all_zero_local_mem"] is not True
            or int(m["runtime_total_kernels"]) != len(EXPECTED_RUNTIME_KERNELS)
            or int(m["runtime_zero_local_mem_kernels"])
            != int(m["runtime_total_kernels"])
            or int(m["runtime_total_local_bytes"]) != 0
            or int(m["sass_kv_insn_delta"]) != -104
            or int(m["sass_k_insn_delta"]) != -104
            or int(m["sass_kv_rcp_uip"]) != 2
            or int(m["sass_kv_rcp_cn"]) != 0
            or int(m["sass_k_rcp_uip"]) != 2
            or int(m["sass_k_rcp_cn"]) != 0
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS report violates build/SASS gate")

        if (
            m["e42_byte_iso_ok"] is not True
            or int(m["e42_actual_bytes_per_kv"]) != BYTES_PER_KV_E42_ISO
            or float(m["lop3_1bit_unpack_probe_max_err"]) > 0.0
            or int(m["suite1_exactness_pass_cells"])
            != int(m["suite1_exactness_total_cells"])
            or int(m["suite1_exactness_total_cells"]) != len(_EXACTNESS_CASE_KEYS) * 2
            or float(m["suite1_exactness_min_cosine"]) < 0.99999
            or float(m["suite1_exactness_max_abs_err"]) > 1e-3
            or float(m["suite1_uip_raw_blowup_ratio"]) <= 10.0
            or abs(float(m["suite1_cn_g90_norm_ratio"]) - 0.90 * SQRT_PI_OVER_2) > 0.02
            or float(m["suite1_blowup_reduction_factor"]) < 9.5
            or m["suite1_neg_controls_degraded"] is not True
            or int(m["suite1_pack_kv_wins"]) < 29
            or int(m["suite1_pack_kv_total_blocks"]) != 30
            or float(m["suite1_pack_kv_min_ratio"]) <= 1.0
            or float(m["suite1_pack_kv_max_ratio"])
            < float(m["suite1_pack_kv_min_ratio"])
            or int(m["suite1_pack_k_only_wins"]) < 30
            or int(m["suite1_pack_k_only_total_blocks"]) != 30
            or float(m["suite1_pack_k_only_min_ratio"]) <= 1.0
            or float(m["suite1_pack_k_only_max_ratio"])
            < float(m["suite1_pack_k_only_min_ratio"])
            or int(m["suite1_decode_zero_overhead_cells"])
            != int(m["suite1_decode_total_cells"])
            or int(m["suite1_decode_total_cells"])
            != len(DECODE_SEQ_LENS) * len(DECODE_BATCHES)
            or float(m["suite1_decode_min_speedup_ratio"]) <= 0.97
            or float(m["suite1_decode_max_speedup_ratio"]) >= 1.03
            or float(m["suite1_decode_max_speedup_ratio"])
            < float(m["suite1_decode_min_speedup_ratio"])
            or float(m["suite1_mma_vs_popc_m1_min_x"]) <= 1.0
            or float(m["suite1_mma_vs_popc_m16_min_x"]) <= 1.0
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS report violates Suite 1 gate")

        if (
            m["suite2_residency_label"] != "live_32l_synthetic_residency"
            or not math.isclose(
                float(m["suite2_excluded_fp16_embeddings_mib"]),
                FP16_UNTIED_COMBINED_MIB,
                abs_tol=0.5,
                rel_tol=0.0,
            )
            or float(m["suite2_projected_with_fp16_embeddings_mib"])
            <= T4_MEMORY_TOTAL_MIB
            or m["suite2_fits_live_16gb_t4"] is not True
            or m["suite2_zero_host_swap_verified"] is not True
            or float(m["suite2_post_alloc_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
            or float(m["suite2_post_alloc_nvml_used_mib"])
            > float(m["suite2_peak_nvml_used_mib"])
            or float(m["suite2_peak_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
            or float(m["suite2_peak_cuda_used_mib"])
            >= float(hw["cuda_mem_get_info_total_mib"])
            or float(m["suite2_vram_leak_mib"]) > 32.0
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS report violates Suite 2 gate")

        if (
            int(m["suite3_total_real_layers"]) != EXPECTED_TOTAL_REAL_LAYERS
            or float(m["suite3_global_min_cuda_vs_py_parity_cos"]) < 0.99999
            or float(m["suite3_qwen25_1p5b_3a_min_parity_cos"]) < 0.99999
            or float(m["suite3_qwen25_3b_3a_min_parity_cos"]) < 0.99999
            or float(m["suite3_global_min_cuda_vs_py_parity_cos"])
            > float(m["suite3_qwen25_1p5b_3a_min_parity_cos"])
            or float(m["suite3_global_min_cuda_vs_py_parity_cos"])
            > float(m["suite3_qwen25_3b_3a_min_parity_cos"])
            or float(m["suite3_qwen25_1p5b_3a_s4r64_cn90_kl"])
            >= float(m["suite3_qwen25_1p5b_3a_s4r64_uip_kl"])
            or float(m["suite3_qwen25_1p5b_3a_s4r64_cn90_top1"])
            <= float(m["suite3_qwen25_1p5b_3a_s4r64_uip_top1"])
            or float(m["suite3_qwen25_3b_3a_s4r64_cn90_kl"])
            >= float(m["suite3_qwen25_3b_3a_s4r64_uip_kl"])
            or float(m["suite3_qwen25_3b_3a_s4r64_cn90_top1"])
            <= float(m["suite3_qwen25_3b_3a_s4r64_uip_top1"])
            or float(m["suite3_qwen25_1p5b_4k_w0_cos"]) < 0.999
            or float(m["suite3_qwen25_1p5b_2k_w0_cos"]) < 0.999
            or float(m["suite3_qwen25_3b_4k_w0_cos"]) < 0.999
            or float(m["suite3_qwen25_3b_2k_w0_cos"]) < 0.999
            or m["suite3_qwen25_1p5b_4k_cn_g90_verdict"] != "A_BETTER"
            or m["suite3_qwen25_3b_4k_cn_g90_verdict"] != "A_BETTER"
            or int(m["suite3_qwen25_1p5b_4k_cn_g90_wins"]) != _SUITE3B_NUM_WINDOWS
            or int(m["suite3_qwen25_3b_4k_cn_g90_wins"]) != _SUITE3B_NUM_WINDOWS
            or int(m["suite3_qwen25_1p5b_2k_cn_g90_wins"]) != _SUITE3B_NUM_WINDOWS
            or int(m["suite3_qwen25_3b_2k_cn_g90_wins"]) != _SUITE3B_NUM_WINDOWS
            or float(m["suite3_qwen25_1p5b_4k_cn_g90_ppl"])
            >= float(m["suite3_qwen25_1p5b_4k_uip_raw_ppl"])
            or float(m["suite3_qwen25_3b_4k_cn_g90_ppl"])
            >= float(m["suite3_qwen25_3b_4k_uip_raw_ppl"])
            or float(m["suite3_qwen25_1p5b_2k_cn_g90_ppl"])
            >= float(m["suite3_qwen25_1p5b_2k_uip_raw_ppl"])
            or float(m["suite3_qwen25_3b_2k_cn_g90_ppl"])
            >= float(m["suite3_qwen25_3b_2k_uip_raw_ppl"])
            or float(m["suite3_qwen25_1p5b_4k_zero_cold_ppl"])
            <= float(m["suite3_qwen25_1p5b_4k_fp16_ppl"])
            or float(m["suite3_qwen25_3b_4k_zero_cold_ppl"])
            <= float(m["suite3_qwen25_3b_4k_fp16_ppl"])
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS report violates Suite 3 gate")

    caveats_raw = report.get("caveats")
    if (
        not isinstance(caveats_raw, list)
        or not caveats_raw
        or any(not isinstance(c, str) for c in caveats_raw)
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.caveats missing or invalid")
    try:
        exp_caveats = _build_caveats(exp_verdict, report, holds_raw)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        _fail("REPORT_SEAL_MISMATCH", f"report invalid for caveats: {exc}")
    if list(caveats_raw) != exp_caveats:
        _fail(
            "REPORT_SEAL_MISMATCH",
            "report.caveats disagrees with validated report metrics/holds",
        )


# ---------------------------------------------------------------- manifest checks
def _normalize_prose(text: str) -> str:
    """NFKC + zero-width strip + symbol fold in strict O(n) time (no regexes)."""
    norm = unicodedata.normalize("NFKC", text)
    out_chars: list[str] = []
    for ch in norm:
        if ch in _MANIFEST_ZERO_WIDTH_SET:
            continue
        if ch in ("\u2212", "\ufe63", "\uff0d", "\u2010", "\u2011"):
            out_chars.append("-")
        elif ch in ("\uff05", "\ufe6a"):
            out_chars.append("%")
        elif ch in ("\u2044", "\u2215", "\uff0f"):
            out_chars.append("/")
        elif ch in ("\ufe62", "\uff0b"):
            out_chars.append("+")
        elif ch == "\u2192":
            out_chars.append("->")
        elif ch == "\u00d7":
            out_chars.append("x")
        elif ch.isdecimal() and not ch.isascii():
            out_chars.append(str(unicodedata.digit(ch)))
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _skip_ws_back(text: str, pos: int, floor: int) -> int:
    while pos > floor and text[pos - 1].isspace():
        pos -= 1
    return pos


def _skip_ws_fwd(text: str, pos: int, limit: int) -> int:
    while pos < limit and text[pos].isspace():
        pos += 1
    return pos


def _is_sentence_dot_at(text: str, idx: int) -> bool:
    return text[idx] == "." and (idx + 1 >= len(text) or text[idx + 1].isspace())


def _extract_num_before(
    text: str, end: int, floor: int = 0
) -> tuple[str, int, bool] | None:
    """Walk backwards from ``end`` to extract one numeric/grouped token in O(end-floor).

    Supports unspaced grouped separators (``1'191``, ``1\\u2019191``, ``1\\u066c191``,
    ``2,005``), non-breaking Unicode spaces, repeated ``, \\u00a0`` filler, decimals,
    and Unicode leading signs without merging across sentence-final periods.
    """
    if end <= floor or not _is_ascii_digit(text[end - 1]):
        return None
    i = end
    while i > floor and _is_ascii_digit(text[i - 1]):
        i -= 1
    right_len = end - i
    seen_dot = False
    malformed = False
    digits_parts: list[str] = [text[i:end]]

    while i > floor:
        if text[i - 1] == ".":
            if i - 1 > floor and _is_ascii_digit(text[i - 2]):
                if seen_dot:
                    malformed = True
                seen_dot = True
                i -= 1
                d_end = i
                while i > floor and _is_ascii_digit(text[i - 1]):
                    i -= 1
                digits_parts.append(".")
                digits_parts.append(text[i:d_end])
                right_len = d_end - i
                continue
            break

        j = i
        sep_count = 0
        had_ws = False
        had_nb_ws = False
        had_ascii_or_nl_ws = False
        while j > floor:
            ch = text[j - 1]
            if ch in _MANIFEST_GROUP_SEP_SET:
                sep_count += 1
                j -= 1
            elif ch in _MANIFEST_NB_SPACE_SET:
                had_ws = True
                had_nb_ws = True
                j -= 1
            elif ch in _MANIFEST_INLINE_WS_SET or ch in ("\n", "\r", "\v", "\f"):
                had_ws = True
                had_ascii_or_nl_ws = True
                j -= 1
            else:
                break

        if j == i or j <= floor or not _is_ascii_digit(text[j - 1]):
            break

        if sep_count == 0:
            if seen_dot or not had_nb_ws or had_ascii_or_nl_ws or right_len != 3:
                break
        elif had_ws:
            l_end = j
            l_start = j
            while l_start > floor and _is_ascii_digit(text[l_start - 1]):
                l_start -= 1
            left_len = l_end - l_start
            prev_is_sep = (
                l_start > floor and text[l_start - 1] in _MANIFEST_GROUP_SEP_SET
            )
            prev_is_dot = l_start > floor and text[l_start - 1] == "."
            left_is_ident = l_start > floor and _is_word_char(text[l_start - 1])
            multi_or_nb = sep_count > 1 or (had_nb_ws and not had_ascii_or_nl_ws)
            if (
                prev_is_dot
                or left_is_ident
                or not (
                    multi_or_nb or prev_is_sep or (left_len <= 3 and right_len == 3)
                )
            ):
                break
        i = j
        d_end = i
        while i > floor and _is_ascii_digit(text[i - 1]):
            i -= 1
        digits_parts.append(text[i:d_end])
        right_len = d_end - i

    neg_count = 0
    has_sign = False
    sign_pos = i
    while sign_pos > floor and text[sign_pos - 1] in _MANIFEST_SIGN_SET:
        sign_pos -= 1
        has_sign = True
        if text[sign_pos] in _MANIFEST_NEG_SIGN_SET:
            neg_count += 1
    if has_sign and (sign_pos == 0 or not _is_word_char(text[sign_pos - 1])):
        i = sign_pos
        sign_prefix = "-" if (neg_count % 2 == 1) else ""
    else:
        sign_prefix = ""

    if i > 0 and _is_word_char(text[i - 1]):
        return None
    if malformed:
        return ("__MALFORMED__", i, False)
    return (sign_prefix + "".join(reversed(digits_parts)), i, True)


def _extract_pair_before(
    text: str, end: int, floor: int = 0
) -> tuple[str, str, int] | None:
    rhs = _extract_num_before(text, end, floor=floor)
    if rhs is None:
        return None
    num2, start2, _ = rhs
    slash_end = _skip_ws_back(text, start2, floor)
    if slash_end <= floor or text[slash_end - 1] != "/":
        return None
    end1 = _skip_ws_back(text, slash_end - 1, floor)
    lhs = _extract_num_before(text, end1, floor=floor)
    if lhs is None:
        return None
    num1, start1, _ = lhs
    return (num1, num2, start1)


def _extract_num_fwd(text: str, start: int, limit: int) -> tuple[str, int] | None:
    """Walk forward from ``start`` to read one non-negative integer/grouped token."""
    if start >= limit or not _is_ascii_digit(text[start]):
        return None
    i = start
    parts: list[str] = []
    while i < limit and _is_ascii_digit(text[i]):
        i += 1
    parts.append(text[start:i])
    while i < limit:
        j = i
        sep_count = 0
        had_nb = False
        had_ascii = False
        while j < limit:
            ch = text[j]
            if ch in _MANIFEST_GROUP_SEP_SET:
                sep_count += 1
                j += 1
            elif ch in _MANIFEST_NB_SPACE_SET:
                had_nb = True
                j += 1
            elif ch in _MANIFEST_INLINE_WS_SET:
                had_ascii = True
                j += 1
            else:
                break
        if j == i or j >= limit or not _is_ascii_digit(text[j]):
            break
        if sep_count == 0 and (had_ascii or not had_nb):
            break
        if sep_count == 1 and had_ascii:
            d_end = j
            while d_end < limit and _is_ascii_digit(text[d_end]):
                d_end += 1
            if d_end - j != 3:
                break
        d_start = j
        while j < limit and _is_ascii_digit(text[j]):
            j += 1
        parts.append(text[d_start:j])
        i = j
    return ("".join(parts), i)


def _match_word_token_fwd(text: str, pos: int, limit: int) -> tuple[str, int] | None:
    p = _skip_ws_fwd(text, pos, limit)
    if p >= limit or not _is_word_char(text[p]):
        return None
    q = p
    while q < limit and _is_word_char(text[q]):
        q += 1
    return (text[p:q], q)


def _parse_manifest_int(token: str, where: str, label: str) -> int:
    if token == "__MALFORMED__" or "." in token:
        _fail("MANIFEST_MISMATCH", f"{where}: malformed {label} integer {token!r}")
    try:
        return int(token)
    except (ValueError, OverflowError) as exc:
        _fail("MANIFEST_MISMATCH", f"{where}: invalid {label} integer: {exc}")


def _parse_manifest_float(token: str, where: str, label: str) -> float:
    if token == "__MALFORMED__":
        _fail("MANIFEST_MISMATCH", f"{where}: malformed {label} number {token!r}")
    try:
        val = float(token)
    except (ValueError, OverflowError) as exc:
        _fail("MANIFEST_MISMATCH", f"{where}: invalid {label} number: {exc}")
    if not math.isfinite(val):
        _fail("MANIFEST_MISMATCH", f"{where}: non-finite {label} number {token!r}")
    return val


def _find_phrase_hits(text_low: str, phrase: str) -> list[tuple[int, int, int]]:
    """Return disjoint ``(tok_end, phrase_end, floor)`` tuples in strict O(n) time."""
    out: list[tuple[int, int, int]] = []
    n = len(text_low)
    plen = len(phrase)
    floor = 0
    pos = 0
    while pos < n:
        idx = text_low.find(phrase, pos)
        if idx < 0:
            break
        end = idx + plen
        after_ok = end >= n or not _is_word_char(text_low[end])
        before_ws = idx > floor and text_low[idx - 1].isspace()
        if after_ok and before_ws:
            tok_end = _skip_ws_back(text_low, idx, floor)
            out.append((tok_end, end, floor))
            floor = end
        pos = end
    return out


def _build_cn_window_tags(text_low: str) -> tuple[list[int], list[str | None]]:
    """Single O(n) pass recording clause-scoped ``cn_g90`` / ``cn_g100`` markers."""
    n = len(text_low)
    positions: list[int] = [0]
    tags: list[str | None] = [None]
    active: str | None = None
    i = 0
    while i < n:
        ch = text_low[i]
        if ch == ";" or _is_sentence_dot_at(text_low, i):
            if active is not None:
                active = None
                positions.append(i + 1)
                tags.append(None)
            i += 1
            continue
        if ch == "c" and (i == 0 or not _is_word_char(text_low[i - 1])):
            if text_low.startswith("cn_g90", i) and (
                i + 6 >= n or not _is_word_char(text_low[i + 6])
            ):
                active = "cn_g90"
                positions.append(i)
                tags.append(active)
                i += 6
                continue
            if text_low.startswith("cn_g100", i) and (
                i + 7 >= n or not _is_word_char(text_low[i + 7])
            ):
                active = "cn_g100"
                positions.append(i)
                tags.append(active)
                i += 7
                continue
        i += 1
    return (positions, tags)


def _check_prose_blob(where: str, text: str, m: Mapping[str, Any]) -> None:
    """Validate numeric and claim consistency inside one prose string in O(n) time."""
    if _MANIFEST_INVERTED_RATIO_RE.search(_collapse_ws(text)) is not None:
        _fail(
            "MANIFEST_MISMATCH",
            f"{where}: inverted s_cn / uip_raw ratio wording forbidden",
        )
    tl = text.lower()
    n = len(tl)

    pair_specs: tuple[tuple[str, tuple[int, int], str], ...] = (
        (
            "ptxas",
            (int(m["ptxas_zero_spill_kernels"]), int(m["ptxas_total_kernels"])),
            "PTXAS",
        ),
        (
            "runtime",
            (
                int(m["runtime_zero_local_mem_kernels"]),
                int(m["runtime_total_kernels"]),
            ),
            "runtime",
        ),
        (
            "k+v",
            (int(m["suite1_pack_kv_wins"]), int(m["suite1_pack_kv_total_blocks"])),
            "K+V",
        ),
        (
            "k-only",
            (
                int(m["suite1_pack_k_only_wins"]),
                int(m["suite1_pack_k_only_total_blocks"]),
            ),
            "K-only",
        ),
        (
            "zero-decode-overhead",
            (
                int(m["suite1_decode_zero_overhead_cells"]),
                int(m["suite1_decode_total_cells"]),
            ),
            "decode",
        ),
        (
            "zero-overhead",
            (
                int(m["suite1_decode_zero_overhead_cells"]),
                int(m["suite1_decode_total_cells"]),
            ),
            "decode",
        ),
    )
    for phrase, expected_pair, label in pair_specs:
        for tok_end, _, floor in _find_phrase_hits(tl, phrase):
            pair = _extract_pair_before(tl, tok_end, floor=floor)
            if pair is None:
                continue
            a = _parse_manifest_int(pair[0], where, label)
            b = _parse_manifest_int(pair[1], where, label)
            if (a, b) != expected_pair:
                _fail("MANIFEST_MISMATCH", f"{where}: {label} claim {a}/{b}")

    for neg_phrase in ("negative controls", "negative control"):
        for tok_end, _, floor in _find_phrase_hits(tl, neg_phrase):
            cand_end = tok_end
            if tl[max(floor, cand_end - 8) : cand_end] == "degraded" and (
                cand_end - 8 == floor or not _is_word_char(tl[cand_end - 9])
            ):
                cand_end = _skip_ws_back(tl, cand_end - 8, floor)
            pair = _extract_pair_before(tl, cand_end, floor=floor)
            if pair is None:
                continue
            a = _parse_manifest_int(pair[0], where, "negative control")
            b = _parse_manifest_int(pair[1], where, "negative control")
            if (a, b) != (3, 3):
                _fail("MANIFEST_MISMATCH", f"{where}: negative control claim {a}/{b}")

    pos = 0
    floor = 0
    while pos < n:
        idx = tl.find("b/kv", pos)
        if idx < 0:
            break
        end = idx + 4
        if end >= n or not _is_word_char(tl[end]):
            tok_end = _skip_ws_back(tl, idx, floor)
            num = _extract_num_before(tl, tok_end, floor=floor)
            if num is not None:
                val = _parse_manifest_float(num[0], where, "B/kv")
                if not math.isclose(
                    val,
                    float(m["e42_actual_bytes_per_kv"]),
                    abs_tol=1e-6,
                    rel_tol=0.0,
                ):
                    _fail("MANIFEST_MISMATCH", f"{where}: B/kv claim {num[0]!r}")
            floor = end
        pos = end

    exp_layers = int(m["suite3_total_real_layers"])
    for layer_phrase in (
        "real layers",
        "real transformer layers",
        "real qwen2.5 layers",
    ):
        for tok_end, _, fl in _find_phrase_hits(tl, layer_phrase):
            num = _extract_num_before(tl, tok_end, floor=fl)
            if num is None:
                continue
            val_i = _parse_manifest_int(num[0], where, "layers")
            if val_i != exp_layers:
                _fail("MANIFEST_MISMATCH", f"{where}: layers claim {val_i}")

    exp_emb = float(m["suite2_excluded_fp16_embeddings_mib"])
    pos = 0
    floor = 0
    while pos < n:
        idx = tl.find("mib", pos)
        if idx < 0:
            break
        end = idx + 3
        if end >= n or not _is_word_char(tl[end]):
            cur = _match_word_token_fwd(tl, end, n)
            if cur is not None and cur[0] == "of":
                cur = _match_word_token_fwd(tl, cur[1], n)
            if cur is not None and cur[0] == "untied":
                cur = _match_word_token_fwd(tl, cur[1], n)
            if cur is not None and cur[0] == "fp16":
                w_target = _match_word_token_fwd(tl, cur[1], n)
                if w_target is not None and w_target[0] in (
                    "embed_tokens",
                    "embeddings",
                ):
                    tok_end = _skip_ws_back(tl, idx, floor)
                    num = _extract_num_before(tl, tok_end, floor=floor)
                    if num is not None:
                        val = _parse_manifest_float(
                            num[0], where, "excluded embeddings"
                        )
                        if not math.isclose(val, exp_emb, abs_tol=0.1, rel_tol=0.0):
                            _fail(
                                "MANIFEST_MISMATCH",
                                f"{where}: excluded embeddings claim {num[0]!r}",
                            )
                    floor = w_target[1]
        pos = end

    pos = 0
    floor = 0
    while pos < n:
        idx = tl.find("w", pos)
        if idx < 0:
            break
        end = idx + 1
        prev_ok = idx > 0 and (_is_ascii_digit(tl[idx - 1]) or tl[idx - 1].isspace())
        next_ok = end < n and tl[end].isspace()
        if prev_ok and next_ok:
            w1 = _match_word_token_fwd(tl, end, n)
            if w1 is not None and w1[0] in ("fleet", "speculative"):
                w2 = _match_word_token_fwd(tl, w1[1], n)
                if w2 is not None and w2[0] == "watt":
                    w2 = _match_word_token_fwd(tl, w2[1], n)
                if w2 is not None and w2[0] == "credit":
                    tok_end = _skip_ws_back(tl, idx, floor)
                    num = _extract_num_before(tl, tok_end, floor=floor)
                    if num is not None:
                        val = _parse_manifest_float(num[0], where, "watt credit")
                        if val != 0.0:
                            _fail(
                                "MANIFEST_MISMATCH",
                                f"{where}: non-zero watt credit claim {num[0]!r}",
                            )
                    floor = w2[1]
        pos = end

    exp_sass = int(m["sass_kv_insn_delta"])
    for sass_phrase in ("sass insns", "sass insn"):
        for tok_end, _, fl in _find_phrase_hits(tl, sass_phrase):
            num = _extract_num_before(tl, tok_end, floor=fl)
            if num is None:
                continue
            val_i = _parse_manifest_int(num[0], where, "SASS delta")
            if val_i != exp_sass:
                _fail("MANIFEST_MISMATCH", f"{where}: SASS delta claim {val_i}")

    exp_rcp = (int(m["sass_kv_rcp_uip"]), int(m["sass_kv_rcp_cn"]))
    pos = 0
    while pos < n:
        idx = tl.find("rcp", pos)
        if idx < 0:
            break
        end = idx + 3
        before_ok = idx == 0 or not _is_word_char(tl[idx - 1])
        after_ok = end < n and tl[end].isspace()
        if before_ok and after_ok:
            p1 = _skip_ws_fwd(tl, end, n)
            n1 = _extract_num_fwd(tl, p1, n)
            if n1 is not None:
                pa = _skip_ws_fwd(tl, n1[1], n)
                if tl.startswith("->", pa):
                    p2 = _skip_ws_fwd(tl, pa + 2, n)
                    n2 = _extract_num_fwd(tl, p2, n)
                    if n2 is not None:
                        a = _parse_manifest_int(n1[0], where, "RCP")
                        b = _parse_manifest_int(n2[0], where, "RCP")
                        if (a, b) != exp_rcp:
                            _fail("MANIFEST_MISMATCH", f"{where}: RCP claim {a}->{b}")
                        pos = n2[1]
                        continue
        pos = end

    tag_positions, tag_values = _build_cn_window_tags(tl)
    tag_idx = 0
    exp_cn90_wins = int(m["suite3_qwen25_1p5b_4k_cn_g90_wins"])
    win_hits: list[tuple[int, int, int]] = []
    pos = 0
    floor = 0
    while pos < n:
        idx = tl.find("window", pos)
        if idx < 0:
            break
        end = idx + 6
        if end < n and tl[end] == "s":
            end += 1
        after_ok = end >= n or not _is_word_char(tl[end])
        before_ws = idx > floor and tl[idx - 1].isspace()
        if after_ok and before_ws:
            win_hits.append((_skip_ws_back(tl, idx, floor), end, floor))
            floor = end
        pos = end
    for tok_end, w_end, fl in win_hits:
        pair = _extract_pair_before(tl, tok_end, floor=fl)
        if pair is None:
            continue
        w_num = _parse_manifest_int(pair[0], where, "windows")
        w_den = _parse_manifest_int(pair[1], where, "windows")
        if w_den != _SUITE3B_NUM_WINDOWS or not (0 <= w_num <= w_den):
            _fail("MANIFEST_MISMATCH", f"{where}: windows claim {w_num}/{w_den}")
        while (
            tag_idx + 1 < len(tag_positions) and tag_positions[tag_idx + 1] <= tok_end
        ):
            tag_idx += 1
        active_tag = tag_values[tag_idx]
        if active_tag == "cn_g90" and (w_num, w_den) != (
            exp_cn90_wins,
            _SUITE3B_NUM_WINDOWS,
        ):
            _fail("MANIFEST_MISMATCH", f"{where}: cn_g90 windows claim {w_num}/{w_den}")
        if active_tag == "cn_g100" and (w_num, w_den) != (5, _SUITE3B_NUM_WINDOWS):
            _fail(
                "MANIFEST_MISMATCH",
                f"{where}: cn_g100 3B 4K windows claim {w_num}/{w_den}",
            )
        aw1 = _match_word_token_fwd(tl, w_end, n)
        if (
            aw1 is not None
            and (
                (aw1[0] == "end" and tl.startswith("-to-end", aw1[1]))
                or (
                    aw1[0] == "ppl"
                    and (aw2 := _match_word_token_fwd(tl, aw1[1], n)) is not None
                    and aw2[0] == "rescue"
                )
            )
            and (w_num, w_den) != (exp_cn90_wins, _SUITE3B_NUM_WINDOWS)
        ):
            _fail("MANIFEST_MISMATCH", f"{where}: cn_g90 windows claim {w_num}/{w_den}")

    m1_pct = 100.0 * float(m["suite2_m1_live_vs_projected"])
    m16_pct = 100.0 * float(m["suite2_m16_live_vs_projected"])
    for tok_end, _, fl in _find_phrase_hits(tl, "of projected"):
        cur_end = tok_end
        while cur_end > fl:
            if tl[cur_end - 1] not in _MANIFEST_PCT_SCALES:
                break
            scale = _MANIFEST_PCT_SCALES[tl[cur_end - 1]]
            num_end = _skip_ws_back(tl, cur_end - 1, fl)
            num = _extract_num_before(tl, num_end, floor=fl)
            if num is None:
                break
            val_pct = _parse_manifest_float(num[0], where, "live/projected pct") * scale
            if not (
                math.isclose(val_pct, m1_pct, abs_tol=0.05, rel_tol=0.0)
                or math.isclose(val_pct, m16_pct, abs_tol=0.05, rel_tol=0.0)
            ):
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}: live/projected pct claim {num[0]!r}",
                )
            ws_before = _skip_ws_back(tl, num[1], fl)
            if (
                ws_before >= fl + 3
                and tl[ws_before - 3 : ws_before] == "and"
                and (ws_before - 3 == fl or not _is_word_char(tl[ws_before - 4]))
            ):
                cur_end = _skip_ws_back(tl, ws_before - 3, fl)
                continue
            break


def _check_manifest_prose(manifest: Mapping[str, Any], m: Mapping[str, Any]) -> None:
    title = _normalize_prose(_req_str(manifest, "title", "$manifest"))
    if _MANIFEST_TITLE_FORBIDDEN_RE.search(_collapse_ws(title)) is not None:
        _fail(
            "MANIFEST_MISMATCH", f"$manifest.title contains forbidden claim: {title!r}"
        )

    policy = _req_dict(manifest, "policy", "$manifest")
    cross = _req_dict(manifest, "cross_references", "$manifest")
    analyzer = _req_dict(manifest, "companion_analyzer", "$manifest")
    raw_list = _req_list(manifest, "raw_receipts", "$manifest")

    prose_blobs: list[tuple[str, str]] = [
        ("$manifest.title", title),
        (
            "$manifest.policy.selection_policy",
            _normalize_prose(_req_str(policy, "selection_policy", "$manifest.policy")),
        ),
        (
            "$manifest.companion_analyzer.notes",
            _normalize_prose(
                _req_str(analyzer, "notes", "$manifest.companion_analyzer")
            ),
        ),
    ]
    for ck, cv in cross.items():
        if isinstance(cv, str):
            prose_blobs.append(
                (f"$manifest.cross_references.{ck}", _normalize_prose(cv))
            )
    for idx, entry in enumerate(raw_list):
        if isinstance(entry, Mapping) and isinstance(
            entry.get("public_release_changes"), str
        ):
            prose_blobs.append(
                (
                    f"$manifest.raw_receipts[{idx}].public_release_changes",
                    _normalize_prose(entry["public_release_changes"]),
                )
            )

    for where, text in prose_blobs:
        _check_prose_blob(where, text, m)

    sel = _normalize_prose(_req_str(policy, "selection_policy", "$manifest.policy"))
    if "e42_1bit_unbiased_1m_t4_receipt.json" not in sel and (
        "predecessor_provenance_note_disclosure" not in cross
        or "e42_1bit_unbiased_1m_t4_receipt.json"
        not in _normalize_prose(str(cross["predecessor_provenance_note_disclosure"]))
    ):
        _fail(
            "MANIFEST_MISMATCH",
            "$manifest must disclose benign predecessor provenance note referencing "
            "e42_1bit_unbiased_1m_t4_receipt.json",
        )


def validate_bundle_manifest(
    manifest: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    receipt_file_bytes: int | None = None,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
) -> None:
    """Cross-check ``BUNDLE_MANIFEST.json`` against a sealed E50 report and disk files."""
    _verify_report_seal(report, require_present=True)
    if not isinstance(manifest, Mapping):
        _fail("NOT_OBJECT", "manifest must be a mapping")
    _scan_doc(manifest, "$manifest")

    if _req_str(manifest, "schema", "$manifest") != MANIFEST_SCHEMA:
        _fail("MANIFEST_MISMATCH", "manifest.schema mismatch")
    if _req_str(manifest, "bundle_id", "$manifest") != EXPECTED_BUNDLE_ID:
        _fail("MANIFEST_MISMATCH", "manifest.bundle_id mismatch")
    _req_utc(manifest, "generated_utc", "$manifest")

    policy = _req_dict(manifest, "policy", "$manifest")
    if _req_str(policy, "classification", "$manifest.policy") != (
        "PUBLIC_REPRODUCIBILITY_BUNDLE"
    ):
        _fail("MANIFEST_MISMATCH", "manifest.policy.classification mismatch")
    if _req_str(policy, "license", "$manifest.policy") != "Apache-2.0":
        _fail("MANIFEST_MISMATCH", "manifest.policy.license mismatch")

    bdocs = _req_list(manifest, "bundle_documents", "$manifest")
    if bdocs != [BUNDLED_MANIFEST_NAME, BUNDLED_README_NAME]:
        _fail("MANIFEST_MISMATCH", f"manifest.bundle_documents unexpected: {bdocs!r}")

    raw_list = _req_list(manifest, "raw_receipts", "$manifest")
    if len(raw_list) != 1 or not isinstance(raw_list[0], Mapping):
        _fail("MANIFEST_MISMATCH", "manifest.raw_receipts must contain exactly 1 entry")
    rec = raw_list[0]
    rwhere = "$manifest.raw_receipts[0]"
    if _req_str(rec, "filename", rwhere) != BUNDLED_RECEIPT_NAME:
        _fail("MANIFEST_MISMATCH", f"{rwhere}.filename mismatch")
    if _req_str(rec, "bundled_path", rwhere) != f"receipts/{BUNDLED_RECEIPT_NAME}":
        _fail("MANIFEST_MISMATCH", f"{rwhere}.bundled_path mismatch")
    rec_bytes = _req_int(rec, "bytes", rwhere, lo=1)
    if receipt_file_bytes is not None and rec_bytes != receipt_file_bytes:
        _fail(
            "MANIFEST_MISMATCH",
            f"{rwhere}.bytes={rec_bytes} != actual {receipt_file_bytes}",
        )
    rec_sha = _req_sha256(rec, "sha256", rwhere)
    orig_sha = _req_sha256(rec, "original_verbatim_file_sha256", rwhere)
    if report["receipt_file_sha256"] is not None:
        _check_pin(f"{rwhere}.sha256", str(report["receipt_file_sha256"]), rec_sha)
        _check_pin(
            f"{rwhere}.original_verbatim_file_sha256",
            str(report["receipt_file_sha256"]),
            orig_sha,
        )
    if _req_int(rec, "original_verbatim_bytes", rwhere, lo=1) != rec_bytes:
        _fail("MANIFEST_MISMATCH", f"{rwhere}.original_verbatim_bytes mismatch")
    _check_pin(
        f"{rwhere}.embedded_receipt_sha256",
        str(report["receipt_sha256"]),
        _req_sha256(rec, "embedded_receipt_sha256", rwhere),
    )
    _check_pin(
        f"{rwhere}.recorded_cuda_source_sha256",
        str(report["cuda_source_sha256"]),
        _req_sha256(rec, "recorded_cuda_source_sha256", rwhere),
    )
    _check_pin(
        f"{rwhere}.recorded_receipt_script_sha256",
        str(report["script_sha256"]),
        _req_sha256(rec, "recorded_receipt_script_sha256", rwhere),
    )
    if _req_str(rec, "recorded_script_sha256_source", rwhere) != str(
        report["script_sha256_source"]
    ):
        _fail("MANIFEST_MISMATCH", f"{rwhere}.recorded_script_sha256_source mismatch")
    _check_pin(
        f"{rwhere}.recorded_script_sha256",
        EXPECTED_UNBUNDLED_SCRIPT_SHA256,
        _req_sha256(rec, "recorded_script_sha256", rwhere),
    )
    if _req_list(rec, "redacted_fields", rwhere) != []:
        _fail("MANIFEST_MISMATCH", f"{rwhere}.redacted_fields must be empty")

    rd_entry = _req_dict(manifest, "readme_document", "$manifest")
    rd_bytes = _req_int(rd_entry, "bytes", "$manifest.readme_document", lo=1)
    rd_sha = _req_sha256(rd_entry, "sha256", "$manifest.readme_document")
    if _req_str(rd_entry, "bundled_path", "$manifest.readme_document") != (
        BUNDLED_README_NAME
    ):
        _fail("MANIFEST_MISMATCH", "manifest.readme_document.bundled_path mismatch")
    if readme_path is not None:
        actual_sha, actual_bytes, _ = load_file_sha256(readme_path)
        if actual_bytes != rd_bytes or not hmac.compare_digest(actual_sha, rd_sha):
            _fail(
                "MANIFEST_MISMATCH",
                f"README.md mismatch: manifest=({rd_bytes}, {rd_sha}) vs "
                f"actual=({actual_bytes}, {actual_sha})",
            )

    an = _req_dict(manifest, "companion_analyzer", "$manifest")
    an_rel = _req_str(an, "repo_relative_path", "$manifest.companion_analyzer")
    if an_rel != COMPANION_ANALYZER_REL.as_posix():
        _fail("MANIFEST_MISMATCH", "manifest.companion_analyzer path mismatch")
    an_bytes = _req_int(an, "bytes", "$manifest.companion_analyzer", lo=1)
    an_sha = _req_sha256(an, "sha256", "$manifest.companion_analyzer")
    if analyzer_path is not None:
        actual_sha, actual_bytes, _ = load_file_sha256(analyzer_path)
        if actual_bytes != an_bytes or not hmac.compare_digest(actual_sha, an_sha):
            _fail(
                "MANIFEST_MISMATCH",
                f"{an_rel} mismatch: manifest=({an_bytes}, {an_sha}) vs "
                f"actual=({actual_bytes}, {actual_sha})",
            )
    ts_rel = _req_str(an, "test_suite", "$manifest.companion_analyzer")
    if ts_rel != COMPANION_TEST_SUITE_REL.as_posix():
        _fail("MANIFEST_MISMATCH", "manifest.companion_analyzer.test_suite mismatch")
    ts_bytes = _req_int(an, "test_suite_bytes", "$manifest.companion_analyzer", lo=1)
    ts_sha = _req_sha256(an, "test_suite_sha256", "$manifest.companion_analyzer")
    if test_suite_path is not None:
        actual_sha, actual_bytes, _ = load_file_sha256(test_suite_path)
        if actual_bytes != ts_bytes or not hmac.compare_digest(actual_sha, ts_sha):
            _fail(
                "MANIFEST_MISMATCH",
                f"{ts_rel} mismatch: manifest=({ts_bytes}, {ts_sha}) vs "
                f"actual=({actual_bytes}, {actual_sha})",
            )

    m = report["metrics"]
    hm = _req_dict(manifest, "headline_verified_metrics", "$manifest")
    hwhere = "$manifest.headline_verified_metrics"
    if _req_str(hm, "status", hwhere) != str(report["status"]):
        _fail("MANIFEST_MISMATCH", f"{hwhere}.status mismatch")
    if not _is_exact_zero_number(hm.get("fleet_watt_credit_w")) or not (
        _is_exact_zero_number(hm.get("speculative_watt_credit_w"))
    ):
        _fail("MANIFEST_MISMATCH", f"{hwhere}: watt credits must be exact 0.0")
    exact_int_map: tuple[tuple[str, str], ...] = (
        ("ptxas_zero_spill_kernels", "ptxas_zero_spill_kernels"),
        ("ptxas_total_kernels", "ptxas_total_kernels"),
        ("runtime_zero_local_mem_kernels", "runtime_zero_local_mem_kernels"),
        ("runtime_total_kernels", "runtime_total_kernels"),
        ("sass_kv_insn_delta", "sass_kv_insn_delta"),
        ("sass_k_insn_delta", "sass_k_insn_delta"),
        ("sass_kv_rcp_uip", "sass_kv_rcp_uip"),
        ("sass_kv_rcp_cn", "sass_kv_rcp_cn"),
        ("e42_actual_bytes_per_kv", "e42_actual_bytes_per_kv"),
        ("suite1_pack_kv_wins", "suite1_pack_kv_wins"),
        ("suite1_pack_kv_total_blocks", "suite1_pack_kv_total_blocks"),
        ("suite1_pack_k_only_wins", "suite1_pack_k_only_wins"),
        ("suite1_pack_k_only_total_blocks", "suite1_pack_k_only_total_blocks"),
        ("suite1_decode_zero_overhead_cells", "suite1_decode_zero_overhead_cells"),
        ("suite1_decode_total_cells", "suite1_decode_total_cells"),
        ("suite3_total_real_layers", "suite3_total_real_layers"),
        ("suite3_qwen25_1p5b_4k_cn_g90_wins", "suite3_qwen25_1p5b_4k_cn_g90_wins"),
        ("suite3_qwen25_3b_4k_cn_g90_wins", "suite3_qwen25_3b_4k_cn_g90_wins"),
        ("suite3_qwen25_1p5b_2k_cn_g90_wins", "suite3_qwen25_1p5b_2k_cn_g90_wins"),
        ("suite3_qwen25_3b_2k_cn_g90_wins", "suite3_qwen25_3b_2k_cn_g90_wins"),
    )
    for hm_k, m_k in exact_int_map:
        if _req_int(hm, hm_k, hwhere) != int(m[m_k]):
            _fail("MANIFEST_MISMATCH", f"{hwhere}.{hm_k} mismatch")

    float_tol_map: tuple[tuple[str, str, float], ...] = (
        ("suite1_exactness_min_cosine", "suite1_exactness_min_cosine", 1e-7),
        ("suite1_blowup_reduction_factor", "suite1_blowup_reduction_factor", 1e-3),
        ("suite1_decode_min_speedup_ratio", "suite1_decode_min_speedup_ratio", 1e-4),
        ("suite1_decode_max_speedup_ratio", "suite1_decode_max_speedup_ratio", 1e-4),
        ("suite2_post_alloc_nvml_used_mib", "suite2_post_alloc_nvml_used_mib", 0.01),
        ("suite2_peak_nvml_used_mib", "suite2_peak_nvml_used_mib", 0.01),
        (
            "suite2_excluded_fp16_embeddings_mib",
            "suite2_excluded_fp16_embeddings_mib",
            0.01,
        ),
        (
            "suite2_projected_with_fp16_embeddings_mib",
            "suite2_projected_with_fp16_embeddings_mib",
            0.05,
        ),
        ("suite2_m1_live_ms", "suite2_m1_live_ms", 0.01),
        ("suite2_m1_live_tok_s", "suite2_m1_live_tok_s", 0.01),
        ("suite2_m16_live_ms", "suite2_m16_live_ms", 0.01),
        ("suite2_m16_live_tok_s", "suite2_m16_live_tok_s", 0.01),
        (
            "suite3_global_min_cuda_vs_py_parity_cos",
            "suite3_global_min_cuda_vs_py_parity_cos",
            1e-7,
        ),
        (
            "suite3_qwen25_1p5b_4k_uip_raw_ppl",
            "suite3_qwen25_1p5b_4k_uip_raw_ppl",
            1e-4,
        ),
        ("suite3_qwen25_1p5b_4k_cn_g90_ppl", "suite3_qwen25_1p5b_4k_cn_g90_ppl", 1e-4),
        ("suite3_qwen25_3b_4k_uip_raw_ppl", "suite3_qwen25_3b_4k_uip_raw_ppl", 1e-4),
        ("suite3_qwen25_3b_4k_cn_g90_ppl", "suite3_qwen25_3b_4k_cn_g90_ppl", 1e-4),
        (
            "suite3_qwen25_1p5b_2k_uip_raw_ppl",
            "suite3_qwen25_1p5b_2k_uip_raw_ppl",
            1e-4,
        ),
        ("suite3_qwen25_1p5b_2k_cn_g90_ppl", "suite3_qwen25_1p5b_2k_cn_g90_ppl", 1e-4),
        ("suite3_qwen25_3b_2k_uip_raw_ppl", "suite3_qwen25_3b_2k_uip_raw_ppl", 1e-4),
        ("suite3_qwen25_3b_2k_cn_g90_ppl", "suite3_qwen25_3b_2k_cn_g90_ppl", 1e-4),
    )
    for hm_k, m_k, tol in float_tol_map:
        if not math.isclose(
            _req_float(hm, hm_k, hwhere), float(m[m_k]), abs_tol=tol, rel_tol=0.0
        ):
            _fail("MANIFEST_MISMATCH", f"{hwhere}.{hm_k} mismatch")
    if _req_str(hm, "suite3_qwen25_3b_4k_cn_g100_verdict", hwhere) != str(
        m["suite3_qwen25_3b_4k_cn_g100_verdict"]
    ):
        _fail(
            "MANIFEST_MISMATCH",
            f"{hwhere}.suite3_qwen25_3b_4k_cn_g100_verdict mismatch",
        )

    _check_manifest_prose(manifest, m)


# ---------------------------------------------------------------- top-level API
def validate_e50_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    receipt_file_bytes: int | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    script_sha256_actual: str | None = None,
    expected_script_sha256: str | None = None,
    cuda_source_sha256_actual: str | None = None,
    expected_cuda_source_sha256: str | None = None,
    readme_sha256_actual: str | None = None,
    expected_readme_sha256: str | None = None,
    manifest_doc: Mapping[str, Any] | None = None,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
    manifest_verified: bool = False,
    root_sha256sums_verified: bool = False,
) -> dict[str, Any]:
    """Validate an E50 K1V1 s_cn 1M sm_75 receipt independently and fail closed."""
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "E50 receipt must be a mapping")
    _scan_doc(doc, "$e50")
    _req_exact_keys(doc, _TOP_FIELDS, "$e50")

    holds: list[str] = []

    if _req_str(doc, "experiment", "$e50") != E50_EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"unexpected experiment {doc['experiment']!r}")
    timestamp_utc = _req_utc(doc, "timestamp_utc", "$e50")

    sim_only = _req_bool(doc, "simulation_only", "$e50")
    if sim_only:
        holds.append("E50_SIMULATION_ONLY")

    watt_credit = _req_float(doc, "fleet_watt_credit_w", "$e50")
    if watt_credit != 0.0:
        _fail("WATT_CREDIT_NONZERO", f"$e50.fleet_watt_credit_w={watt_credit!r}")

    status = _req_str(doc, "status", "$e50")
    if status != "OK":
        holds.append("E50_STATUS_NOT_OK")

    script_sha = _req_sha256(doc, "script_sha256", "$e50")
    script_sha_src = _req_str(doc, "script_sha256_source", "$e50")
    if script_sha_src not in _VALID_SCRIPT_SHA_SOURCES:
        _fail(
            "BAD_SCRIPT_SOURCE", f"unexpected script_sha256_source {script_sha_src!r}"
        )

    seal = _req_sha256(doc, "receipt_sha256", "$e50")
    computed_seal = canonical_sha256(doc, "receipt_sha256")
    if not hmac.compare_digest(computed_seal, seal):
        _fail("BAD_SELF_SEAL", f"E50 expected seal {computed_seal}, got {seal}")

    sw = _req_dict(doc, "software", "$e50")
    _req_exact_keys(sw, _SOFTWARE_FIELDS, "$e50.software")
    sw_out = {
        "python": _req_str(sw, "python", "$e50.software"),
        "torch": _req_str(sw, "torch", "$e50.software"),
        "cuda_runtime": _req_str(sw, "cuda_runtime", "$e50.software"),
    }

    hw_start = _validate_telemetry_snapshot(
        _req_dict(doc, "hardware_start", "$e50"),
        "$e50.hardware_start",
        holds,
        expect_native=False,
    )
    hw_end = _validate_telemetry_snapshot(
        _req_dict(doc, "hardware_end", "$e50"),
        "$e50.hardware_end",
        holds,
        expect_native=True,
    )
    wall_s = _req_float(doc, "total_wall_s", "$e50", lo=0.01, hi=1e6)

    build_m = _validate_build_and_spill(
        _req_dict(doc, "cuda_build_and_spill_proof", "$e50"), holds
    )
    cuda_sha = str(build_m["cuda_src_sha256"])

    if script_sha_src == "cuda_src_fallback" and not hmac.compare_digest(
        script_sha, cuda_sha
    ):
        _fail(
            "CONTRADICTORY_SCRIPT_SHA",
            f"script_sha256_source='cuda_src_fallback' but "
            f"script_sha256={script_sha} != cuda_src_sha256={cuda_sha}",
        )

    if receipt_file_sha256 is not None:
        if _SHA_RE.fullmatch(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", "invalid E50 receipt_file_sha256")
        _check_pin(
            "e50.receipt_file_sha256",
            receipt_file_sha256,
            expected_receipt_file_sha256,
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("MISSING_DIGEST", "e50 receipt_file_sha256 required for pin check")
    _check_pin("e50.receipt_sha256", seal, expected_receipt_sha256)

    if script_sha256_actual is not None:
        if _SHA_RE.fullmatch(script_sha256_actual) is None:
            _fail("BAD_DIGEST", "invalid E50 script_sha256_actual")
        if script_sha_src == "file":
            _check_pin("e50.script_file_sha256", script_sha256_actual, script_sha)
        _check_pin("e50.script_sha256", script_sha256_actual, expected_script_sha256)
    elif expected_script_sha256 is not None:
        if script_sha_src == "file":
            _check_pin("e50.script_sha256", script_sha, expected_script_sha256)
        else:
            _fail(
                "MISSING_DIGEST",
                "e50 script_sha256_actual required when script_sha256_source != 'file'",
            )

    if cuda_source_sha256_actual is not None:
        if _SHA_RE.fullmatch(cuda_source_sha256_actual) is None:
            _fail("BAD_DIGEST", "invalid E50 cuda_source_sha256_actual")
        _check_pin("e50.cuda_source_ast_sha256", cuda_source_sha256_actual, cuda_sha)
        _check_pin(
            "e50.cuda_source_sha256",
            cuda_source_sha256_actual,
            expected_cuda_source_sha256,
        )
    elif expected_cuda_source_sha256 is not None:
        _check_pin("e50.cuda_source_sha256", cuda_sha, expected_cuda_source_sha256)

    if readme_sha256_actual is not None:
        if _SHA_RE.fullmatch(readme_sha256_actual) is None:
            _fail("BAD_DIGEST", "invalid E50 readme_sha256_actual")
        _check_pin("e50.readme_sha256", readme_sha256_actual, expected_readme_sha256)
    elif expected_readme_sha256 is not None:
        _fail("MISSING_DIGEST", "e50 readme_sha256_actual required for pin check")

    s1_m, proj_1m = _validate_suite1(
        _req_dict(doc, "suite1_kernels_and_paired_abba", "$e50"), holds
    )
    s2_m = _validate_suite2(
        _req_dict(doc, "suite2_live_32l_1m_residency", "$e50"), proj_1m, holds
    )
    s3_m, models_out, ds_out = _validate_suite3(
        _req_dict(doc, "suite3_real_llm_compiled_kernel_rescue", "$e50"), holds
    )
    _validate_verdict_summary(
        _req_dict(doc, "verdict_summary", "$e50"), build_m, s1_m, s2_m, s3_m
    )

    unique_holds = sorted(set(holds))
    verdict = "PASS" if not unique_holds else "HOLD"
    effective_manifest_verified = manifest_verified or (manifest_doc is not None)
    body: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "verdict": verdict,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "manifest_verified": effective_manifest_verified,
        "root_sha256sums_verified": root_sha256sums_verified,
        "holds": unique_holds,
        "experiment": E50_EXPERIMENT_ID,
        "timestamp_utc": timestamp_utc,
        "status": status,
        "total_wall_s": wall_s,
        "receipt_file_sha256": receipt_file_sha256,
        "receipt_sha256": seal,
        "script_sha256": script_sha,
        "script_sha256_source": script_sha_src,
        "script_file_sha256": script_sha256_actual,
        "script_verified_on_disk": script_sha256_actual is not None,
        "cuda_source_sha256": cuda_sha,
        "cuda_source_verified_on_disk": cuda_source_sha256_actual is not None,
        "readme_sha256": readme_sha256_actual,
        "software": sw_out,
        "hardware_start": hw_start,
        "hardware_end": hw_end,
        "models": models_out,
        "dataset": ds_out,
        "metrics": {**build_m, **s1_m, **s2_m, **s3_m},
    }
    body["caveats"] = _build_caveats(verdict, body, unique_holds)
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    if manifest_doc is not None:
        validate_bundle_manifest(
            manifest_doc,
            body,
            receipt_file_bytes=receipt_file_bytes,
            readme_path=readme_path,
            analyzer_path=analyzer_path,
            test_suite_path=test_suite_path,
        )
    return body


def validate_bundle_dir(
    bundle_dir: str | os.PathLike[str],
    *,
    pin_archived: bool = False,
    require_manifest: bool = False,
    verify_root_sha256sums: bool = False,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_cuda_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a Bundle 19 directory (with optional manifest and root SHA256SUMS)."""
    bdir = check_regular_directory(bundle_dir)
    rdir = check_regular_directory(bdir / "receipts")
    rec_path = rdir / BUNDLED_RECEIPT_NAME
    doc, fsha, fbytes, _ = load_receipt(rec_path)

    manifest_path = bdir / BUNDLED_MANIFEST_NAME
    manifest_doc: dict[str, Any] | None = None
    manifest_fsha: str | None = None
    readme_path: Path | None = None
    analyzer_path: Path | None = None
    test_suite_path: Path | None = None
    readme_sha: str | None = None
    try:
        os.lstat(manifest_path)
    except FileNotFoundError:
        if require_manifest:
            _fail("MANIFEST_MISSING", f"{manifest_path} not found")
    except OSError as exc:
        _fail("UNREADABLE", f"{manifest_path}: {exc.strerror}")
    else:
        manifest_doc, manifest_fsha, _, _ = load_receipt(manifest_path)
        rd_cand = bdir / BUNDLED_README_NAME
        try:
            os.lstat(rd_cand)
        except FileNotFoundError:
            _fail("MANIFEST_MISMATCH", f"missing required bundle README: {rd_cand}")
        except OSError as exc:
            _fail("UNREADABLE", f"{rd_cand}: {exc.strerror}")
        readme_path = rd_cand
        readme_sha, _, _ = load_file_sha256(readme_path)
        parent = bdir.parent
        an_cand = parent / COMPANION_ANALYZER_REL
        ts_cand = parent / COMPANION_TEST_SUITE_REL
        if an_cand.exists() or an_cand.is_symlink():
            analyzer_path = an_cand
        if ts_cand.exists() or ts_cand.is_symlink():
            test_suite_path = ts_cand

    root_ok = False
    if verify_root_sha256sums:
        if manifest_fsha is None:
            _fail("MANIFEST_MISSING", "root SHA256SUMS verification requires manifest")
        root_ok, readme_path, analyzer_path, test_suite_path, _, _ = (
            _verify_archived_bundle19_root(
                bdir.parent,
                receipt_fsha=fsha,
                manifest_fsha=manifest_fsha,
            )
        )
        readme_sha, _, _ = load_file_sha256(readme_path)

    return validate_e50_receipt(
        doc,
        receipt_file_sha256=fsha,
        receipt_file_bytes=fbytes,
        expected_receipt_file_sha256=(
            EXPECTED_RECEIPT_FILE_SHA256
            if pin_archived
            else expected_receipt_file_sha256
        ),
        expected_receipt_sha256=(
            EXPECTED_RECEIPT_SHA256 if pin_archived else expected_receipt_sha256
        ),
        expected_cuda_source_sha256=(
            EXPECTED_CUDA_SOURCE_SHA256 if pin_archived else expected_cuda_source_sha256
        ),
        readme_sha256_actual=readme_sha,
        manifest_doc=manifest_doc,
        readme_path=readme_path,
        analyzer_path=analyzer_path,
        test_suite_path=test_suite_path,
        manifest_verified=manifest_doc is not None,
        root_sha256sums_verified=root_ok,
    )


def validate_archived_bundle19(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate archived Bundle 19 with all canonical digests and root SHA256SUMS locked."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    return validate_bundle_dir(
        root / BUNDLED_DIR_REL,
        pin_archived=True,
        require_manifest=True,
        verify_root_sha256sums=True,
    )


# ---------------------------------------------------------------- rendering
def render_summary(report: Mapping[str, Any]) -> str:
    """Compact pure-ASCII summary of a sealed E50 validation report."""
    _verify_report_seal(report, require_present=True)
    m = report["metrics"]
    hw = report["hardware_start"]
    lines = [
        f"SILICON E50 K1V1-CN-1M-SM75 {report['verdict']} [{report['mode']}]",
        (
            f"GPU: {hw['gpu_name']} ({hw['enforced_power_cap_w']:.1f} W cap, "
            f"{hw['nvml_vram_total_mib']:.1f} MiB, driver {hw['driver_version']}, "
            f"{m['num_sm']} SMs) | Layout: {m['e42_actual_bytes_per_kv']} B/kv "
            f"E42 byte-iso ({m['suite2_kv_cold_1m_32l_gib']:.3f} GiB @ 1M 32L)"
        ),
        (
            f"Build: PTXAS {m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} "
            f"zero-spill ({m['ptxas_total_spill_bytes']} B spills) | "
            f"Runtime {m['runtime_zero_local_mem_kernels']}/{m['runtime_total_kernels']} "
            f"zero-local | SASS {m['sass_kv_insn_delta']} insns, "
            f"RCP {m['sass_kv_rcp_uip']}->{m['sass_kv_rcp_cn']} (KV & K-only)"
        ),
        (
            f"Suite 1: exactness {m['suite1_exactness_pass_cells']}/"
            f"{m['suite1_exactness_total_cells']} (min cos="
            f"{m['suite1_exactness_min_cosine']:.8f}), blowup reduction "
            f"{m['suite1_blowup_reduction_factor']:.2f}x, neg_ctrl="
            f"{m['suite1_neg_controls_degraded']} | Pack ABBA wins: K+V "
            f"{m['suite1_pack_kv_wins']}/{m['suite1_pack_kv_total_blocks']} "
            f"({m['suite1_pack_kv_min_ratio']:.4f}x..{m['suite1_pack_kv_max_ratio']:.4f}x), "
            f"K-only {m['suite1_pack_k_only_wins']}/{m['suite1_pack_k_only_total_blocks']} "
            f"({m['suite1_pack_k_only_min_ratio']:.4f}x..{m['suite1_pack_k_only_max_ratio']:.4f}x) | "
            f"Decode zero-overhead {m['suite1_decode_zero_overhead_cells']}/"
            f"{m['suite1_decode_total_cells']} "
            f"(uip_raw_ms/s_cn_ms {m['suite1_decode_min_speedup_ratio']:.4f}x-"
            f"{m['suite1_decode_max_speedup_ratio']:.4f}x)"
        ),
        (
            f"Suite 2 ({m['suite2_residency_label']}): post-alloc "
            f"{m['suite2_post_alloc_nvml_used_mib']:.2f} MiB / peak "
            f"{m['suite2_peak_nvml_used_mib']:.2f} MiB NVML "
            f"(free {m['suite2_peak_nvml_free_mib']:.2f} MiB, excluded "
            f"{m['suite2_excluded_fp16_embeddings_mib']:.1f} MiB FP16 emb) | "
            f"Live 32L 1M: M1={m['suite2_m1_live_tok_s']:.2f} tok/s, "
            f"M16={m['suite2_m16_live_tok_s']:.2f} tok/s"
        ),
        (
            f"Suite 3 ({m['suite3_total_real_layers']} real layers, min CUDA-vs-Py cos="
            f"{m['suite3_global_min_cuda_vs_py_parity_cos']:.8f}): "
            f"Qwen2.5-1.5B 4K PPL {m['suite3_qwen25_1p5b_4k_uip_raw_ppl']:.2f}->"
            f"{m['suite3_qwen25_1p5b_4k_cn_g90_ppl']:.2f} "
            f"({m['suite3_qwen25_1p5b_4k_delta_ppl']:+.2f}, "
            f"{m['suite3_qwen25_1p5b_4k_cn_g90_wins']}/8) | "
            f"Qwen2.5-3B 4K PPL {m['suite3_qwen25_3b_4k_uip_raw_ppl']:.2f}->"
            f"{m['suite3_qwen25_3b_4k_cn_g90_ppl']:.2f} "
            f"({m['suite3_qwen25_3b_4k_delta_ppl']:+.2f}, "
            f"{m['suite3_qwen25_3b_4k_cn_g90_wins']}/8)"
        ),
        (
            f"Digests: seal={report['receipt_sha256']} "
            f"cuda={report['cuda_source_sha256']} "
            f"manifest={report['manifest_verified']} "
            f"root_sha256sums={report['root_sha256sums_verified']}"
        ),
        f"Holds: {', '.join(report['holds']) or 'none'}",
        (
            f"Watt credit: fleet {report['fleet_watt_credit_w']} W, "
            f"speculative {report['speculative_watt_credit_w']} W; "
            f"live GPU activation: {report['live_gpu_activation']}"
        ),
    ]
    lines.extend(f"Caveat: {text}" for text in report["caveats"])
    lines.append(f"Report SHA-256: {report['report_sha256']}")
    return "\n".join(lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Pure-ASCII Markdown summary of a sealed E50 validation report."""
    _verify_report_seal(report, require_present=True)
    m = report["metrics"]
    hw = report["hardware_start"]
    lines = [
        f"# SILICON E50 Validation Report -- {report['verdict']}",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Experiment:** `{report['experiment']}`",
        (
            f"- **GPU:** `{hw['gpu_name']}` ({hw['enforced_power_cap_w']:.1f} W cap, "
            f"{m['num_sm']} SMs, driver `{hw['driver_version']}`)"
        ),
        (
            f"- **Layout:** `{m['e42_actual_bytes_per_kv']} B/kv` E42 byte-iso "
            f"(`{m['suite2_kv_cold_1m_32l_gib']:.3f} GiB` @ 32L 1M)"
        ),
        (
            f"- **Manifest Verified:** `{report['manifest_verified']}` | "
            f"**Root SHA256SUMS Verified:** `{report['root_sha256sums_verified']}`"
        ),
        f"- **Holds:** `{', '.join(report['holds']) or 'none'}`",
        (
            f"- **Watt Credit:** fleet `{report['fleet_watt_credit_w']} W`, "
            f"speculative `{report['speculative_watt_credit_w']} W`; "
            f"live GPU activation: `{report['live_gpu_activation']}`"
        ),
        "",
        "| Domain | Key Verified Metric | Value |",
        "|---|---|---|",
        (
            f"| Build | PTXAS / Runtime zero-spill | "
            f"{m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} & "
            f"{m['runtime_zero_local_mem_kernels']}/{m['runtime_total_kernels']} |"
        ),
        (
            f"| SASS | Pack delta (K+V & K-only) | "
            f"{m['sass_kv_insn_delta']} insns, RCP {m['sass_kv_rcp_uip']}->{m['sass_kv_rcp_cn']} |"
        ),
        (
            f"| Suite 1 | Pack ABBA wins (K+V / K-only) | "
            f"{m['suite1_pack_kv_wins']}/{m['suite1_pack_kv_total_blocks']} & "
            f"{m['suite1_pack_k_only_wins']}/{m['suite1_pack_k_only_total_blocks']} |"
        ),
        (
            f"| Suite 1 | Decode `uip_raw_ms / s_cn_ms` (>1.0 = `s_cn` faster) | "
            f"{m['suite1_decode_min_speedup_ratio']:.4f}x-{m['suite1_decode_max_speedup_ratio']:.4f}x "
            f"({m['suite1_decode_zero_overhead_cells']}/{m['suite1_decode_total_cells']} zero-overhead) |"
        ),
        (
            f"| Suite 2 | Post-alloc / peak NVML (MiB) | "
            f"{m['suite2_post_alloc_nvml_used_mib']:.2f} / {m['suite2_peak_nvml_used_mib']:.2f} "
            f"(excluded {m['suite2_excluded_fp16_embeddings_mib']:.1f} MiB FP16 emb) |"
        ),
        (
            f"| Suite 2 | Live 32L 1M tok/s (M=1 / M=16) | "
            f"{m['suite2_m1_live_tok_s']:.2f} / {m['suite2_m16_live_tok_s']:.2f} |"
        ),
        (
            f"| Suite 3A | Min CUDA-vs-Python parity ({m['suite3_total_real_layers']}L) | "
            f"{m['suite3_global_min_cuda_vs_py_parity_cos']:.8f} |"
        ),
        (
            f"| Suite 3B | Qwen2.5-1.5B 4K PPL (`uip_raw` -> `cn_g90`) | "
            f"{m['suite3_qwen25_1p5b_4k_uip_raw_ppl']:.4f} -> "
            f"{m['suite3_qwen25_1p5b_4k_cn_g90_ppl']:.4f} "
            f"({m['suite3_qwen25_1p5b_4k_cn_g90_wins']}/8) |"
        ),
        (
            f"| Suite 3B | Qwen2.5-3B 4K PPL (`uip_raw` -> `cn_g90`) | "
            f"{m['suite3_qwen25_3b_4k_uip_raw_ppl']:.4f} -> "
            f"{m['suite3_qwen25_3b_4k_cn_g90_ppl']:.4f} "
            f"({m['suite3_qwen25_3b_4k_cn_g90_wins']}/8) |"
        ),
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {text}" for text in report["caveats"])
    lines.extend(["", f"**Report SHA-256:** `{report['report_sha256']}`"])
    return "\n".join(lines)


# ---------------------------------------------------------------- atomic output
class _StagedWrite:
    """Sibling temp file staged under an open dir_fd for atomic multi-file commit."""

    __slots__ = (
        "backup_bytes",
        "backup_name",
        "committed",
        "dir_fd",
        "existed",
        "existing_id",
        "path",
        "temp_name",
        "temp_present",
        "written_id",
    )

    def __init__(
        self,
        path: Path,
        dir_fd: int,
        temp_name: str,
        written_id: tuple[int, int],
        *,
        existed: bool,
        existing_id: tuple[int, int] | None,
    ) -> None:
        self.path = path
        self.dir_fd = dir_fd
        self.temp_name = temp_name
        self.written_id = written_id
        self.existed = existed
        self.existing_id = existing_id
        self.backup_name: str | None = None
        self.backup_bytes: bytes | None = None
        self.committed = False
        self.temp_present = True


def _stage_atomic_bytes(
    path: str | os.PathLike[str],
    payload: bytes,
    *,
    inputs: Sequence[str | os.PathLike[str]] = (),
    input_ids: Sequence[tuple[int, int]] = (),
) -> _StagedWrite:
    if os.path.basename(os.fspath(path)) in ("", ".", ".."):
        _fail("BAD_OUTPUT", f"not a file path: {path}")
    target = Path(path)
    temp = f".silicon-e50-{secrets.token_hex(12)}.tmp"
    dir_fd = -1
    temp_created = False
    try:
        protected = set(input_ids)
        with contextlib.suppress(OSError):
            self_stat = os.stat(Path(__file__).resolve())
            protected.add((self_stat.st_dev, self_stat.st_ino))
        for source in inputs:
            info = os.stat(source)
            protected.add((info.st_dev, info.st_ino))
        dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        existed = False
        existing_id: tuple[int, int] | None = None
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
            existing_id = (current.st_dev, current.st_ino)
            if existing_id in protected:
                _fail("OUTPUT_CLOBBERS_INPUT", str(path))
            existed = True
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open(temp, flags, 0o644, dir_fd=dir_fd)
        temp_created = True
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            written = os.fstat(handle.fileno())
        return _StagedWrite(
            target,
            dir_fd,
            temp,
            (written.st_dev, written.st_ino),
            existed=existed,
            existing_id=existing_id,
        )
    except BaseException as exc:
        if temp_created and dir_fd >= 0:
            with contextlib.suppress(OSError):
                os.unlink(temp, dir_fd=dir_fd)
        if dir_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(dir_fd)
        if isinstance(exc, ValidationError):
            raise
        if isinstance(exc, (OSError, TypeError, ValueError)):
            _fail("WRITE_FAILED", f"{path}: {exc}")
        raise


def _backup_existing_for_rollback(entry: _StagedWrite) -> None:
    if not entry.existed:
        return
    bak = f".silicon-e50-bak-{secrets.token_hex(12)}.tmp"
    try:
        os.link(
            entry.path.name,
            bak,
            src_dir_fd=entry.dir_fd,
            dst_dir_fd=entry.dir_fd,
        )
    except OSError:
        fd = os.open(
            entry.path.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=entry.dir_fd,
        )
        with os.fdopen(fd, "rb") as handle:
            entry.backup_bytes = handle.read()
    else:
        entry.backup_name = bak


def _restore_staged_entry(entry: _StagedWrite) -> None:
    if entry.existed:
        if entry.backup_name is not None:
            with contextlib.suppress(OSError):
                os.replace(
                    entry.backup_name,
                    entry.path.name,
                    src_dir_fd=entry.dir_fd,
                    dst_dir_fd=entry.dir_fd,
                )
                entry.backup_name = None
                with contextlib.suppress(OSError):
                    os.fsync(entry.dir_fd)
        elif entry.backup_bytes is not None:
            restore_tmp = f".silicon-e50-rst-{secrets.token_hex(12)}.tmp"
            with contextlib.suppress(OSError):
                flags = (
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
                )
                fd = os.open(restore_tmp, flags, 0o644, dir_fd=entry.dir_fd)
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(entry.backup_bytes)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(
                        restore_tmp,
                        entry.path.name,
                        src_dir_fd=entry.dir_fd,
                        dst_dir_fd=entry.dir_fd,
                    )
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(restore_tmp, dir_fd=entry.dir_fd)
                    raise
                with contextlib.suppress(OSError):
                    os.fsync(entry.dir_fd)
    else:
        with contextlib.suppress(OSError):
            current = os.stat(
                entry.path.name, dir_fd=entry.dir_fd, follow_symlinks=False
            )
            if (current.st_dev, current.st_ino) == entry.written_id:
                os.unlink(entry.path.name, dir_fd=entry.dir_fd)
                with contextlib.suppress(OSError):
                    os.fsync(entry.dir_fd)


def _commit_staged_writes(staged: Sequence[_StagedWrite]) -> None:
    committed: list[_StagedWrite] = []
    last_idx = len(staged) - 1
    try:
        for idx, entry in enumerate(staged):
            try:
                if idx < last_idx and entry.existed:
                    _backup_existing_for_rollback(entry)
                os.replace(
                    entry.temp_name,
                    entry.path.name,
                    src_dir_fd=entry.dir_fd,
                    dst_dir_fd=entry.dir_fd,
                )
            except (OSError, TypeError, ValueError) as exc:
                _fail("WRITE_FAILED", f"{entry.path}: {exc}")
            entry.temp_present = False
            entry.committed = True
            committed.append(entry)
            with contextlib.suppress(OSError):
                os.fsync(entry.dir_fd)
    except BaseException:
        for entry in reversed(committed):
            _restore_staged_entry(entry)
        raise


def _cleanup_staged_writes(staged: Sequence[_StagedWrite]) -> None:
    for entry in staged:
        if entry.dir_fd < 0:
            continue
        if entry.temp_present:
            with contextlib.suppress(OSError):
                os.unlink(entry.temp_name, dir_fd=entry.dir_fd)
                entry.temp_present = False
        if entry.backup_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(entry.backup_name, dir_fd=entry.dir_fd)
                entry.backup_name = None
        with contextlib.suppress(OSError):
            os.close(entry.dir_fd)
            entry.dir_fd = -1


def _write_atomic_bytes(
    path: str | os.PathLike[str],
    payload: bytes,
    *,
    inputs: Sequence[str | os.PathLike[str]] = (),
    input_ids: Sequence[tuple[int, int]] = (),
) -> tuple[int, int]:
    staged = [_stage_atomic_bytes(path, payload, inputs=inputs, input_ids=input_ids)]
    try:
        _commit_staged_writes(staged)
        return staged[0].written_id
    finally:
        _cleanup_staged_writes(staged)


def write_report(
    path: str | os.PathLike[str],
    report: Mapping[str, Any],
    inputs: Sequence[str | os.PathLike[str]] = (),
    input_ids: Sequence[tuple[int, int]] = (),
) -> tuple[int, int]:
    """Atomically replace ``path``; refuse symlinks, non-files, and any input/self file."""
    _verify_report_seal(report, require_present=True)
    try:
        payload = (
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode(
                "ascii"
            )
            + b"\n"
        )
    except (TypeError, ValueError) as exc:
        _fail("WRITE_FAILED", f"{path}: {exc}")
    return _write_atomic_bytes(path, payload, inputs=inputs, input_ids=input_ids)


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
            "Validate SILICON E50 compiled sm_75 1-bit 1M-token single-L2-norm (s_cn) "
            "receipt offline."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help=(
            "validate archived Bundle 19 receipt, BUNDLE_MANIFEST.json, and root "
            "SHA256SUMS.txt with all canonical SHA-256 digests immutably locked"
        ),
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="path to a Bundle 19 directory containing receipts/ and optional BUNDLE_MANIFEST.json",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to a standalone E50 JSON receipt",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="optional path to unbundled E50 script (for --receipt mode only)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="optional BUNDLE_MANIFEST.json path (for --receipt mode only)",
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
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="atomically write the Markdown report to this path",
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
    if args.receipt is None and (args.script is not None or args.manifest is not None):
        parser.error("--script and --manifest can only be used with --receipt")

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
    repo_root = Path(__file__).resolve().parents[2]

    try:
        if (
            args.out is not None
            and args.markdown_out is not None
            and os.path.realpath(args.out) == os.path.realpath(args.markdown_out)
        ):
            _fail(
                "OUTPUT_CLOBBERS_INPUT",
                "--out and --markdown-out must not target the same file",
            )

        input_paths: list[Path] = []
        input_ids: list[tuple[int, int]] = []
        self_analyzer = Path(__file__).resolve()
        _, self_id = _read_regular_file(self_analyzer)
        input_paths.append(self_analyzer)
        input_ids.append(self_id)

        manifest_doc: dict[str, Any] | None = None
        readme_path: Path | None = None
        analyzer_path: Path | None = None
        test_suite_path: Path | None = None
        readme_sha: str | None = None
        script_sha: str | None = None
        cuda_sha: str | None = None
        root_sums_ok = False

        if args.archived:
            bdir = check_regular_directory(repo_root / BUNDLED_DIR_REL)
            rdir = check_regular_directory(bdir / "receipts")
            rec_path = rdir / BUNDLED_RECEIPT_NAME
            manifest_path: Path | None = bdir / BUNDLED_MANIFEST_NAME
            exp_file: str | None = EXPECTED_RECEIPT_FILE_SHA256
            exp_seal: str | None = EXPECTED_RECEIPT_SHA256
            exp_script: str | None = EXPECTED_UNBUNDLED_SCRIPT_SHA256
            exp_cuda: str | None = EXPECTED_CUDA_SOURCE_SHA256
            check_root = True
        elif args.bundle_dir is not None:
            bdir = check_regular_directory(args.bundle_dir)
            rdir = check_regular_directory(bdir / "receipts")
            rec_path = rdir / BUNDLED_RECEIPT_NAME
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
            check_root = False
        else:
            rec_path = Path(args.receipt)
            manifest_path = Path(args.manifest) if args.manifest is not None else None
            exp_file = args.expected_receipt_file_sha256
            exp_seal = args.expected_receipt_sha256
            exp_script = args.expected_script_sha256
            exp_cuda = args.expected_cuda_source_sha256
            check_root = False

        input_paths.append(rec_path)
        doc, fsha, fbytes, rec_id = load_receipt(rec_path)
        input_ids.append(rec_id)

        if args.script is not None:
            sp = Path(args.script)
            input_paths.append(sp)
            script_sha, cuda_sha, sid = load_script_info(sp)
            input_ids.append(sid)

        manifest_fsha: str | None = None
        if manifest_path is not None:
            input_paths.append(manifest_path)
            manifest_doc, manifest_fsha, _, mid = load_receipt(manifest_path)
            input_ids.append(mid)
            if args.bundle_dir is not None:
                cand_rd = manifest_path.parent / BUNDLED_README_NAME
                try:
                    os.lstat(cand_rd)
                except FileNotFoundError:
                    _fail(
                        "MANIFEST_MISMATCH",
                        f"missing required bundle README: {cand_rd}",
                    )
                except OSError as exc:
                    raise ValidationError(
                        "UNREADABLE", f"{cand_rd}: {exc.strerror}"
                    ) from exc
                readme_path = cand_rd
                parent = manifest_path.parent.parent
                an_cand = parent / COMPANION_ANALYZER_REL
                ts_cand = parent / COMPANION_TEST_SUITE_REL
                if an_cand.exists() or an_cand.is_symlink():
                    analyzer_path = an_cand
                if ts_cand.exists() or ts_cand.is_symlink():
                    test_suite_path = ts_cand

        if check_root:
            if manifest_fsha is None:
                _fail("MANIFEST_MISSING", "archived mode requires BUNDLE_MANIFEST.json")
            (
                root_sums_ok,
                readme_path,
                analyzer_path,
                test_suite_path,
                extra_paths,
                extra_ids,
            ) = _verify_archived_bundle19_root(
                repo_root,
                receipt_fsha=fsha,
                manifest_fsha=manifest_fsha,
            )
            input_paths.extend(extra_paths)
            input_ids.extend(extra_ids)
        else:
            for extra in (readme_path, analyzer_path, test_suite_path):
                if extra is not None:
                    _, _, eid = load_file_sha256(extra)
                    input_paths.append(extra)
                    input_ids.append(eid)

        if readme_path is not None:
            readme_sha, _, _ = load_file_sha256(readme_path)

        # Avoid failing archived mode for missing unbundled script (manifest pins it)
        effective_exp_script = None if args.archived else exp_script
        report = validate_e50_receipt(
            doc,
            receipt_file_sha256=fsha,
            receipt_file_bytes=fbytes,
            expected_receipt_file_sha256=exp_file,
            expected_receipt_sha256=exp_seal,
            script_sha256_actual=script_sha,
            expected_script_sha256=effective_exp_script,
            cuda_source_sha256_actual=cuda_sha,
            expected_cuda_source_sha256=exp_cuda,
            readme_sha256_actual=readme_sha,
            manifest_doc=manifest_doc,
            readme_path=readme_path,
            analyzer_path=analyzer_path,
            test_suite_path=test_suite_path,
            manifest_verified=manifest_doc is not None,
            root_sha256sums_verified=root_sums_ok,
        )

        if fmt == "markdown":
            text = render_markdown(report)
        elif fmt == "summary":
            text = render_summary(report)
        else:
            text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)

        json_payload: bytes | None = None
        if args.out is not None:
            _verify_report_seal(report, require_present=True)
            try:
                json_payload = (
                    json.dumps(
                        report, indent=2, sort_keys=True, allow_nan=False
                    ).encode("ascii")
                    + b"\n"
                )
            except (TypeError, ValueError) as exc:
                _fail("WRITE_FAILED", f"{args.out}: {exc}")
        md_payload: bytes | None = None
        if args.markdown_out is not None:
            md_payload = render_markdown(report).encode("ascii") + b"\n"

        staged: list[_StagedWrite] = []
        try:
            if args.out is not None and json_payload is not None:
                staged.append(
                    _stage_atomic_bytes(
                        args.out,
                        json_payload,
                        inputs=input_paths,
                        input_ids=input_ids,
                    )
                )
            if args.markdown_out is not None and md_payload is not None:
                md_ids = list(input_ids)
                for prev in staged:
                    md_ids.append(prev.written_id)
                    if prev.existing_id is not None:
                        md_ids.append(prev.existing_id)
                staged.append(
                    _stage_atomic_bytes(
                        args.markdown_out,
                        md_payload,
                        inputs=input_paths,
                        input_ids=md_ids,
                    )
                )
            payload = text if text.endswith("\n") else text + "\n"
            if not _write(sys.stdout, payload):
                _write(
                    sys.stderr,
                    "ERROR STDOUT: the report could not be written to stdout\n",
                )
                return EXIT_ERROR
            _commit_staged_writes(staged)
        finally:
            _cleanup_staged_writes(staged)
    except ValidationError as exc:
        return _refuse(exc.code, exc.detail, as_json)
    except Exception as exc:  # noqa: BLE001 -- fail closed on unexpected fault
        return _refuse("INTERNAL", f"{type(exc).__name__}: {exc}", as_json)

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
