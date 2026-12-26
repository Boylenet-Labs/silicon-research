"""SILICON E51 + E52: Heterogeneous sigma_perp & Byte-Iso V2-vs-V1 Dissection Validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe, ``mypy --strict`` clean) paired validator for the Operation
SILICON E51 and E52 live cloud Tesla T4 (``sm_75``) receipts packaged in Bundle 20
(``20_colab_t4_hetero_sigma_perp_v2_dissection_e51_e52/``):

  * **SILICON E51 (zero-calibration sigma_perp K3V2+K1V1-s_cn 48 B/kv 768K study):**
    ``25/25`` PTXAS zero-spill + ``25/25`` runtime zero-local-mem ``sm_75`` kernels,
    ``3/3`` exact ``0.0``-error ``lop3`` probes, ``24/24`` CUDA-vs-Python exactness
    cells (``cos >= 0.99999``), ``5/5`` degraded negative controls, ``64`` real
    Qwen2.5 layers preserving the honest split dual-mechanism verdict (CONFIRMED
    4K Passkey NIAH breakthrough ``44/48`` vs byte-iso ``bottom25`` ``37/48``,
    ``p = 0.015625``, and ``47/48`` for ``top50``; FALSIFIED WikiText-2 PPL parity vs
    ``68 B/kv`` ``uniform_k2v2``, ``0/8`` wins on both models), and live 32L ``768K``
    ``live_32l_synthetic_residency`` (``13,878.19 / 15,360.0 MiB`` NVML post-alloc,
    ``2,004.0 MiB`` excluded untied FP16 embeddings disclosed).
  * **SILICON E52 (exact 68 B/kv byte-iso K3V2+K2V2+K1V2 & V2-vs-V1 dissection):**
    ``30/30`` PTXAS zero-spill + ``30/30`` runtime zero-local-mem ``sm_75`` kernels,
    ``3/3`` exact ``0.0``-error ``lop3`` probes, standalone ``e52_k1v2_cn_dequant``
    parity, ``24/24`` exactness cells (``cos >= 0.999998``), ``8/8`` degraded
    negative controls, ``64`` real Qwen2.5 layers confirming ``V1 -> V2`` =
    ``41.24%`` pooled NLL / ``46.15%`` pooled NIAH and ``48/48`` NIAH on all three
    sigma_perp-guided hetero arms while HONESTLY FALSIFYING exact-``68 B/kv`` hetero
    PPL parity vs ``uniform_k2v2`` (``3/16`` and ``0/16`` wins) and ``512K`` paired
    ``ABCCBA`` latency parity (``uniform_k2v2`` faster by ``2.7%-9.9%``), plus live
    32L ``768K`` ``52 B/kv`` ``uniform_k1v2_cn_g90`` residency (``14,638.19 / 15,360.0``
    MiB NVML post-alloc, ``2,004.0 MiB`` excluded untied FP16 embeddings disclosed).
  * **Cross-receipt consistency check:** verifies byte-tight agreement between E51 and
    E52 on shared ``dataset``, ``model_meta``, ``sigma_perp`` layer rankings, and
    shared 4K WikiText-2 arms (``fp16_ref``, ``uniform_k2v2``, ``k1v1_cn_g90``).

Hardening enforced across both receipts:
  * Pure structural OPSEC scanning on both keys and string values (zero private IP or
    hostname literals in source).
  * Recursively immutable module globals (``tuple``, ``frozenset``,
    ``MappingProxyType``), default ``rel_tol=0.0`` in ``_check_close``, exact
    ``(n, min, med, p95, max)`` order-statistic timing polytope in E51 S1/S3 & E52 S1,
    exact ``p95_ms`` recomputation from raw ``iter_ms`` in E52 S3, zero bootstrap CI
    slack with exact support/``1/5000`` grid/unanimous-sign/CI-vs-p locks across E51
    and E52 (per-method, per-model, and pooled ``N=16``), unchained derivations,
    ``fp16_ref`` locks, and exact ``100*k/2048`` ``top1_agree_pct`` grid.
  * Full ``_verify_report_seal`` (supporting both paired ``REPORT_SCHEMA`` and
    single-receipt ``SINGLE_REPORT_SCHEMA``) invoked at entry of ``render_summary``,
    ``render_markdown``, ``write_report``, and ``validate_bundle_manifest`` (which
    requires paired ``REPORT_SCHEMA``), NFKC + Unicode-aware manifest prose checks,
    strict root ``SHA256SUMS.txt`` verification, and embedded CLI with unconditional
    self-clobber guard and atomic retraction.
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
    "BUNDLED_E51_RECEIPT_NAME",
    "BUNDLED_E51_RECEIPT_REL",
    "BUNDLED_E52_RECEIPT_NAME",
    "BUNDLED_E52_RECEIPT_REL",
    "BUNDLED_MANIFEST_NAME",
    "BUNDLED_MANIFEST_REL",
    "BUNDLED_README_NAME",
    "BUNDLED_README_REL",
    "COMPANION_ANALYZER_NAME",
    "COMPANION_ANALYZER_REL",
    "COMPANION_TEST_SUITE_NAME",
    "COMPANION_TEST_SUITE_REL",
    "E51_ALL_HOLD_CODES",
    "E51_EXPERIMENT_ID",
    "E52_ALL_HOLD_CODES",
    "E52_EXPERIMENT_ID",
    "EXIT_ERROR",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXPECTED_BUNDLE_ID",
    "EXPECTED_E51_CUDA_SOURCE_SHA256",
    "EXPECTED_E51_RECEIPT_FILE_SHA256",
    "EXPECTED_E51_RECEIPT_SHA256",
    "EXPECTED_E51_UNBUNDLED_SCRIPT_SHA256",
    "EXPECTED_E52_CUDA_SOURCE_SHA256",
    "EXPECTED_E52_RECEIPT_FILE_SHA256",
    "EXPECTED_E52_RECEIPT_SHA256",
    "EXPECTED_E52_UNBUNDLED_SCRIPT_SHA256",
    "MANIFEST_SCHEMA",
    "MODE",
    "REPORT_SCHEMA",
    "SINGLE_REPORT_SCHEMA",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "check_regular_directory",
    "default_bundle_dir",
    "default_e51_receipt_path",
    "default_e52_receipt_path",
    "default_manifest_path",
    "extract_cuda_source_sha256",
    "load_file_sha256",
    "load_receipt",
    "load_script_info",
    "main",
    "mcnemar_exact_two_sided_p",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "sign_test_exact_two_sided_p",
    "validate_archived_bundle20",
    "validate_bundle20",
    "validate_bundle_dir",
    "validate_bundle_manifest",
    "validate_e51_receipt",
    "validate_e52_receipt",
    "wilcoxon_exact_two_sided",
    "wilson_ci95",
    "write_report",
)

REPORT_SCHEMA = (
    "boylenet.silicon.bundle20.e51_e52_hetero_v2_dissection_validator_report.v1"
)
SINGLE_REPORT_SCHEMA = "boylenet.silicon.e51_e52.single_receipt_validator_report.v1"
MANIFEST_SCHEMA = "boylenet.silicon.bundle_manifest.v1"
EXPECTED_BUNDLE_ID = "BUNDLE-20-CLOUD-T4-E51-E52-HETERO-SIGMA-PERP-V2-DISSECTION"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

E51_EXPERIMENT_ID = "SILICON_E51_HETERO_SIGMA_PERP_K3V2_K1V1_SM75_T4"
E52_EXPERIMENT_ID = "SILICON_E52_BYTE_ISO_K3V2_K1V2_V2_DISSECTION_SM75_T4"

BUNDLED_DIR_REL = Path("20_colab_t4_hetero_sigma_perp_v2_dissection_e51_e52")
BUNDLED_MANIFEST_NAME = "BUNDLE_MANIFEST.json"
BUNDLED_README_NAME = "README.md"
BUNDLED_E51_RECEIPT_NAME = "e51_hetero_sigma_perp_k3v2_k1v1_sm75_t4_receipt.json"
BUNDLED_E52_RECEIPT_NAME = "e52_byte_iso_k3v2_k1v2_v2_dissection_sm75_t4_receipt.json"
BUNDLED_MANIFEST_REL = BUNDLED_DIR_REL / BUNDLED_MANIFEST_NAME
BUNDLED_README_REL = BUNDLED_DIR_REL / BUNDLED_README_NAME
BUNDLED_E51_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E51_RECEIPT_NAME
BUNDLED_E52_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E52_RECEIPT_NAME
COMPANION_ANALYZER_NAME = "e51_e52_hetero_v2_dissection_validator.py"
COMPANION_ANALYZER_REL = Path("src/silicon_research") / COMPANION_ANALYZER_NAME
COMPANION_TEST_SUITE_NAME = "test_bundle20_e51_e52_validator.py"
COMPANION_TEST_SUITE_REL = Path("tests") / COMPANION_TEST_SUITE_NAME

EXPECTED_E51_UNBUNDLED_SCRIPT_SHA256 = (
    "45f5a4045e693409950fa292eb5965e5ce2ab6fbfc19d3a08513294cccdf4273"
)
EXPECTED_E51_RECEIPT_FILE_SHA256 = (
    "9752d4ef106c83847836a81917f13763f723803501efe07d83768a7a19565669"
)
EXPECTED_E51_RECEIPT_SHA256 = (
    "19b14023edb4751bf50e961413bccd254d672a10d373f571a5ba2b520ca89e11"
)
EXPECTED_E51_CUDA_SOURCE_SHA256 = (
    "1e27f1e494eede773ca45a6d1cbd660ed41fe98010557b4f06d0ec2b3585f061"
)
EXPECTED_E51_RECEIPT_BYTES = 123791

EXPECTED_E52_UNBUNDLED_SCRIPT_SHA256 = (
    "586ffb0dff7b9deead20d4691fcc2309aa105cbc3630058c4f27656790009a25"
)
EXPECTED_E52_RECEIPT_FILE_SHA256 = (
    "08f8d91e0834e93b0ef73da2a453afdc9005505759c8e66fb3286760ec57ac97"
)
EXPECTED_E52_RECEIPT_SHA256 = (
    "b315c44b290465ccf5c06bc8297eec2dbb36971cf1e8027080d00395370f2b91"
)
EXPECTED_E52_CUDA_SOURCE_SHA256 = (
    "fb6b4dd8a46b9bbd3a84e1ace0f24995b27ba9ff5d6c82d2d56d37b6035a8aa1"
)
EXPECTED_E52_RECEIPT_BYTES = 271349

MAX_BYTES = 4 << 20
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
SIGMA_PERP_CONST = math.sqrt(math.pi / 2.0 - 1.0)
WILSON_Z_95 = 1.959963984540054

BYTES_PER_KV_K1V1 = 36
BYTES_PER_KV_HETERO_TOP25 = 48
BYTES_PER_KV_K1V2 = 52
BYTES_PER_KV_HETERO_64B = 64
BYTES_PER_KV_K2V2 = 68
BYTES_PER_KV_K3V2 = 84
BYTES_PER_KV_FP16 = 512

LLAMA3_LAYERS = 32
LLAMA3_K3V2_LAYERS = 8
LLAMA3_K1V1_LAYERS = 24
LLAMA3_Q_HEADS = 32
LLAMA3_KV_HEADS = 8
LLAMA3_GQA_GROUP = 4
SEQ_LEN_512K = 524288
SEQ_LEN_768K = 786432
FP16_UNTIED_EMB_MIB = 1002.0
FP16_UNTIED_LM_HEAD_MIB = 1002.0
FP16_UNTIED_COMBINED_MIB = 2004.0

DATASET_ID = "Salesforce/wikitext"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
DATASET_SHA = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_TEXT_SHA256 = "430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9"
DATASET_NUM_NONEMPTY_LINES = 2891
DATASET_NUM_CHARS = 1288512

EXPECTED_TOTAL_REAL_LAYERS = 64
_PPL_NUM_WINDOWS = 8
_PPL_EVAL_TOKENS_PER_WINDOW = 256
_PPL_TOTAL_EVAL_TOKENS = _PPL_NUM_WINDOWS * _PPL_EVAL_TOKENS_PER_WINDOW
_BOOTSTRAP_RESAMPLES = 10000
_BOOTSTRAP_P_GRID_DENOM = _BOOTSTRAP_RESAMPLES // 2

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
_MODEL_KEYS: tuple[str, ...] = ("qwen25_1p5b", "qwen25_3b")

# ---------------------------------------------------------------- E51 specs
_E51_EXPECTED_PTXAS_KERNELS: frozenset[str] = frozenset(
    {
        "_Z12e51_fill_u32Pjlj",
        "_Z13e51_k2v2_packPK6__halfS1_PKfPjPS_S4_S5_ii",
        "_Z13e51_k3v2_packPK6__halfS1_PKfP5uint4PS_PjS6_iii",
        "_Z16e51_k1v1_cn_packPK6__halfS1_PKfP5uint4PS_S5_S6_iif",
        "_Z17e51_q_signfwht128ILb0EEvPK6__halfPS0_iiii",
        "_Z17e51_q_signfwht128ILb1EEvPK6__halfPS0_iiii",
        "_Z19e51_unpack_i1_probeP6__half",
        "_Z19e51_unpack_i2_probeP6__half",
        "_Z19e51_unpack_i3_probeP6__half",
        "_Z20e51_fill_scales_fp16P6__halfljf",
        "_Z20e51_kv_decode_stage1ILi1ELi4ELi2ELi2ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi1ELi4ELi2ELi3ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi1ELi4ELi3ELi1ELi1ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi1ELi4ELi3ELi1ELi1ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi1ELi4ELi3ELi2ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi1ELi4ELi3ELi3ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi4ELi1ELi2ELi1ELi1ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi4ELi1ELi2ELi1ELi1ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi4ELi1ELi2ELi2ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi4ELi1ELi2ELi2ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi4ELi1ELi2ELi3ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e51_kv_decode_stage1ILi4ELi1ELi2ELi3ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z21e51_k1v1_uip_raw_packPK6__halfS1_PKfP5uint4PS_S5_S6_ii",
        "_Z29e51_splitk_reduce_inv_fwht128ILb0EEvPKfS1_S1_PvPfS3_iiii",
        "_Z29e51_splitk_reduce_inv_fwht128ILb1EEvPKfS1_S1_PvPfS3_iiii",
    }
)
_E51_EXPECTED_RUNTIME_KERNELS: frozenset[str] = frozenset(
    {
        "e51_fill_scales_fp16",
        "e51_fill_u32",
        "e51_k1v1_cn_pack",
        "e51_k1v1_uip_raw_pack",
        "e51_k2v2_pack",
        "e51_k3v2_pack",
        "e51_kv_decode_stage1<1,4,2,K2V2,causal>",
        "e51_kv_decode_stage1<1,4,2,K3V2,causal>",
        "e51_kv_decode_stage1<1,4,3,K1V1,causal>",
        "e51_kv_decode_stage1<1,4,3,K1V1,noncausal>",
        "e51_kv_decode_stage1<1,4,3,K2V2,noncausal>",
        "e51_kv_decode_stage1<1,4,3,K3V2,noncausal>",
        "e51_kv_decode_stage1<4,1,2,K1V1,causal>",
        "e51_kv_decode_stage1<4,1,2,K1V1,noncausal>",
        "e51_kv_decode_stage1<4,1,2,K2V2,causal>",
        "e51_kv_decode_stage1<4,1,2,K2V2,noncausal>",
        "e51_kv_decode_stage1<4,1,2,K3V2,causal>",
        "e51_kv_decode_stage1<4,1,2,K3V2,noncausal>",
        "e51_q_signfwht128<false>",
        "e51_q_signfwht128<true>",
        "e51_splitk_reduce_inv_fwht128<false>",
        "e51_splitk_reduce_inv_fwht128<true>",
        "e51_unpack_i1_probe",
        "e51_unpack_i2_probe",
        "e51_unpack_i3_probe",
    }
)
_E51_EXACTNESS_FORMATS: frozenset[str] = frozenset(
    {"k3v2", "k2v2", "k1v1_cn", "k1v1_uip_raw"}
)
_E51_S1_BASELINE_FORMATS: Mapping[str, int] = MappingProxyType(
    {
        "k3v2": BYTES_PER_KV_K3V2,
        "k2v2": BYTES_PER_KV_K2V2,
        "k1v1_cn": BYTES_PER_KV_K1V1,
    }
)
_E51_PPL_METHODS: frozenset[str] = frozenset(
    {
        "fp16_ref",
        "neg_ctrl_zero_cold",
        "k1v1_uip_raw",
        "k1v1_cn_g90",
        "hetero_bottom25_k3v2",
        "hetero_top25_k3v2",
        "hetero_top37p5_k3v2",
        "hetero_top50_k3v2",
        "uniform_k2v2",
    }
)
_E51_PPL_CONTRAST_SPECS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "hetero_top25_vs_uniform_k2v2": ("hetero_top25_k3v2", "uniform_k2v2"),
        "hetero_top25_vs_bottom25": ("hetero_top25_k3v2", "hetero_bottom25_k3v2"),
        "hetero_top25_vs_k1v1_cn_g90": ("hetero_top25_k3v2", "k1v1_cn_g90"),
        "hetero_top25_vs_k1v1_uip_raw": ("hetero_top25_k3v2", "k1v1_uip_raw"),
        "hetero_top37p5_vs_uniform_k2v2": ("hetero_top37p5_k3v2", "uniform_k2v2"),
        "hetero_top50_vs_uniform_k2v2": ("hetero_top50_k3v2", "uniform_k2v2"),
        "hetero_bottom25_vs_k1v1_cn_g90": ("hetero_bottom25_k3v2", "k1v1_cn_g90"),
        "k1v1_cn_g90_vs_k1v1_uip_raw": ("k1v1_cn_g90", "k1v1_uip_raw"),
        "uniform_k2v2_vs_k1v1_cn_g90": ("uniform_k2v2", "k1v1_cn_g90"),
    }
)
_E51_NIAH_METHODS: frozenset[str] = frozenset(
    {
        "fp16_ref",
        "neg_ctrl_zero_cold",
        "k1v1_uip_raw",
        "k1v1_cn_g90",
        "hetero_bottom25_k3v2",
        "hetero_top25_k3v2",
        "hetero_top50_k3v2",
        "uniform_k2v2",
    }
)
_E51_NIAH_MCNEMAR_SPECS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "hetero_top25_vs_uniform_k2v2": ("hetero_top25_k3v2", "uniform_k2v2"),
        "hetero_top25_vs_bottom25": ("hetero_top25_k3v2", "hetero_bottom25_k3v2"),
        "hetero_top25_vs_k1v1_cn_g90": ("hetero_top25_k3v2", "k1v1_cn_g90"),
        "hetero_top25_vs_k1v1_uip_raw": ("hetero_top25_k3v2", "k1v1_uip_raw"),
        "hetero_top50_vs_uniform_k2v2": ("hetero_top50_k3v2", "uniform_k2v2"),
        "hetero_bottom25_vs_k1v1_cn_g90": ("hetero_bottom25_k3v2", "k1v1_cn_g90"),
        "k1v1_cn_g90_vs_k1v1_uip_raw": ("k1v1_cn_g90", "k1v1_uip_raw"),
        "uniform_k2v2_vs_k1v1_cn_g90": ("uniform_k2v2", "k1v1_cn_g90"),
    }
)
_E51_NIAH_DEPTHS_PCT: tuple[float, ...] = (15.0, 40.0, 65.0, 85.0)
_E51_NIAH_DEPTH_KEYS: tuple[str, ...] = ("15pct", "40pct", "65pct", "85pct")
_E51_VALID_SCRIPT_SHA_SOURCES: frozenset[str] = frozenset(
    {"file", "module_source_marker", "module_source", "cuda_src_fallback"}
)

# ---------------------------------------------------------------- E52 specs
_E52_EXPECTED_PTXAS_KERNELS: frozenset[str] = frozenset(
    {
        "_Z12e52_fill_u32Pjlj",
        "_Z13e52_k2v2_packPK6__halfS1_PKfPjPS_S4_S5_ii",
        "_Z13e52_k3v2_packPK6__halfS1_PKfP5uint4PS_PjS6_iii",
        "_Z16e52_k1v1_cn_packPK6__halfS1_PKfP5uint4PS_S5_S6_iif",
        "_Z16e52_k1v2_cn_packPK6__halfS1_PKfP5uint4PS_PjS6_iif",
        "_Z17e52_q_signfwht128ILb0EEvPK6__halfPS0_iiii",
        "_Z17e52_q_signfwht128ILb1EEvPK6__halfPS0_iiii",
        "_Z19e52_k1v2_cn_dequantPKjPK6__halfS0_S3_PfS4_ii",
        "_Z19e52_unpack_i1_probeP6__half",
        "_Z19e52_unpack_i2_probeP6__half",
        "_Z19e52_unpack_i3_probeP6__half",
        "_Z20e52_fill_scales_fp16P6__halfljf",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi2ELi1ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi2ELi1ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi2ELi2ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi2ELi3ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi3ELi1ELi1ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi3ELi1ELi1ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi3ELi2ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi1ELi4ELi3ELi3ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi1ELi1ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi1ELi1ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi1ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi1ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi2ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi2ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi3ELi2ELb0EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z20e52_kv_decode_stage1ILi4ELi1ELi2ELi3ELi2ELb1EEvPK6__halfPKvS2_S4_S2_PfS5_S5_iiiiiiif",
        "_Z29e52_splitk_reduce_inv_fwht128ILb0EEvPKfS1_S1_PvPfS3_iiii",
        "_Z29e52_splitk_reduce_inv_fwht128ILb1EEvPKfS1_S1_PvPfS3_iiii",
    }
)
_E52_EXPECTED_RUNTIME_KERNELS: frozenset[str] = frozenset(
    {
        "e52_fill_scales_fp16",
        "e52_fill_u32",
        "e52_k1v1_cn_pack",
        "e52_k1v2_cn_dequant",
        "e52_k1v2_cn_pack",
        "e52_k2v2_pack",
        "e52_k3v2_pack",
        "e52_kv_decode_stage1<1,4,2,K1V2,causal>",
        "e52_kv_decode_stage1<1,4,2,K1V2,noncausal>",
        "e52_kv_decode_stage1<1,4,2,K2V2,causal>",
        "e52_kv_decode_stage1<1,4,2,K3V2,causal>",
        "e52_kv_decode_stage1<1,4,3,K1V1,causal>",
        "e52_kv_decode_stage1<1,4,3,K1V1,noncausal>",
        "e52_kv_decode_stage1<1,4,3,K2V2,noncausal>",
        "e52_kv_decode_stage1<1,4,3,K3V2,noncausal>",
        "e52_kv_decode_stage1<4,1,2,K1V1,causal>",
        "e52_kv_decode_stage1<4,1,2,K1V1,noncausal>",
        "e52_kv_decode_stage1<4,1,2,K1V2,causal>",
        "e52_kv_decode_stage1<4,1,2,K1V2,noncausal>",
        "e52_kv_decode_stage1<4,1,2,K2V2,causal>",
        "e52_kv_decode_stage1<4,1,2,K2V2,noncausal>",
        "e52_kv_decode_stage1<4,1,2,K3V2,causal>",
        "e52_kv_decode_stage1<4,1,2,K3V2,noncausal>",
        "e52_q_signfwht128<false>",
        "e52_q_signfwht128<true>",
        "e52_splitk_reduce_inv_fwht128<false>",
        "e52_splitk_reduce_inv_fwht128<true>",
        "e52_unpack_i1_probe",
        "e52_unpack_i2_probe",
        "e52_unpack_i3_probe",
    }
)
_E52_EXACTNESS_FORMATS: frozenset[str] = frozenset(
    {"k3v2", "k2v2", "k1v2_cn", "k1v1_cn"}
)
_E52_FORMAT_BYTES_PER_KV: Mapping[str, int] = MappingProxyType(
    {
        "k3v2": BYTES_PER_KV_K3V2,
        "k2v2": BYTES_PER_KV_K2V2,
        "k1v2_cn": BYTES_PER_KV_K1V2,
        "k1v1_cn": BYTES_PER_KV_K1V1,
    }
)
_E52_S1_BASELINE_CTXS: Mapping[str, int] = MappingProxyType(
    {"512K": SEQ_LEN_512K, "768K": SEQ_LEN_768K}
)
_E52_PPL_METHODS: frozenset[str] = frozenset(
    {
        "fp16_ref",
        "uniform_k2v2",
        "uniform_k1v2_cn_g90",
        "uniform_k1v1_cn_g90",
        "hetero_25_50_25_top",
        "hetero_25_50_25_bot",
        "hetero_50_50_top",
        "hetero_50_50_bot",
        "hetero_64b_top25_k3v2_mid50_k2v2_bot25_k1v1",
    }
)
_E52_NIAH_METHODS: frozenset[str] = _E52_PPL_METHODS | frozenset(
    {"sanity_neg_ctrl_zero_cold"}
)
_E52_CONTRAST_SPECS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "hetero_25_50_25_top_vs_uniform_k2v2": ("hetero_25_50_25_top", "uniform_k2v2"),
        "hetero_25_50_25_top_vs_hetero_25_50_25_bot": (
            "hetero_25_50_25_top",
            "hetero_25_50_25_bot",
        ),
        "hetero_50_50_top_vs_uniform_k2v2": ("hetero_50_50_top", "uniform_k2v2"),
        "hetero_50_50_top_vs_hetero_50_50_bot": (
            "hetero_50_50_top",
            "hetero_50_50_bot",
        ),
        "hetero_25_50_25_top_vs_hetero_50_50_top": (
            "hetero_25_50_25_top",
            "hetero_50_50_top",
        ),
        "hetero_64b_vs_uniform_k2v2": (
            "hetero_64b_top25_k3v2_mid50_k2v2_bot25_k1v1",
            "uniform_k2v2",
        ),
        "hetero_64b_vs_hetero_25_50_25_top": (
            "hetero_64b_top25_k3v2_mid50_k2v2_bot25_k1v1",
            "hetero_25_50_25_top",
        ),
        "uniform_k1v2_vs_uniform_k1v1": ("uniform_k1v2_cn_g90", "uniform_k1v1_cn_g90"),
        "uniform_k2v2_vs_uniform_k1v2": ("uniform_k2v2", "uniform_k1v2_cn_g90"),
        "uniform_k2v2_vs_uniform_k1v1": ("uniform_k2v2", "uniform_k1v1_cn_g90"),
        "hetero_25_50_25_bot_vs_uniform_k2v2": ("hetero_25_50_25_bot", "uniform_k2v2"),
        "hetero_50_50_bot_vs_uniform_k2v2": ("hetero_50_50_bot", "uniform_k2v2"),
    }
)
_E52_NIAH_DEPTHS_PCT: tuple[float, ...] = (5.0, 23.0, 41.0, 59.0, 77.0, 95.0)
_E52_NIAH_DEPTH_KEYS: tuple[str, ...] = (
    "5pct",
    "23pct",
    "41pct",
    "59pct",
    "77pct",
    "95pct",
)
_E52_VALID_SCRIPT_SHA_SOURCES: frozenset[str] = frozenset(
    {
        "file",
        "ipython_linecache_marker",
        "module_source_marker",
        "module_source",
        "cuda_src_fallback",
    }
)
_EXACTNESS_CASE_KEYS: frozenset[str] = frozenset(
    {
        "llama_gqa4_S1024_M1",
        "llama_gqa4_S4096_M16",
        "qwen15b_gqa6_S1791_M1",
        "qwen3b_gqa8_S4028_M1",
        "qwen15b_gqa6_causal_M64",
        "qwen3b_gqa8_causal_S1027",
    }
)

# ---------------------------------------------------------------- hold codes
_E51_CROSS_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E51_SIMULATION_ONLY",
        "E51_STATUS_NOT_OK",
        "E51_HW_NOT_TESLA_T4",
        "E51_HW_POWER_CAP_NOT_70W",
        "E51_HW_VRAM_MISMATCH",
        "E51_HW_SM_COUNT_MISMATCH",
    }
)
_E51_BUILD_HOLD_CODES: frozenset[str] = frozenset(
    {"E51_PTXAS_SPILLS_DETECTED", "E51_RUNTIME_LOCAL_MEM_NONZERO"}
)
_E51_S1_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E51_LOP3_PROBE_NONZERO_ERR",
        "E51_SUITE1_EXACTNESS_FAILED",
        "E51_SUITE1_NEGATIVE_CONTROLS_FAILED",
    }
)
_E51_S2_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E51_SUITE2_DATASET_OR_MODEL_MISMATCH",
        "E51_SUITE2_SIGMA_PERP_RANKING_FAILED",
        "E51_SUITE2_PARITY_OR_HOOKS_FAILED",
        "E51_SUITE2_NIAH_BREAKTHROUGH_FAILED",
        "E51_SUITE2_PPL_DUAL_MECHANISM_MISMATCH",
    }
)
_E51_S3_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E51_SUITE3_RESIDENCY_NOT_FITTING",
        "E51_SUITE3_LIVE_DECODE_NONFINITE",
        "E51_SUITE3_VRAM_LEAK",
        "E51_SUITE3_EXCLUDED_EMBEDDINGS_NOT_DISCLOSED",
    }
)
E51_ALL_HOLD_CODES: frozenset[str] = (
    _E51_CROSS_HOLD_CODES
    | _E51_BUILD_HOLD_CODES
    | _E51_S1_HOLD_CODES
    | _E51_S2_HOLD_CODES
    | _E51_S3_HOLD_CODES
)

_E52_CROSS_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E52_SIMULATION_ONLY",
        "E52_STATUS_NOT_OK",
        "E52_HW_NOT_TESLA_T4",
        "E52_HW_POWER_CAP_NOT_70W",
        "E52_HW_VRAM_MISMATCH",
        "E52_HW_SM_COUNT_MISMATCH",
    }
)
_E52_BUILD_HOLD_CODES: frozenset[str] = frozenset(
    {"E52_PTXAS_SPILLS_DETECTED", "E52_RUNTIME_LOCAL_MEM_NONZERO"}
)
_E52_S1_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E52_LOP3_PROBE_NONZERO_ERR",
        "E52_K1V2_DEQUANT_PARITY_FAILED",
        "E52_SUITE1_EXACTNESS_FAILED",
        "E52_SUITE1_NEGATIVE_CONTROLS_FAILED",
    }
)
_E52_S2_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E52_SUITE2_DATASET_OR_MODEL_MISMATCH",
        "E52_SUITE2_SIGMA_PERP_RANKING_FAILED",
        "E52_SUITE2_PARITY_OR_HOOKS_FAILED",
        "E52_SUITE2_V2_DISSECTION_FAILED",
        "E52_SUITE2_NIAH_WINS_FAILED",
        "E52_SUITE2_BYTE_ISO_PPL_FALSIFICATION_MISMATCH",
    }
)
_E52_S3_HOLD_CODES: frozenset[str] = frozenset(
    {
        "E52_SUITE3A_512K_LATENCY_FALSIFICATION_MISMATCH",
        "E52_SUITE3B_768K_K1V2_RESIDENCY_FAILED",
        "E52_SUITE3_VRAM_LEAK",
        "E52_SUITE3_EXCLUDED_EMBEDDINGS_NOT_DISCLOSED",
    }
)
E52_ALL_HOLD_CODES: frozenset[str] = (
    _E52_CROSS_HOLD_CODES
    | _E52_BUILD_HOLD_CODES
    | _E52_S1_HOLD_CODES
    | _E52_S2_HOLD_CODES
    | _E52_S3_HOLD_CODES
)
ALL_HOLD_CODES: frozenset[str] = E51_ALL_HOLD_CODES | E52_ALL_HOLD_CODES

# ---------------------------------------------------------------- exact key sets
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
        "power_draw_w",
        "enforced_power_cap_w",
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
    }
)
_PTXAS_ENTRY_BASE: frozenset[str] = frozenset(
    {"spill_stores_b", "spill_loads_b", "registers"}
)
_PTXAS_ENTRY_SMEM: frozenset[str] = _PTXAS_ENTRY_BASE | frozenset({"smem_bytes"})
_RUNTIME_ENTRY_FIELDS: frozenset[str] = frozenset(
    {"num_regs", "shared_bytes", "local_size_bytes", "max_active_blocks_per_sm"}
)
_LOP3_PROBE_FIELDS: frozenset[str] = frozenset(
    {"i1_lop3_max_err", "i2_lop3_max_err", "i3_2p1_lop3_max_err"}
)
_DEQ_STATS_FIELDS: frozenset[str] = frozenset(
    {"cosine", "max_abs_err", "mean_abs_err", "mse", "rel_l2_err", "all_finite"}
)
_EXACTNESS_CELL_FIELDS: frozenset[str] = _DEQ_STATS_FIELDS | frozenset(
    {"k_scale_max_abs_err", "v_scale_max_abs_err"}
)
_S1_BASELINE_CELL_FIELDS: frozenset[str] = frozenset(
    {
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "bytes_per_kv",
        "kv_bytes_1layer",
        "effective_bw_gb_s",
        "mma_splits",
    }
)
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
        "sigma_perp_zero_calib_ranking",
        "suite2_4k_wikitext2_ppl_compiled",
        "suite2_4k_passkey_niah_compiled",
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
_PER_LAYER_FIELDS: frozenset[str] = frozenset(
    {"layer", "q_rms", "k_mc_rms", "sigma_perp", "sigma_perp_tail64", "rank_desc"}
)
_W0_PARITY_ENTRY_FIELDS: frozenset[str] = frozenset(
    {
        "logits_cosine",
        "logits_top1_exact_agree_pct",
        "cuda_window0_nll",
        "pysim_window0_nll",
        "abs_nll_diff",
    }
)
_DEPTH_ENTRY_FIELDS: frozenset[str] = frozenset({"exact", "total", "rate"})
_MCNEMAR_ENTRY_FIELDS: frozenset[str] = frozenset(
    {
        "arm_a",
        "arm_b",
        "a_only_wins",
        "b_only_wins",
        "both_pass",
        "both_fail",
        "discordant_total",
        "p_mcnemar_exact_two_sided",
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

# E51 exact key sets
_E51_TOP_FIELDS: frozenset[str] = frozenset(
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
        "suite1_unified_sm75_kernels",
        "suite2_real_llm_compiled_eval",
        "suite3_live_32l_768k_hetero_residency",
        "verdict_summary",
        "hardware_end",
        "total_wall_s",
        "status",
        "receipt_sha256",
    }
)
_E51_SUITE1_FIELDS: frozenset[str] = frozenset(
    {
        "hardware_lop3_probes",
        "min_cuda_vs_python_cos_by_format",
        "all_4_formats_cos_ge_0p99999",
        "exactness_cases",
        "negative_controls",
        "single_layer_768k_decode_baseline",
        "telemetry_end",
    }
)
_E51_NEG_CTRL_FIELDS: frozenset[str] = frozenset(
    {
        "k3v2_wrong_rademacher_seed_cos",
        "k3v2_zero_k_scales_cos",
        "k3v2_corrupted_bitplane2_cos",
        "k1v1_wrong_rademacher_seed_cos",
        "k1v1_zero_k_scales_cos",
        "all_negative_controls_degraded",
    }
)
_E51_SUITE2_FIELDS: frozenset[str] = frozenset({"dataset", "models"})
_E51_SIGMA_PERP_FIELDS: frozenset[str] = frozenset(
    {
        "warmup_seq_len",
        "warmup_disjoint_from_eval",
        "warmup_elapsed_s",
        "num_layers",
        "sigma_perp_min",
        "sigma_perp_mean",
        "sigma_perp_max",
        "sigma_perp_max_over_min_ratio",
        "ranked_layers_desc",
        "top25_k3v2_layers",
        "bottom25_k3v2_layers",
        "top37p5_k3v2_layers",
        "top50_k3v2_layers",
        "top25_overlap_with_tail64",
        "per_layer",
    }
)
_E51_PPL_BLOCK_FIELDS: frozenset[str] = frozenset(
    {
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
_E51_W0_PARITY_ARMS: frozenset[str] = frozenset({"hetero_top25_k3v2", "uniform_k2v2"})
_E51_PPL_METHOD_FIELDS: frozenset[str] = frozenset(
    {
        "avg_bytes_per_kv",
        "description",
        "compiled_kernel_hook_calls",
        "kernel_calls_by_format",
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
_E51_KERNEL_CALL_FMT_FIELDS: frozenset[str] = frozenset(
    {"k3v2", "k2v2", "k1v1_cn", "k1v1_uip_raw", "zero"}
)
_E51_PPL_CONTRAST_FIELDS: frozenset[str] = frozenset(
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
_E51_NIAH_BLOCK_FIELDS: frozenset[str] = frozenset(
    {
        "seq_len",
        "depths_pct",
        "seeds_per_depth",
        "num_trials",
        "max_new_tokens",
        "cold_span",
        "min_needle_start",
        "max_needle_end",
        "elapsed_s",
        "trial0_step0_cuda_vs_pysim_parity",
        "methods",
        "paired_mcnemar_tests",
    }
)
_E51_TRIAL0_PARITY_FIELDS: frozenset[str] = frozenset(
    {"arm", "step0_logits_cosine", "step0_top1_exact_match"}
)
_E51_NIAH_METHOD_FIELDS: frozenset[str] = frozenset(
    {
        "avg_bytes_per_kv",
        "description",
        "compiled_kernel_hook_calls",
        "exact_matches",
        "total",
        "exact_match_rate",
        "wilson_ci95",
        "substring_matches",
        "by_depth",
        "per_trial_exact",
    }
)
_E51_SUITE3_FIELDS: frozenset[str] = frozenset(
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
_E51_LLAMA_GEOM_FIELDS: frozenset[str] = frozenset(
    {
        "layers",
        "k3v2_layers",
        "k1v1_cn_layers",
        "q_heads",
        "kv_heads",
        "gqa_group",
        "head_dim",
        "seq_len_768k",
        "avg_bytes_per_kv",
    }
)
_E51_VRAM_ACCT_FIELDS: frozenset[str] = frozenset(
    {
        "k3v2_8l_768k_mib",
        "k1v1_cn_24l_768k_mib",
        "kv_cold_768k_32l_bytes",
        "kv_cold_768k_32l_mib",
        "kv_cold_768k_32l_gib",
        "w4_32l_linear_plus_norm_mib",
        "hot_4k_fp16_32l_mib",
        "total_resident_tensors_mib",
        "kv_vram_savings_vs_uniform_k2v2_pct",
        "uniform_k2v2_768k_kv_mib_would_be",
        "uniform_k2v2_768k_total_mib_would_be",
        "uniform_k2v2_768k_oom_on_16gb_t4",
        "in_place_gpu_fill_ms",
        "excluded_fp16_embeddings_disclosure",
    }
)
_E51_MEM_STAGES_FIELDS: frozenset[str] = frozenset(
    {
        "baseline_nvml_cuda",
        "baseline_nvidia_smi",
        "post_alloc_nvml_cuda",
        "post_alloc_nvidia_smi",
        "peak_nvidia_smi",
        "post_free_nvml_cuda",
    }
)
_E51_LIVE_32L_FIELDS: frozenset[str] = frozenset(
    {
        "mode_label",
        "M",
        "num_layers_physical",
        "k3v2_layers_physical",
        "k1v1_cn_layers_physical",
        "seq_len",
        "mma_splits",
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "wall_ms_32l_live",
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
_E51_VERDICT_SUMMARY_FIELDS: frozenset[str] = frozenset(
    {
        "ptxas_zero_spill_ok",
        "runtime_zero_local_mem_ok",
        "all_4_kernels_exact_cos_ge_0p99999",
        "live_32l_768k_hetero_fits_single_t4_ok",
        "live_32l_768k_nvml_used_mib",
        "live_32l_768k_m1_tok_s",
        "live_32l_768k_m16_tok_s",
        "models",
    }
)
_E51_VERDICT_MODEL_FIELDS: frozenset[str] = frozenset(
    {
        "ppl_fp16",
        "ppl_k1v1_uip_raw_36b",
        "ppl_k1v1_cn_g90_36b",
        "ppl_hetero_bottom25_48b",
        "ppl_hetero_top25_48b",
        "ppl_hetero_top37p5_54b",
        "ppl_hetero_top50_60b",
        "ppl_uniform_k2v2_68b",
        "ppl_top25_vs_bottom25_verdict",
        "ppl_top25_vs_k2v2_verdict",
        "ppl_top50_vs_k2v2_verdict",
        "niah_fp16",
        "niah_neg_ctrl",
        "niah_k1v1_uip_raw_36b",
        "niah_k1v1_cn_g90_36b",
        "niah_hetero_bottom25_48b",
        "niah_hetero_top25_48b",
        "niah_hetero_top50_60b",
        "niah_uniform_k2v2_68b",
        "niah_top25_vs_bottom25_mcnemar_p",
        "niah_top25_vs_k2v2_mcnemar_p",
        "niah_top50_vs_k2v2_mcnemar_p",
    }
)

# E52 exact key sets
_E52_TOP_FIELDS: frozenset[str] = frozenset(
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
        "suite1_unified_sm75_kernels",
        "suite2_real_llm_compiled_eval",
        "suite3_live_32l_residency_and_latency",
        "verdict_summary",
        "hardware_end",
        "total_wall_s",
        "status",
        "receipt_sha256",
    }
)
_E52_SUITE1_FIELDS: frozenset[str] = frozenset(
    {
        "hardware_lop3_probes",
        "e52_k1v2_cn_dequant_parity",
        "min_cuda_vs_python_cos_by_format",
        "max_cuda_vs_python_abs_err_by_format",
        "all_4_formats_cos_ge_0p999998",
        "exactness_cases",
        "negative_controls",
        "single_layer_decode_baselines",
        "telemetry_end",
    }
)
_E52_K1V2_DEQ_PARITY_FIELDS: frozenset[str] = frozenset(
    {"shape", "k_scale_max_abs_err", "v_scale_max_abs_err", "k_deq", "v_deq"}
)
_E52_NEG_CTRL_FIELDS: frozenset[str] = frozenset(
    {
        "k3v2_wrong_rademacher_seed_cos",
        "k3v2_zero_k_scales_cos",
        "k3v2_corrupted_bitplane2_cos",
        "k1v2_wrong_rademacher_seed_cos",
        "k1v2_zero_k_scales_cos",
        "k1v2_corrupted_v2_bits_cos",
        "k1v1_wrong_rademacher_seed_cos",
        "k1v1_zero_k_scales_cos",
        "all_negative_controls_degraded",
    }
)
_E52_SUITE2_FIELDS: frozenset[str] = frozenset(
    {"dataset", "models", "pooled_cross_model_n16_ppl_and_n48_niah"}
)
_E52_SIGMA_PERP_FIELDS: frozenset[str] = frozenset(
    {
        "warmup_seq_len",
        "warmup_disjoint_from_eval",
        "warmup_elapsed_s",
        "num_layers",
        "sigma_perp_min",
        "sigma_perp_mean",
        "sigma_perp_max",
        "sigma_perp_max_over_min_ratio",
        "ranked_layers_desc",
        "top25_layers",
        "mid50_layers",
        "bot25_layers",
        "top50_layers",
        "bot50_layers",
        "per_layer",
    }
)
_E52_PPL_BLOCK_FIELDS: frozenset[str] = _E51_PPL_BLOCK_FIELDS | frozenset(
    {"v2_vs_v1_mechanistic_dissection"}
)
_E52_W0_PARITY_ARMS: frozenset[str] = frozenset(
    {"uniform_k2v2", "uniform_k1v2_cn_g90", "hetero_25_50_25_top"}
)
_E52_PPL_METHOD_FIELDS: frozenset[str] = frozenset(
    {
        "avg_bytes_per_kv",
        "description",
        "layer_assignment",
        "compiled_kernel_hook_calls",
        "kernel_calls_by_format",
        "nll_mean",
        "ppl",
        "delta_ppl_vs_fp16",
        "delta_nll_vs_fp16",
        "delta_nll_vs_fp16_ci95",
        "kl_div_mean",
        "top1_agree_pct",
        "per_window_nll",
        "per_window_ppl",
        "per_window_kl",
    }
)
_E52_KERNEL_CALL_FMT_FIELDS: frozenset[str] = frozenset(
    {"k3v2", "k2v2", "k1v2_cn", "k1v1_cn"}
)
_E52_PPL_CONTRAST_FIELDS: frozenset[str] = frozenset(
    {
        "arm_a",
        "arm_b",
        "delta_ppl_overall_a_minus_b",
        "delta_ppl_window_mean_a_minus_b",
        "delta_ppl_window_ci95",
        "delta_nll_a_minus_b",
        "delta_nll_ci95",
        "delta_kl_a_minus_b",
        "p_boot_two_sided",
        "p_sign_exact_two_sided",
        "p_wilcoxon_exact_two_sided",
        "wilcoxon_w_stat",
        "verdict",
        "window_wins_a",
        "window_wins_b",
        "num_windows",
    }
)
_E52_V2_DISSECTION_FIELDS: frozenset[str] = frozenset(
    {
        "ppl",
        "nll",
        "kl",
        "nll_v1_to_v2_share_per_window_pct",
        "nll_v1_to_v2_share_window_boot_ci95",
    }
)
_E52_V2_DISSECTION_METRIC_FIELDS: frozenset[str] = frozenset(
    {
        "fp16_ref",
        "uniform_k1v1_cn_g90_36b",
        "uniform_k1v2_cn_g90_52b",
        "uniform_k2v2_68b",
        "gap_total_k1v1_to_k2v2",
        "gap_from_v1_to_v2",
        "gap_from_k1_to_k2",
        "pct_of_k1v1_to_k2v2_gap_from_v1_to_v2",
        "pct_of_k1v1_to_k2v2_gap_from_k1_to_k2",
        "pct_of_k1v1_to_fp16_gap_closed_by_v2_alone",
        "pct_of_k1v1_to_fp16_gap_closed_by_k2v2",
    }
)
_E52_TRIAL0_PARITY_ARMS: frozenset[str] = frozenset(
    {"uniform_k1v2_cn_g90", "hetero_25_50_25_top"}
)
_E52_TRIAL0_PARITY_ENTRY_FIELDS: frozenset[str] = frozenset(
    {"step0_logits_cosine", "step0_top1_exact_match"}
)
_E52_NIAH_METHOD_FIELDS: frozenset[str] = _E51_NIAH_METHOD_FIELDS | frozenset(
    {"layer_assignment"}
)
_E52_POOLED_BLOCK_FIELDS: frozenset[str] = frozenset(
    {"ppl_paired_contrasts_n16", "niah_mcnemar_contrasts_n48"}
)
_E52_POOLED_PPL_ENTRY_FIELDS: frozenset[str] = frozenset(
    {
        "arm_a",
        "arm_b",
        "n_windows_pooled",
        "delta_nll_a_minus_b",
        "delta_nll_ci95",
        "p_boot_two_sided",
        "p_sign_exact_two_sided",
        "p_wilcoxon_exact_two_sided",
        "window_wins_a",
        "window_wins_b",
    }
)
_E52_POOLED_NIAH_ENTRY_FIELDS: frozenset[str] = _MCNEMAR_ENTRY_FIELDS | frozenset(
    {"a_exact_48", "b_exact_48", "total"}
)
_E52_SUITE3_FIELDS: frozenset[str] = frozenset(
    {
        "telemetry_start",
        "telemetry_end",
        "part3a_512k_exact_68b_abccba",
        "part3b_uniform_k1v2_52b_high_context",
    }
)
_E52_PART3A_FIELDS: frozenset[str] = frozenset(
    {
        "seq_len",
        "abba_schedule",
        "summary_by_config",
        "paired_comparisons_vs_uniform_k2v2",
        "raw_blocks",
    }
)
_E52_PART3A_CONFIGS: frozenset[str] = frozenset(
    {"uniform_k2v2", "hetero_25_50_25", "hetero_50_50"}
)
_E52_PART3A_SUMMARY_FIELDS: frozenset[str] = frozenset(
    {
        "avg_bytes_per_kv",
        "layers_layout",
        "kv_cold_32l_mib",
        "total_resident_tensors_mib",
        "nvml_vram_used_mib_median",
        "excluded_fp16_embeddings_disclosure",
        "M1",
        "M16_shared_prefix",
    }
)
_E52_PART3A_SUMMARY_MODE_FIELDS: frozenset[str] = frozenset(
    {
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "live_32l_tok_s",
        "achieved_dram_gb_s",
        "temp_c_blocks",
        "sm_clock_mhz_blocks",
    }
)
_E52_PART3A_PAIRED_FIELDS: frozenset[str] = frozenset(
    {
        "M1_speedup_ratio",
        "M1_delta_ms",
        "M1_delta_pct",
        "M16_shared_prefix_speedup_ratio",
        "M16_shared_prefix_delta_ms",
        "M16_shared_prefix_delta_pct",
    }
)
_E52_LAYERS_LAYOUT_FIELDS: frozenset[str] = frozenset(
    {"k3v2", "k2v2", "k1v2_cn", "total"}
)
_E52_VRAM_ACCT_FIELDS: frozenset[str] = frozenset(
    {
        "kv_cold_32l_bytes",
        "kv_cold_32l_mib",
        "kv_cold_32l_gib",
        "w4_32l_linear_plus_norm_mib",
        "hot_4k_fp16_32l_mib",
        "total_resident_tensors_mib",
        "in_place_gpu_fill_ms",
        "excluded_fp16_embeddings_disclosure",
    }
)
_E52_DECODE_BLOCK_MODE_FIELDS: frozenset[str] = frozenset(
    {
        "mode_label",
        "M",
        "shared_prefix",
        "seq_len",
        "mma_splits",
        "n",
        "median_ms",
        "mean_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "iter_ms",
        "wall_ms_32l_live",
        "live_32l_tok_s",
        "live_32l_wall_tok_s",
        "bytes_read_32l_gb",
        "achieved_dram_gb_s",
        "pct_t4_320gbs_peak",
        "last_layer_out_sha256_prefix",
        "telemetry_peak",
    }
)
_E52_PART3A_RAW_BLOCK_FIELDS: frozenset[str] = frozenset(
    {
        "config_name",
        "residency_label",
        "fits_live_16gb_t4",
        "zero_host_swap_verified",
        "seq_len",
        "layers_layout",
        "avg_bytes_per_kv",
        "vram_accounting",
        "post_alloc_nvml_cuda",
        "post_alloc_nvidia_smi",
        "peak_nvidia_smi",
        "decode",
        "abba_tag",
    }
)
_E52_PART3B_FIELDS: frozenset[str] = frozenset(
    {
        "attempted_768k",
        "fits_768k_live_t4",
        "oom_768k_error",
        "achieved_seq_len",
        "achieved_label",
        "result",
    }
)
_E52_PART3B_RESULT_FIELDS: frozenset[str] = _E52_PART3A_RAW_BLOCK_FIELDS - frozenset(
    {"abba_tag"}
)
_E52_VERDICT_SUMMARY_FIELDS: frozenset[str] = frozenset(
    {
        "ptxas_zero_spill_ok",
        "ptxas_zero_spill_ratio",
        "runtime_zero_local_mem_ok",
        "runtime_zero_local_mem_ratio",
        "all_4_formats_cos_ge_0p999998",
        "suite3a_512k_68b_uniform_k2v2_m1_tok_s",
        "suite3a_512k_68b_hetero_25_50_25_m1_tok_s",
        "suite3a_512k_68b_hetero_50_50_m1_tok_s",
        "suite3a_512k_68b_uniform_k2v2_m16sp_tok_s",
        "suite3a_512k_68b_hetero_25_50_25_m16sp_tok_s",
        "suite3a_512k_68b_hetero_50_50_m16sp_tok_s",
        "suite3b_k1v2_52b_achieved_label",
        "suite3b_k1v2_52b_fits_768k_live_t4",
        "suite3b_k1v2_52b_nvml_used_mib",
        "suite3b_k1v2_52b_m1_tok_s",
        "suite3b_k1v2_52b_m16sp_tok_s",
        "models",
    }
)
_E52_VERDICT_MODEL_FIELDS: frozenset[str] = frozenset(
    {
        "ppl_by_arm",
        "niah_by_arm",
        "v2_share_of_k1v1_to_k2v2_ppl_gap_pct",
        "v2_share_of_k1v1_to_k2v2_nll_gap_pct",
        "ppl_hetero_25_50_25_top_vs_k2v2",
        "ppl_hetero_50_50_top_vs_k2v2",
        "ppl_hetero_25_50_25_top_vs_bot",
        "ppl_hetero_50_50_top_vs_bot",
        "niah_mcnemar_p_top25_50_25_vs_k2v2",
        "niah_mcnemar_p_top25_50_25_vs_bot",
        "niah_mcnemar_p_top50_50_vs_k2v2",
        "niah_mcnemar_p_top50_50_vs_bot",
        "niah_mcnemar_p_k1v2_vs_k1v1",
    }
)
_E52_VERDICT_PPL_K2V2_SUB: frozenset[str] = frozenset(
    {"dPPL", "dNLL", "wins", "p_wilc", "verdict"}
)
_E52_VERDICT_PPL_BOT_SUB: frozenset[str] = frozenset({"dPPL", "wins", "p_wilc"})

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
    r"\blossless\b|\bguaranteed\b|\bfull[- ]model 768k fp16\b|"
    r"\bhetero beats k2v2 on ppl\b|\bhetero beats k2v2 on latency\b",
    re.IGNORECASE,
)
_MANIFEST_ZERO_WIDTH_SET: frozenset[str] = frozenset(
    {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff"}
)
_MANIFEST_UNICODE_SPACE_SET: frozenset[str] = frozenset(
    {
        "\u00a0",
        "\u1680",
        "\u2000",
        "\u2001",
        "\u2002",
        "\u2003",
        "\u2004",
        "\u2005",
        "\u2006",
        "\u2007",
        "\u2008",
        "\u2009",
        "\u200a",
        "\u202f",
        "\u205f",
        "\u3000",
    }
)

_PROSE_PTXAS_RE = re.compile(r"(?<![\w/.,+\-%])(\d+)/(\d+)\s+PTXAS\b", re.IGNORECASE)
_PROSE_RUNTIME_RE = re.compile(
    r"(?<![\w/.,+\-%])(\d+)/(\d+)\s+runtime\b", re.IGNORECASE
)
_PROSE_E51_PTXAS_RE = re.compile(
    r"\bE51(?:[^.;]|\.(?!\s|$)){0,45}?(?<![\w/.,+\-%])(\d+)/(\d+)\s+PTXAS\b",
    re.IGNORECASE,
)
_PROSE_E52_PTXAS_RE = re.compile(
    r"\bE52(?:[^.;]|\.(?!\s|$)){0,45}?(?<![\w/.,+\-%])(\d+)/(\d+)\s+PTXAS\b",
    re.IGNORECASE,
)
_PROSE_BYTES_PER_KV_RE = re.compile(
    r"(?<![\w/.,+\-%])(\d+(?:\.\d+)?)\s*B/kv\b", re.IGNORECASE
)
_PROSE_EXCL_EMB_RE = re.compile(
    r"(?<![\w/.,+\-%])(\d+(?:\.\d+)?)\s*MiB\s+(?:of\s+)?(?:untied\s+)?FP16\s+(?:embed_tokens|embeddings)\b",
    re.IGNORECASE,
)
_PROSE_WATT_CREDIT_RE = re.compile(
    r"(?<![\w/.,+\-%])([+-]?\d+(?:\.\d+)?)\s*W\s+(?:fleet|speculative)\s+(?:watt\s+)?credit\b",
    re.IGNORECASE,
)
_PROSE_REAL_LAYERS_RE = re.compile(
    r"(?<![\w/.,+\-%])(\d+)\s+real\s+(?:transformer\s+|Qwen2\.5\s+)?layers\b",
    re.IGNORECASE,
)
_PROSE_E51_TOP25_NIAH_RE = re.compile(
    r"\bE51\b(?:[^.;]|\.(?!\s|$)){0,80}?\btop25(?:[^.;]|\.(?!\s|$)){0,25}?"
    r"(?<![\w/.,+\-%])(\d+)/(\d+)\b",
    re.IGNORECASE,
)
_PROSE_E52_K1V1_NIAH_RE = re.compile(
    r"\bE52\b(?:[^.;]|\.(?!\s|$)){0,120}?\bk1v1_cn_g90\b(?:[^.;]|\.(?!\s|$)){0,35}?"
    r"(?<![\w/.,+\-%])(\d+)/(\d+)\b",
    re.IGNORECASE,
)
_ALLOWED_B_PER_KV: frozenset[float] = frozenset(
    {0.0, 36.0, 48.0, 52.0, 53.14, 54.0, 54.67, 60.0, 64.0, 68.0, 84.0, 512.0}
)


# ---------------------------------------------------------------- default paths
def default_bundle_dir(repo_root: str | os.PathLike[str] | None = None) -> Path:
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    return root / BUNDLED_DIR_REL


def default_e51_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E51_RECEIPT_NAME


def default_e52_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E52_RECEIPT_NAME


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


# ---------------------------------------------------------------- statistics
def wilson_ci95(
    hits: int, total: int, *, z: float = WILSON_Z_95
) -> tuple[float, float]:
    """Exact two-sided 95% Wilson score interval for binomial proportion."""
    if total <= 0 or hits < 0 or hits > total:
        _fail("BAD_WILSON", f"invalid binomial counts hits={hits}, total={total}")
    p = hits / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_two_sided_p(a_only_wins: int, b_only_wins: int) -> float:
    """Exact two-sided binomial McNemar p-value from discordant counts."""
    if a_only_wins < 0 or b_only_wins < 0:
        _fail("BAD_MCNEMAR", f"negative discordant counts {a_only_wins}, {b_only_wins}")
    n = a_only_wins + b_only_wins
    if n == 0:
        return 1.0
    k = min(a_only_wins, b_only_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def sign_test_exact_two_sided_p(diffs: Sequence[float]) -> float:
    """Exact two-sided binomial sign-test p-value on paired differences."""
    nz = [d for d in diffs if abs(d) > 1e-15]
    n = len(nz)
    if n == 0:
        return 1.0
    k = min(sum(1 for d in nz if d < 0.0), sum(1 for d in nz if d > 0.0))
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n))


def wilcoxon_exact_two_sided(diffs: Sequence[float]) -> tuple[float, float]:
    """Exact two-sided Wilcoxon signed-rank statistic W and p-value (exact DP)."""
    nz = [d for d in diffs if abs(d) > 1e-15]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0
    indexed = sorted(enumerate(nz), key=lambda x: abs(x[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(indexed[j + 1][1]) - abs(indexed[i][1])) <= 1e-15:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    w_pos = sum(r for d, r in zip(nz, ranks, strict=True) if d > 0.0)
    w_neg = sum(r for d, r in zip(nz, ranks, strict=True) if d < 0.0)
    w_obs = min(w_pos, w_neg)
    r2 = [round(2.0 * r) for r in ranks]
    obs2 = round(2.0 * w_obs)
    dp: dict[int, int] = {0: 1}
    for val in r2:
        ndp = dict(dp)
        for s, cnt in dp.items():
            ndp[s + val] = ndp.get(s + val, 0) + cnt
        dp = ndp
    le = sum(cnt for s, cnt in dp.items() if s <= obs2)
    return w_obs, min(1.0, 2.0 * le / float(1 << n))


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
    """Read a regular E51/E52 script and return (file_sha256, cuda_src_sha256, (dev, ino))."""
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
    """Verify root ``SHA256SUMS.txt`` strictly; fail closed on any tamper or omission."""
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
            f"SHA256SUMS.txt missing expected Bundle 20 entries: {', '.join(missing)}",
        )
    return True, sums_path, sums_id


def _verify_archived_bundle20_root(
    root: Path,
    *,
    e51_fsha: str,
    e52_fsha: str,
    manifest_fsha: str,
) -> tuple[bool, Path, Path, Path, list[Path], list[tuple[int, int]]]:
    """Verify root ``SHA256SUMS.txt`` covers all 6 archived Bundle 20 files."""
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
            BUNDLED_E51_RECEIPT_REL.as_posix(): e51_fsha,
            BUNDLED_E52_RECEIPT_REL.as_posix(): e52_fsha,
            BUNDLED_MANIFEST_REL.as_posix(): manifest_fsha,
            BUNDLED_README_REL.as_posix(): readme_fsha,
            COMPANION_ANALYZER_REL.as_posix(): analyzer_fsha,
            COMPANION_TEST_SUITE_REL.as_posix(): test_fsha,
        },
    )
    return (
        root_ok,
        readme_path,
        analyzer_path,
        test_path,
        [sums_path, readme_path, analyzer_path, test_path],
        [sums_id, readme_id, analyzer_id, test_id],
    )


# ---------------------------------------------------------------- OPSEC / scan
def _is_exact_zero_number(val: Any) -> bool:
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
        out = f"{out}[{part}]" if isinstance(part, int) else f"{out}.{part}"
    return out


def _check_string_opsec(text: str, path_tuple: tuple[str | int, ...]) -> None:
    for code, pat in _OPSEC_PATTERNS:
        if pat.search(text) is not None:
            _fail(code, f"{_format_scan_path(path_tuple)}: OPSEC pattern rejected")


def _scan_doc(obj: Any, where: str) -> None:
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


def _req_int_list(
    mapping: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> list[int]:
    raw = _req_list(mapping, key, where)
    out: list[int] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, int):
            _fail("BAD_TYPE", f"{where}.{key}[{idx}]: expected int")
        if lo is not None and item < lo:
            _fail("OUT_OF_RANGE", f"{where}.{key}[{idx}]={item} < {lo}")
        if hi is not None and item > hi:
            _fail("OUT_OF_RANGE", f"{where}.{key}[{idx}]={item} > {hi}")
        out.append(item)
    return out


def _req_float_list(
    mapping: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> list[float]:
    raw = _req_list(mapping, key, where)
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
        if lo is not None and fv < lo:
            _fail("OUT_OF_RANGE", f"{where}.{key}[{idx}]={fv} < {lo}")
        if hi is not None and fv > hi:
            _fail("OUT_OF_RANGE", f"{where}.{key}[{idx}]={fv} > {hi}")
        out.append(fv)
    return out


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


def _is_valid_ascii_nonempty(val: Any) -> bool:
    return isinstance(val, str) and bool(val) and val.isascii()


def _is_valid_sha256_str(val: Any) -> bool:
    return isinstance(val, str) and _SHA_RE.fullmatch(val) is not None


def _safe_exp(val: float, where: str) -> float:
    try:
        out = math.exp(val)
    except OverflowError:
        _fail("BAD_FLOAT", f"{where}: math.exp({val!r}) overflowed")
    if not math.isfinite(out):
        _fail("BAD_FLOAT", f"{where}: math.exp({val!r}) non-finite")
    return out


# ---------------------------------------------------------------- math & stat helpers
def _timing_mean_bounds(
    n: int, mn: float, med: float, p95: float, mx: float, where: str
) -> tuple[float, float]:
    """Exact order-statistic mean bounds for ``(n, min, median, s[int(0.95*(n-1))], max)``."""
    eps = 1e-9
    if n == 1:
        if not (
            abs(mn - med) <= eps and abs(med - p95) <= eps and abs(p95 - mx) <= eps
        ):
            _fail("CONTRADICTORY_TIMING", f"{where}: n=1 requires min==med==p95==max")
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
    n = _req_int(t, "n", where, lo=1, hi=10000)
    med = _req_float(t, "median_ms", where, lo=1e-6, hi=1e7)
    mean = _req_float(t, "mean_ms", where, lo=1e-6, hi=1e7)
    mn = _req_float(t, "min_ms", where, lo=1e-6, hi=1e7)
    p95 = _req_float(t, "p95_ms", where, lo=1e-6, hi=1e7)
    mx = _req_float(t, "max_ms", where, lo=1e-6, hi=1e7)
    if n == 2:
        if not (abs(p95 - mn) <= 1e-9 and mn <= med + 1e-9 and med <= mx + 1e-9):
            _fail(
                "CONTRADICTORY_TIMING",
                f"{where}: n=2 requires p95==min <= med <= max",
            )
    elif not (mn <= med + 1e-9 and med <= p95 + 1e-9 and p95 <= mx + 1e-9):
        _fail("CONTRADICTORY_TIMING", f"{where}: requires min <= med <= p95 <= max")
    lo_mean, hi_mean = _timing_mean_bounds(n, mn, med, p95, mx, where)
    if not (lo_mean - 1e-6 <= mean <= hi_mean + 1e-6):
        _fail(
            "CONTRADICTORY_TIMING",
            f"{where}: mean_ms={mean!r} outside quantile polytope "
            f"[{lo_mean!r}, {hi_mean!r}]",
        )
    return n, med, mean, mn, p95, mx


def _validate_pct_grid(val: float, denom: int, label: str) -> None:
    k = round(val * float(denom) / 100.0)
    if not (0 <= k <= denom) or abs(val - 100.0 * float(k) / float(denom)) > 1e-6:
        _fail(
            "CONTRADICTORY_GRID",
            f"{label}={val!r} not on exact 100*k/{denom} grid",
        )


def _check_ci_support(
    ci_lo: float,
    ci_hi: float,
    point: float,
    diffs: Sequence[float],
    where: str,
    *,
    tol: float = 1e-9,
) -> None:
    if not (min(diffs) - tol <= ci_lo and ci_hi <= max(diffs) + tol):
        _fail(
            "BAD_CI95",
            f"{where}: ci95=[{ci_lo}, {ci_hi}] outside support "
            f"[{min(diffs)}, {max(diffs)}]",
        )
    if not (ci_lo - tol <= point <= ci_hi + tol):
        _fail("BAD_CI95", f"{where}: point={point} outside ci95=[{ci_lo}, {ci_hi}]")


def _check_bootstrap_contrast(
    ci_lo: float,
    ci_hi: float,
    dnll: float,
    p_val: float,
    diffs: Sequence[float],
    where: str,
) -> None:
    _check_ci_support(ci_lo, ci_hi, dnll, diffs, where)
    k_p = round(p_val * float(_BOOTSTRAP_P_GRID_DENOM))
    if abs(p_val - float(k_p) / float(_BOOTSTRAP_P_GRID_DENOM)) > 1e-9:
        _fail(
            "CONTRADICTORY_PVAL",
            f"{where}.p_boot_two_sided={p_val!r} not on exact "
            f"1/{_BOOTSTRAP_P_GRID_DENOM} grid",
        )
    if max(diffs) < 0.0 and (p_val != 0.0 or dnll >= 0.0 or ci_hi >= 0.0):
        _fail(
            "CONTRADICTORY_BOOTSTRAP",
            f"{where}: all diffs < 0 requires p=0.0, dnll<0, ci_hi<0",
        )
    if min(diffs) > 0.0 and (p_val != 0.0 or dnll <= 0.0 or ci_lo <= 0.0):
        _fail(
            "CONTRADICTORY_BOOTSTRAP",
            f"{where}: all diffs > 0 requires p=0.0, dnll>0, ci_lo>0",
        )
    if (ci_hi < 0.0 or ci_lo > 0.0) and p_val > 0.05 + 1e-4:
        _fail(
            "CONTRADICTORY_BOOTSTRAP",
            f"{where}: CI [{ci_lo}, {ci_hi}] excludes 0 but p={p_val}",
        )
    if (ci_lo <= 0.0 <= ci_hi) and p_val < 0.05 - 1e-4:
        _fail(
            "CONTRADICTORY_BOOTSTRAP",
            f"{where}: CI [{ci_lo}, {ci_hi}] crosses 0 but p={p_val}",
        )


def _exact_p95_from_iters(iters: Sequence[float]) -> float:
    ordered = sorted(iters)
    idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return ordered[idx]


# ---------------------------------------------------------------- telemetry
def _validate_telemetry_snapshot(
    snap: Mapping[str, Any],
    where: str,
    holds: list[str],
    prefix: str,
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
        holds.append(f"{prefix}_HW_NOT_TESLA_T4")

    nvml_used = _req_float(snap, "nvml_vram_used_mib", where, lo=0.0, hi=1e6)
    nvml_free = _req_float(snap, "nvml_vram_free_mib", where, lo=0.0, hi=1e6)
    nvml_total = _req_float(snap, "nvml_vram_total_mib", where, lo=1.0, hi=1e6)
    _check_close(
        f"{where}.nvml_vram_sum", nvml_used + nvml_free, nvml_total, abs_tol=0.15
    )
    if not math.isclose(nvml_total, T4_MEMORY_TOTAL_MIB, abs_tol=1.0, rel_tol=0.0):
        holds.append(f"{prefix}_HW_VRAM_MISMATCH")

    cuda_used = _req_float(snap, "cuda_mem_get_info_used_mib", where, lo=0.0, hi=1e6)
    cuda_free = _req_float(snap, "cuda_mem_get_info_free_mib", where, lo=0.0, hi=1e6)
    cuda_total = _req_float(snap, "cuda_mem_get_info_total_mib", where, lo=1.0, hi=1e6)
    _check_close(
        f"{where}.cuda_mem_sum", cuda_used + cuda_free, cuda_total, abs_tol=0.15
    )
    if cuda_total > nvml_total + 1.0:
        holds.append(f"{prefix}_HW_VRAM_MISMATCH")

    torch_alloc = _req_float(snap, "torch_allocated_mib", where, lo=0.0, hi=1e6)
    torch_res = _req_float(snap, "torch_reserved_mib", where, lo=0.0, hi=1e6)
    if torch_alloc > torch_res + 1.0:
        _fail(
            "CONTRADICTORY_VRAM",
            f"{where}: torch_allocated_mib ({torch_alloc}) > torch_reserved_mib ({torch_res})",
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
    if abs(power_cap - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.append(f"{prefix}_HW_POWER_CAP_NOT_70W")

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
        "power_draw_w": power_draw,
        "enforced_power_cap_w": power_cap,
        "temp_c": temp_c,
        "sm_clock_mhz": sm_clk,
        "mem_clock_mhz": mem_clk,
    }


def _validate_nvidia_smi(
    smi: Mapping[str, Any], where: str, holds: list[str], prefix: str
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
            "BAD_NVIDIA_SMI_CSV", f"{where}.raw_csv: expected 10 cols, got {len(parts)}"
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
        holds.append(f"{prefix}_HW_NOT_TESLA_T4")
    if abs(pwr_lim - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.append(f"{prefix}_HW_POWER_CAP_NOT_70W")
    if not math.isclose(mem_tot, T4_MEMORY_TOTAL_MIB, abs_tol=1.0, rel_tol=0.0):
        holds.append(f"{prefix}_HW_VRAM_MISMATCH")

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


def _validate_build_and_spill(
    build: Mapping[str, Any],
    where: str,
    prefix: str,
    expected_ptxas: frozenset[str],
    expected_rt: frozenset[str],
    holds: list[str],
) -> dict[str, Any]:
    _req_exact_keys(build, _BUILD_FIELDS, where)
    compile_wall_s = _req_float(build, "compile_wall_s", where, lo=0.01, hi=3600.0)
    nvcc_version = _req_str(build, "nvcc_version", where)
    nvcc_cmd = _req_str(build, "nvcc_cmd", where)
    if "-arch=sm_75" not in nvcc_cmd:
        _fail("BAD_NVCC_CMD", f"{where}.nvcc_cmd missing -arch=sm_75")
    cuda_src_sha = _req_sha256(build, "cuda_src_sha256", where)
    num_sm = _req_int(build, "num_sm", where, lo=1, hi=1024)
    if num_sm != T4_NUM_SM:
        holds.append(f"{prefix}_HW_SM_COUNT_MISMATCH")

    ptxas = _req_dict(build, "ptxas_kernels", where)
    _req_exact_keys(ptxas, expected_ptxas, f"{where}.ptxas_kernels")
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
    if (
        ptxas_tot_stored != len(ptxas)
        or ptxas_zero_stored != ptxas_zero
        or ptxas_all_stored != (ptxas_zero == len(ptxas))
    ):
        _fail("CONTRADICTORY_PTXAS", f"{where}: PTXAS summary mismatch")
    if not ptxas_all_stored or total_spill_stores > 0 or total_spill_loads > 0:
        holds.append(f"{prefix}_PTXAS_SPILLS_DETECTED")

    rt = _req_dict(build, "runtime_kernels", where)
    _req_exact_keys(rt, expected_rt, f"{where}.runtime_kernels")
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
    if (
        rt_tot_stored != len(rt)
        or rt_zero_stored != rt_zero
        or rt_all_stored != (rt_zero == len(rt))
    ):
        _fail("CONTRADICTORY_RUNTIME", f"{where}: runtime summary mismatch")
    if not rt_all_stored or total_local_bytes > 0:
        holds.append(f"{prefix}_RUNTIME_LOCAL_MEM_NONZERO")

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
    }


def _verify_file_and_script_pins(
    prefix: str,
    *,
    script_sha: str,
    script_sha_src: str,
    cuda_sha: str,
    receipt_file_sha256: str | None,
    expected_receipt_file_sha256: str | None,
    seal: str,
    expected_receipt_sha256: str | None,
    script_sha256_actual: str | None,
    expected_script_sha256: str | None,
    cuda_source_sha256_actual: str | None,
    expected_cuda_source_sha256: str | None,
    readme_sha256_actual: str | None,
    expected_readme_sha256: str | None,
) -> None:
    if script_sha_src == "cuda_src_fallback" and not hmac.compare_digest(
        script_sha, cuda_sha
    ):
        _fail(
            "CONTRADICTORY_SCRIPT_SHA",
            f"{prefix}: script_sha256_source='cuda_src_fallback' but "
            f"script_sha256={script_sha} != cuda_src_sha256={cuda_sha}",
        )
    if receipt_file_sha256 is not None:
        if _SHA_RE.fullmatch(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", f"invalid {prefix} receipt_file_sha256")
        _check_pin(
            f"{prefix}.receipt_file_sha256",
            receipt_file_sha256,
            expected_receipt_file_sha256,
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("MISSING_DIGEST", f"{prefix} receipt_file_sha256 required for pin check")
    _check_pin(f"{prefix}.receipt_sha256", seal, expected_receipt_sha256)

    if script_sha256_actual is not None:
        if _SHA_RE.fullmatch(script_sha256_actual) is None:
            _fail("BAD_DIGEST", f"invalid {prefix} script_sha256_actual")
        if script_sha_src in (
            "file",
            "ipython_linecache_marker",
            "module_source_marker",
            "module_source",
        ):
            _check_pin(f"{prefix}.script_file_sha256", script_sha256_actual, script_sha)
        _check_pin(
            f"{prefix}.script_sha256", script_sha256_actual, expected_script_sha256
        )
    elif expected_script_sha256 is not None:
        if script_sha_src in (
            "file",
            "ipython_linecache_marker",
            "module_source_marker",
            "module_source",
        ):
            _check_pin(f"{prefix}.script_sha256", script_sha, expected_script_sha256)
        else:
            _fail(
                "MISSING_DIGEST",
                f"{prefix} script_sha256_actual required when script_sha256_source == 'cuda_src_fallback'",
            )

    if cuda_source_sha256_actual is not None:
        if _SHA_RE.fullmatch(cuda_source_sha256_actual) is None:
            _fail("BAD_DIGEST", f"invalid {prefix} cuda_source_sha256_actual")
        _check_pin(
            f"{prefix}.cuda_source_ast_sha256", cuda_source_sha256_actual, cuda_sha
        )
        _check_pin(
            f"{prefix}.cuda_source_sha256",
            cuda_source_sha256_actual,
            expected_cuda_source_sha256,
        )
    elif expected_cuda_source_sha256 is not None:
        _check_pin(
            f"{prefix}.cuda_source_sha256", cuda_sha, expected_cuda_source_sha256
        )

    if readme_sha256_actual is not None:
        if _SHA_RE.fullmatch(readme_sha256_actual) is None:
            _fail("BAD_DIGEST", f"invalid {prefix} readme_sha256_actual")
        _check_pin(
            f"{prefix}.readme_sha256", readme_sha256_actual, expected_readme_sha256
        )
    elif expected_readme_sha256 is not None:
        _fail("MISSING_DIGEST", f"{prefix} readme_sha256_actual required for pin check")


def _validate_dataset(
    ds: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> dict[str, Any]:
    _req_exact_keys(ds, _DATASET_FIELDS, where)
    ds_id = _req_str(ds, "dataset_id", where)
    ds_file = _req_str(ds, "dataset_file", where)
    ds_sha = _req_str(ds, "dataset_sha", where)
    ds_lines = _req_int(ds, "num_nonempty_lines", where, lo=1)
    ds_chars = _req_int(ds, "num_chars", where, lo=1)
    ds_tsha = _req_sha256(ds, "text_sha256", where)
    if (
        ds_id != DATASET_ID
        or ds_file != DATASET_FILE
        or ds_sha != DATASET_SHA
        or ds_lines != DATASET_NUM_NONEMPTY_LINES
        or ds_chars != DATASET_NUM_CHARS
        or ds_tsha != DATASET_TEXT_SHA256
    ):
        holds.append(f"{prefix}_SUITE2_DATASET_OR_MODEL_MISMATCH")
    return {
        "dataset_id": ds_id,
        "dataset_file": ds_file,
        "dataset_sha": ds_sha,
        "num_nonempty_lines": ds_lines,
        "num_chars": ds_chars,
        "text_sha256": ds_tsha,
    }


def _validate_excluded_embeddings(
    excl: Mapping[str, Any],
    nvml_used: float,
    where: str,
    holds: list[str],
    prefix: str,
    *,
    require_2004_text: bool,
) -> tuple[float, float]:
    _req_exact_keys(excl, _EXCL_EMB_FIELDS, where)
    emb = _req_float(excl, "excluded_embed_tokens_fp16_mib", where, lo=0.0)
    lmh = _req_float(excl, "excluded_lm_head_fp16_mib", where, lo=0.0)
    comb = _req_float(excl, "excluded_combined_untied_fp16_mib", where, lo=0.0)
    proj = _req_float(excl, "projected_with_fp16_embeddings_mib", where, lo=0.0)
    exceeds = _req_bool(excl, "would_exceed_t4_15360_mib", where)
    note = _req_str(excl, "honest_note", where)
    _check_close(f"{where}.combined", comb, emb + lmh, abs_tol=0.05)
    _check_close(
        f"{where}.projected_with_fp16_embeddings_mib",
        proj,
        nvml_used + comb,
        abs_tol=0.25,
    )
    if exceeds != (proj > T4_MEMORY_TOTAL_MIB):
        _fail(
            "CONTRADICTORY_VRAM",
            f"{where}.would_exceed_t4_15360_mib={exceeds} vs proj={proj}",
        )
    text_ok = "embed_tokens" in note and "lm_head" in note
    if require_2004_text:
        text_ok = text_ok and "2,004.0" in note
    if (
        not math.isclose(emb, FP16_UNTIED_EMB_MIB, abs_tol=0.5, rel_tol=0.0)
        or not math.isclose(lmh, FP16_UNTIED_LM_HEAD_MIB, abs_tol=0.5, rel_tol=0.0)
        or not math.isclose(comb, FP16_UNTIED_COMBINED_MIB, abs_tol=0.5, rel_tol=0.0)
        or not exceeds
        or not text_ok
    ):
        holds.append(f"{prefix}_SUITE3_EXCLUDED_EMBEDDINGS_NOT_DISCLOSED")
    return comb, proj


# ---------------------------------------------------------------- E51 validation
def _validate_e51_suite1(
    s1: Mapping[str, Any], holds: list[str]
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    where = "$e51.suite1_unified_sm75_kernels"
    _req_exact_keys(s1, _E51_SUITE1_FIELDS, where)

    probes = _req_dict(s1, "hardware_lop3_probes", where)
    _req_exact_keys(probes, _LOP3_PROBE_FIELDS, f"{where}.hardware_lop3_probes")
    probe_vals = {
        k: _req_float(probes, k, f"{where}.hardware_lop3_probes", lo=0.0)
        for k in sorted(_LOP3_PROBE_FIELDS)
    }
    if any(v != 0.0 for v in probe_vals.values()):
        holds.append("E51_LOP3_PROBE_NONZERO_ERR")

    exact = _req_dict(s1, "exactness_cases", where)
    _req_exact_keys(exact, _EXACTNESS_CASE_KEYS, f"{where}.exactness_cases")
    min_cos_by_fmt: dict[str, float] = {fmt: 2.0 for fmt in _E51_EXACTNESS_FORMATS}
    global_min_cos = 2.0
    pass_cells = 0
    total_cells = 0
    for cname in sorted(_EXACTNESS_CASE_KEYS):
        cdict = _req_dict(exact, cname, f"{where}.exactness_cases")
        _req_exact_keys(cdict, _E51_EXACTNESS_FORMATS, f"{where}.exactness.{cname}")
        for fmt in sorted(_E51_EXACTNESS_FORMATS):
            cell = _req_dict(cdict, fmt, f"{where}.exactness.{cname}")
            cwhere = f"{where}.exactness.{cname}.{fmt}"
            _req_exact_keys(cell, _EXACTNESS_CELL_FIELDS, cwhere)
            _req_float(cell, "k_scale_max_abs_err", cwhere, lo=0.0, hi=1.0)
            _req_float(cell, "v_scale_max_abs_err", cwhere, lo=0.0, hi=1.0)
            cos = _req_float(cell, "cosine", cwhere, lo=-1.0, hi=1.0001)
            max_err = _req_float(cell, "max_abs_err", cwhere, lo=0.0)
            mean_err = _req_float(cell, "mean_abs_err", cwhere, lo=0.0)
            _req_float(cell, "mse", cwhere, lo=0.0)
            _req_float(cell, "rel_l2_err", cwhere, lo=0.0)
            all_fin = _req_bool(cell, "all_finite", cwhere)
            if mean_err > max_err + 1e-12:
                _fail(
                    "CONTRADICTORY_EXACTNESS",
                    f"{cwhere}: mean_abs_err ({mean_err}) > max_abs_err ({max_err})",
                )
            total_cells += 1
            min_cos_by_fmt[fmt] = min(min_cos_by_fmt[fmt], cos)
            global_min_cos = min(global_min_cos, cos)
            if all_fin and cos >= 0.99999:
                pass_cells += 1

    stored_min = _req_dict(s1, "min_cuda_vs_python_cos_by_format", where)
    _req_exact_keys(
        stored_min, _E51_EXACTNESS_FORMATS, f"{where}.min_cuda_vs_python_cos_by_format"
    )
    for fmt in sorted(_E51_EXACTNESS_FORMATS):
        sval = _req_float(
            stored_min,
            fmt,
            f"{where}.min_cuda_vs_python_cos_by_format",
            lo=-1.0,
            hi=1.0001,
        )
        _check_close(f"{where}.min_cos.{fmt}", sval, min_cos_by_fmt[fmt], abs_tol=1e-12)

    all_4_ok = _req_bool(s1, "all_4_formats_cos_ge_0p99999", where)
    if all_4_ok != all(v >= 0.99999 for v in min_cos_by_fmt.values()):
        _fail(
            "CONTRADICTORY_EXACTNESS", f"{where}.all_4_formats_cos_ge_0p99999 mismatch"
        )
    if not all_4_ok or pass_cells != total_cells:
        holds.append("E51_SUITE1_EXACTNESS_FAILED")

    neg = _req_dict(s1, "negative_controls", where)
    _req_exact_keys(neg, _E51_NEG_CTRL_FIELDS, f"{where}.negative_controls")
    neg_cos = {
        k: _req_float(neg, k, f"{where}.negative_controls", lo=-1.0, hi=1.0001)
        for k in sorted(_E51_NEG_CTRL_FIELDS - {"all_negative_controls_degraded"})
    }
    neg_flag = _req_bool(neg, "all_negative_controls_degraded", f"{where}.neg_ctrl")
    if neg_flag != all(v < 0.5 for v in neg_cos.values()):
        _fail("CONTRADICTORY_NEG_CTRL", f"{where}.all_negative_controls_degraded")
    if not neg_flag:
        holds.append("E51_SUITE1_NEGATIVE_CONTROLS_FAILED")

    base = _req_dict(s1, "single_layer_768k_decode_baseline", where)
    _req_exact_keys(
        base,
        frozenset(_E51_S1_BASELINE_FORMATS.keys()),
        f"{where}.single_layer_768k_decode_baseline",
    )
    baseline_medians: dict[str, dict[str, float]] = {}
    for fmt, exp_bpk in _E51_S1_BASELINE_FORMATS.items():
        fdict = _req_dict(base, fmt, f"{where}.single_layer_768k_decode_baseline")
        _req_exact_keys(
            fdict, frozenset({"M1", "M16"}), f"{where}.single_layer_768k.{fmt}"
        )
        baseline_medians[fmt] = {}
        for mkey in ("M1", "M16"):
            cell = _req_dict(fdict, mkey, f"{where}.single_layer_768k.{fmt}")
            cwhere = f"{where}.single_layer_768k.{fmt}.{mkey}"
            _req_exact_keys(cell, _S1_BASELINE_CELL_FIELDS, cwhere)
            _, med, _, _, _, _ = _check_timing_ordering(cell, cwhere)
            bpk = _req_int(cell, "bytes_per_kv", cwhere, lo=1)
            kv_bytes = _req_int(cell, "kv_bytes_1layer", cwhere, lo=1)
            exp_kv_bytes = SEQ_LEN_768K * LLAMA3_KV_HEADS * exp_bpk
            if bpk != exp_bpk or kv_bytes != exp_kv_bytes:
                _fail("CONTRADICTORY_BYTES", f"{cwhere}: bytes/kv mismatch")
            bw = _req_float(cell, "effective_bw_gb_s", cwhere, lo=0.0)
            _check_close(
                f"{cwhere}.effective_bw_gb_s",
                bw,
                exp_kv_bytes / (med * 1e6),
                abs_tol=1e-4,
            )
            _req_int(cell, "mma_splits", cwhere, lo=1, hi=256)
            baseline_medians[fmt][mkey] = med

    _validate_telemetry_snapshot(
        _req_dict(s1, "telemetry_end", where),
        f"{where}.telemetry_end",
        holds,
        "E51",
        expect_native=True,
    )
    return (
        {
            "suite1_lop3_max_err": max(probe_vals.values()),
            "suite1_exactness_pass_cells": pass_cells,
            "suite1_exactness_total_cells": total_cells,
            "suite1_exactness_min_cosine": global_min_cos,
            "suite1_all_4_formats_cos_ge_0p99999": all_4_ok,
            "suite1_neg_controls_degraded": neg_flag,
            "suite1_neg_controls_max_cos": max(neg_cos.values()),
            "suite1_768k_k3v2_m1_ms": baseline_medians["k3v2"]["M1"],
            "suite1_768k_k3v2_m16_ms": baseline_medians["k3v2"]["M16"],
            "suite1_768k_k2v2_m1_ms": baseline_medians["k2v2"]["M1"],
            "suite1_768k_k2v2_m16_ms": baseline_medians["k2v2"]["M16"],
            "suite1_768k_k1v1_cn_m1_ms": baseline_medians["k1v1_cn"]["M1"],
            "suite1_768k_k1v1_cn_m16_ms": baseline_medians["k1v1_cn"]["M16"],
        },
        baseline_medians,
    )


def _validate_e51_sigma_perp(
    sp: Mapping[str, Any], n_layers: int, where: str, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(sp, _E51_SIGMA_PERP_FIELDS, where)
    warmup_seq = _req_int(sp, "warmup_seq_len", where, lo=1)
    disjoint = _req_bool(sp, "warmup_disjoint_from_eval", where)
    _req_float(sp, "warmup_elapsed_s", where, lo=0.0, hi=3600.0)
    if _req_int(sp, "num_layers", where, lo=1) != n_layers:
        _fail("CONTRADICTORY_RANKING", f"{where}.num_layers mismatch")
    per_layer_raw = _req_list(sp, "per_layer", where)
    if len(per_layer_raw) != n_layers:
        _fail("CONTRADICTORY_RANKING", f"{where}.per_layer len mismatch")

    sp_vals: list[float] = []
    tail_vals: list[float] = []
    rank_desc_by_layer: dict[int, int] = {}
    for idx, row_raw in enumerate(per_layer_raw):
        if not isinstance(row_raw, Mapping):
            _fail("BAD_TYPE", f"{where}.per_layer[{idx}]: expected object")
        rwhere = f"{where}.per_layer[{idx}]"
        _req_exact_keys(row_raw, _PER_LAYER_FIELDS, rwhere)
        layer_idx = _req_int(row_raw, "layer", rwhere, lo=0, hi=n_layers - 1)
        if layer_idx != idx:
            _fail("CONTRADICTORY_RANKING", f"{rwhere}.layer={layer_idx} != {idx}")
        q_rms = _req_float(row_raw, "q_rms", rwhere, lo=1e-9)
        k_mc_rms = _req_float(row_raw, "k_mc_rms", rwhere, lo=1e-9)
        sigma_perp = _req_float(row_raw, "sigma_perp", rwhere, lo=1e-9)
        sigma_tail = _req_float(row_raw, "sigma_perp_tail64", rwhere, lo=1e-9)
        rdesc = _req_int(row_raw, "rank_desc", rwhere, lo=0, hi=n_layers - 1)
        _check_close(
            f"{rwhere}.sigma_perp",
            sigma_perp,
            q_rms * k_mc_rms * SIGMA_PERP_CONST,
            abs_tol=1e-9,
        )
        sp_vals.append(sigma_perp)
        tail_vals.append(sigma_tail)
        rank_desc_by_layer[layer_idx] = rdesc

    sp_min = _req_float(sp, "sigma_perp_min", where, lo=1e-9)
    sp_mean = _req_float(sp, "sigma_perp_mean", where, lo=1e-9)
    sp_max = _req_float(sp, "sigma_perp_max", where, lo=1e-9)
    sp_ratio = _req_float(sp, "sigma_perp_max_over_min_ratio", where, lo=1.0)
    _check_close(f"{where}.sigma_perp_min", sp_min, min(sp_vals), abs_tol=1e-9)
    _check_close(
        f"{where}.sigma_perp_mean", sp_mean, statistics.fmean(sp_vals), abs_tol=1e-9
    )
    _check_close(f"{where}.sigma_perp_max", sp_max, max(sp_vals), abs_tol=1e-9)
    _check_close(
        f"{where}.sigma_perp_max_over_min_ratio",
        sp_ratio,
        max(sp_vals) / min(sp_vals),
        abs_tol=1e-9,
    )

    ranked = _req_int_list(sp, "ranked_layers_desc", where, lo=0, hi=n_layers - 1)
    expected_ranked = sorted(range(n_layers), key=lambda i: (-sp_vals[i], i))
    if ranked != expected_ranked:
        _fail("CONTRADICTORY_RANKING", f"{where}.ranked_layers_desc mismatch")
    for rank_pos, l_idx in enumerate(ranked):
        if rank_desc_by_layer[l_idx] != rank_pos:
            _fail("CONTRADICTORY_RANKING", f"{where}.rank_desc mismatch")

    k25 = round(0.25 * n_layers)
    k375 = round(0.375 * n_layers)
    k50 = round(0.50 * n_layers)
    top25 = _req_int_list(sp, "top25_k3v2_layers", where, lo=0, hi=n_layers - 1)
    bot25 = _req_int_list(sp, "bottom25_k3v2_layers", where, lo=0, hi=n_layers - 1)
    top375 = _req_int_list(sp, "top37p5_k3v2_layers", where, lo=0, hi=n_layers - 1)
    top50 = _req_int_list(sp, "top50_k3v2_layers", where, lo=0, hi=n_layers - 1)
    if (
        top25 != sorted(ranked[:k25])
        or bot25 != sorted(ranked[-k25:])
        or top375 != sorted(ranked[:k375])
        or top50 != sorted(ranked[:k50])
    ):
        _fail("CONTRADICTORY_RANKING", f"{where}: layer tier partition mismatch")

    tail_ranked = sorted(range(n_layers), key=lambda i: (-tail_vals[i], i))
    exp_overlap = len(set(top25) & set(tail_ranked[:k25]))
    overlap = _req_int(sp, "top25_overlap_with_tail64", where, lo=0, hi=k25)
    if overlap != exp_overlap:
        _fail("CONTRADICTORY_RANKING", f"{where}.top25_overlap_with_tail64 mismatch")
    if not disjoint or warmup_seq < 256 or sp_ratio <= 1.5 or overlap < max(1, k25 - 1):
        holds.append("E51_SUITE2_SIGMA_PERP_RANKING_FAILED")

    return {
        "k25": k25,
        "k375": k375,
        "k50": k50,
        "ranked_layers_desc": ranked,
        "top25": top25,
        "bot25": bot25,
        "top50": top50,
        "sigma_perp_by_layer": sp_vals,
        "sigma_perp_min": sp_min,
        "sigma_perp_mean": sp_mean,
        "sigma_perp_max": sp_max,
        "sigma_perp_ratio": sp_ratio,
        "top25_overlap_with_tail64": overlap,
    }


def _validate_e51_suite2_ppl(
    ppl_blk: Mapping[str, Any],
    n_layers: int,
    sp_info: Mapping[str, Any],
    where: str,
    holds: list[str],
) -> dict[str, Any]:
    _req_exact_keys(ppl_blk, _E51_PPL_BLOCK_FIELDS, where)
    num_win = _req_int(ppl_blk, "num_windows", where, lo=1, hi=1000)
    prefill = _req_int(ppl_blk, "prefill_len", where, lo=1)
    eval_per = _req_int(ppl_blk, "eval_tokens_per_window", where, lo=1)
    tot_eval = _req_int(ppl_blk, "total_eval_tokens", where, lo=1)
    if tot_eval != num_win * eval_per:
        _fail("CONTRADICTORY_MATH", f"{where}.total_eval_tokens mismatch")
    sink = _req_int(ppl_blk, "sink", where, lo=0)
    recent = _req_int(ppl_blk, "recent", where, lo=0)
    if (
        num_win != _PPL_NUM_WINDOWS
        or prefill != 3840
        or eval_per != _PPL_EVAL_TOKENS_PER_WINDOW
        or sink != 4
        or recent != 64
    ):
        holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")
    _req_float(ppl_blk, "elapsed_s", where, lo=0.01, hi=36000.0)

    k25, k375, k50 = int(sp_info["k25"]), int(sp_info["k375"]), int(sp_info["k50"])
    expected_avg_b: dict[str, float] = {
        "fp16_ref": float(BYTES_PER_KV_FP16),
        "neg_ctrl_zero_cold": 0.0,
        "k1v1_uip_raw": float(BYTES_PER_KV_K1V1),
        "k1v1_cn_g90": float(BYTES_PER_KV_K1V1),
        "hetero_bottom25_k3v2": (
            k25 * BYTES_PER_KV_K3V2 + (n_layers - k25) * BYTES_PER_KV_K1V1
        )
        / n_layers,
        "hetero_top25_k3v2": (
            k25 * BYTES_PER_KV_K3V2 + (n_layers - k25) * BYTES_PER_KV_K1V1
        )
        / n_layers,
        "hetero_top37p5_k3v2": (
            k375 * BYTES_PER_KV_K3V2 + (n_layers - k375) * BYTES_PER_KV_K1V1
        )
        / n_layers,
        "hetero_top50_k3v2": (
            k50 * BYTES_PER_KV_K3V2 + (n_layers - k50) * BYTES_PER_KV_K1V1
        )
        / n_layers,
        "uniform_k2v2": float(BYTES_PER_KV_K2V2),
    }
    expected_fmt_calls: dict[str, dict[str, int]] = {
        "fp16_ref": {"k3v2": 0, "k2v2": 0, "k1v1_cn": 0, "k1v1_uip_raw": 0, "zero": 0},
        "neg_ctrl_zero_cold": {
            "k3v2": 0,
            "k2v2": 0,
            "k1v1_cn": 0,
            "k1v1_uip_raw": 0,
            "zero": num_win * n_layers,
        },
        "k1v1_uip_raw": {
            "k3v2": 0,
            "k2v2": 0,
            "k1v1_cn": 0,
            "k1v1_uip_raw": num_win * n_layers,
            "zero": 0,
        },
        "k1v1_cn_g90": {
            "k3v2": 0,
            "k2v2": 0,
            "k1v1_cn": num_win * n_layers,
            "k1v1_uip_raw": 0,
            "zero": 0,
        },
        "hetero_bottom25_k3v2": {
            "k3v2": num_win * k25,
            "k2v2": 0,
            "k1v1_cn": num_win * (n_layers - k25),
            "k1v1_uip_raw": 0,
            "zero": 0,
        },
        "hetero_top25_k3v2": {
            "k3v2": num_win * k25,
            "k2v2": 0,
            "k1v1_cn": num_win * (n_layers - k25),
            "k1v1_uip_raw": 0,
            "zero": 0,
        },
        "hetero_top37p5_k3v2": {
            "k3v2": num_win * k375,
            "k2v2": 0,
            "k1v1_cn": num_win * (n_layers - k375),
            "k1v1_uip_raw": 0,
            "zero": 0,
        },
        "hetero_top50_k3v2": {
            "k3v2": num_win * k50,
            "k2v2": 0,
            "k1v1_cn": num_win * (n_layers - k50),
            "k1v1_uip_raw": 0,
            "zero": 0,
        },
        "uniform_k2v2": {
            "k3v2": 0,
            "k2v2": num_win * n_layers,
            "k1v1_cn": 0,
            "k1v1_uip_raw": 0,
            "zero": 0,
        },
    }

    methods = _req_dict(ppl_blk, "methods", where)
    _req_exact_keys(methods, _E51_PPL_METHODS, f"{where}.methods")
    per_win_map: dict[str, list[float]] = {}
    nll_map: dict[str, float] = {}
    ppl_map: dict[str, float] = {}
    kl_map: dict[str, float] = {}
    top1_map: dict[str, float] = {}

    for mname in ["fp16_ref", *sorted(_E51_PPL_METHODS - {"fp16_ref"})]:
        mv = _req_dict(methods, mname, f"{where}.methods")
        mwhere = f"{where}.methods.{mname}"
        _req_exact_keys(mv, _E51_PPL_METHOD_FIELDS, mwhere)
        avg_b = _req_float(mv, "avg_bytes_per_kv", mwhere, lo=0.0, hi=1024.0)
        _check_close(
            f"{mwhere}.avg_bytes_per_kv", avg_b, expected_avg_b[mname], abs_tol=1e-4
        )
        _req_str(mv, "description", mwhere)
        hooks = _req_int(mv, "compiled_kernel_hook_calls", mwhere, lo=0)
        kc = _req_dict(mv, "kernel_calls_by_format", mwhere)
        _req_exact_keys(
            kc, _E51_KERNEL_CALL_FMT_FIELDS, f"{mwhere}.kernel_calls_by_format"
        )
        kc_ints = {
            fk: _req_int(kc, fk, f"{mwhere}.kernel_calls_by_format", lo=0)
            for fk in sorted(_E51_KERNEL_CALL_FMT_FIELDS)
        }
        if sum(kc_ints.values()) != hooks:
            _fail("CONTRADICTORY_HOOKS", f"{mwhere}: hook count mismatch")
        if kc_ints != expected_fmt_calls[mname]:
            holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")

        pwn = _req_float_list(mv, "per_window_nll", mwhere, lo=0.0, hi=100.0)
        if len(pwn) != num_win:
            _fail("CONTRADICTORY_MATH", f"{mwhere}.per_window_nll len mismatch")
        calc_nll = statistics.fmean(pwn)
        calc_ppl = _safe_exp(calc_nll, f"{mwhere}.nll_mean")
        nll_mean = _req_float(mv, "nll_mean", mwhere, lo=0.0, hi=100.0)
        ppl_val = _req_float(mv, "ppl", mwhere, lo=1.0, hi=1e9)
        _check_close(f"{mwhere}.nll_mean", nll_mean, calc_nll, abs_tol=1e-9)
        _check_close(f"{mwhere}.ppl", ppl_val, calc_ppl, abs_tol=1e-7)

        per_win_map[mname] = pwn
        nll_map[mname] = calc_nll
        ppl_map[mname] = calc_ppl

        fp16_nll = nll_map["fp16_ref"]
        fp16_ppl = ppl_map["fp16_ref"]
        dppl = _req_float(mv, "delta_ppl_vs_fp16", mwhere)
        dnll = _req_float(mv, "delta_nll_vs_fp16", mwhere)
        ci_lo, ci_hi = _req_ci95(mv, "delta_nll_vs_fp16_ci95", mwhere)
        _check_close(
            f"{mwhere}.delta_ppl_vs_fp16", dppl, calc_ppl - fp16_ppl, abs_tol=1e-7
        )
        _check_close(
            f"{mwhere}.delta_nll_vs_fp16", dnll, calc_nll - fp16_nll, abs_tol=1e-9
        )
        kl = _req_float(mv, "kl_div_mean", mwhere, lo=0.0, hi=100.0)
        top1 = _req_float(mv, "top1_agree_pct", mwhere, lo=0.0, hi=100.0)
        _validate_pct_grid(top1, tot_eval, f"{mwhere}.top1_agree_pct")
        kl_map[mname] = kl
        top1_map[mname] = top1

        if mname == "fp16_ref":
            if (
                ci_lo != 0.0
                or ci_hi != 0.0
                or dnll != 0.0
                or dppl != 0.0
                or kl != 0.0
                or top1 != 100.0
            ):
                _fail(
                    "CONTRADICTORY_MATH",
                    f"{mwhere}: fp16_ref requires kl=0, top1=100, deltas=0, ci=[0,0]",
                )
        else:
            diffs_fp16 = [
                a - b for a, b in zip(pwn, per_win_map["fp16_ref"], strict=True)
            ]
            _check_ci_support(ci_lo, ci_hi, dnll, diffs_fp16, f"{mwhere}.ci_vs_fp16")

    if ppl_map["neg_ctrl_zero_cold"] <= ppl_map["fp16_ref"] + 1.0:
        holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")

    w0_par = _req_dict(ppl_blk, "window0_e2e_cuda_vs_pysim_parity", where)
    _req_exact_keys(
        w0_par, _E51_W0_PARITY_ARMS, f"{where}.window0_e2e_cuda_vs_pysim_parity"
    )
    w0_min_cos = 2.0
    for arm in sorted(_E51_W0_PARITY_ARMS):
        entry = _req_dict(w0_par, arm, f"{where}.window0_parity")
        ewhere = f"{where}.window0_parity.{arm}"
        _req_exact_keys(entry, _W0_PARITY_ENTRY_FIELDS, ewhere)
        lcos = _req_float(entry, "logits_cosine", ewhere, lo=-1.0, hi=1.0001)
        ltop1 = _req_float(
            entry, "logits_top1_exact_agree_pct", ewhere, lo=0.0, hi=100.0
        )
        _validate_pct_grid(ltop1, eval_per, f"{ewhere}.logits_top1_exact_agree_pct")
        c_nll = _req_float(entry, "cuda_window0_nll", ewhere, lo=0.0, hi=100.0)
        p_nll = _req_float(entry, "pysim_window0_nll", ewhere, lo=0.0, hi=100.0)
        diff = _req_float(entry, "abs_nll_diff", ewhere, lo=0.0, hi=100.0)
        _check_close(
            f"{ewhere}.cuda_window0_nll", c_nll, per_win_map[arm][0], abs_tol=1e-9
        )
        _check_close(f"{ewhere}.abs_nll_diff", diff, abs(c_nll - p_nll), abs_tol=1e-9)
        w0_min_cos = min(w0_min_cos, lcos)
        if lcos < 0.999 or diff > 0.05:
            holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")

    contrasts = _req_dict(ppl_blk, "paired_contrasts", where)
    _req_exact_keys(
        contrasts,
        frozenset(_E51_PPL_CONTRAST_SPECS.keys()),
        f"{where}.paired_contrasts",
    )
    verdicts_out: dict[str, str] = {}
    wins_out: dict[str, int] = {}
    deltas_out: dict[str, float] = {}
    for cname, (exp_a, exp_b) in _E51_PPL_CONTRAST_SPECS.items():
        c = _req_dict(contrasts, cname, f"{where}.paired_contrasts")
        cwhere = f"{where}.paired_contrasts.{cname}"
        _req_exact_keys(c, _E51_PPL_CONTRAST_FIELDS, cwhere)
        arm_a = _req_str(c, "arm_a", cwhere)
        arm_b = _req_str(c, "arm_b", cwhere)
        if arm_a != exp_a or arm_b != exp_b:
            _fail("CONTRADICTORY_CONTRAST", f"{cwhere}: arm_a/arm_b mismatch")
        diffs = [
            a - b for a, b in zip(per_win_map[arm_a], per_win_map[arm_b], strict=True)
        ]
        dnll = _req_float(c, "delta_nll_a_minus_b", cwhere)
        _check_close(
            f"{cwhere}.delta_nll_a_minus_b", dnll, statistics.fmean(diffs), abs_tol=1e-9
        )
        ci_lo, ci_hi = _req_ci95(c, "ci95", cwhere)
        p_boot = _req_float(c, "p_boot_two_sided", cwhere, lo=0.0, hi=1.0)
        _check_bootstrap_contrast(ci_lo, ci_hi, dnll, p_boot, diffs, cwhere)
        verdict_str = _req_str(c, "verdict", cwhere)
        exp_verdict = (
            "A_BETTER"
            if ci_hi < 0.0
            else ("B_BETTER" if ci_lo > 0.0 else "CI_CROSSES_ZERO")
        )
        if verdict_str != exp_verdict:
            _fail("CONTRADICTORY_VERDICT", f"{cwhere}.verdict mismatch")
        if _req_int(c, "num_windows", cwhere, lo=1) != num_win:
            _fail("CONTRADICTORY_MATH", f"{cwhere}.num_windows mismatch")
        wins_a = _req_int(c, "window_wins_a", cwhere, lo=0, hi=num_win)
        if wins_a != sum(1 for d in diffs if d < 0.0):
            _fail("CONTRADICTORY_WINS", f"{cwhere}.window_wins_a mismatch")
        verdicts_out[cname] = verdict_str
        wins_out[cname] = wins_a
        deltas_out[cname] = dnll

    for cname in (
        "hetero_top25_vs_k1v1_cn_g90",
        "hetero_top25_vs_k1v1_uip_raw",
        "k1v1_cn_g90_vs_k1v1_uip_raw",
        "uniform_k2v2_vs_k1v1_cn_g90",
    ):
        if verdicts_out[cname] != "A_BETTER" or wins_out[cname] != num_win:
            holds.append("E51_SUITE2_PPL_DUAL_MECHANISM_MISMATCH")
    for cname in (
        "hetero_top25_vs_uniform_k2v2",
        "hetero_top37p5_vs_uniform_k2v2",
        "hetero_top50_vs_uniform_k2v2",
    ):
        if (
            verdicts_out[cname] != "B_BETTER"
            or wins_out[cname] != 0
            or deltas_out[cname] <= 0.0
        ):
            holds.append("E51_SUITE2_PPL_DUAL_MECHANISM_MISMATCH")
    if verdicts_out["hetero_top25_vs_bottom25"] != "CI_CROSSES_ZERO":
        holds.append("E51_SUITE2_PPL_DUAL_MECHANISM_MISMATCH")

    return {
        "ppl_map": ppl_map,
        "nll_map": nll_map,
        "kl_map": kl_map,
        "top1_map": top1_map,
        "per_win_map": per_win_map,
        "verdicts": verdicts_out,
        "wins": wins_out,
        "deltas": deltas_out,
        "w0_min_cos": w0_min_cos,
        "top37p5_avg_b": expected_avg_b["hetero_top37p5_k3v2"],
    }


def _validate_e51_suite2_niah(
    niah_blk: Mapping[str, Any],
    n_layers: int,
    sp_info: Mapping[str, Any],
    where: str,
    holds: list[str],
) -> dict[str, Any]:
    _req_exact_keys(niah_blk, _E51_NIAH_BLOCK_FIELDS, where)
    seq_len = _req_int(niah_blk, "seq_len", where, lo=1)
    depths = _req_float_list(niah_blk, "depths_pct", where, lo=0.0, hi=100.0)
    seeds_per = _req_int(niah_blk, "seeds_per_depth", where, lo=1)
    num_trials = _req_int(niah_blk, "num_trials", where, lo=1)
    max_new = _req_int(niah_blk, "max_new_tokens", where, lo=1)
    if num_trials != len(depths) * seeds_per:
        _fail("CONTRADICTORY_NIAH", f"{where}.num_trials mismatch")
    if (
        seq_len != 4096
        or tuple(depths) != _E51_NIAH_DEPTHS_PCT
        or seeds_per != 6
        or max_new != 10
    ):
        holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")
    cold_span = _req_int_list(niah_blk, "cold_span", where, lo=0, hi=seq_len)
    if len(cold_span) != 2 or cold_span[0] >= cold_span[1]:
        _fail("BAD_COLD_SPAN", f"{where}.cold_span={cold_span}")
    min_ns = _req_int(niah_blk, "min_needle_start", where, lo=0, hi=seq_len)
    max_ne = _req_int(niah_blk, "max_needle_end", where, lo=0, hi=seq_len)
    if not (cold_span[0] < min_ns < max_ne < cold_span[1]):
        _fail("CONTRADICTORY_NIAH", f"{where}: needle span outside cold_span")
    _req_float(niah_blk, "elapsed_s", where, lo=0.01, hi=36000.0)

    t0p = _req_dict(niah_blk, "trial0_step0_cuda_vs_pysim_parity", where)
    _req_exact_keys(
        t0p, _E51_TRIAL0_PARITY_FIELDS, f"{where}.trial0_step0_cuda_vs_pysim_parity"
    )
    t0_arm = _req_str(t0p, "arm", f"{where}.trial0")
    t0_cos = _req_float(
        t0p, "step0_logits_cosine", f"{where}.trial0", lo=-1.0, hi=1.0001
    )
    t0_top1 = _req_bool(t0p, "step0_top1_exact_match", f"{where}.trial0")
    if t0_arm != "hetero_top25_k3v2" or t0_cos < 0.9999 or not t0_top1:
        holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")

    k25, k50 = int(sp_info["k25"]), int(sp_info["k50"])
    expected_avg_b: dict[str, float] = {
        "fp16_ref": float(BYTES_PER_KV_FP16),
        "neg_ctrl_zero_cold": 0.0,
        "k1v1_uip_raw": float(BYTES_PER_KV_K1V1),
        "k1v1_cn_g90": float(BYTES_PER_KV_K1V1),
        "hetero_bottom25_k3v2": (
            k25 * BYTES_PER_KV_K3V2 + (n_layers - k25) * BYTES_PER_KV_K1V1
        )
        / n_layers,
        "hetero_top25_k3v2": (
            k25 * BYTES_PER_KV_K3V2 + (n_layers - k25) * BYTES_PER_KV_K1V1
        )
        / n_layers,
        "hetero_top50_k3v2": (
            k50 * BYTES_PER_KV_K3V2 + (n_layers - k50) * BYTES_PER_KV_K1V1
        )
        / n_layers,
        "uniform_k2v2": float(BYTES_PER_KV_K2V2),
    }
    expected_hooks_non_fp16 = num_trials * max_new * n_layers

    methods = _req_dict(niah_blk, "methods", where)
    _req_exact_keys(methods, _E51_NIAH_METHODS, f"{where}.methods")
    per_trial_map: dict[str, list[int]] = {}
    hits_map: dict[str, int] = {}
    for mname in sorted(_E51_NIAH_METHODS):
        mv = _req_dict(methods, mname, f"{where}.methods")
        mwhere = f"{where}.methods.{mname}"
        _req_exact_keys(mv, _E51_NIAH_METHOD_FIELDS, mwhere)
        avg_b = _req_float(mv, "avg_bytes_per_kv", mwhere, lo=0.0, hi=1024.0)
        _check_close(
            f"{mwhere}.avg_bytes_per_kv", avg_b, expected_avg_b[mname], abs_tol=1e-4
        )
        _req_str(mv, "description", mwhere)
        hooks = _req_int(mv, "compiled_kernel_hook_calls", mwhere, lo=0)
        if hooks != (0 if mname == "fp16_ref" else expected_hooks_non_fp16):
            holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")
        pte = _req_int_list(mv, "per_trial_exact", mwhere, lo=0, hi=1)
        if len(pte) != num_trials:
            _fail("CONTRADICTORY_NIAH", f"{mwhere}.per_trial_exact len mismatch")
        hits = _req_int(mv, "exact_matches", mwhere, lo=0, hi=num_trials)
        tot = _req_int(mv, "total", mwhere, lo=1)
        if tot != num_trials or hits != sum(pte):
            _fail("CONTRADICTORY_NIAH", f"{mwhere}: exact_matches mismatch")
        _check_close(
            f"{mwhere}.exact_match_rate",
            _req_float(mv, "exact_match_rate", mwhere, lo=0.0, hi=1.0),
            hits / tot,
            abs_tol=1e-12,
        )
        w_lo, w_hi = _req_ci95(mv, "wilson_ci95", mwhere)
        exp_lo, exp_hi = wilson_ci95(hits, tot)
        _check_close(f"{mwhere}.wilson_ci95[0]", w_lo, exp_lo, abs_tol=1e-9)
        _check_close(f"{mwhere}.wilson_ci95[1]", w_hi, exp_hi, abs_tol=1e-9)
        if _req_int(mv, "substring_matches", mwhere, lo=0, hi=num_trials) < hits:
            _fail("CONTRADICTORY_NIAH", f"{mwhere}: substring_matches < exact_matches")

        by_d = _req_dict(mv, "by_depth", mwhere)
        _req_exact_keys(by_d, frozenset(_E51_NIAH_DEPTH_KEYS), f"{mwhere}.by_depth")
        depth_sum = 0
        for d_idx, dk in enumerate(_E51_NIAH_DEPTH_KEYS):
            de = _req_dict(by_d, dk, f"{mwhere}.by_depth")
            dwhere = f"{mwhere}.by_depth.{dk}"
            _req_exact_keys(de, _DEPTH_ENTRY_FIELDS, dwhere)
            d_ex = _req_int(de, "exact", dwhere, lo=0, hi=seeds_per)
            d_tot = _req_int(de, "total", dwhere, lo=1)
            d_rate = _req_float(de, "rate", dwhere, lo=0.0, hi=1.0)
            if d_tot != seeds_per or d_ex != sum(
                pte[d_idx :: len(_E51_NIAH_DEPTH_KEYS)]
            ):
                _fail("CONTRADICTORY_NIAH", f"{dwhere}: stride slice mismatch")
            _check_close(f"{dwhere}.rate", d_rate, d_ex / d_tot, abs_tol=1e-12)
            depth_sum += d_ex
        if depth_sum != hits:
            _fail("CONTRADICTORY_NIAH", f"{mwhere}: by_depth sum mismatch")
        per_trial_map[mname] = pte
        hits_map[mname] = hits

    mcnemar = _req_dict(niah_blk, "paired_mcnemar_tests", where)
    _req_exact_keys(
        mcnemar,
        frozenset(_E51_NIAH_MCNEMAR_SPECS.keys()),
        f"{where}.paired_mcnemar_tests",
    )
    mc_out: dict[str, dict[str, Any]] = {}
    for pname, (exp_a, exp_b) in _E51_NIAH_MCNEMAR_SPECS.items():
        mc = _req_dict(mcnemar, pname, f"{where}.paired_mcnemar_tests")
        mcwhere = f"{where}.paired_mcnemar_tests.{pname}"
        _req_exact_keys(mc, _MCNEMAR_ENTRY_FIELDS, mcwhere)
        if (
            _req_str(mc, "arm_a", mcwhere) != exp_a
            or _req_str(mc, "arm_b", mcwhere) != exp_b
        ):
            _fail("CONTRADICTORY_MCNEMAR", f"{mcwhere}: arm mismatch")
        pa, pb = per_trial_map[exp_a], per_trial_map[exp_b]
        calc_a = sum(1 for x, y in zip(pa, pb, strict=True) if x == 1 and y == 0)
        calc_b = sum(1 for x, y in zip(pa, pb, strict=True) if x == 0 and y == 1)
        calc_bp = sum(1 for x, y in zip(pa, pb, strict=True) if x == 1 and y == 1)
        calc_bf = sum(1 for x, y in zip(pa, pb, strict=True) if x == 0 and y == 0)
        a_only = _req_int(mc, "a_only_wins", mcwhere, lo=0, hi=num_trials)
        b_only = _req_int(mc, "b_only_wins", mcwhere, lo=0, hi=num_trials)
        bp = _req_int(mc, "both_pass", mcwhere, lo=0, hi=num_trials)
        bf = _req_int(mc, "both_fail", mcwhere, lo=0, hi=num_trials)
        disc = _req_int(mc, "discordant_total", mcwhere, lo=0, hi=num_trials)
        if (a_only, b_only, bp, bf, disc) != (
            calc_a,
            calc_b,
            calc_bp,
            calc_bf,
            calc_a + calc_b,
        ):
            _fail("CONTRADICTORY_MCNEMAR", f"{mcwhere}: counts mismatch")
        p_val = _req_float(mc, "p_mcnemar_exact_two_sided", mcwhere, lo=0.0, hi=1.0)
        _check_close(
            f"{mcwhere}.p",
            p_val,
            mcnemar_exact_two_sided_p(a_only, b_only),
            abs_tol=1e-12,
        )
        mc_out[pname] = {"a_only_wins": a_only, "b_only_wins": b_only, "p": p_val}

    if hits_map["fp16_ref"] != num_trials:
        holds.append("E51_SUITE2_NIAH_BREAKTHROUGH_FAILED")
    if hits_map["neg_ctrl_zero_cold"] != 0:
        holds.append("E51_SUITE2_PARITY_OR_HOOKS_FAILED")
    return {
        "num_trials": num_trials,
        "hits_map": hits_map,
        "per_trial_map": per_trial_map,
        "mcnemar": mc_out,
        "trial0_step0_cos": t0_cos,
    }


def _validate_e51_suite2(
    s2: Mapping[str, Any], holds: list[str]
) -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]
]:
    where = "$e51.suite2_real_llm_compiled_eval"
    _req_exact_keys(s2, _E51_SUITE2_FIELDS, where)
    ds_out = _validate_dataset(
        _req_dict(s2, "dataset", where), f"{where}.dataset", holds, "E51"
    )
    models = _req_dict(s2, "models", where)
    _req_exact_keys(models, frozenset(EXPECTED_MODELS.keys()), f"{where}.models")

    total_real_layers = 0
    models_out: dict[str, Any] = {}
    metrics_out: dict[str, Any] = {}
    s2_for_verdict: dict[str, Any] = {}
    cross_ref: dict[str, Any] = {}
    combined_trials: dict[str, list[int]] = {k: [] for k in _E51_NIAH_METHODS}

    for mkey in _MODEL_KEYS:
        exp_meta = EXPECTED_MODELS[mkey]
        mblock = _req_dict(models, mkey, f"{where}.models")
        mwhere = f"{where}.models.{mkey}"
        _req_exact_keys(mblock, _MODEL_BLOCK_FIELDS, mwhere)
        meta = _req_dict(mblock, "model_meta", mwhere)
        _req_exact_keys(meta, _MODEL_META_FIELDS, f"{mwhere}.model_meta")
        m_id = _req_str(meta, "model_id", f"{mwhere}.model_meta")
        m_rev = _req_str(meta, "revision_sha", f"{mwhere}.model_meta")
        m_params = _req_int(meta, "num_parameters", f"{mwhere}.model_meta", lo=1)
        m_layers = _req_int(meta, "num_hidden_layers", f"{mwhere}.model_meta", lo=1)
        m_q = _req_int(meta, "num_attention_heads", f"{mwhere}.model_meta", lo=1)
        m_kv = _req_int(meta, "num_key_value_heads", f"{mwhere}.model_meta", lo=1)
        m_hd = _req_int(meta, "head_dim", f"{mwhere}.model_meta", lo=1)
        _req_float(meta, "load_s", f"{mwhere}.model_meta", lo=0.01, hi=3600.0)
        if (
            m_id != exp_meta["model_id"]
            or m_rev != exp_meta["revision_sha"]
            or m_params != exp_meta["num_parameters"]
            or m_layers != exp_meta["num_hidden_layers"]
            or m_q != exp_meta["num_attention_heads"]
            or m_kv != exp_meta["num_key_value_heads"]
            or m_hd != exp_meta["head_dim"]
        ):
            holds.append("E51_SUITE2_DATASET_OR_MODEL_MISMATCH")
        total_real_layers += m_layers

        sp_info = _validate_e51_sigma_perp(
            _req_dict(mblock, "sigma_perp_zero_calib_ranking", mwhere),
            m_layers,
            f"{mwhere}.sigma_perp_zero_calib_ranking",
            holds,
        )
        ppl_info = _validate_e51_suite2_ppl(
            _req_dict(mblock, "suite2_4k_wikitext2_ppl_compiled", mwhere),
            m_layers,
            sp_info,
            f"{mwhere}.suite2_4k_wikitext2_ppl_compiled",
            holds,
        )
        niah_info = _validate_e51_suite2_niah(
            _req_dict(mblock, "suite2_4k_passkey_niah_compiled", mwhere),
            m_layers,
            sp_info,
            f"{mwhere}.suite2_4k_passkey_niah_compiled",
            holds,
        )
        _req_float(mblock, "model_wall_s", mwhere, lo=0.01, hi=36000.0)
        _validate_telemetry_snapshot(
            _req_dict(mblock, "telemetry_after_model", mwhere),
            f"{mwhere}.telemetry_after_model",
            holds,
            "E51",
            expect_native=True,
        )

        mc = niah_info["mcnemar"]
        hits = niah_info["hits_map"]
        if mkey == "qwen25_1p5b":
            if (
                mc["hetero_top25_vs_bottom25"]["a_only_wins"]
                <= mc["hetero_top25_vs_bottom25"]["b_only_wins"]
                or mc["hetero_top25_vs_bottom25"]["p"] >= 0.05
                or mc["hetero_top25_vs_k1v1_cn_g90"]["p"] >= 0.05
                or mc["hetero_top25_vs_k1v1_uip_raw"]["p"] >= 0.001
            ):
                holds.append("E51_SUITE2_NIAH_BREAKTHROUGH_FAILED")
        elif (
            hits["hetero_top25_k3v2"] < 23
            or mc["hetero_top25_vs_k1v1_cn_g90"]["p"] >= 0.005
            or mc["hetero_top25_vs_k1v1_uip_raw"]["p"] >= 0.001
        ):
            holds.append("E51_SUITE2_NIAH_BREAKTHROUGH_FAILED")

        for arm_name, pte in niah_info["per_trial_map"].items():
            combined_trials[arm_name].extend(pte)

        models_out[mkey] = {
            "model_id": m_id,
            "revision_sha": m_rev,
            "num_hidden_layers": m_layers,
            "num_attention_heads": m_q,
            "num_key_value_heads": m_kv,
            "head_dim": m_hd,
        }
        s2_for_verdict[mkey] = {
            "ppl_map": ppl_info["ppl_map"],
            "ppl_verdicts": ppl_info["verdicts"],
            "niah_hits": hits,
            "niah_total": niah_info["num_trials"],
            "niah_mcnemar": mc,
        }
        cross_ref[mkey] = {
            "meta": {
                "model_id": m_id,
                "revision_sha": m_rev,
                "num_parameters": m_params,
                "num_hidden_layers": m_layers,
                "num_attention_heads": m_q,
                "num_key_value_heads": m_kv,
                "head_dim": m_hd,
            },
            "ranked_layers_desc": sp_info["ranked_layers_desc"],
            "top25": sp_info["top25"],
            "bot25": sp_info["bot25"],
            "top50": sp_info["top50"],
            "sigma_perp_by_layer": sp_info["sigma_perp_by_layer"],
            "shared_ppl": {
                "fp16_ref": {
                    "ppl": ppl_info["ppl_map"]["fp16_ref"],
                    "nll": ppl_info["nll_map"]["fp16_ref"],
                    "kl": ppl_info["kl_map"]["fp16_ref"],
                    "top1": ppl_info["top1_map"]["fp16_ref"],
                    "pwn": ppl_info["per_win_map"]["fp16_ref"],
                },
                "uniform_k2v2": {
                    "ppl": ppl_info["ppl_map"]["uniform_k2v2"],
                    "nll": ppl_info["nll_map"]["uniform_k2v2"],
                    "kl": ppl_info["kl_map"]["uniform_k2v2"],
                    "top1": ppl_info["top1_map"]["uniform_k2v2"],
                    "pwn": ppl_info["per_win_map"]["uniform_k2v2"],
                },
                "k1v1_cn_g90": {
                    "ppl": ppl_info["ppl_map"]["k1v1_cn_g90"],
                    "nll": ppl_info["nll_map"]["k1v1_cn_g90"],
                    "kl": ppl_info["kl_map"]["k1v1_cn_g90"],
                    "top1": ppl_info["top1_map"]["k1v1_cn_g90"],
                    "pwn": ppl_info["per_win_map"]["k1v1_cn_g90"],
                },
            },
        }
        metrics_out[f"suite2_{mkey}_sigma_perp_ratio"] = sp_info["sigma_perp_ratio"]
        metrics_out[f"suite2_{mkey}_top37p5_avg_bytes_per_kv"] = ppl_info[
            "top37p5_avg_b"
        ]
        metrics_out[f"suite2_{mkey}_ppl_fp16"] = ppl_info["ppl_map"]["fp16_ref"]
        metrics_out[f"suite2_{mkey}_ppl_uip_raw"] = ppl_info["ppl_map"]["k1v1_uip_raw"]
        metrics_out[f"suite2_{mkey}_ppl_cn_g90"] = ppl_info["ppl_map"]["k1v1_cn_g90"]
        metrics_out[f"suite2_{mkey}_ppl_bottom25"] = ppl_info["ppl_map"][
            "hetero_bottom25_k3v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_top25"] = ppl_info["ppl_map"][
            "hetero_top25_k3v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_top50"] = ppl_info["ppl_map"][
            "hetero_top50_k3v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_uniform_k2v2"] = ppl_info["ppl_map"][
            "uniform_k2v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_top25_vs_k2v2_wins"] = ppl_info["wins"][
            "hetero_top25_vs_uniform_k2v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_top50_vs_k2v2_wins"] = ppl_info["wins"][
            "hetero_top50_vs_uniform_k2v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_top25_vs_k2v2_verdict"] = ppl_info["verdicts"][
            "hetero_top25_vs_uniform_k2v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_top50_vs_k2v2_verdict"] = ppl_info["verdicts"][
            "hetero_top50_vs_uniform_k2v2"
        ]
        metrics_out[f"suite2_{mkey}_ppl_top25_vs_bottom25_verdict"] = ppl_info[
            "verdicts"
        ]["hetero_top25_vs_bottom25"]
        metrics_out[f"suite2_{mkey}_ppl_w0_min_cos"] = ppl_info["w0_min_cos"]
        metrics_out[f"suite2_{mkey}_niah_uip_raw"] = hits["k1v1_uip_raw"]
        metrics_out[f"suite2_{mkey}_niah_cn_g90"] = hits["k1v1_cn_g90"]
        metrics_out[f"suite2_{mkey}_niah_bottom25"] = hits["hetero_bottom25_k3v2"]
        metrics_out[f"suite2_{mkey}_niah_top25"] = hits["hetero_top25_k3v2"]
        metrics_out[f"suite2_{mkey}_niah_top50"] = hits["hetero_top50_k3v2"]
        metrics_out[f"suite2_{mkey}_niah_uniform_k2v2"] = hits["uniform_k2v2"]
        metrics_out[f"suite2_{mkey}_niah_top25_vs_bottom25_p"] = mc[
            "hetero_top25_vs_bottom25"
        ]["p"]
        metrics_out[f"suite2_{mkey}_niah_trial0_cos"] = niah_info["trial0_step0_cos"]

    if total_real_layers != EXPECTED_TOTAL_REAL_LAYERS:
        holds.append("E51_SUITE2_DATASET_OR_MODEL_MISMATCH")

    def _comb_mc(arm_a: str, arm_b: str) -> tuple[int, int, float]:
        pa, pb = combined_trials[arm_a], combined_trials[arm_b]
        a_only = sum(1 for x, y in zip(pa, pb, strict=True) if x == 1 and y == 0)
        b_only = sum(1 for x, y in zip(pa, pb, strict=True) if x == 0 and y == 1)
        return a_only, b_only, mcnemar_exact_two_sided_p(a_only, b_only)

    comb_n = len(combined_trials["hetero_top25_k3v2"])
    t25_b25_a, t25_b25_b, t25_b25_p = _comb_mc(
        "hetero_top25_k3v2", "hetero_bottom25_k3v2"
    )
    t25_cn_a, t25_cn_b, t25_cn_p = _comb_mc("hetero_top25_k3v2", "k1v1_cn_g90")
    t25_uip_a, t25_uip_b, t25_uip_p = _comb_mc("hetero_top25_k3v2", "k1v1_uip_raw")
    _, _, t25_k2v2_p = _comb_mc("hetero_top25_k3v2", "uniform_k2v2")
    c_top50 = sum(combined_trials["hetero_top50_k3v2"])

    if (
        comb_n != 48
        or t25_b25_a <= t25_b25_b
        or t25_b25_p >= 0.05
        or t25_cn_a <= t25_cn_b
        or t25_cn_p >= 1e-4
        or t25_uip_a <= t25_uip_b
        or t25_uip_p >= 1e-8
        or c_top50 < 46
    ):
        holds.append("E51_SUITE2_NIAH_BREAKTHROUGH_FAILED")

    metrics_out["suite2_total_real_layers"] = total_real_layers
    metrics_out["suite2_niah_combined_n"] = comb_n
    metrics_out["suite2_niah_combined_top25"] = sum(
        combined_trials["hetero_top25_k3v2"]
    )
    metrics_out["suite2_niah_combined_bottom25"] = sum(
        combined_trials["hetero_bottom25_k3v2"]
    )
    metrics_out["suite2_niah_combined_cn_g90"] = sum(combined_trials["k1v1_cn_g90"])
    metrics_out["suite2_niah_combined_uip_raw"] = sum(combined_trials["k1v1_uip_raw"])
    metrics_out["suite2_niah_combined_top50"] = c_top50
    metrics_out["suite2_niah_combined_uniform_k2v2"] = sum(
        combined_trials["uniform_k2v2"]
    )
    metrics_out["suite2_niah_combined_top25_vs_bottom25_p"] = t25_b25_p
    metrics_out["suite2_niah_combined_top25_vs_cn_g90_p"] = t25_cn_p
    metrics_out["suite2_niah_combined_top25_vs_uip_raw_p"] = t25_uip_p
    metrics_out["suite2_niah_combined_top25_vs_k2v2_p"] = t25_k2v2_p
    return metrics_out, models_out, ds_out, s2_for_verdict, cross_ref


def _validate_e51_suite3(
    s3: Mapping[str, Any],
    s1_baselines: Mapping[str, Mapping[str, float]],
    holds: list[str],
) -> dict[str, Any]:
    where = "$e51.suite3_live_32l_768k_hetero_residency"
    _req_exact_keys(s3, _E51_SUITE3_FIELDS, where)
    label = _req_str(s3, "residency_label", where)
    fits = _req_bool(s3, "fits_live_16gb_t4", where)
    zero_swap = _req_bool(s3, "zero_host_swap_verified", where)

    geom = _req_dict(s3, "llama3_8b_geometry", where)
    gwhere = f"{where}.llama3_8b_geometry"
    _req_exact_keys(geom, _E51_LLAMA_GEOM_FIELDS, gwhere)
    layers = _req_int(geom, "layers", gwhere, lo=1)
    k3v2_l = _req_int(geom, "k3v2_layers", gwhere, lo=0)
    k1v1_l = _req_int(geom, "k1v1_cn_layers", gwhere, lo=0)
    q_h = _req_int(geom, "q_heads", gwhere, lo=1)
    kv_h = _req_int(geom, "kv_heads", gwhere, lo=1)
    gqa = _req_int(geom, "gqa_group", gwhere, lo=1)
    hd = _req_int(geom, "head_dim", gwhere, lo=1)
    seq_768k = _req_int(geom, "seq_len_768k", gwhere, lo=1)
    avg_bpk = _req_float(geom, "avg_bytes_per_kv", gwhere, lo=1.0)
    if k3v2_l + k1v1_l != layers or q_h != kv_h * gqa:
        _fail("CONTRADICTORY_GEOMETRY", f"{gwhere}: geometry mismatch")
    calc_avg_bpk = (k3v2_l * BYTES_PER_KV_K3V2 + k1v1_l * BYTES_PER_KV_K1V1) / layers
    _check_close(f"{gwhere}.avg_bytes_per_kv", avg_bpk, calc_avg_bpk, abs_tol=1e-9)
    if (
        layers != LLAMA3_LAYERS
        or k3v2_l != LLAMA3_K3V2_LAYERS
        or k1v1_l != LLAMA3_K1V1_LAYERS
        or q_h != LLAMA3_Q_HEADS
        or kv_h != LLAMA3_KV_HEADS
        or hd != HEAD_DIM
        or seq_768k != SEQ_LEN_768K
    ):
        holds.append("E51_SUITE3_RESIDENCY_NOT_FITTING")

    ms = _req_dict(s3, "memory_stages", where)
    _req_exact_keys(ms, _E51_MEM_STAGES_FIELDS, f"{where}.memory_stages")
    base_tel = _validate_telemetry_snapshot(
        _req_dict(ms, "baseline_nvml_cuda", f"{where}.memory_stages"),
        f"{where}.memory_stages.baseline_nvml_cuda",
        holds,
        "E51",
        expect_native=True,
    )
    base_smi = _validate_nvidia_smi(
        _req_dict(ms, "baseline_nvidia_smi", f"{where}.memory_stages"),
        f"{where}.memory_stages.baseline_nvidia_smi",
        holds,
        "E51",
    )
    post_tel = _validate_telemetry_snapshot(
        _req_dict(ms, "post_alloc_nvml_cuda", f"{where}.memory_stages"),
        f"{where}.memory_stages.post_alloc_nvml_cuda",
        holds,
        "E51",
        expect_native=True,
    )
    post_smi = _validate_nvidia_smi(
        _req_dict(ms, "post_alloc_nvidia_smi", f"{where}.memory_stages"),
        f"{where}.memory_stages.post_alloc_nvidia_smi",
        holds,
        "E51",
    )
    peak_smi = _validate_nvidia_smi(
        _req_dict(ms, "peak_nvidia_smi", f"{where}.memory_stages"),
        f"{where}.memory_stages.peak_nvidia_smi",
        holds,
        "E51",
    )
    free_tel = _validate_telemetry_snapshot(
        _req_dict(ms, "post_free_nvml_cuda", f"{where}.memory_stages"),
        f"{where}.memory_stages.post_free_nvml_cuda",
        holds,
        "E51",
        expect_native=True,
    )
    _check_close(
        f"{where}.baseline_smi_vs_cuda",
        base_smi["memory_used_mib"],
        base_tel["cuda_mem_get_info_used_mib"],
        abs_tol=2.0,
    )
    _check_close(
        f"{where}.post_alloc_smi_vs_cuda",
        post_smi["memory_used_mib"],
        post_tel["cuda_mem_get_info_used_mib"],
        abs_tol=2.0,
    )

    va = _req_dict(s3, "vram_accounting", where)
    vwhere = f"{where}.vram_accounting"
    _req_exact_keys(va, _E51_VRAM_ACCT_FIELDS, vwhere)
    k3v2_mib = _req_float(va, "k3v2_8l_768k_mib", vwhere, lo=0.0)
    k1v1_mib = _req_float(va, "k1v1_cn_24l_768k_mib", vwhere, lo=0.0)
    kv_bytes = _req_int(va, "kv_cold_768k_32l_bytes", vwhere, lo=1)
    kv_mib = _req_float(va, "kv_cold_768k_32l_mib", vwhere, lo=1.0)
    kv_gib = _req_float(va, "kv_cold_768k_32l_gib", vwhere, lo=0.1)
    w4_mib = _req_float(va, "w4_32l_linear_plus_norm_mib", vwhere, lo=1.0)
    hot_mib = _req_float(va, "hot_4k_fp16_32l_mib", vwhere, lo=1.0)
    tot_mib = _req_float(va, "total_resident_tensors_mib", vwhere, lo=1.0)
    save_pct = _req_float(va, "kv_vram_savings_vs_uniform_k2v2_pct", vwhere, lo=0.0)
    k2v2_kv_mib = _req_float(va, "uniform_k2v2_768k_kv_mib_would_be", vwhere, lo=1.0)
    k2v2_tot_mib = _req_float(
        va, "uniform_k2v2_768k_total_mib_would_be", vwhere, lo=1.0
    )
    k2v2_oom = _req_bool(va, "uniform_k2v2_768k_oom_on_16gb_t4", vwhere)
    _req_float(va, "in_place_gpu_fill_ms", vwhere, lo=0.01, hi=60000.0)

    exp_k3_bytes = k3v2_l * kv_h * seq_768k * BYTES_PER_KV_K3V2
    exp_k1_bytes = k1v1_l * kv_h * seq_768k * BYTES_PER_KV_K1V1
    exp_kv_bytes = exp_k3_bytes + exp_k1_bytes
    exp_kv_mib = exp_kv_bytes / float(1 << 20)
    if kv_bytes != exp_kv_bytes:
        _fail("CONTRADICTORY_BYTES", f"{vwhere}.kv_cold_768k_32l_bytes mismatch")
    _check_close(f"{vwhere}.k3v2_8l_768k_mib", k3v2_mib, exp_k3_bytes / float(1 << 20))
    _check_close(
        f"{vwhere}.k1v1_cn_24l_768k_mib", k1v1_mib, exp_k1_bytes / float(1 << 20)
    )
    _check_close(f"{vwhere}.kv_cold_768k_32l_mib", kv_mib, exp_kv_mib)
    _check_close(
        f"{vwhere}.kv_cold_768k_32l_gib", kv_gib, exp_kv_bytes / float(1 << 30)
    )
    _check_close(
        f"{vwhere}.total_resident_tensors_mib",
        tot_mib,
        exp_kv_mib + w4_mib + hot_mib,
        abs_tol=0.05,
    )
    # Unchained: derive save_pct directly from calc_avg_bpk / 68 and k2v2_tot from exact bytes
    _check_close(
        f"{vwhere}.kv_vram_savings_vs_uniform_k2v2_pct",
        save_pct,
        (1.0 - calc_avg_bpk / float(BYTES_PER_KV_K2V2)) * 100.0,
        abs_tol=0.01,
    )
    exp_k2v2_kv_mib = layers * kv_h * seq_768k * BYTES_PER_KV_K2V2 / float(1 << 20)
    _check_close(
        f"{vwhere}.uniform_k2v2_768k_kv_mib_would_be", k2v2_kv_mib, exp_k2v2_kv_mib
    )
    exp_k2v2_tot_mib = exp_k2v2_kv_mib + w4_mib + hot_mib
    _check_close(
        f"{vwhere}.uniform_k2v2_768k_total_mib_would_be",
        k2v2_tot_mib,
        exp_k2v2_tot_mib,
        abs_tol=0.05,
    )
    if k2v2_oom != (exp_k2v2_tot_mib > T4_MEMORY_TOTAL_MIB):
        _fail("CONTRADICTORY_VRAM", f"{vwhere}.uniform_k2v2_768k_oom mismatch")

    comb_mib, proj_emb = _validate_excluded_embeddings(
        _req_dict(va, "excluded_fp16_embeddings_disclosure", vwhere),
        float(post_tel["nvml_vram_used_mib"]),
        f"{vwhere}.excluded_fp16_embeddings_disclosure",
        holds,
        "E51",
        require_2004_text=False,
    )

    live = _req_dict(s3, "live_32l_decode", where)
    _req_exact_keys(live, frozenset({"M1", "M16"}), f"{where}.live_32l_decode")
    live_out: dict[str, dict[str, Any]] = {}
    peak_nvml_used = float(post_tel["nvml_vram_used_mib"])
    peak_nvml_free = float(post_tel["nvml_vram_free_mib"])
    for mkey, exp_m in (("M1", 1), ("M16", 16)):
        entry = _req_dict(live, mkey, f"{where}.live_32l_decode")
        lwhere = f"{where}.live_32l_decode.{mkey}"
        _req_exact_keys(entry, _E51_LIVE_32L_FIELDS, lwhere)
        mlabel = _req_str(entry, "mode_label", lwhere)
        if (
            _req_int(entry, "M", lwhere, lo=1) != exp_m
            or _req_int(entry, "num_layers_physical", lwhere, lo=1) != layers
            or _req_int(entry, "k3v2_layers_physical", lwhere, lo=0) != k3v2_l
            or _req_int(entry, "k1v1_cn_layers_physical", lwhere, lo=0) != k1v1_l
            or _req_int(entry, "seq_len", lwhere, lo=1) != seq_768k
        ):
            _fail("CONTRADICTORY_GEOMETRY", f"{lwhere}: geometry mismatch")
        _req_int(entry, "mma_splits", lwhere, lo=1, hi=256)
        # Exact quantile-segment polytope checking mean_ms & med <= p95_ms
        _, med, _, _, _, _ = _check_timing_ordering(entry, lwhere)
        wall_ms = _req_float(entry, "wall_ms_32l_live", lwhere, lo=1e-6)
        live_tok_s = _req_float(
            entry, "live_32l_synthetic_residency_tok_s", lwhere, lo=1e-6
        )
        wall_tok_s = _req_float(
            entry, "live_32l_synthetic_residency_wall_tok_s", lwhere, lo=1e-6
        )
        proj_ms = _req_float(entry, "projected_32l_1layer_x32_ms", lwhere, lo=1e-6)
        proj_tok_s = _req_float(
            entry, "projected_32l_1layer_x32_tok_s", lwhere, lo=1e-6
        )
        ratio = _req_float(entry, "live_vs_projected_ratio", lwhere, lo=1e-6)
        bytes_gb = _req_float(entry, "bytes_read_32l_gb", lwhere, lo=0.1)
        bw = _req_float(entry, "achieved_dram_gb_s", lwhere, lo=0.1)
        pct_peak = _req_float(entry, "pct_t4_320gbs_peak", lwhere, lo=0.0, hi=200.0)
        out_fin = _req_bool(entry, "output_finite", lwhere)
        sha_pref = _req_str(entry, "last_layer_out_sha256_prefix", lwhere)
        if _HEX16_RE.fullmatch(sha_pref) is None:
            _fail("BAD_DIGEST", f"{lwhere}.last_layer_out_sha256_prefix invalid")

        exp_proj_ms = (
            k3v2_l * s1_baselines["k3v2"][mkey] + k1v1_l * s1_baselines["k1v1_cn"][mkey]
        )
        exp_bw = exp_kv_bytes / (med * 1e6)
        _check_close(f"{lwhere}.live_tok_s", live_tok_s, exp_m * 1000.0 / med)
        _check_close(f"{lwhere}.wall_tok_s", wall_tok_s, exp_m * 1000.0 / wall_ms)
        _check_close(
            f"{lwhere}.projected_32l_1layer_x32_ms", proj_ms, exp_proj_ms, abs_tol=1e-5
        )
        _check_close(
            f"{lwhere}.projected_32l_1layer_x32_tok_s",
            proj_tok_s,
            exp_m * 1000.0 / exp_proj_ms,
        )
        # Unchained direct derivation from exp_proj_ms / med and exp_bw / 320
        _check_close(f"{lwhere}.live_vs_projected_ratio", ratio, exp_proj_ms / med)
        _check_close(
            f"{lwhere}.bytes_read_32l_gb", bytes_gb, exp_kv_bytes / 1e9, abs_tol=1e-4
        )
        _check_close(f"{lwhere}.achieved_dram_gb_s", bw, exp_bw, abs_tol=1e-4)
        _check_close(
            f"{lwhere}.pct_t4_320gbs_peak",
            pct_peak,
            100.0 * exp_bw / T4_PEAK_GB_S,
            abs_tol=1e-4,
        )

        peak_tel = _validate_telemetry_snapshot(
            _req_dict(entry, "telemetry_peak", lwhere),
            f"{lwhere}.telemetry_peak",
            holds,
            "E51",
            expect_native=True,
        )
        if float(peak_tel["nvml_vram_used_mib"]) > peak_nvml_used:
            peak_nvml_used = float(peak_tel["nvml_vram_used_mib"])
            peak_nvml_free = float(peak_tel["nvml_vram_free_mib"])
        _check_close(
            f"{lwhere}.peak_smi_vs_cuda",
            peak_smi["memory_used_mib"],
            peak_tel["cuda_mem_get_info_used_mib"],
            abs_tol=2.0,
        )
        if not out_fin or mlabel != "live_32l_synthetic_residency":
            holds.append("E51_SUITE3_LIVE_DECODE_NONFINITE")
        live_out[mkey] = {
            "median_ms": med,
            "live_tok_s": live_tok_s,
            "projected_tok_s": proj_tok_s,
        }

    if (
        label != "live_32l_synthetic_residency"
        or not fits
        or not zero_swap
        or not k2v2_oom
        or float(post_tel["nvml_vram_used_mib"]) >= T4_MEMORY_TOTAL_MIB
        or peak_nvml_used >= T4_MEMORY_TOTAL_MIB
    ):
        holds.append("E51_SUITE3_RESIDENCY_NOT_FITTING")
    if (
        float(free_tel["nvml_vram_used_mib"])
        > float(base_tel["nvml_vram_used_mib"]) + 64.0
    ):
        holds.append("E51_SUITE3_VRAM_LEAK")

    return {
        "suite3_residency_label": label,
        "suite3_fits_live_16gb_t4": fits,
        "suite3_avg_bytes_per_kv": avg_bpk,
        "suite3_kv_cold_768k_32l_gib": kv_gib,
        "suite3_kv_vram_savings_vs_k2v2_pct": save_pct,
        "suite3_uniform_k2v2_768k_oom": k2v2_oom,
        "suite3_post_alloc_nvml_used_mib": float(post_tel["nvml_vram_used_mib"]),
        "suite3_post_alloc_nvml_free_mib": float(post_tel["nvml_vram_free_mib"]),
        "suite3_peak_nvml_used_mib": peak_nvml_used,
        "suite3_peak_nvml_free_mib": peak_nvml_free,
        "suite3_post_free_nvml_used_mib": float(free_tel["nvml_vram_used_mib"]),
        "suite3_excluded_fp16_embeddings_mib": comb_mib,
        "suite3_projected_with_fp16_embeddings_mib": proj_emb,
        "suite3_m1_live_ms": live_out["M1"]["median_ms"],
        "suite3_m1_live_tok_s": live_out["M1"]["live_tok_s"],
        "suite3_m1_projected_tok_s": live_out["M1"]["projected_tok_s"],
        "suite3_m16_live_ms": live_out["M16"]["median_ms"],
        "suite3_m16_live_tok_s": live_out["M16"]["live_tok_s"],
        "suite3_m16_projected_tok_s": live_out["M16"]["projected_tok_s"],
    }


def _validate_e51_verdict_summary(
    vs: Mapping[str, Any],
    build_m: Mapping[str, Any],
    s1_m: Mapping[str, Any],
    s2_for_verdict: Mapping[str, Any],
    s3_m: Mapping[str, Any],
) -> None:
    where = "$e51.verdict_summary"
    _req_exact_keys(vs, _E51_VERDICT_SUMMARY_FIELDS, where)
    if (
        _req_bool(vs, "ptxas_zero_spill_ok", where)
        != bool(build_m["ptxas_all_zero_spill"])
        or _req_bool(vs, "runtime_zero_local_mem_ok", where)
        != bool(build_m["runtime_all_zero_local_mem"])
        or _req_bool(vs, "all_4_kernels_exact_cos_ge_0p99999", where)
        != bool(s1_m["suite1_all_4_formats_cos_ge_0p99999"])
        or _req_bool(vs, "live_32l_768k_hetero_fits_single_t4_ok", where)
        != bool(s3_m["suite3_fits_live_16gb_t4"])
    ):
        _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{where}: bool flag mismatch")
    _check_close(
        f"{where}.nvml_used",
        _req_float(vs, "live_32l_768k_nvml_used_mib", where, lo=0.0),
        float(s3_m["suite3_post_alloc_nvml_used_mib"]),
    )
    _check_close(
        f"{where}.m1_tok_s",
        _req_float(vs, "live_32l_768k_m1_tok_s", where, lo=0.0),
        float(s3_m["suite3_m1_live_tok_s"]),
    )
    _check_close(
        f"{where}.m16_tok_s",
        _req_float(vs, "live_32l_768k_m16_tok_s", where, lo=0.0),
        float(s3_m["suite3_m16_live_tok_s"]),
    )
    vmodels = _req_dict(vs, "models", where)
    _req_exact_keys(vmodels, frozenset(EXPECTED_MODELS.keys()), f"{where}.models")
    for mkey in _MODEL_KEYS:
        vm = _req_dict(vmodels, mkey, f"{where}.models")
        vmwhere = f"{where}.models.{mkey}"
        _req_exact_keys(vm, _E51_VERDICT_MODEL_FIELDS, vmwhere)
        ref = s2_for_verdict[mkey]
        for vfield, mname in (
            ("ppl_fp16", "fp16_ref"),
            ("ppl_k1v1_uip_raw_36b", "k1v1_uip_raw"),
            ("ppl_k1v1_cn_g90_36b", "k1v1_cn_g90"),
            ("ppl_hetero_bottom25_48b", "hetero_bottom25_k3v2"),
            ("ppl_hetero_top25_48b", "hetero_top25_k3v2"),
            ("ppl_hetero_top37p5_54b", "hetero_top37p5_k3v2"),
            ("ppl_hetero_top50_60b", "hetero_top50_k3v2"),
            ("ppl_uniform_k2v2_68b", "uniform_k2v2"),
        ):
            _check_close(
                f"{vmwhere}.{vfield}",
                _req_float(vm, vfield, vmwhere, lo=1.0),
                float(ref["ppl_map"][mname]),
            )
        for vfield, cname in (
            ("ppl_top25_vs_bottom25_verdict", "hetero_top25_vs_bottom25"),
            ("ppl_top25_vs_k2v2_verdict", "hetero_top25_vs_uniform_k2v2"),
            ("ppl_top50_vs_k2v2_verdict", "hetero_top50_vs_uniform_k2v2"),
        ):
            if _req_str(vm, vfield, vmwhere) != ref["ppl_verdicts"][cname]:
                _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{vmwhere}.{vfield} mismatch")
        for vfield, mname in (
            ("niah_fp16", "fp16_ref"),
            ("niah_neg_ctrl", "neg_ctrl_zero_cold"),
            ("niah_k1v1_uip_raw_36b", "k1v1_uip_raw"),
            ("niah_k1v1_cn_g90_36b", "k1v1_cn_g90"),
            ("niah_hetero_bottom25_48b", "hetero_bottom25_k3v2"),
            ("niah_hetero_top25_48b", "hetero_top25_k3v2"),
            ("niah_hetero_top50_60b", "hetero_top50_k3v2"),
            ("niah_uniform_k2v2_68b", "uniform_k2v2"),
        ):
            exp_s = f"{ref['niah_hits'][mname]}/{ref['niah_total']}"
            if _req_str(vm, vfield, vmwhere) != exp_s:
                _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{vmwhere}.{vfield} mismatch")
        for vfield, pname in (
            ("niah_top25_vs_bottom25_mcnemar_p", "hetero_top25_vs_bottom25"),
            ("niah_top25_vs_k2v2_mcnemar_p", "hetero_top25_vs_uniform_k2v2"),
            ("niah_top50_vs_k2v2_mcnemar_p", "hetero_top50_vs_uniform_k2v2"),
        ):
            _check_close(
                f"{vmwhere}.{vfield}",
                _req_float(vm, vfield, vmwhere, lo=0.0, hi=1.0),
                float(ref["niah_mcnemar"][pname]["p"]),
                abs_tol=1e-12,
            )


# ---------------------------------------------------------------- E52 validation
def _validate_e52_suite1(s1: Mapping[str, Any], holds: list[str]) -> dict[str, Any]:
    where = "$e52.suite1_unified_sm75_kernels"
    _req_exact_keys(s1, _E52_SUITE1_FIELDS, where)

    probes = _req_dict(s1, "hardware_lop3_probes", where)
    _req_exact_keys(probes, _LOP3_PROBE_FIELDS, f"{where}.hardware_lop3_probes")
    probe_vals = {
        k: _req_float(probes, k, f"{where}.hardware_lop3_probes", lo=0.0)
        for k in sorted(_LOP3_PROBE_FIELDS)
    }
    if any(v != 0.0 for v in probe_vals.values()):
        holds.append("E52_LOP3_PROBE_NONZERO_ERR")

    deq = _req_dict(s1, "e52_k1v2_cn_dequant_parity", where)
    dwhere = f"{where}.e52_k1v2_cn_dequant_parity"
    _req_exact_keys(deq, _E52_K1V2_DEQ_PARITY_FIELDS, dwhere)
    shape = _req_int_list(deq, "shape", dwhere, lo=1)
    if len(shape) != 3 or shape[2] != HEAD_DIM:
        _fail("BAD_SHAPE", f"{dwhere}.shape={shape!r}")
    k_sc_err = _req_float(deq, "k_scale_max_abs_err", dwhere, lo=0.0, hi=1.0)
    v_sc_err = _req_float(deq, "v_scale_max_abs_err", dwhere, lo=0.0, hi=1.0)
    deq_cos: dict[str, float] = {}
    deq_fin = True
    for part in ("k_deq", "v_deq"):
        pd = _req_dict(deq, part, dwhere)
        pwhere = f"{dwhere}.{part}"
        _req_exact_keys(pd, _DEQ_STATS_FIELDS, pwhere)
        cos = _req_float(pd, "cosine", pwhere, lo=-1.0, hi=1.0001)
        max_e = _req_float(pd, "max_abs_err", pwhere, lo=0.0)
        mean_e = _req_float(pd, "mean_abs_err", pwhere, lo=0.0)
        _req_float(pd, "mse", pwhere, lo=0.0)
        _req_float(pd, "rel_l2_err", pwhere, lo=0.0)
        fin = _req_bool(pd, "all_finite", pwhere)
        if mean_e > max_e + 1e-12:
            _fail("CONTRADICTORY_EXACTNESS", f"{pwhere}: mean_abs_err > max_abs_err")
        deq_cos[part] = cos
        deq_fin = deq_fin and fin
    if (
        not deq_fin
        or k_sc_err > 1e-4
        or v_sc_err > 1e-4
        or deq_cos["k_deq"] < 0.99999
        or deq_cos["v_deq"] < 0.999999
    ):
        holds.append("E52_K1V2_DEQUANT_PARITY_FAILED")

    exact = _req_dict(s1, "exactness_cases", where)
    _req_exact_keys(exact, _EXACTNESS_CASE_KEYS, f"{where}.exactness_cases")
    min_cos_by_fmt: dict[str, float] = {fmt: 2.0 for fmt in _E52_EXACTNESS_FORMATS}
    max_err_by_fmt: dict[str, float] = {fmt: 0.0 for fmt in _E52_EXACTNESS_FORMATS}
    global_min_cos = 2.0
    pass_cells = 0
    total_cells = 0
    for cname in sorted(_EXACTNESS_CASE_KEYS):
        cdict = _req_dict(exact, cname, f"{where}.exactness_cases")
        _req_exact_keys(cdict, _E52_EXACTNESS_FORMATS, f"{where}.exactness.{cname}")
        for fmt in sorted(_E52_EXACTNESS_FORMATS):
            cell = _req_dict(cdict, fmt, f"{where}.exactness.{cname}")
            cwhere = f"{where}.exactness.{cname}.{fmt}"
            _req_exact_keys(cell, _EXACTNESS_CELL_FIELDS, cwhere)
            _req_float(cell, "k_scale_max_abs_err", cwhere, lo=0.0, hi=1.0)
            _req_float(cell, "v_scale_max_abs_err", cwhere, lo=0.0, hi=1.0)
            cos = _req_float(cell, "cosine", cwhere, lo=-1.0, hi=1.0001)
            max_err = _req_float(cell, "max_abs_err", cwhere, lo=0.0)
            mean_err = _req_float(cell, "mean_abs_err", cwhere, lo=0.0)
            _req_float(cell, "mse", cwhere, lo=0.0)
            _req_float(cell, "rel_l2_err", cwhere, lo=0.0)
            all_fin = _req_bool(cell, "all_finite", cwhere)
            if mean_err > max_err + 1e-12:
                _fail(
                    "CONTRADICTORY_EXACTNESS", f"{cwhere}: mean_abs_err > max_abs_err"
                )
            total_cells += 1
            min_cos_by_fmt[fmt] = min(min_cos_by_fmt[fmt], cos)
            max_err_by_fmt[fmt] = max(max_err_by_fmt[fmt], max_err)
            global_min_cos = min(global_min_cos, cos)
            if all_fin and cos >= 0.999998:
                pass_cells += 1

    stored_min = _req_dict(s1, "min_cuda_vs_python_cos_by_format", where)
    _req_exact_keys(
        stored_min, _E52_EXACTNESS_FORMATS, f"{where}.min_cuda_vs_python_cos_by_format"
    )
    stored_max_err = _req_dict(s1, "max_cuda_vs_python_abs_err_by_format", where)
    _req_exact_keys(
        stored_max_err,
        _E52_EXACTNESS_FORMATS,
        f"{where}.max_cuda_vs_python_abs_err_by_format",
    )
    for fmt in sorted(_E52_EXACTNESS_FORMATS):
        _check_close(
            f"{where}.min_cos.{fmt}",
            _req_float(stored_min, fmt, f"{where}.min_cos", lo=-1.0, hi=1.0001),
            min_cos_by_fmt[fmt],
            abs_tol=1e-12,
        )
        _check_close(
            f"{where}.max_err.{fmt}",
            _req_float(stored_max_err, fmt, f"{where}.max_err", lo=0.0),
            max_err_by_fmt[fmt],
            abs_tol=1e-12,
        )

    all_4_ok = _req_bool(s1, "all_4_formats_cos_ge_0p999998", where)
    if all_4_ok != all(v >= 0.999998 for v in min_cos_by_fmt.values()):
        _fail("CONTRADICTORY_EXACTNESS", f"{where}.all_4_formats_cos_ge_0p999998")
    if not all_4_ok or pass_cells != total_cells:
        holds.append("E52_SUITE1_EXACTNESS_FAILED")

    neg = _req_dict(s1, "negative_controls", where)
    _req_exact_keys(neg, _E52_NEG_CTRL_FIELDS, f"{where}.negative_controls")
    neg_cos = {
        k: _req_float(neg, k, f"{where}.negative_controls", lo=-1.0001, hi=1.0001)
        for k in sorted(_E52_NEG_CTRL_FIELDS - {"all_negative_controls_degraded"})
    }
    neg_flag = _req_bool(neg, "all_negative_controls_degraded", f"{where}.neg_ctrl")
    if neg_flag != all(v < 0.5 for v in neg_cos.values()):
        _fail("CONTRADICTORY_NEG_CTRL", f"{where}.all_negative_controls_degraded")
    if not neg_flag:
        holds.append("E52_SUITE1_NEGATIVE_CONTROLS_FAILED")

    base = _req_dict(s1, "single_layer_decode_baselines", where)
    _req_exact_keys(
        base,
        frozenset(_E52_S1_BASELINE_CTXS.keys()),
        f"{where}.single_layer_decode_baselines",
    )
    for ctx_label, seq_len in _E52_S1_BASELINE_CTXS.items():
        cdict = _req_dict(base, ctx_label, f"{where}.single_layer_decode_baselines")
        _req_exact_keys(
            cdict,
            frozenset(_E52_FORMAT_BYTES_PER_KV.keys()),
            f"{where}.single_layer.{ctx_label}",
        )
        for fmt, exp_bpk in _E52_FORMAT_BYTES_PER_KV.items():
            fdict = _req_dict(cdict, fmt, f"{where}.single_layer.{ctx_label}")
            _req_exact_keys(
                fdict,
                frozenset({"M1", "M16"}),
                f"{where}.single_layer.{ctx_label}.{fmt}",
            )
            exp_1l_bytes = LLAMA3_KV_HEADS * seq_len * exp_bpk
            for mkey in ("M1", "M16"):
                cell = _req_dict(fdict, mkey, f"{where}.single_layer.{ctx_label}.{fmt}")
                cwhere = f"{where}.single_layer.{ctx_label}.{fmt}.{mkey}"
                _req_exact_keys(cell, _S1_BASELINE_CELL_FIELDS, cwhere)
                # Exact quantile-segment polytope checking mean_ms & med <= p95_ms
                _, med, _, _, _, _ = _check_timing_ordering(cell, cwhere)
                if (
                    _req_int(cell, "bytes_per_kv", cwhere, lo=1) != exp_bpk
                    or _req_int(cell, "kv_bytes_1layer", cwhere, lo=1) != exp_1l_bytes
                ):
                    _fail("CONTRADICTORY_BYTES", f"{cwhere}: bytes/kv mismatch")
                _check_close(
                    f"{cwhere}.effective_bw_gb_s",
                    _req_float(cell, "effective_bw_gb_s", cwhere, lo=0.0),
                    exp_1l_bytes / (med * 1e6),
                    abs_tol=1e-3,
                )
                _req_int(cell, "mma_splits", cwhere, lo=1, hi=1024)

    _validate_telemetry_snapshot(
        _req_dict(s1, "telemetry_end", where),
        f"{where}.telemetry_end",
        holds,
        "E52",
        expect_native=True,
    )
    return {
        "suite1_lop3_max_err": max(probe_vals.values()),
        "suite1_k1v2_deq_k_cos": deq_cos["k_deq"],
        "suite1_k1v2_deq_v_cos": deq_cos["v_deq"],
        "suite1_exactness_pass_cells": pass_cells,
        "suite1_exactness_total_cells": total_cells,
        "suite1_exactness_min_cosine": global_min_cos,
        "suite1_all_4_formats_cos_ge_0p999998": all_4_ok,
        "suite1_neg_controls_count": len(neg_cos),
        "suite1_neg_controls_degraded": neg_flag,
        "suite1_neg_controls_max_cos": max(neg_cos.values()),
    }


def _expected_e52_layer_assignment(
    arm: str, n_layers: int, sp_parts: Mapping[str, list[int]]
) -> tuple[dict[str, Any], float]:
    all_l = list(range(n_layers))
    if arm == "fp16_ref":
        return {"mode": "fp16"}, float(BYTES_PER_KV_FP16)
    if arm == "sanity_neg_ctrl_zero_cold":
        return {"mode": "zero"}, 0.0
    if arm == "uniform_k2v2":
        return {"k2v2": all_l}, float(BYTES_PER_KV_K2V2)
    if arm == "uniform_k1v2_cn_g90":
        return {"k1v2_cn": all_l}, float(BYTES_PER_KV_K1V2)
    if arm == "uniform_k1v1_cn_g90":
        return {"k1v1_cn": all_l}, float(BYTES_PER_KV_K1V1)
    if arm == "hetero_25_50_25_top":
        la: dict[str, Any] = {
            "k3v2": sp_parts["top25_layers"],
            "k2v2": sp_parts["mid50_layers"],
            "k1v2_cn": sp_parts["bot25_layers"],
        }
    elif arm == "hetero_25_50_25_bot":
        la = {
            "k3v2": sp_parts["bot25_layers"],
            "k2v2": sp_parts["mid50_layers"],
            "k1v2_cn": sp_parts["top25_layers"],
        }
    elif arm == "hetero_50_50_top":
        la = {"k3v2": sp_parts["top50_layers"], "k1v2_cn": sp_parts["bot50_layers"]}
    elif arm == "hetero_50_50_bot":
        la = {"k3v2": sp_parts["bot50_layers"], "k1v2_cn": sp_parts["top50_layers"]}
    elif arm == "hetero_64b_top25_k3v2_mid50_k2v2_bot25_k1v1":
        la = {
            "k3v2": sp_parts["top25_layers"],
            "k2v2": sp_parts["mid50_layers"],
            "k1v1_cn": sp_parts["bot25_layers"],
        }
    else:
        _fail("BAD_ARM", f"unexpected arm {arm!r}")
    avg_b = (
        sum(_E52_FORMAT_BYTES_PER_KV[fmt] * len(ls) for fmt, ls in la.items())
        / n_layers
    )
    return la, avg_b


def _validate_e52_sigma_perp(
    sp: Mapping[str, Any], n_layers: int, where: str, holds: list[str]
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    _req_exact_keys(sp, _E52_SIGMA_PERP_FIELDS, where)
    warmup_len = _req_int(sp, "warmup_seq_len", where, lo=1)
    disjoint = _req_bool(sp, "warmup_disjoint_from_eval", where)
    _req_float(sp, "warmup_elapsed_s", where, lo=0.0)
    if _req_int(sp, "num_layers", where, lo=4) != n_layers:
        _fail("CONTRADICTORY_LAYERS", f"{where}.num_layers mismatch")
    per_layer = _req_list(sp, "per_layer", where)
    if len(per_layer) != n_layers:
        _fail("CONTRADICTORY_LAYERS", f"{where}.per_layer len mismatch")

    sp_vals: list[tuple[int, float]] = []
    seen_layers: set[int] = set()
    by_layer_list = [0.0] * n_layers
    for idx, entry in enumerate(per_layer):
        if not isinstance(entry, Mapping):
            _fail("BAD_TYPE", f"{where}.per_layer[{idx}]: expected object")
        ewhere = f"{where}.per_layer[{idx}]"
        _req_exact_keys(entry, _PER_LAYER_FIELDS, ewhere)
        layer_id = _req_int(entry, "layer", ewhere, lo=0, hi=n_layers - 1)
        if layer_id in seen_layers:
            _fail("DUPLICATE_LAYER", f"{ewhere}: duplicate layer {layer_id}")
        seen_layers.add(layer_id)
        q_rms = _req_float(entry, "q_rms", ewhere, lo=0.0)
        k_rms = _req_float(entry, "k_mc_rms", ewhere, lo=0.0)
        sval = _req_float(entry, "sigma_perp", ewhere, lo=0.0)
        _req_float(entry, "sigma_perp_tail64", ewhere, lo=0.0)
        _req_int(entry, "rank_desc", ewhere, lo=0, hi=n_layers - 1)
        _check_close(
            f"{ewhere}.sigma_perp", sval, q_rms * k_rms * SIGMA_PERP_CONST, abs_tol=1e-9
        )
        sp_vals.append((layer_id, sval))
        by_layer_list[layer_id] = sval

    ranked_expected = [lid for lid, _ in sorted(sp_vals, key=lambda x: (-x[1], x[0]))]
    rank_of = {lid: r for r, lid in enumerate(ranked_expected)}
    for entry in per_layer:
        if entry["rank_desc"] != rank_of[entry["layer"]]:
            _fail("CONTRADICTORY_RANKING", f"{where}: rank_desc mismatch")
    if (
        _req_int_list(sp, "ranked_layers_desc", where, lo=0, hi=n_layers - 1)
        != ranked_expected
    ):
        _fail("CONTRADICTORY_RANKING", f"{where}.ranked_layers_desc mismatch")

    vals_only = [v for _, v in sp_vals]
    sp_min = _req_float(sp, "sigma_perp_min", where, lo=0.0)
    sp_mean = _req_float(sp, "sigma_perp_mean", where, lo=0.0)
    sp_max = _req_float(sp, "sigma_perp_max", where, lo=0.0)
    sp_ratio = _req_float(sp, "sigma_perp_max_over_min_ratio", where, lo=0.0)
    _check_close(f"{where}.sigma_perp_min", sp_min, min(vals_only), abs_tol=1e-9)
    _check_close(
        f"{where}.sigma_perp_mean", sp_mean, statistics.fmean(vals_only), abs_tol=1e-9
    )
    _check_close(f"{where}.sigma_perp_max", sp_max, max(vals_only), abs_tol=1e-9)
    _check_close(
        f"{where}.sigma_perp_max_over_min_ratio",
        sp_ratio,
        max(vals_only) / min(vals_only) if min(vals_only) > 0.0 else 0.0,
        abs_tol=1e-7,
    )

    q25, q50 = n_layers // 4, n_layers // 2
    expected_parts: dict[str, list[int]] = {
        "top25_layers": sorted(ranked_expected[:q25]),
        "mid50_layers": sorted(ranked_expected[q25 : n_layers - q25]),
        "bot25_layers": sorted(ranked_expected[n_layers - q25 :]),
        "top50_layers": sorted(ranked_expected[:q50]),
        "bot50_layers": sorted(ranked_expected[q50:]),
    }
    for pkey, exp_list in expected_parts.items():
        if _req_int_list(sp, pkey, where, lo=0, hi=n_layers - 1) != exp_list:
            _fail("CONTRADICTORY_RANKING", f"{where}.{pkey} mismatch")
    if not disjoint or warmup_len != 1024 or sp_ratio < 2.0:
        holds.append("E52_SUITE2_SIGMA_PERP_RANKING_FAILED")

    return expected_parts, {
        "ranked_layers_desc": ranked_expected,
        "sigma_perp_by_layer": by_layer_list,
        "sigma_perp_min": sp_min,
        "sigma_perp_mean": sp_mean,
        "sigma_perp_max": sp_max,
        "sigma_perp_max_over_min_ratio": sp_ratio,
    }


def _validate_e52_v2_dissection(
    dis: Mapping[str, Any],
    methods: Mapping[str, Mapping[str, Any]],
    where: str,
) -> dict[str, float]:
    _req_exact_keys(dis, _E52_V2_DISSECTION_FIELDS, where)
    out: dict[str, float] = {}
    for dkey, mfield in (("ppl", "ppl"), ("nll", "nll_mean"), ("kl", "kl_div_mean")):
        sub = _req_dict(dis, dkey, where)
        swhere = f"{where}.{dkey}"
        _req_exact_keys(sub, _E52_V2_DISSECTION_METRIC_FIELDS, swhere)
        fp16_v = float(methods["fp16_ref"][mfield])
        k1v1_v = float(methods["uniform_k1v1_cn_g90"][mfield])
        k1v2_v = float(methods["uniform_k1v2_cn_g90"][mfield])
        k2v2_v = float(methods["uniform_k2v2"][mfield])
        _check_close(f"{swhere}.fp16_ref", _req_float(sub, "fp16_ref", swhere), fp16_v)
        _check_close(
            f"{swhere}.k1v1", _req_float(sub, "uniform_k1v1_cn_g90_36b", swhere), k1v1_v
        )
        _check_close(
            f"{swhere}.k1v2", _req_float(sub, "uniform_k1v2_cn_g90_52b", swhere), k1v2_v
        )
        _check_close(
            f"{swhere}.k2v2", _req_float(sub, "uniform_k2v2_68b", swhere), k2v2_v
        )
        gap_tot = k1v1_v - k2v2_v
        gap_v = k1v1_v - k1v2_v
        gap_k = k1v2_v - k2v2_v
        _check_close(
            f"{swhere}.gap_tot",
            _req_float(sub, "gap_total_k1v1_to_k2v2", swhere),
            gap_tot,
        )
        _check_close(
            f"{swhere}.gap_v", _req_float(sub, "gap_from_v1_to_v2", swhere), gap_v
        )
        _check_close(
            f"{swhere}.gap_k", _req_float(sub, "gap_from_k1_to_k2", swhere), gap_k
        )
        if abs(gap_tot) <= 1e-12 or abs(k1v1_v - fp16_v) <= 1e-12:
            _fail("CONTRADICTORY_DISSECTION", f"{swhere}: degenerate zero gap")
        pct_v = 100.0 * gap_v / gap_tot
        pct_k = 100.0 * gap_k / gap_tot
        _check_close(
            f"{swhere}.pct_v",
            _req_float(sub, "pct_of_k1v1_to_k2v2_gap_from_v1_to_v2", swhere),
            pct_v,
            abs_tol=1e-4,
        )
        _check_close(
            f"{swhere}.pct_k",
            _req_float(sub, "pct_of_k1v1_to_k2v2_gap_from_k1_to_k2", swhere),
            pct_k,
            abs_tol=1e-4,
        )
        _check_close(
            f"{swhere}.pct_fp16_v",
            _req_float(sub, "pct_of_k1v1_to_fp16_gap_closed_by_v2_alone", swhere),
            100.0 * gap_v / (k1v1_v - fp16_v),
            abs_tol=1e-4,
        )
        _check_close(
            f"{swhere}.pct_fp16_k2",
            _req_float(sub, "pct_of_k1v1_to_fp16_gap_closed_by_k2v2", swhere),
            100.0 * gap_tot / (k1v1_v - fp16_v),
            abs_tol=1e-4,
        )
        out[f"{dkey}_v2_share_pct"] = pct_v
        out[f"{dkey}_k2_share_pct"] = pct_k

    pwn_k1v1 = methods["uniform_k1v1_cn_g90"]["per_window_nll"]
    pwn_k1v2 = methods["uniform_k1v2_cn_g90"]["per_window_nll"]
    pwn_k2v2 = methods["uniform_k2v2"]["per_window_nll"]
    stored_pw_share = _req_float_list(dis, "nll_v1_to_v2_share_per_window_pct", where)
    if len(stored_pw_share) != len(pwn_k1v1):
        _fail("CONTRADICTORY_DISSECTION", f"{where}: per-window share len mismatch")
    computed_shares: list[float] = []
    for idx, (sval, n11, n12, n22) in enumerate(
        zip(stored_pw_share, pwn_k1v1, pwn_k1v2, pwn_k2v2, strict=True)
    ):
        denom = n11 - n22
        if abs(denom) <= 1e-12:
            _fail("CONTRADICTORY_DISSECTION", f"{where}: zero window gap idx={idx}")
        comp = 100.0 * (n11 - n12) / denom
        _check_close(f"{where}.pw_share[{idx}]", sval, comp, abs_tol=1e-4)
        computed_shares.append(comp)
    ci_lo, ci_hi = _req_ci95(dis, "nll_v1_to_v2_share_window_boot_ci95", where)
    _check_ci_support(
        ci_lo,
        ci_hi,
        statistics.fmean(computed_shares),
        computed_shares,
        f"{where}.nll_v1_to_v2_share_window_boot_ci95",
        tol=1e-4,
    )
    return out


def _validate_e52_model_ppl(
    ppl: Mapping[str, Any],
    n_layers: int,
    sp_parts: Mapping[str, list[int]],
    where: str,
    holds: list[str],
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    _req_exact_keys(ppl, _E52_PPL_BLOCK_FIELDS, where)
    num_win = _req_int(ppl, "num_windows", where, lo=1)
    prefill = _req_int(ppl, "prefill_len", where, lo=1)
    eval_per = _req_int(ppl, "eval_tokens_per_window", where, lo=1)
    tot_eval = _req_int(ppl, "total_eval_tokens", where, lo=1)
    sink = _req_int(ppl, "sink", where, lo=0)
    recent = _req_int(ppl, "recent", where, lo=0)
    _req_float(ppl, "elapsed_s", where, lo=0.0)
    if tot_eval != num_win * eval_per:
        _fail("CONTRADICTORY_PPL", f"{where}: total_eval_tokens mismatch")
    if (
        num_win != _PPL_NUM_WINDOWS
        or prefill != 3840
        or eval_per != _PPL_EVAL_TOKENS_PER_WINDOW
        or sink != 4
        or recent != 64
    ):
        holds.append("E52_SUITE2_PARITY_OR_HOOKS_FAILED")

    methods = _req_dict(ppl, "methods", where)
    _req_exact_keys(methods, _E52_PPL_METHODS, f"{where}.methods")
    parsed_methods: dict[str, dict[str, Any]] = {}
    pwn_by_arm: dict[str, list[float]] = {}

    for arm in ["fp16_ref", *sorted(_E52_PPL_METHODS - {"fp16_ref"})]:
        mv = _req_dict(methods, arm, f"{where}.methods")
        mwhere = f"{where}.methods.{arm}"
        _req_exact_keys(mv, _E52_PPL_METHOD_FIELDS, mwhere)
        avg_b = _req_float(mv, "avg_bytes_per_kv", mwhere, lo=0.0)
        _req_str(mv, "description", mwhere)
        la = _req_dict(mv, "layer_assignment", mwhere)
        exp_la, exp_avg_b = _expected_e52_layer_assignment(arm, n_layers, sp_parts)
        if dict(la) != exp_la:
            _fail("CONTRADICTORY_LAYER_ASSIGNMENT", f"{mwhere}.layer_assignment")
        _check_close(f"{mwhere}.avg_bytes_per_kv", avg_b, exp_avg_b)

        hooks = _req_int(mv, "compiled_kernel_hook_calls", mwhere, lo=0)
        kfmt = _req_dict(mv, "kernel_calls_by_format", mwhere)
        _req_exact_keys(
            kfmt, _E52_KERNEL_CALL_FMT_FIELDS, f"{mwhere}.kernel_calls_by_format"
        )
        fmt_counts = {
            fk: _req_int(kfmt, fk, f"{mwhere}.kernel_calls_by_format", lo=0)
            for fk in _E52_KERNEL_CALL_FMT_FIELDS
        }
        if sum(fmt_counts.values()) != hooks:
            _fail("CONTRADICTORY_HOOKS", f"{mwhere}: hook count mismatch")
        if arm == "fp16_ref":
            if hooks != 0:
                holds.append("E52_SUITE2_PARITY_OR_HOOKS_FAILED")
        else:
            if hooks != num_win * n_layers:
                holds.append("E52_SUITE2_PARITY_OR_HOOKS_FAILED")
            for fk in _E52_KERNEL_CALL_FMT_FIELDS:
                if fmt_counts[fk] != num_win * len(exp_la.get(fk, [])):
                    _fail("CONTRADICTORY_HOOKS", f"{mwhere}.kernel_calls.{fk} mismatch")

        pwn = _req_float_list(mv, "per_window_nll", mwhere, lo=0.0)
        pwp = _req_float_list(mv, "per_window_ppl", mwhere, lo=1.0)
        pwk = _req_float_list(mv, "per_window_kl", mwhere, lo=0.0)
        if len(pwn) != num_win or len(pwp) != num_win or len(pwk) != num_win:
            _fail("CONTRADICTORY_PPL", f"{mwhere}: per_window len mismatch")
        # Eliminate chained drift: derive ppl/kl/nll directly from raw window lists
        calc_nll = statistics.fmean(pwn)
        calc_ppl = _safe_exp(calc_nll, f"{mwhere}.nll_mean")
        calc_kl = statistics.fmean(pwk)
        nll_mean = _req_float(mv, "nll_mean", mwhere, lo=0.0)
        ppl_val = _req_float(mv, "ppl", mwhere, lo=1.0)
        kl_mean = _req_float(mv, "kl_div_mean", mwhere, lo=0.0)
        _check_close(f"{mwhere}.nll_mean", nll_mean, calc_nll, abs_tol=1e-9)
        _check_close(f"{mwhere}.ppl", ppl_val, calc_ppl, abs_tol=1e-7)
        _check_close(f"{mwhere}.kl_div_mean", kl_mean, calc_kl, abs_tol=1e-9)
        for idx, (wn, wp) in enumerate(zip(pwn, pwp, strict=True)):
            _check_close(
                f"{mwhere}.pwp[{idx}]",
                wp,
                _safe_exp(wn, f"{mwhere}.pwn[{idx}]"),
                abs_tol=1e-7,
            )

        top1 = _req_float(mv, "top1_agree_pct", mwhere, lo=0.0, hi=100.0)
        _validate_pct_grid(top1, tot_eval, f"{mwhere}.top1_agree_pct")

        pwn_by_arm[arm] = pwn
        parsed_methods[arm] = {
            "nll_mean": calc_nll,
            "ppl": calc_ppl,
            "kl_div_mean": calc_kl,
            "top1_agree_pct": top1,
            "per_window_nll": pwn,
            "per_window_ppl": [
                _safe_exp(w, f"{mwhere}.pwn[{idx}]") for idx, w in enumerate(pwn)
            ],
            "per_window_kl": pwk,
        }

        fp16_nll = parsed_methods["fp16_ref"]["nll_mean"]
        fp16_ppl = parsed_methods["fp16_ref"]["ppl"]
        dppl = _req_float(mv, "delta_ppl_vs_fp16", mwhere)
        dnll = _req_float(mv, "delta_nll_vs_fp16", mwhere)
        ci_lo, ci_hi = _req_ci95(mv, "delta_nll_vs_fp16_ci95", mwhere)
        _check_close(
            f"{mwhere}.delta_ppl_vs_fp16", dppl, calc_ppl - fp16_ppl, abs_tol=1e-7
        )
        _check_close(
            f"{mwhere}.delta_nll_vs_fp16", dnll, calc_nll - fp16_nll, abs_tol=1e-9
        )
        if arm == "fp16_ref":
            if (
                ci_lo != 0.0
                or ci_hi != 0.0
                or dnll != 0.0
                or dppl != 0.0
                or kl_mean != 0.0
                or any(v != 0.0 for v in pwk)
                or top1 != 100.0
            ):
                _fail(
                    "CONTRADICTORY_MATH",
                    f"{mwhere}: fp16_ref requires kl=0, top1=100, deltas=0, ci=[0,0]",
                )
        else:
            diffs_fp16 = [
                a - b for a, b in zip(pwn, pwn_by_arm["fp16_ref"], strict=True)
            ]
            _check_ci_support(ci_lo, ci_hi, dnll, diffs_fp16, f"{mwhere}.ci_vs_fp16")

    w0 = _req_dict(ppl, "window0_e2e_cuda_vs_pysim_parity", where)
    _req_exact_keys(
        w0, _E52_W0_PARITY_ARMS, f"{where}.window0_e2e_cuda_vs_pysim_parity"
    )
    for arm in sorted(_E52_W0_PARITY_ARMS):
        pe = _req_dict(w0, arm, f"{where}.window0_e2e_cuda_vs_pysim_parity")
        pwhere = f"{where}.window0_parity.{arm}"
        _req_exact_keys(pe, _W0_PARITY_ENTRY_FIELDS, pwhere)
        lcos = _req_float(pe, "logits_cosine", pwhere, lo=-1.0, hi=1.0001)
        ltop1 = _req_float(pe, "logits_top1_exact_agree_pct", pwhere, lo=0.0, hi=100.0)
        _validate_pct_grid(ltop1, eval_per, f"{pwhere}.logits_top1_exact_agree_pct")
        cnll = _req_float(pe, "cuda_window0_nll", pwhere, lo=0.0)
        pnll = _req_float(pe, "pysim_window0_nll", pwhere, lo=0.0)
        adiff = _req_float(pe, "abs_nll_diff", pwhere, lo=0.0)
        _check_close(f"{pwhere}.abs_nll_diff", adiff, abs(cnll - pnll), abs_tol=1e-9)
        _check_close(
            f"{pwhere}.cuda_window0_nll", cnll, pwn_by_arm[arm][0], abs_tol=1e-9
        )
        if lcos < 0.999 or ltop1 < 95.0 or adiff > 0.02:
            holds.append("E52_SUITE2_PARITY_OR_HOOKS_FAILED")

    dis_out = _validate_e52_v2_dissection(
        _req_dict(ppl, "v2_vs_v1_mechanistic_dissection", where),
        parsed_methods,
        f"{where}.v2_vs_v1_mechanistic_dissection",
    )

    contrasts = _req_dict(ppl, "paired_contrasts", where)
    _req_exact_keys(
        contrasts, frozenset(_E52_CONTRAST_SPECS.keys()), f"{where}.paired_contrasts"
    )
    contrast_summary: dict[str, dict[str, Any]] = {}
    for cname, (exp_a, exp_b) in _E52_CONTRAST_SPECS.items():
        cv = _req_dict(contrasts, cname, f"{where}.paired_contrasts")
        cwhere = f"{where}.paired_contrasts.{cname}"
        _req_exact_keys(cv, _E52_PPL_CONTRAST_FIELDS, cwhere)
        if (
            _req_str(cv, "arm_a", cwhere) != exp_a
            or _req_str(cv, "arm_b", cwhere) != exp_b
            or _req_int(cv, "num_windows", cwhere, lo=1) != num_win
        ):
            _fail("CONTRADICTORY_CONTRAST", f"{cwhere}: arm/window mismatch")
        ma, mb = parsed_methods[exp_a], parsed_methods[exp_b]
        diffs = [
            a - b
            for a, b in zip(ma["per_window_nll"], mb["per_window_nll"], strict=True)
        ]
        pdiffs = [
            a - b
            for a, b in zip(ma["per_window_ppl"], mb["per_window_ppl"], strict=True)
        ]
        _check_close(
            f"{cwhere}.delta_ppl_overall_a_minus_b",
            _req_float(cv, "delta_ppl_overall_a_minus_b", cwhere),
            ma["ppl"] - mb["ppl"],
            abs_tol=1e-7,
        )
        dppl_wm = _req_float(cv, "delta_ppl_window_mean_a_minus_b", cwhere)
        _check_close(
            f"{cwhere}.delta_ppl_window_mean_a_minus_b",
            dppl_wm,
            statistics.fmean(pdiffs),
            abs_tol=1e-7,
        )
        pci_lo, pci_hi = _req_ci95(cv, "delta_ppl_window_ci95", cwhere)
        _check_ci_support(
            pci_lo, pci_hi, dppl_wm, pdiffs, f"{cwhere}.delta_ppl_window_ci95"
        )
        dnll = _req_float(cv, "delta_nll_a_minus_b", cwhere)
        _check_close(
            f"{cwhere}.delta_nll_a_minus_b", dnll, statistics.fmean(diffs), abs_tol=1e-9
        )
        ci_lo, ci_hi = _req_ci95(cv, "delta_nll_ci95", cwhere)
        p_boot = _req_float(cv, "p_boot_two_sided", cwhere, lo=0.0, hi=1.0)
        _check_bootstrap_contrast(ci_lo, ci_hi, dnll, p_boot, diffs, cwhere)
        _check_close(
            f"{cwhere}.delta_kl_a_minus_b",
            _req_float(cv, "delta_kl_a_minus_b", cwhere),
            ma["kl_div_mean"] - mb["kl_div_mean"],
            abs_tol=1e-9,
        )
        p_sign = _req_float(cv, "p_sign_exact_two_sided", cwhere, lo=0.0, hi=1.0)
        p_wilc = _req_float(cv, "p_wilcoxon_exact_two_sided", cwhere, lo=0.0, hi=1.0)
        w_stat = _req_float(cv, "wilcoxon_w_stat", cwhere, lo=0.0)
        _check_close(
            f"{cwhere}.p_sign",
            p_sign,
            sign_test_exact_two_sided_p(diffs),
            abs_tol=1e-12,
        )
        exp_w, exp_pw = wilcoxon_exact_two_sided(diffs)
        _check_close(f"{cwhere}.wilcoxon_w_stat", w_stat, exp_w, abs_tol=1e-9)
        _check_close(f"{cwhere}.p_wilcoxon", p_wilc, exp_pw, abs_tol=1e-12)
        wa = _req_int(cv, "window_wins_a", cwhere, lo=0, hi=num_win)
        wb = _req_int(cv, "window_wins_b", cwhere, lo=0, hi=num_win)
        if wa != sum(1 for d in diffs if d < 0.0) or wb != sum(
            1 for d in diffs if d > 0.0
        ):
            _fail("CONTRADICTORY_WINS", f"{cwhere}: wins mismatch")
        verdict_str = _req_str(cv, "verdict", cwhere)
        exp_verdict = (
            "A_BETTER"
            if ci_hi < 0.0
            else ("B_BETTER" if ci_lo > 0.0 else "CI_CROSSES_ZERO")
        )
        if verdict_str != exp_verdict:
            _fail("CONTRADICTORY_VERDICT", f"{cwhere}.verdict mismatch")
        contrast_summary[cname] = {
            "dPPL": ma["ppl"] - mb["ppl"],
            "dNLL": dnll,
            "wins_a": wa,
            "num_windows": num_win,
            "p_boot": p_boot,
            "p_wilc": p_wilc,
            "verdict": verdict_str,
        }

    return pwn_by_arm, {
        "ppl_map": {arm: pm["ppl"] for arm, pm in parsed_methods.items()},
        "nll_map": {arm: pm["nll_mean"] for arm, pm in parsed_methods.items()},
        "kl_map": {arm: pm["kl_div_mean"] for arm, pm in parsed_methods.items()},
        "top1_map": {arm: pm["top1_agree_pct"] for arm, pm in parsed_methods.items()},
        "dissection": dis_out,
        "contrasts": contrast_summary,
    }


def _validate_e52_model_niah(
    niah: Mapping[str, Any],
    n_layers: int,
    sp_parts: Mapping[str, list[int]],
    where: str,
    holds: list[str],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    _req_exact_keys(niah, _E51_NIAH_BLOCK_FIELDS, where)
    seq_len = _req_int(niah, "seq_len", where, lo=1)
    depths = _req_float_list(niah, "depths_pct", where, lo=0.0, hi=100.0)
    seeds_per = _req_int(niah, "seeds_per_depth", where, lo=1)
    num_trials = _req_int(niah, "num_trials", where, lo=1)
    max_new = _req_int(niah, "max_new_tokens", where, lo=1)
    cold_span = _req_int_list(niah, "cold_span", where, lo=0)
    min_ns = _req_int(niah, "min_needle_start", where, lo=0)
    max_ne = _req_int(niah, "max_needle_end", where, lo=0)
    _req_float(niah, "elapsed_s", where, lo=0.0)
    if len(cold_span) != 2 or cold_span[0] >= cold_span[1]:
        _fail("BAD_COLD_SPAN", f"{where}.cold_span={cold_span!r}")
    if num_trials != len(depths) * seeds_per:
        _fail("CONTRADICTORY_NIAH", f"{where}: num_trials mismatch")
    if (
        seq_len != 4096
        or tuple(depths) != _E52_NIAH_DEPTHS_PCT
        or seeds_per != 4
        or num_trials != 24
        or max_new != 10
        or min_ns < cold_span[0]
        or max_ne > cold_span[1]
    ):
        holds.append("E52_SUITE2_PARITY_OR_HOOKS_FAILED")

    t0 = _req_dict(niah, "trial0_step0_cuda_vs_pysim_parity", where)
    _req_exact_keys(
        t0, _E52_TRIAL0_PARITY_ARMS, f"{where}.trial0_step0_cuda_vs_pysim_parity"
    )
    for arm in sorted(_E52_TRIAL0_PARITY_ARMS):
        pe = _req_dict(t0, arm, f"{where}.trial0_step0_cuda_vs_pysim_parity")
        pwhere = f"{where}.trial0_parity.{arm}"
        _req_exact_keys(pe, _E52_TRIAL0_PARITY_ENTRY_FIELDS, pwhere)
        if _req_float(
            pe, "step0_logits_cosine", pwhere, lo=-1.0, hi=1.0001
        ) < 0.9999 or not _req_bool(pe, "step0_top1_exact_match", pwhere):
            holds.append("E52_SUITE2_PARITY_OR_HOOKS_FAILED")

    methods = _req_dict(niah, "methods", where)
    _req_exact_keys(methods, _E52_NIAH_METHODS, f"{where}.methods")
    pte_by_arm: dict[str, list[int]] = {}
    hits_by_arm: dict[str, int] = {}
    for arm in sorted(_E52_NIAH_METHODS):
        mv = _req_dict(methods, arm, f"{where}.methods")
        mwhere = f"{where}.methods.{arm}"
        _req_exact_keys(mv, _E52_NIAH_METHOD_FIELDS, mwhere)
        avg_b = _req_float(mv, "avg_bytes_per_kv", mwhere, lo=0.0)
        _req_str(mv, "description", mwhere)
        la = _req_dict(mv, "layer_assignment", mwhere)
        exp_la, exp_avg_b = _expected_e52_layer_assignment(arm, n_layers, sp_parts)
        if dict(la) != exp_la:
            _fail("CONTRADICTORY_LAYER_ASSIGNMENT", f"{mwhere}.layer_assignment")
        _check_close(f"{mwhere}.avg_bytes_per_kv", avg_b, exp_avg_b)
        hooks = _req_int(mv, "compiled_kernel_hook_calls", mwhere, lo=0)
        if hooks != (0 if arm == "fp16_ref" else num_trials * max_new * n_layers):
            holds.append("E52_SUITE2_PARITY_OR_HOOKS_FAILED")
        pte = _req_int_list(mv, "per_trial_exact", mwhere, lo=0, hi=1)
        if len(pte) != num_trials:
            _fail("CONTRADICTORY_NIAH", f"{mwhere}.per_trial_exact len mismatch")
        exact_m = _req_int(mv, "exact_matches", mwhere, lo=0, hi=num_trials)
        tot = _req_int(mv, "total", mwhere, lo=1)
        if tot != num_trials or exact_m != sum(pte):
            _fail("CONTRADICTORY_NIAH", f"{mwhere}: exact_matches mismatch")
        _check_close(
            f"{mwhere}.exact_match_rate",
            _req_float(mv, "exact_match_rate", mwhere, lo=0.0, hi=1.0),
            exact_m / num_trials,
            abs_tol=1e-12,
        )
        w_lo, w_hi = _req_ci95(mv, "wilson_ci95", mwhere)
        exp_w_lo, exp_w_hi = wilson_ci95(exact_m, num_trials)
        _check_close(f"{mwhere}.wilson_ci95[0]", w_lo, exp_w_lo, abs_tol=1e-9)
        _check_close(f"{mwhere}.wilson_ci95[1]", w_hi, exp_w_hi, abs_tol=1e-9)
        if _req_int(mv, "substring_matches", mwhere, lo=0, hi=num_trials) < exact_m:
            _fail("CONTRADICTORY_NIAH", f"{mwhere}: substring_matches < exact_matches")
        by_d = _req_dict(mv, "by_depth", mwhere)
        _req_exact_keys(by_d, frozenset(_E52_NIAH_DEPTH_KEYS), f"{mwhere}.by_depth")
        depth_sum = 0
        for d_idx, dkey in enumerate(_E52_NIAH_DEPTH_KEYS):
            de = _req_dict(by_d, dkey, f"{mwhere}.by_depth")
            dwhere = f"{mwhere}.by_depth.{dkey}"
            _req_exact_keys(de, _DEPTH_ENTRY_FIELDS, dwhere)
            d_ex = _req_int(de, "exact", dwhere, lo=0, hi=seeds_per)
            d_tot = _req_int(de, "total", dwhere, lo=1)
            d_rate = _req_float(de, "rate", dwhere, lo=0.0, hi=1.0)
            if d_tot != seeds_per or d_ex != sum(
                pte[d_idx :: len(_E52_NIAH_DEPTH_KEYS)]
            ):
                _fail("CONTRADICTORY_NIAH", f"{dwhere}: stride-6 mismatch")
            _check_close(f"{dwhere}.rate", d_rate, d_ex / seeds_per, abs_tol=1e-12)
            depth_sum += d_ex
        if depth_sum != exact_m:
            _fail("CONTRADICTORY_NIAH", f"{mwhere}: by_depth sum mismatch")
        pte_by_arm[arm] = pte
        hits_by_arm[arm] = exact_m

    mct = _req_dict(niah, "paired_mcnemar_tests", where)
    _req_exact_keys(
        mct, frozenset(_E52_CONTRAST_SPECS.keys()), f"{where}.paired_mcnemar_tests"
    )
    mc_out: dict[str, dict[str, Any]] = {}
    for pname, (exp_a, exp_b) in _E52_CONTRAST_SPECS.items():
        mc = _req_dict(mct, pname, f"{where}.paired_mcnemar_tests")
        mcwhere = f"{where}.paired_mcnemar_tests.{pname}"
        _req_exact_keys(mc, _MCNEMAR_ENTRY_FIELDS, mcwhere)
        if (
            _req_str(mc, "arm_a", mcwhere) != exp_a
            or _req_str(mc, "arm_b", mcwhere) != exp_b
        ):
            _fail("CONTRADICTORY_MCNEMAR", f"{mcwhere}: arm mismatch")
        pa, pb = pte_by_arm[exp_a], pte_by_arm[exp_b]
        exp_a_only = sum(1 for x, y in zip(pa, pb, strict=True) if x == 1 and y == 0)
        exp_b_only = sum(1 for x, y in zip(pa, pb, strict=True) if x == 0 and y == 1)
        exp_bp = sum(1 for x, y in zip(pa, pb, strict=True) if x == 1 and y == 1)
        exp_bf = sum(1 for x, y in zip(pa, pb, strict=True) if x == 0 and y == 0)
        a_only = _req_int(mc, "a_only_wins", mcwhere, lo=0, hi=num_trials)
        b_only = _req_int(mc, "b_only_wins", mcwhere, lo=0, hi=num_trials)
        bp = _req_int(mc, "both_pass", mcwhere, lo=0, hi=num_trials)
        bf = _req_int(mc, "both_fail", mcwhere, lo=0, hi=num_trials)
        disc = _req_int(mc, "discordant_total", mcwhere, lo=0, hi=num_trials)
        if (a_only, b_only, bp, bf, disc) != (
            exp_a_only,
            exp_b_only,
            exp_bp,
            exp_bf,
            exp_a_only + exp_b_only,
        ):
            _fail("CONTRADICTORY_MCNEMAR", f"{mcwhere}: counts mismatch")
        pval = _req_float(mc, "p_mcnemar_exact_two_sided", mcwhere, lo=0.0, hi=1.0)
        _check_close(
            f"{mcwhere}.p",
            pval,
            mcnemar_exact_two_sided_p(exp_a_only, exp_b_only),
            abs_tol=1e-12,
        )
        mc_out[pname] = {"a_only": a_only, "b_only": b_only, "p": pval}

    return pte_by_arm, {"hits": hits_by_arm, "total": num_trials, "mcnemar": mc_out}


def _validate_e52_suite2(
    s2: Mapping[str, Any], holds: list[str]
) -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]
]:
    where = "$e52.suite2_real_llm_compiled_eval"
    _req_exact_keys(s2, _E52_SUITE2_FIELDS, where)
    ds_out = _validate_dataset(
        _req_dict(s2, "dataset", where), f"{where}.dataset", holds, "E52"
    )
    models = _req_dict(s2, "models", where)
    _req_exact_keys(models, frozenset(EXPECTED_MODELS.keys()), f"{where}.models")

    total_real_layers = 0
    models_out: dict[str, Any] = {}
    s2_for_verdict: dict[str, Any] = {}
    cross_ref: dict[str, Any] = {}
    pwn_all: dict[str, dict[str, list[float]]] = {}
    pte_all: dict[str, dict[str, list[int]]] = {}

    for mkey in _MODEL_KEYS:
        m = _req_dict(models, mkey, f"{where}.models")
        mwhere = f"{where}.models.{mkey}"
        _req_exact_keys(m, _MODEL_BLOCK_FIELDS, mwhere)
        meta = _req_dict(m, "model_meta", mwhere)
        mmwhere = f"{mwhere}.model_meta"
        _req_exact_keys(meta, _MODEL_META_FIELDS, mmwhere)
        exp_m = EXPECTED_MODELS[mkey]
        m_id = _req_str(meta, "model_id", mmwhere)
        m_rev = _req_str(meta, "revision_sha", mmwhere)
        m_par = _req_int(meta, "num_parameters", mmwhere, lo=1)
        m_nl = _req_int(meta, "num_hidden_layers", mmwhere, lo=1)
        m_qh = _req_int(meta, "num_attention_heads", mmwhere, lo=1)
        m_kvh = _req_int(meta, "num_key_value_heads", mmwhere, lo=1)
        m_hd = _req_int(meta, "head_dim", mmwhere, lo=1)
        _req_float(meta, "load_s", mmwhere, lo=0.0)
        if (
            m_id != exp_m["model_id"]
            or m_rev != exp_m["revision_sha"]
            or m_par != exp_m["num_parameters"]
            or m_nl != exp_m["num_hidden_layers"]
            or m_qh != exp_m["num_attention_heads"]
            or m_kvh != exp_m["num_key_value_heads"]
            or m_hd != exp_m["head_dim"]
        ):
            holds.append("E52_SUITE2_DATASET_OR_MODEL_MISMATCH")
        total_real_layers += m_nl

        sp_parts, sp_out = _validate_e52_sigma_perp(
            _req_dict(m, "sigma_perp_zero_calib_ranking", mwhere),
            m_nl,
            f"{mwhere}.sigma_perp_zero_calib_ranking",
            holds,
        )
        pwn_by_arm, ppl_out = _validate_e52_model_ppl(
            _req_dict(m, "suite2_4k_wikitext2_ppl_compiled", mwhere),
            m_nl,
            sp_parts,
            f"{mwhere}.suite2_4k_wikitext2_ppl_compiled",
            holds,
        )
        pte_by_arm, niah_out = _validate_e52_model_niah(
            _req_dict(m, "suite2_4k_passkey_niah_compiled", mwhere),
            m_nl,
            sp_parts,
            f"{mwhere}.suite2_4k_passkey_niah_compiled",
            holds,
        )
        _req_float(m, "model_wall_s", mwhere, lo=0.01)
        _validate_telemetry_snapshot(
            _req_dict(m, "telemetry_after_model", mwhere),
            f"{mwhere}.telemetry_after_model",
            holds,
            "E52",
            expect_native=True,
        )

        pwn_all[mkey] = pwn_by_arm
        pte_all[mkey] = pte_by_arm
        models_out[mkey] = {
            "model_id": m_id,
            "revision_sha": m_rev,
            "num_hidden_layers": m_nl,
            "sigma_perp_max_over_min_ratio": sp_out["sigma_perp_max_over_min_ratio"],
            "ppl_by_arm": ppl_out["ppl_map"],
            "v2_dissection": ppl_out["dissection"],
            "niah_hits": niah_out["hits"],
            "niah_total": niah_out["total"],
        }
        s2_for_verdict[mkey] = {
            "ppl_map": ppl_out["ppl_map"],
            "dissection": ppl_out["dissection"],
            "ppl_contrasts": ppl_out["contrasts"],
            "niah_hits": niah_out["hits"],
            "niah_total": niah_out["total"],
            "niah_mcnemar": niah_out["mcnemar"],
        }
        cross_ref[mkey] = {
            "meta": {
                "model_id": m_id,
                "revision_sha": m_rev,
                "num_parameters": m_par,
                "num_hidden_layers": m_nl,
                "num_attention_heads": m_qh,
                "num_key_value_heads": m_kvh,
                "head_dim": m_hd,
            },
            "ranked_layers_desc": sp_out["ranked_layers_desc"],
            "top25": sp_parts["top25_layers"],
            "bot25": sp_parts["bot25_layers"],
            "top50": sp_parts["top50_layers"],
            "sigma_perp_by_layer": sp_out["sigma_perp_by_layer"],
            "shared_ppl": {
                "fp16_ref": {
                    "ppl": ppl_out["ppl_map"]["fp16_ref"],
                    "nll": ppl_out["nll_map"]["fp16_ref"],
                    "kl": ppl_out["kl_map"]["fp16_ref"],
                    "top1": ppl_out["top1_map"]["fp16_ref"],
                    "pwn": pwn_by_arm["fp16_ref"],
                },
                "uniform_k2v2": {
                    "ppl": ppl_out["ppl_map"]["uniform_k2v2"],
                    "nll": ppl_out["nll_map"]["uniform_k2v2"],
                    "kl": ppl_out["kl_map"]["uniform_k2v2"],
                    "top1": ppl_out["top1_map"]["uniform_k2v2"],
                    "pwn": pwn_by_arm["uniform_k2v2"],
                },
                "k1v1_cn_g90": {
                    "ppl": ppl_out["ppl_map"]["uniform_k1v1_cn_g90"],
                    "nll": ppl_out["nll_map"]["uniform_k1v1_cn_g90"],
                    "kl": ppl_out["kl_map"]["uniform_k1v1_cn_g90"],
                    "top1": ppl_out["top1_map"]["uniform_k1v1_cn_g90"],
                    "pwn": pwn_by_arm["uniform_k1v1_cn_g90"],
                },
            },
        }

    if total_real_layers != EXPECTED_TOTAL_REAL_LAYERS:
        holds.append("E52_SUITE2_DATASET_OR_MODEL_MISMATCH")

    pooled = _req_dict(s2, "pooled_cross_model_n16_ppl_and_n48_niah", where)
    pwhere = f"{where}.pooled_cross_model_n16_ppl_and_n48_niah"
    _req_exact_keys(pooled, _E52_POOLED_BLOCK_FIELDS, pwhere)

    p_ppl = _req_dict(pooled, "ppl_paired_contrasts_n16", pwhere)
    _req_exact_keys(
        p_ppl,
        frozenset(_E52_CONTRAST_SPECS.keys()),
        f"{pwhere}.ppl_paired_contrasts_n16",
    )
    pooled_ppl_out: dict[str, dict[str, Any]] = {}
    for cname, (exp_a, exp_b) in _E52_CONTRAST_SPECS.items():
        cv = _req_dict(p_ppl, cname, f"{pwhere}.ppl_paired_contrasts_n16")
        cwhere = f"{pwhere}.ppl.{cname}"
        _req_exact_keys(cv, _E52_POOLED_PPL_ENTRY_FIELDS, cwhere)
        if (
            _req_str(cv, "arm_a", cwhere) != exp_a
            or _req_str(cv, "arm_b", cwhere) != exp_b
        ):
            _fail("CONTRADICTORY_POOLED", f"{cwhere}: arm mismatch")
        pa = pwn_all["qwen25_1p5b"][exp_a] + pwn_all["qwen25_3b"][exp_a]
        pb = pwn_all["qwen25_1p5b"][exp_b] + pwn_all["qwen25_3b"][exp_b]
        nw = _req_int(cv, "n_windows_pooled", cwhere, lo=1)
        if nw != len(pa):
            _fail("CONTRADICTORY_POOLED", f"{cwhere}.n_windows_pooled mismatch")
        diffs = [a - b for a, b in zip(pa, pb, strict=True)]
        dnll = _req_float(cv, "delta_nll_a_minus_b", cwhere)
        _check_close(
            f"{cwhere}.delta_nll_a_minus_b", dnll, statistics.fmean(diffs), abs_tol=1e-9
        )
        ci_lo, ci_hi = _req_ci95(cv, "delta_nll_ci95", cwhere)
        p_boot = _req_float(cv, "p_boot_two_sided", cwhere, lo=0.0, hi=1.0)
        _check_bootstrap_contrast(ci_lo, ci_hi, dnll, p_boot, diffs, cwhere)
        _check_close(
            f"{cwhere}.p_sign",
            _req_float(cv, "p_sign_exact_two_sided", cwhere, lo=0.0, hi=1.0),
            sign_test_exact_two_sided_p(diffs),
            abs_tol=1e-12,
        )
        _, exp_pw = wilcoxon_exact_two_sided(diffs)
        p_wilc = _req_float(cv, "p_wilcoxon_exact_two_sided", cwhere, lo=0.0, hi=1.0)
        _check_close(f"{cwhere}.p_wilcoxon", p_wilc, exp_pw, abs_tol=1e-12)
        wa = _req_int(cv, "window_wins_a", cwhere, lo=0, hi=nw)
        wb = _req_int(cv, "window_wins_b", cwhere, lo=0, hi=nw)
        if wa != sum(1 for d in diffs if d < 0.0) or wb != sum(
            1 for d in diffs if d > 0.0
        ):
            _fail("CONTRADICTORY_WINS", f"{cwhere}: wins mismatch")
        pooled_ppl_out[cname] = {"dnll": dnll, "p_wilc": p_wilc, "wa": wa, "wb": wb}

    p_niah = _req_dict(pooled, "niah_mcnemar_contrasts_n48", pwhere)
    _req_exact_keys(
        p_niah,
        frozenset(_E52_CONTRAST_SPECS.keys()),
        f"{pwhere}.niah_mcnemar_contrasts_n48",
    )
    pooled_niah_out: dict[str, dict[str, Any]] = {}
    for pname, (exp_a, exp_b) in _E52_CONTRAST_SPECS.items():
        mc = _req_dict(p_niah, pname, f"{pwhere}.niah_mcnemar_contrasts_n48")
        mcwhere = f"{pwhere}.niah.{pname}"
        _req_exact_keys(mc, _E52_POOLED_NIAH_ENTRY_FIELDS, mcwhere)
        if (
            _req_str(mc, "arm_a", mcwhere) != exp_a
            or _req_str(mc, "arm_b", mcwhere) != exp_b
        ):
            _fail("CONTRADICTORY_POOLED", f"{mcwhere}: arm mismatch")
        na = pte_all["qwen25_1p5b"][exp_a] + pte_all["qwen25_3b"][exp_a]
        nb = pte_all["qwen25_1p5b"][exp_b] + pte_all["qwen25_3b"][exp_b]
        tot = _req_int(mc, "total", mcwhere, lo=1)
        if tot != len(na):
            _fail("CONTRADICTORY_POOLED", f"{mcwhere}.total mismatch")
        a_ex = _req_int(mc, "a_exact_48", mcwhere, lo=0, hi=tot)
        b_ex = _req_int(mc, "b_exact_48", mcwhere, lo=0, hi=tot)
        exp_a_only = sum(1 for x, y in zip(na, nb, strict=True) if x == 1 and y == 0)
        exp_b_only = sum(1 for x, y in zip(na, nb, strict=True) if x == 0 and y == 1)
        exp_bp = sum(1 for x, y in zip(na, nb, strict=True) if x == 1 and y == 1)
        exp_bf = sum(1 for x, y in zip(na, nb, strict=True) if x == 0 and y == 0)
        a_only = _req_int(mc, "a_only_wins", mcwhere, lo=0, hi=tot)
        b_only = _req_int(mc, "b_only_wins", mcwhere, lo=0, hi=tot)
        bp = _req_int(mc, "both_pass", mcwhere, lo=0, hi=tot)
        bf = _req_int(mc, "both_fail", mcwhere, lo=0, hi=tot)
        disc = _req_int(mc, "discordant_total", mcwhere, lo=0, hi=tot)
        if (a_ex, b_ex, a_only, b_only, bp, bf, disc) != (
            sum(na),
            sum(nb),
            exp_a_only,
            exp_b_only,
            exp_bp,
            exp_bf,
            exp_a_only + exp_b_only,
        ):
            _fail("CONTRADICTORY_MCNEMAR", f"{mcwhere}: pooled counts mismatch")
        pval = _req_float(mc, "p_mcnemar_exact_two_sided", mcwhere, lo=0.0, hi=1.0)
        _check_close(
            f"{mcwhere}.p",
            pval,
            mcnemar_exact_two_sided_p(exp_a_only, exp_b_only),
            abs_tol=1e-12,
        )
        pooled_niah_out[pname] = {
            "a_exact": a_ex,
            "b_exact": b_ex,
            "a_only": a_only,
            "b_only": b_only,
            "p": pval,
        }

    nll_gap_tot = -pooled_ppl_out["uniform_k2v2_vs_uniform_k1v1"]["dnll"]
    nll_gap_v2 = -pooled_ppl_out["uniform_k1v2_vs_uniform_k1v1"]["dnll"]
    nll_gap_k2 = -pooled_ppl_out["uniform_k2v2_vs_uniform_k1v2"]["dnll"]
    v2_nll_share = 100.0 * nll_gap_v2 / nll_gap_tot if nll_gap_tot > 1e-12 else 0.0
    k2_nll_share = 100.0 * nll_gap_k2 / nll_gap_tot if nll_gap_tot > 1e-12 else 0.0
    niah_gap_tot = (
        pooled_niah_out["uniform_k2v2_vs_uniform_k1v1"]["a_exact"]
        - pooled_niah_out["uniform_k2v2_vs_uniform_k1v1"]["b_exact"]
    )
    niah_gap_v2 = (
        pooled_niah_out["uniform_k1v2_vs_uniform_k1v1"]["a_exact"]
        - pooled_niah_out["uniform_k1v2_vs_uniform_k1v1"]["b_exact"]
    )
    niah_gap_k2 = (
        pooled_niah_out["uniform_k2v2_vs_uniform_k1v2"]["a_exact"]
        - pooled_niah_out["uniform_k2v2_vs_uniform_k1v2"]["b_exact"]
    )
    v2_niah_share = 100.0 * niah_gap_v2 / niah_gap_tot if niah_gap_tot > 0 else 0.0
    k2_niah_share = 100.0 * niah_gap_k2 / niah_gap_tot if niah_gap_tot > 0 else 0.0

    if (
        nll_gap_tot <= 0.0
        or nll_gap_v2 <= 0.0
        or nll_gap_k2 <= 0.0
        or pooled_ppl_out["uniform_k1v2_vs_uniform_k1v1"]["p_wilc"] >= 0.01
        or pooled_ppl_out["uniform_k2v2_vs_uniform_k1v2"]["p_wilc"] >= 0.01
        or pooled_niah_out["uniform_k1v2_vs_uniform_k1v1"]["p"] >= 0.05
        or pooled_niah_out["uniform_k2v2_vs_uniform_k1v2"]["p"] >= 0.05
        or not (20.0 <= v2_nll_share <= 65.0)
        or not (20.0 <= v2_niah_share <= 65.0)
    ):
        holds.append("E52_SUITE2_V2_DISSECTION_FAILED")

    comb_fp16 = sum(pte_all["qwen25_1p5b"]["fp16_ref"]) + sum(
        pte_all["qwen25_3b"]["fp16_ref"]
    )
    comb_zero = sum(pte_all["qwen25_1p5b"]["sanity_neg_ctrl_zero_cold"]) + sum(
        pte_all["qwen25_3b"]["sanity_neg_ctrl_zero_cold"]
    )
    mc_50_bot = pooled_niah_out["hetero_50_50_top_vs_hetero_50_50_bot"]
    if (
        comb_fp16 != 48
        or comb_zero != 0
        or pooled_niah_out["hetero_25_50_25_top_vs_uniform_k2v2"]["a_exact"] != 48
        or pooled_niah_out["hetero_50_50_top_vs_uniform_k2v2"]["a_exact"] != 48
        or pooled_niah_out["hetero_64b_vs_uniform_k2v2"]["a_exact"] != 48
        or mc_50_bot["b_only"] != 0
        or mc_50_bot["p"] >= 0.01
    ):
        holds.append("E52_SUITE2_NIAH_WINS_FAILED")

    p_25_k2 = pooled_ppl_out["hetero_25_50_25_top_vs_uniform_k2v2"]
    p_50_k2 = pooled_ppl_out["hetero_50_50_top_vs_uniform_k2v2"]
    p_25_bot = pooled_ppl_out["hetero_25_50_25_top_vs_hetero_25_50_25_bot"]
    p_50_bot = pooled_ppl_out["hetero_50_50_top_vs_hetero_50_50_bot"]
    p_25_50 = pooled_ppl_out["hetero_25_50_25_top_vs_hetero_50_50_top"]
    if (
        p_25_k2["dnll"] <= 0.0
        or p_25_k2["wa"] >= p_25_k2["wb"]
        or p_25_k2["p_wilc"] >= 0.05
        or p_50_k2["dnll"] <= 0.0
        or p_50_k2["wa"] != 0
        or p_50_k2["p_wilc"] >= 0.001
        or any(
            s2_for_verdict[mk]["ppl_contrasts"]["hetero_25_50_25_top_vs_uniform_k2v2"][
                "verdict"
            ]
            != "B_BETTER"
            for mk in _MODEL_KEYS
        )
        or any(
            s2_for_verdict[mk]["ppl_contrasts"]["hetero_50_50_top_vs_uniform_k2v2"][
                "verdict"
            ]
            != "B_BETTER"
            for mk in _MODEL_KEYS
        )
        or p_25_bot["dnll"] >= 0.0
        or p_25_bot["p_wilc"] >= 0.05
        or p_50_bot["dnll"] >= 0.0
        or p_50_bot["p_wilc"] >= 0.05
        or p_25_50["dnll"] >= 0.0
        or p_25_50["p_wilc"] >= 0.01
    ):
        holds.append("E52_SUITE2_BYTE_ISO_PPL_FALSIFICATION_MISMATCH")

    metrics_s2: dict[str, Any] = {
        "suite2_total_real_layers": total_real_layers,
        "suite2_pooled_v2_nll_share_pct": v2_nll_share,
        "suite2_pooled_k2_nll_share_pct": k2_nll_share,
        "suite2_pooled_v2_nll_p_wilc": pooled_ppl_out["uniform_k1v2_vs_uniform_k1v1"][
            "p_wilc"
        ],
        "suite2_pooled_k2_nll_p_wilc": pooled_ppl_out["uniform_k2v2_vs_uniform_k1v2"][
            "p_wilc"
        ],
        "suite2_pooled_v2_niah_share_pct": v2_niah_share,
        "suite2_pooled_k2_niah_share_pct": k2_niah_share,
        "suite2_pooled_v2_niah_p_mcnemar": pooled_niah_out[
            "uniform_k1v2_vs_uniform_k1v1"
        ]["p"],
        "suite2_pooled_k2_niah_p_mcnemar": pooled_niah_out[
            "uniform_k2v2_vs_uniform_k1v2"
        ]["p"],
        "suite2_niah_combined_n": 48,
        "suite2_niah_combined_k1v1_cn_g90": pooled_niah_out[
            "uniform_k1v2_vs_uniform_k1v1"
        ]["b_exact"],
        "suite2_niah_combined_hetero_25_50_25_top": pooled_niah_out[
            "hetero_25_50_25_top_vs_uniform_k2v2"
        ]["a_exact"],
        "suite2_niah_combined_hetero_50_50_top": pooled_niah_out[
            "hetero_50_50_top_vs_uniform_k2v2"
        ]["a_exact"],
        "suite2_niah_combined_hetero_64b": pooled_niah_out[
            "hetero_64b_vs_uniform_k2v2"
        ]["a_exact"],
        "suite2_niah_combined_uniform_k2v2": pooled_niah_out[
            "hetero_25_50_25_top_vs_uniform_k2v2"
        ]["b_exact"],
        "suite2_niah_combined_hetero_50_50_bot": mc_50_bot["b_exact"],
        "suite2_niah_combined_50_50_top_vs_bot_a_only": mc_50_bot["a_only"],
        "suite2_niah_combined_50_50_top_vs_bot_b_only": mc_50_bot["b_only"],
        "suite2_niah_combined_50_50_top_vs_bot_p": mc_50_bot["p"],
        "suite2_ppl_pooled_25_50_25_vs_k2v2_wins_a": p_25_k2["wa"],
        "suite2_ppl_pooled_25_50_25_vs_k2v2_p_wilc": p_25_k2["p_wilc"],
        "suite2_ppl_pooled_50_50_vs_k2v2_wins_a": p_50_k2["wa"],
        "suite2_ppl_pooled_50_50_vs_k2v2_p_wilc": p_50_k2["p_wilc"],
        "suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_wilc": s2_for_verdict["qwen25_3b"][
            "ppl_contrasts"
        ]["hetero_25_50_25_top_vs_uniform_k2v2"]["p_wilc"],
        "suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_boot": s2_for_verdict["qwen25_3b"][
            "ppl_contrasts"
        ]["hetero_25_50_25_top_vs_uniform_k2v2"]["p_boot"],
    }
    return metrics_s2, models_out, ds_out, s2_for_verdict, cross_ref


def _validate_e52_residency_block(
    blk: Mapping[str, Any],
    where: str,
    holds: list[str],
    *,
    expect_abba_tag: bool,
    expected_seq_len: int,
    expected_avg_b: float,
) -> dict[str, Any]:
    _req_exact_keys(
        blk,
        _E52_PART3A_RAW_BLOCK_FIELDS if expect_abba_tag else _E52_PART3B_RESULT_FIELDS,
        where,
    )
    cfg = _req_str(blk, "config_name", where)
    res_label = _req_str(blk, "residency_label", where)
    fits = _req_bool(blk, "fits_live_16gb_t4", where)
    zero_swap = _req_bool(blk, "zero_host_swap_verified", where)
    if _req_int(blk, "seq_len", where, lo=1) != expected_seq_len:
        _fail("CONTRADICTORY_SEQ_LEN", f"{where}.seq_len mismatch")
    abba_tag = _req_str(blk, "abba_tag", where) if expect_abba_tag else ""

    lay = _req_dict(blk, "layers_layout", where)
    _req_exact_keys(lay, _E52_LAYERS_LAYOUT_FIELDS, f"{where}.layers_layout")
    n_k3 = _req_int(lay, "k3v2", f"{where}.layers_layout", lo=0)
    n_k2 = _req_int(lay, "k2v2", f"{where}.layers_layout", lo=0)
    n_k12 = _req_int(lay, "k1v2_cn", f"{where}.layers_layout", lo=0)
    n_tot = _req_int(lay, "total", f"{where}.layers_layout", lo=1)
    if n_tot != LLAMA3_LAYERS or (n_k3 + n_k2 + n_k12) != n_tot:
        _fail("CONTRADICTORY_LAYERS", f"{where}.layers_layout sum mismatch")
    comp_avg_b = (
        n_k3 * BYTES_PER_KV_K3V2 + n_k2 * BYTES_PER_KV_K2V2 + n_k12 * BYTES_PER_KV_K1V2
    ) / float(n_tot)
    avg_b = _req_float(blk, "avg_bytes_per_kv", where, lo=1.0)
    _check_close(f"{where}.avg_bytes_per_kv", avg_b, comp_avg_b, abs_tol=1e-9)
    _check_close(
        f"{where}.avg_bytes_per_kv_expected", avg_b, expected_avg_b, abs_tol=1e-9
    )

    post_tel = _validate_telemetry_snapshot(
        _req_dict(blk, "post_alloc_nvml_cuda", where),
        f"{where}.post_alloc_nvml_cuda",
        holds,
        "E52",
        expect_native=True,
    )
    _validate_nvidia_smi(
        _req_dict(blk, "post_alloc_nvidia_smi", where),
        f"{where}.post_alloc_nvidia_smi",
        holds,
        "E52",
    )
    _validate_nvidia_smi(
        _req_dict(blk, "peak_nvidia_smi", where),
        f"{where}.peak_nvidia_smi",
        holds,
        "E52",
    )

    va = _req_dict(blk, "vram_accounting", where)
    vwhere = f"{where}.vram_accounting"
    _req_exact_keys(va, _E52_VRAM_ACCT_FIELDS, vwhere)
    kv_bytes = _req_int(va, "kv_cold_32l_bytes", vwhere, lo=1)
    exp_kv_bytes = (
        LLAMA3_KV_HEADS
        * expected_seq_len
        * (
            n_k3 * BYTES_PER_KV_K3V2
            + n_k2 * BYTES_PER_KV_K2V2
            + n_k12 * BYTES_PER_KV_K1V2
        )
    )
    if kv_bytes != exp_kv_bytes:
        _fail("CONTRADICTORY_BYTES", f"{vwhere}.kv_cold_32l_bytes mismatch")
    exp_kv_mib = exp_kv_bytes / float(1 << 20)
    kv_mib = _req_float(va, "kv_cold_32l_mib", vwhere, lo=1.0)
    kv_gib = _req_float(va, "kv_cold_32l_gib", vwhere, lo=0.1)
    _check_close(f"{vwhere}.kv_cold_32l_mib", kv_mib, exp_kv_mib)
    _check_close(f"{vwhere}.kv_cold_32l_gib", kv_gib, exp_kv_bytes / float(1 << 30))
    w4_mib = _req_float(va, "w4_32l_linear_plus_norm_mib", vwhere, lo=1.0)
    hot_mib = _req_float(va, "hot_4k_fp16_32l_mib", vwhere, lo=1.0)
    tot_res = _req_float(va, "total_resident_tensors_mib", vwhere, lo=1.0)
    _check_close(
        f"{vwhere}.total_resident_tensors_mib",
        tot_res,
        exp_kv_mib + w4_mib + hot_mib,
        abs_tol=0.05,
    )
    _req_float(va, "in_place_gpu_fill_ms", vwhere, lo=0.0)
    excl_comb, excl_proj = _validate_excluded_embeddings(
        _req_dict(va, "excluded_fp16_embeddings_disclosure", vwhere),
        float(post_tel["nvml_vram_used_mib"]),
        f"{vwhere}.excluded_fp16_embeddings_disclosure",
        holds,
        "E52",
        require_2004_text=True,
    )

    dec = _req_dict(blk, "decode", where)
    _req_exact_keys(dec, frozenset({"M1", "M16_shared_prefix"}), f"{where}.decode")
    dec_out: dict[str, dict[str, Any]] = {}
    for mkey, exp_m, exp_sp in (("M1", 1, False), ("M16_shared_prefix", 16, True)):
        dm = _req_dict(dec, mkey, f"{where}.decode")
        dwhere = f"{where}.decode.{mkey}"
        _req_exact_keys(dm, _E52_DECODE_BLOCK_MODE_FIELDS, dwhere)
        if (
            _req_str(dm, "mode_label", dwhere) != "live_32l_synthetic_residency"
            or _req_int(dm, "M", dwhere, lo=1) != exp_m
            or _req_bool(dm, "shared_prefix", dwhere) != exp_sp
            or _req_int(dm, "seq_len", dwhere, lo=1) != expected_seq_len
        ):
            _fail("CONTRADICTORY_DECODE", f"{dwhere}: mode/geometry mismatch")
        _req_int(dm, "mma_splits", dwhere, lo=1)
        n_it = _req_int(dm, "n", dwhere, lo=1)
        iters = _req_float_list(dm, "iter_ms", dwhere, lo=1e-6)
        if len(iters) != n_it:
            _fail("CONTRADICTORY_TIMING", f"{dwhere}: len(iter_ms) != n")
        exp_med = statistics.median(iters)
        exp_p95 = _exact_p95_from_iters(iters)
        med = _req_float(dm, "median_ms", dwhere, lo=1e-6)
        _check_close(f"{dwhere}.median_ms", med, exp_med, abs_tol=1e-9)
        _check_close(
            f"{dwhere}.mean_ms",
            _req_float(dm, "mean_ms", dwhere, lo=1e-6),
            statistics.fmean(iters),
            abs_tol=1e-9,
        )
        _check_close(
            f"{dwhere}.min_ms",
            _req_float(dm, "min_ms", dwhere, lo=1e-6),
            min(iters),
            abs_tol=1e-9,
        )
        # Exact recomputation of p95_ms from raw iter_ms (0.00e+00 residual)
        _check_close(
            f"{dwhere}.p95_ms",
            _req_float(dm, "p95_ms", dwhere, lo=1e-6),
            exp_p95,
            abs_tol=1e-9,
        )
        _check_close(
            f"{dwhere}.max_ms",
            _req_float(dm, "max_ms", dwhere, lo=1e-6),
            max(iters),
            abs_tol=1e-9,
        )
        wall_ms = _req_float(dm, "wall_ms_32l_live", dwhere, lo=1e-6)
        tok_s = _req_float(dm, "live_32l_tok_s", dwhere, lo=1e-6)
        exp_dram = exp_kv_bytes / (exp_med * 1e6)
        _check_close(f"{dwhere}.live_32l_tok_s", tok_s, exp_m * 1000.0 / exp_med)
        _check_close(
            f"{dwhere}.live_32l_wall_tok_s",
            _req_float(dm, "live_32l_wall_tok_s", dwhere, lo=1e-6),
            exp_m * 1000.0 / wall_ms,
        )
        _check_close(
            f"{dwhere}.bytes_read_32l_gb",
            _req_float(dm, "bytes_read_32l_gb", dwhere, lo=0.1),
            exp_kv_bytes / 1e9,
            abs_tol=1e-3,
        )
        _check_close(
            f"{dwhere}.achieved_dram_gb_s",
            _req_float(dm, "achieved_dram_gb_s", dwhere, lo=0.0),
            exp_dram,
            abs_tol=1e-4,
        )
        _check_close(
            f"{dwhere}.pct_t4_320gbs_peak",
            _req_float(dm, "pct_t4_320gbs_peak", dwhere, lo=0.0, hi=100.0),
            100.0 * exp_dram / T4_PEAK_GB_S,
            abs_tol=1e-5,
        )
        if (
            _HEX16_RE.fullmatch(_req_str(dm, "last_layer_out_sha256_prefix", dwhere))
            is None
        ):
            _fail("BAD_DIGEST", f"{dwhere}.last_layer_out_sha256_prefix invalid")
        peak_tel = _validate_telemetry_snapshot(
            _req_dict(dm, "telemetry_peak", dwhere),
            f"{dwhere}.telemetry_peak",
            holds,
            "E52",
            expect_native=True,
        )
        dec_out[mkey] = {
            "iters": iters,
            "median_ms": exp_med,
            "tok_s": tok_s,
            "peak_nvml_used_mib": peak_tel["nvml_vram_used_mib"],
            "peak_temp_c": peak_tel["temp_c"],
            "peak_sm_clock_mhz": peak_tel["sm_clock_mhz"],
        }

    return {
        "config_name": cfg,
        "abba_tag": abba_tag,
        "residency_label": res_label,
        "fits": fits,
        "zero_swap": zero_swap,
        "layers_layout": dict(lay),
        "kv_mib": kv_mib,
        "kv_gib": kv_gib,
        "tot_res_mib": tot_res,
        "post_nvml_used_mib": post_tel["nvml_vram_used_mib"],
        "post_nvml_free_mib": post_tel["nvml_vram_free_mib"],
        "excl_comb_mib": excl_comb,
        "excl_proj_mib": excl_proj,
        "decode": dec_out,
    }


def _validate_e52_suite3(
    s3: Mapping[str, Any], hw_end: Mapping[str, Any], holds: list[str]
) -> dict[str, Any]:
    where = "$e52.suite3_live_32l_residency_and_latency"
    _req_exact_keys(s3, _E52_SUITE3_FIELDS, where)
    tel_start = _validate_telemetry_snapshot(
        _req_dict(s3, "telemetry_start", where),
        f"{where}.telemetry_start",
        holds,
        "E52",
        expect_native=True,
    )
    tel_end = _validate_telemetry_snapshot(
        _req_dict(s3, "telemetry_end", where),
        f"{where}.telemetry_end",
        holds,
        "E52",
        expect_native=True,
    )
    if (
        float(tel_end["torch_allocated_mib"]) > 64.0
        or float(hw_end["torch_allocated_mib"]) > 64.0
        or float(hw_end["nvml_vram_used_mib"]) - float(tel_start["nvml_vram_used_mib"])
        > 100.0
    ):
        holds.append("E52_SUITE3_VRAM_LEAK")

    p3a = _req_dict(s3, "part3a_512k_exact_68b_abccba", where)
    a_where = f"{where}.part3a_512k_exact_68b_abccba"
    _req_exact_keys(p3a, _E52_PART3A_FIELDS, a_where)
    if _req_int(p3a, "seq_len", a_where, lo=1) != SEQ_LEN_512K:
        _fail("CONTRADICTORY_SEQ_LEN", f"{a_where}.seq_len mismatch")
    if _req_list(p3a, "abba_schedule", a_where) != ["A1", "B1", "C1", "C2", "B2", "A2"]:
        _fail("BAD_ABCCBA_SCHEDULE", f"{a_where}.abba_schedule mismatch")

    raw_blocks = _req_list(p3a, "raw_blocks", a_where)
    if len(raw_blocks) != 6:
        _fail("BAD_ABCCBA_BLOCKS", f"{a_where}.raw_blocks len != 6")
    expected_order = (
        ("A1", "uniform_k2v2"),
        ("B1", "hetero_25_50_25"),
        ("C1", "hetero_50_50"),
        ("C2", "hetero_50_50"),
        ("B2", "hetero_25_50_25"),
        ("A2", "uniform_k2v2"),
    )
    parsed_blocks: dict[str, list[dict[str, Any]]] = {
        cfg: [] for cfg in _E52_PART3A_CONFIGS
    }
    p3a_fit_ok = True
    for idx, (rb, (exp_tag, exp_cfg)) in enumerate(
        zip(raw_blocks, expected_order, strict=True)
    ):
        if not isinstance(rb, Mapping):
            _fail("BAD_TYPE", f"{a_where}.raw_blocks[{idx}]: expected object")
        pb = _validate_e52_residency_block(
            rb,
            f"{a_where}.raw_blocks[{idx}]",
            holds,
            expect_abba_tag=True,
            expected_seq_len=SEQ_LEN_512K,
            expected_avg_b=float(BYTES_PER_KV_K2V2),
        )
        if pb["abba_tag"] != exp_tag or pb["config_name"] != exp_cfg:
            _fail("BAD_ABCCBA_ORDER", f"{a_where}.raw_blocks[{idx}] order mismatch")
        if (
            not pb["fits"]
            or not pb["zero_swap"]
            or pb["residency_label"] != "live_32l_synthetic_residency"
            or float(pb["post_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
        ):
            p3a_fit_ok = False
        parsed_blocks[exp_cfg].append(pb)

    sbc = _req_dict(p3a, "summary_by_config", a_where)
    _req_exact_keys(sbc, _E52_PART3A_CONFIGS, f"{a_where}.summary_by_config")
    p3a_meds: dict[str, dict[str, float]] = {}
    p3a_toks: dict[str, dict[str, float]] = {}
    kv_bytes_512k_68 = (
        LLAMA3_LAYERS * LLAMA3_KV_HEADS * SEQ_LEN_512K * BYTES_PER_KV_K2V2
    )
    for cfg in sorted(_E52_PART3A_CONFIGS):
        sc = _req_dict(sbc, cfg, f"{a_where}.summary_by_config")
        scwhere = f"{a_where}.summary_by_config.{cfg}"
        _req_exact_keys(sc, _E52_PART3A_SUMMARY_FIELDS, scwhere)
        _check_close(
            f"{scwhere}.avg_bytes_per_kv",
            _req_float(sc, "avg_bytes_per_kv", scwhere),
            float(BYTES_PER_KV_K2V2),
        )
        if (
            dict(_req_dict(sc, "layers_layout", scwhere))
            != parsed_blocks[cfg][0]["layers_layout"]
        ):
            _fail("CONTRADICTORY_LAYERS", f"{scwhere}.layers_layout mismatch")
        _check_close(
            f"{scwhere}.kv_cold_32l_mib",
            _req_float(sc, "kv_cold_32l_mib", scwhere),
            parsed_blocks[cfg][0]["kv_mib"],
        )
        _check_close(
            f"{scwhere}.total_resident_tensors_mib",
            _req_float(sc, "total_resident_tensors_mib", scwhere),
            parsed_blocks[cfg][0]["tot_res_mib"],
        )
        nvml_med = _req_float(sc, "nvml_vram_used_mib_median", scwhere, lo=0.0)
        _check_close(
            f"{scwhere}.nvml_vram_used_mib_median",
            nvml_med,
            statistics.median(b["post_nvml_used_mib"] for b in parsed_blocks[cfg]),
            abs_tol=0.05,
        )
        _validate_excluded_embeddings(
            _req_dict(sc, "excluded_fp16_embeddings_disclosure", scwhere),
            nvml_med,
            f"{scwhere}.excluded_fp16_embeddings_disclosure",
            holds,
            "E52",
            require_2004_text=True,
        )
        p3a_meds[cfg] = {}
        p3a_toks[cfg] = {}
        for mkey, exp_m in (("M1", 1), ("M16_shared_prefix", 16)):
            sm = _req_dict(sc, mkey, scwhere)
            smwhere = f"{scwhere}.{mkey}"
            _req_exact_keys(sm, _E52_PART3A_SUMMARY_MODE_FIELDS, smwhere)
            all_iters = [
                x for b in parsed_blocks[cfg] for x in b["decode"][mkey]["iters"]
            ]
            if _req_int(sm, "n", smwhere, lo=1) != len(all_iters):
                _fail("CONTRADICTORY_TIMING", f"{smwhere}.n mismatch")
            exp_med = statistics.median(all_iters)
            exp_p95 = _exact_p95_from_iters(all_iters)
            med = _req_float(sm, "median_ms", smwhere, lo=1e-6)
            _check_close(f"{smwhere}.median_ms", med, exp_med, abs_tol=1e-9)
            _check_close(
                f"{smwhere}.mean_ms",
                _req_float(sm, "mean_ms", smwhere, lo=1e-6),
                statistics.fmean(all_iters),
                abs_tol=1e-9,
            )
            _check_close(
                f"{smwhere}.min_ms",
                _req_float(sm, "min_ms", smwhere, lo=1e-6),
                min(all_iters),
                abs_tol=1e-9,
            )
            # Exact recomputation of p95_ms from pooled all_iters (0.00e+00 residual)
            _check_close(
                f"{smwhere}.p95_ms",
                _req_float(sm, "p95_ms", smwhere, lo=1e-6),
                exp_p95,
                abs_tol=1e-9,
            )
            _check_close(
                f"{smwhere}.max_ms",
                _req_float(sm, "max_ms", smwhere, lo=1e-6),
                max(all_iters),
                abs_tol=1e-9,
            )
            tok_s = _req_float(sm, "live_32l_tok_s", smwhere, lo=1e-6)
            _check_close(f"{smwhere}.live_32l_tok_s", tok_s, exp_m * 1000.0 / exp_med)
            _check_close(
                f"{smwhere}.achieved_dram_gb_s",
                _req_float(sm, "achieved_dram_gb_s", smwhere, lo=0.0),
                kv_bytes_512k_68 / (exp_med * 1e6),
                abs_tol=1e-4,
            )
            if _req_int_list(sm, "temp_c_blocks", smwhere, lo=-20, hi=150) != [
                int(b["decode"][mkey]["peak_temp_c"]) for b in parsed_blocks[cfg]
            ]:
                _fail("CONTRADICTORY_TELEMETRY", f"{smwhere}.temp_c_blocks mismatch")
            if _req_int_list(sm, "sm_clock_mhz_blocks", smwhere, lo=1, hi=5000) != [
                int(b["decode"][mkey]["peak_sm_clock_mhz"]) for b in parsed_blocks[cfg]
            ]:
                _fail(
                    "CONTRADICTORY_TELEMETRY", f"{smwhere}.sm_clock_mhz_blocks mismatch"
                )
            p3a_meds[cfg][mkey] = exp_med
            p3a_toks[cfg][mkey] = tok_s

    pcomp = _req_dict(p3a, "paired_comparisons_vs_uniform_k2v2", a_where)
    _req_exact_keys(
        pcomp,
        frozenset({"hetero_25_50_25_vs_uniform_k2v2", "hetero_50_50_vs_uniform_k2v2"}),
        f"{a_where}.paired_comparisons_vs_uniform_k2v2",
    )
    u_m1, u_m16 = (
        p3a_meds["uniform_k2v2"]["M1"],
        p3a_meds["uniform_k2v2"]["M16_shared_prefix"],
    )
    delta_pcts: dict[str, float] = {}
    latency_falsified_ok = p3a_fit_ok
    for hcfg, pkey in (
        ("hetero_25_50_25", "hetero_25_50_25_vs_uniform_k2v2"),
        ("hetero_50_50", "hetero_50_50_vs_uniform_k2v2"),
    ):
        pc = _req_dict(pcomp, pkey, f"{a_where}.paired_comparisons_vs_uniform_k2v2")
        pcw = f"{a_where}.paired.{pkey}"
        _req_exact_keys(pc, _E52_PART3A_PAIRED_FIELDS, pcw)
        h_m1, h_m16 = p3a_meds[hcfg]["M1"], p3a_meds[hcfg]["M16_shared_prefix"]
        m1_sr = _req_float(pc, "M1_speedup_ratio", pcw, lo=0.0)
        m1_dm = _req_float(pc, "M1_delta_ms", pcw)
        m1_dp = _req_float(pc, "M1_delta_pct", pcw)
        m16_sr = _req_float(pc, "M16_shared_prefix_speedup_ratio", pcw, lo=0.0)
        m16_dm = _req_float(pc, "M16_shared_prefix_delta_ms", pcw)
        m16_dp = _req_float(pc, "M16_shared_prefix_delta_pct", pcw)
        _check_close(f"{pcw}.M1_speedup_ratio", m1_sr, u_m1 / h_m1, abs_tol=1e-9)
        _check_close(f"{pcw}.M1_delta_ms", m1_dm, h_m1 - u_m1)
        _check_close(f"{pcw}.M1_delta_pct", m1_dp, 100.0 * (h_m1 - u_m1) / u_m1)
        _check_close(f"{pcw}.M16_speedup_ratio", m16_sr, u_m16 / h_m16, abs_tol=1e-9)
        _check_close(f"{pcw}.M16_delta_ms", m16_dm, h_m16 - u_m16)
        _check_close(f"{pcw}.M16_delta_pct", m16_dp, 100.0 * (h_m16 - u_m16) / u_m16)
        delta_pcts[f"{hcfg}_M1"] = m1_dp
        delta_pcts[f"{hcfg}_M16sp"] = m16_dp
        if m1_dp <= 0.0 or m16_dp <= 0.0 or m1_sr >= 1.0 or m16_sr >= 1.0:
            latency_falsified_ok = False
    if not latency_falsified_ok:
        holds.append("E52_SUITE3A_512K_LATENCY_FALSIFICATION_MISMATCH")

    p3b = _req_dict(s3, "part3b_uniform_k1v2_52b_high_context", where)
    b_where = f"{where}.part3b_uniform_k1v2_52b_high_context"
    _req_exact_keys(p3b, _E52_PART3B_FIELDS, b_where)
    att_768 = _req_bool(p3b, "attempted_768k", b_where)
    fits_768 = _req_bool(p3b, "fits_768k_live_t4", b_where)
    oom_err = p3b.get("oom_768k_error")
    if oom_err is not None and not isinstance(oom_err, str):
        _fail("BAD_TYPE", f"{b_where}.oom_768k_error: expected null or str")
    ach_seq = _req_int(p3b, "achieved_seq_len", b_where, lo=1)
    ach_lbl = _req_str(p3b, "achieved_label", b_where)
    res3b = _validate_e52_residency_block(
        _req_dict(p3b, "result", b_where),
        f"{b_where}.result",
        holds,
        expect_abba_tag=False,
        expected_seq_len=ach_seq,
        expected_avg_b=float(BYTES_PER_KV_K1V2),
    )
    p3b_peak_nvml = max(
        float(res3b["decode"]["M1"]["peak_nvml_used_mib"]),
        float(res3b["decode"]["M16_shared_prefix"]["peak_nvml_used_mib"]),
    )
    if (
        not att_768
        or not fits_768
        or oom_err is not None
        or ach_seq != SEQ_LEN_768K
        or ach_lbl != "768K"
        or not res3b["fits"]
        or not res3b["zero_swap"]
        or res3b["residency_label"] != "live_32l_synthetic_residency"
        or float(res3b["post_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
        or p3b_peak_nvml >= T4_MEMORY_TOTAL_MIB
        or float(res3b["post_nvml_free_mib"]) <= 0.0
    ):
        holds.append("E52_SUITE3B_768K_K1V2_RESIDENCY_FAILED")

    return {
        "suite3a_uniform_k2v2_m1_tok_s": p3a_toks["uniform_k2v2"]["M1"],
        "suite3a_hetero_25_50_25_m1_tok_s": p3a_toks["hetero_25_50_25"]["M1"],
        "suite3a_hetero_50_50_m1_tok_s": p3a_toks["hetero_50_50"]["M1"],
        "suite3a_uniform_k2v2_m16sp_tok_s": p3a_toks["uniform_k2v2"][
            "M16_shared_prefix"
        ],
        "suite3a_hetero_25_50_25_m16sp_tok_s": p3a_toks["hetero_25_50_25"][
            "M16_shared_prefix"
        ],
        "suite3a_hetero_50_50_m16sp_tok_s": p3a_toks["hetero_50_50"][
            "M16_shared_prefix"
        ],
        "suite3a_hetero_25_50_25_m1_delta_pct": delta_pcts["hetero_25_50_25_M1"],
        "suite3a_hetero_25_50_25_m16sp_delta_pct": delta_pcts["hetero_25_50_25_M16sp"],
        "suite3a_hetero_50_50_m1_delta_pct": delta_pcts["hetero_50_50_M1"],
        "suite3a_hetero_50_50_m16sp_delta_pct": delta_pcts["hetero_50_50_M16sp"],
        "suite3b_residency_label": res3b["residency_label"],
        "suite3b_achieved_label": ach_lbl,
        "suite3b_fits_768k_live_t4": fits_768,
        "suite3b_avg_bytes_per_kv": float(BYTES_PER_KV_K1V2),
        "suite3b_kv_cold_32l_gib": res3b["kv_gib"],
        "suite3b_post_alloc_nvml_used_mib": res3b["post_nvml_used_mib"],
        "suite3b_post_alloc_nvml_free_mib": res3b["post_nvml_free_mib"],
        "suite3b_peak_nvml_used_mib": p3b_peak_nvml,
        "suite3b_m1_live_tok_s": res3b["decode"]["M1"]["tok_s"],
        "suite3b_m16sp_live_tok_s": res3b["decode"]["M16_shared_prefix"]["tok_s"],
        "suite3b_excluded_fp16_embeddings_mib": res3b["excl_comb_mib"],
        "suite3b_projected_with_fp16_embeddings_mib": res3b["excl_proj_mib"],
    }


def _validate_e52_verdict_summary(
    vs: Mapping[str, Any],
    build_m: Mapping[str, Any],
    s1_m: Mapping[str, Any],
    s2_for_verdict: Mapping[str, Any],
    s3_m: Mapping[str, Any],
) -> None:
    where = "$e52.verdict_summary"
    _req_exact_keys(vs, _E52_VERDICT_SUMMARY_FIELDS, where)
    exp_ptx = f"{build_m['ptxas_zero_spill_kernels']}/{build_m['ptxas_total_kernels']}"
    exp_rt = f"{build_m['runtime_zero_local_mem_kernels']}/{build_m['runtime_total_kernels']}"
    if (
        _req_bool(vs, "ptxas_zero_spill_ok", where)
        != bool(build_m["ptxas_all_zero_spill"])
        or _req_str(vs, "ptxas_zero_spill_ratio", where) != exp_ptx
        or _req_bool(vs, "runtime_zero_local_mem_ok", where)
        != bool(build_m["runtime_all_zero_local_mem"])
        or _req_str(vs, "runtime_zero_local_mem_ratio", where) != exp_rt
        or _req_bool(vs, "all_4_formats_cos_ge_0p999998", where)
        != bool(s1_m["suite1_all_4_formats_cos_ge_0p999998"])
        or _req_str(vs, "suite3b_k1v2_52b_achieved_label", where)
        != str(s3_m["suite3b_achieved_label"])
        or _req_bool(vs, "suite3b_k1v2_52b_fits_768k_live_t4", where)
        != bool(s3_m["suite3b_fits_768k_live_t4"])
    ):
        _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{where}: flag/ratio mismatch")
    for vfield, mkey in (
        ("suite3a_512k_68b_uniform_k2v2_m1_tok_s", "suite3a_uniform_k2v2_m1_tok_s"),
        (
            "suite3a_512k_68b_hetero_25_50_25_m1_tok_s",
            "suite3a_hetero_25_50_25_m1_tok_s",
        ),
        ("suite3a_512k_68b_hetero_50_50_m1_tok_s", "suite3a_hetero_50_50_m1_tok_s"),
        (
            "suite3a_512k_68b_uniform_k2v2_m16sp_tok_s",
            "suite3a_uniform_k2v2_m16sp_tok_s",
        ),
        (
            "suite3a_512k_68b_hetero_25_50_25_m16sp_tok_s",
            "suite3a_hetero_25_50_25_m16sp_tok_s",
        ),
        (
            "suite3a_512k_68b_hetero_50_50_m16sp_tok_s",
            "suite3a_hetero_50_50_m16sp_tok_s",
        ),
        ("suite3b_k1v2_52b_nvml_used_mib", "suite3b_post_alloc_nvml_used_mib"),
        ("suite3b_k1v2_52b_m1_tok_s", "suite3b_m1_live_tok_s"),
        ("suite3b_k1v2_52b_m16sp_tok_s", "suite3b_m16sp_live_tok_s"),
    ):
        _check_close(
            f"{where}.{vfield}",
            _req_float(vs, vfield, where, lo=0.0),
            float(s3_m[mkey]),
        )

    vmodels = _req_dict(vs, "models", where)
    _req_exact_keys(vmodels, frozenset(EXPECTED_MODELS.keys()), f"{where}.models")
    for mkey in _MODEL_KEYS:
        vm = _req_dict(vmodels, mkey, f"{where}.models")
        vmwhere = f"{where}.models.{mkey}"
        _req_exact_keys(vm, _E52_VERDICT_MODEL_FIELDS, vmwhere)
        ref = s2_for_verdict[mkey]
        pba = _req_dict(vm, "ppl_by_arm", vmwhere)
        _req_exact_keys(pba, _E52_PPL_METHODS, f"{vmwhere}.ppl_by_arm")
        for arm in _E52_PPL_METHODS:
            _check_close(
                f"{vmwhere}.ppl_by_arm.{arm}",
                _req_float(pba, arm, f"{vmwhere}.ppl_by_arm", lo=1.0),
                round(float(ref["ppl_map"][arm]), 4),
            )
        nba = _req_dict(vm, "niah_by_arm", vmwhere)
        _req_exact_keys(nba, _E52_NIAH_METHODS, f"{vmwhere}.niah_by_arm")
        for arm in _E52_NIAH_METHODS:
            exp_s = f"{ref['niah_hits'][arm]}/{ref['niah_total']}"
            if _req_str(nba, arm, f"{vmwhere}.niah_by_arm") != exp_s:
                _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{vmwhere}.niah.{arm} mismatch")
        _check_close(
            f"{vmwhere}.v2_share_ppl",
            _req_float(vm, "v2_share_of_k1v1_to_k2v2_ppl_gap_pct", vmwhere),
            round(float(ref["dissection"]["ppl_v2_share_pct"]), 2),
            abs_tol=1e-4,
        )
        _check_close(
            f"{vmwhere}.v2_share_nll",
            _req_float(vm, "v2_share_of_k1v1_to_k2v2_nll_gap_pct", vmwhere),
            round(float(ref["dissection"]["nll_v2_share_pct"]), 2),
            abs_tol=1e-4,
        )
        for vfield, cname in (
            ("ppl_hetero_25_50_25_top_vs_k2v2", "hetero_25_50_25_top_vs_uniform_k2v2"),
            ("ppl_hetero_50_50_top_vs_k2v2", "hetero_50_50_top_vs_uniform_k2v2"),
        ):
            sub = _req_dict(vm, vfield, vmwhere)
            swhere = f"{vmwhere}.{vfield}"
            _req_exact_keys(sub, _E52_VERDICT_PPL_K2V2_SUB, swhere)
            cr = ref["ppl_contrasts"][cname]
            _check_close(
                f"{swhere}.dPPL",
                _req_float(sub, "dPPL", swhere),
                round(float(cr["dPPL"]), 4),
                abs_tol=1e-5,
            )
            _check_close(
                f"{swhere}.dNLL",
                _req_float(sub, "dNLL", swhere),
                round(float(cr["dNLL"]), 5),
                abs_tol=1e-6,
            )
            if (
                _req_str(sub, "wins", swhere) != f"{cr['wins_a']}/{cr['num_windows']}"
                or _req_str(sub, "verdict", swhere) != cr["verdict"]
            ):
                _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{swhere}: wins/verdict")
            _check_close(
                f"{swhere}.p_wilc",
                _req_float(sub, "p_wilc", swhere, lo=0.0, hi=1.0),
                float(cr["p_wilc"]),
                abs_tol=1e-12,
            )
        for vfield, cname in (
            (
                "ppl_hetero_25_50_25_top_vs_bot",
                "hetero_25_50_25_top_vs_hetero_25_50_25_bot",
            ),
            ("ppl_hetero_50_50_top_vs_bot", "hetero_50_50_top_vs_hetero_50_50_bot"),
        ):
            sub = _req_dict(vm, vfield, vmwhere)
            swhere = f"{vmwhere}.{vfield}"
            _req_exact_keys(sub, _E52_VERDICT_PPL_BOT_SUB, swhere)
            cr = ref["ppl_contrasts"][cname]
            _check_close(
                f"{swhere}.dPPL",
                _req_float(sub, "dPPL", swhere),
                round(float(cr["dPPL"]), 4),
                abs_tol=1e-5,
            )
            if _req_str(sub, "wins", swhere) != f"{cr['wins_a']}/{cr['num_windows']}":
                _fail("CONTRADICTORY_VERDICT_SUMMARY", f"{swhere}: wins mismatch")
            _check_close(
                f"{swhere}.p_wilc",
                _req_float(sub, "p_wilc", swhere, lo=0.0, hi=1.0),
                float(cr["p_wilc"]),
                abs_tol=1e-12,
            )
        for vfield, pname in (
            (
                "niah_mcnemar_p_top25_50_25_vs_k2v2",
                "hetero_25_50_25_top_vs_uniform_k2v2",
            ),
            (
                "niah_mcnemar_p_top25_50_25_vs_bot",
                "hetero_25_50_25_top_vs_hetero_25_50_25_bot",
            ),
            ("niah_mcnemar_p_top50_50_vs_k2v2", "hetero_50_50_top_vs_uniform_k2v2"),
            (
                "niah_mcnemar_p_top50_50_vs_bot",
                "hetero_50_50_top_vs_hetero_50_50_bot",
            ),
            ("niah_mcnemar_p_k1v2_vs_k1v1", "uniform_k1v2_vs_uniform_k1v1"),
        ):
            _check_close(
                f"{vmwhere}.{vfield}",
                _req_float(vm, vfield, vmwhere, lo=0.0, hi=1.0),
                float(ref["niah_mcnemar"][pname]["p"]),
                abs_tol=1e-12,
            )


# ---------------------------------------------------------------- cross-receipt & caveats
def _check_cross_receipt_consistency(
    e51_ds: Mapping[str, Any],
    e52_ds: Mapping[str, Any],
    e51_xref: Mapping[str, Any],
    e52_xref: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed if E51 and E52 disagree on shared dataset, sigma_perp, or PPL baselines."""
    if dict(e51_ds) != dict(e52_ds):
        _fail("CROSS_RECEIPT_MISMATCH", "E51 and E52 dataset metadata disagree")
    max_sp_diff = 0.0
    max_ppl_diff = 0.0
    max_pw_nll_diff = 0.0
    for mkey in _MODEL_KEYS:
        r51 = e51_xref[mkey]
        r52 = e52_xref[mkey]
        if r51["meta"] != r52["meta"]:
            _fail(
                "CROSS_RECEIPT_MISMATCH", f"{mkey}: model_meta differs across E51/E52"
            )
        if (
            r51["ranked_layers_desc"] != r52["ranked_layers_desc"]
            or r51["top25"] != r52["top25"]
            or r51["bot25"] != r52["bot25"]
            or r51["top50"] != r52["top50"]
        ):
            _fail(
                "CROSS_RECEIPT_MISMATCH",
                f"{mkey}: sigma_perp rankings or layer partitions differ across E51/E52",
            )
        for idx, (v1, v2) in enumerate(
            zip(r51["sigma_perp_by_layer"], r52["sigma_perp_by_layer"], strict=True)
        ):
            diff = abs(float(v1) - float(v2))
            max_sp_diff = max(max_sp_diff, diff)
            if diff > 1e-9:
                _fail(
                    "CROSS_RECEIPT_MISMATCH",
                    f"{mkey}.layer[{idx}]: sigma_perp differs {v1!r} vs {v2!r}",
                )
        for arm in ("fp16_ref", "uniform_k2v2", "k1v1_cn_g90"):
            a1 = r51["shared_ppl"][arm]
            a2 = r52["shared_ppl"][arm]
            ppl_diff = abs(float(a1["ppl"]) - float(a2["ppl"]))
            nll_diff = abs(float(a1["nll"]) - float(a2["nll"]))
            kl_diff = abs(float(a1["kl"]) - float(a2["kl"]))
            top1_diff = abs(float(a1["top1"]) - float(a2["top1"]))
            max_ppl_diff = max(max_ppl_diff, ppl_diff)
            if ppl_diff > 1e-7 or nll_diff > 1e-9 or kl_diff > 1e-9 or top1_diff > 1e-6:
                _fail(
                    "CROSS_RECEIPT_MISMATCH",
                    f"{mkey}.{arm}: shared PPL baseline differs across E51/E52",
                )
            for w_idx, (w1, w2) in enumerate(zip(a1["pwn"], a2["pwn"], strict=True)):
                wd = abs(float(w1) - float(w2))
                max_pw_nll_diff = max(max_pw_nll_diff, wd)
                if wd > 1e-9:
                    _fail(
                        "CROSS_RECEIPT_MISMATCH",
                        f"{mkey}.{arm}.window[{w_idx}]: per_window_nll differs across E51/E52",
                    )
    return {
        "shared_dataset_exact_match": True,
        "shared_sigma_perp_rankings_exact_match": True,
        "max_sigma_perp_abs_diff": max_sp_diff,
        "max_shared_ppl_abs_diff": max_ppl_diff,
        "max_shared_per_window_nll_abs_diff": max_pw_nll_diff,
    }


def _build_single_caveats(
    exp_key: str, verdict: str, report: Mapping[str, Any], holds: list[str]
) -> list[str]:
    m = report["metrics"]
    if exp_key == "e51":
        if verdict == "PASS":
            opening = (
                f"PASS certifies offline E51 receipt integrity, Tesla T4 70.0 W cap, "
                f"{m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} zero-spill "
                f"PTXAS + {m['runtime_zero_local_mem_kernels']}/{m['runtime_total_kernels']} "
                f"zero-local runtime kernels, {m['suite1_exactness_pass_cells']}/"
                f"{m['suite1_exactness_total_cells']} exactness cells, CONFIRMED 4K "
                f"NIAH ({m['suite2_niah_combined_top25']}/48 top25 vs "
                f"{m['suite2_niah_combined_bottom25']}/48 bottom25, "
                f"p={m['suite2_niah_combined_top25_vs_bottom25_p']:.6f}), FALSIFIED "
                "WikiText-2 PPL parity vs 68 B/kv uniform_k2v2 (0/8 on both models), "
                f"and live 32L 768K residency ({m['suite3_post_alloc_nvml_used_mib']:.2f} "
                "/ 15,360.0 MiB NVML). Grants 0.0 W fleet watt credit."
            )
        else:
            opening = (
                f"HOLD: E51 validation failed -- {len(holds)} gate(s) not met "
                f"({', '.join(holds)}). Grants 0.0 W fleet watt credit."
            )
        prec = (
            f"Precision disclosure: hetero_top37p5_k3v2 exact average bytes/kv is "
            f"{m['suite2_qwen25_1p5b_top37p5_avg_bytes_per_kv']:.2f} B/kv (28L) and "
            f"{m['suite2_qwen25_3b_top37p5_avg_bytes_per_kv']:.2f} B/kv (36L) vs "
            "nominal ~54B field label. Excluded untied FP16 embeddings: "
            f"{m['suite3_excluded_fp16_embeddings_mib']:.1f} MiB (projected "
            f"{m['suite3_projected_with_fp16_embeddings_mib']:.1f} MiB > 15,360.0 MiB)."
        )
    else:
        if verdict == "PASS":
            opening = (
                f"PASS certifies offline E52 receipt integrity, Tesla T4 70.0 W cap, "
                f"{m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} zero-spill "
                f"PTXAS + {m['runtime_zero_local_mem_kernels']}/{m['runtime_total_kernels']} "
                f"zero-local runtime kernels, CONFIRMED V1->V2 dissection "
                f"({m['suite2_pooled_v2_nll_share_pct']:.2f}% NLL / "
                f"{m['suite2_pooled_v2_niah_share_pct']:.2f}% NIAH) & 48/48 NIAH on "
                "all 3 sigma_perp-guided hetero arms, FALSIFIED exact-68 B/kv hetero "
                f"PPL ({m['suite2_ppl_pooled_25_50_25_vs_k2v2_wins_a']}/16 & "
                f"{m['suite2_ppl_pooled_50_50_vs_k2v2_wins_a']}/16 vs uniform_k2v2) "
                "and 512K ABCCBA latency parity, and CONFIRMED live 32L 768K 52 B/kv "
                f"residency ({m['suite3b_post_alloc_nvml_used_mib']:.2f} / 15,360.0 MiB "
                "NVML). Grants 0.0 W fleet watt credit."
            )
        else:
            opening = (
                f"HOLD: E52 validation failed -- {len(holds)} gate(s) not met "
                f"({', '.join(holds)}). Grants 0.0 W fleet watt credit."
            )
        prec = (
            "Precision disclosure: on Qwen2.5-3B (N=8), hetero_25_50_25_top vs "
            f"uniform_k2v2 has exact Wilcoxon p={m['suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_wilc']:.5f} "
            f"vs paired bootstrap p={m['suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_boot']:.3f} "
            "(verdict defined by bootstrap CI95); pooled N=16 Wilcoxon "
            f"p={m['suite2_ppl_pooled_25_50_25_vs_k2v2_p_wilc']:.5f}. Excluded untied "
            f"FP16 embeddings: {m['suite3b_excluded_fp16_embeddings_mib']:.1f} MiB "
            f"(projected {m['suite3b_projected_with_fp16_embeddings_mib']:.1f} MiB > 15,360.0 MiB)."
        )
    seal_note = (
        f"script_sha256_source={report['script_sha256_source']!r}; internal "
        "receipt_sha256 self-seal proves canonical JSON consistency, not hardware attestation."
    )
    return [opening, prec, seal_note]


def _build_paired_caveats(
    verdict: str, report: Mapping[str, Any], holds: list[str]
) -> list[str]:
    hold_set = set(holds)
    e51_h = sorted(hold_set & E51_ALL_HOLD_CODES)
    e52_h = sorted(hold_set & E52_ALL_HOLD_CODES)
    m51 = report["e51"]["metrics"]
    m52 = report["e52"]["metrics"]

    if verdict == "PASS":
        opening = (
            "PASS certifies offline Bundle 20 (SILICON E51 + E52) receipt integrity, "
            "Tesla T4 70.0 W cap, zero-spill sm_75 builds (E51 "
            f"{m51['ptxas_zero_spill_kernels']}/{m51['ptxas_total_kernels']} PTXAS/runtime; "
            f"E52 {m52['ptxas_zero_spill_kernels']}/{m52['ptxas_total_kernels']} PTXAS/runtime), "
            "exact cross-receipt consistency on shared Qwen2.5-1.5B/3B sigma_perp rankings "
            "and 4K WikiText-2 baselines, and honest split verdicts across both studies. "
            "It is not a production deployment approval and grants 0.0 W fleet watt credit."
        )
    else:
        opening = (
            f"HOLD: Bundle 20 validation failed -- {len(holds)} gate(s) not met "
            f"({', '.join(holds)}). Not a production deployment approval; grants "
            "0.0 W fleet watt credit."
        )

    e51_c = (
        f"E51 NOT certified (HOLD: {', '.join(e51_h)})."
        if e51_h
        else (
            f"E51 (48 B/kv top25): CONFIRMED 4K NIAH {m51['suite2_niah_combined_top25']}/48 "
            f"vs byte-iso bottom25 {m51['suite2_niah_combined_bottom25']}/48 "
            f"(p={m51['suite2_niah_combined_top25_vs_bottom25_p']:.6f}); FALSIFIED PPL "
            "parity vs uniform_k2v2 (0/8 wins on both models); live 32L 768K "
            f"{m51['suite3_post_alloc_nvml_used_mib']:.2f} / 15,360.0 MiB NVML "
            f"(excluded {m51['suite3_excluded_fp16_embeddings_mib']:.1f} MiB FP16 emb); "
            f"hetero_top37p5_k3v2 exact {m51['suite2_qwen25_1p5b_top37p5_avg_bytes_per_kv']:.2f} "
            f"(28L) / {m51['suite2_qwen25_3b_top37p5_avg_bytes_per_kv']:.2f} (36L) B/kv "
            "vs nominal ~54B label."
        )
    )
    e52_c = (
        f"E52 NOT certified (HOLD: {', '.join(e52_h)})."
        if e52_h
        else (
            f"E52 (52 B/kv K1V2 & exact 68 B/kv byte-iso): CONFIRMED V1->V2 = "
            f"{m52['suite2_pooled_v2_nll_share_pct']:.2f}% pooled NLL / "
            f"{m52['suite2_pooled_v2_niah_share_pct']:.2f}% pooled NIAH and 48/48 NIAH "
            "on all 3 hetero arms; FALSIFIED exact-68 B/kv hetero PPL "
            f"({m52['suite2_ppl_pooled_25_50_25_vs_k2v2_wins_a']}/16 & "
            f"{m52['suite2_ppl_pooled_50_50_vs_k2v2_wins_a']}/16 vs uniform_k2v2) and "
            "512K ABCCBA latency parity; live 32L 768K 52 B/kv "
            f"{m52['suite3b_post_alloc_nvml_used_mib']:.2f} / 15,360.0 MiB NVML "
            f"(excluded {m52['suite3b_excluded_fp16_embeddings_mib']:.1f} MiB FP16 emb). "
            "Qwen2.5-3B 25/50/25 vs K2V2 exact Wilcoxon "
            f"p={m52['suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_wilc']:.5f} vs bootstrap "
            f"p={m52['suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_boot']:.3f} (verdict from "
            f"bootstrap CI95); pooled N=16 Wilcoxon p={m52['suite2_ppl_pooled_25_50_25_vs_k2v2_p_wilc']:.5f}."
        )
    )
    grid_c = (
        "NIAH protocol difference: E51 uses 4 interior depths [15,40,65,85]% x 6 seeds "
        f"(k1v1_cn_g90={m51['suite2_niah_combined_cn_g90']}/48), whereas E52 uses 6 depths "
        "including extremes [5,23,41,59,77,95]% x 4 seeds "
        f"(uniform_k1v1_cn_g90={m52['suite2_niah_combined_k1v1_cn_g90']}/48). "
        "Corpus scope is 4K Qwen2.5-1.5B/3B (not 768K real-LLM task eval)."
    )
    seal_c = (
        f"E51 script_sha256_source={report['e51']['script_sha256_source']!r}, "
        f"E52 script_sha256_source={report['e52']['script_sha256_source']!r} "
        "(generator scripts unbundled; CUDA_SRC hashes checked against receipts & manifest). "
        "receipt_sha256 self-seals prove canonical JSON consistency, not hardware attestation."
    )
    return [opening, e51_c, e52_c, grid_c, seal_c]


_PAIRED_REPORT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "verdict",
        "mode",
        "live_gpu_activation",
        "fleet_watt_credit_w",
        "speculative_watt_credit_w",
        "manifest_verified",
        "root_sha256sums_verified",
        "holds",
        "cross_receipt_consistency",
        "e51",
        "e52",
        "caveats",
        "report_sha256",
    }
)
_SINGLE_REPORT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "verdict",
        "mode",
        "live_gpu_activation",
        "fleet_watt_credit_w",
        "speculative_watt_credit_w",
        "holds",
        "experiment",
        "timestamp_utc",
        "status",
        "total_wall_s",
        "receipt_file_sha256",
        "receipt_sha256",
        "script_sha256",
        "script_sha256_source",
        "cuda_source_sha256",
        "software",
        "hardware_start",
        "hardware_end",
        "models",
        "dataset",
        "metrics",
        "caveats",
        "report_sha256",
    }
)
_HW_SNAP_REQUIRED_KEYS: frozenset[str] = frozenset(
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
        "power_draw_w",
        "enforced_power_cap_w",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)
_XREF_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "shared_dataset_exact_match",
        "shared_sigma_perp_rankings_exact_match",
        "max_sigma_perp_abs_diff",
        "max_shared_ppl_abs_diff",
        "max_shared_per_window_nll_abs_diff",
    }
)
_E51_REPORT_MODEL_KEYS: frozenset[str] = frozenset(
    {
        "model_id",
        "revision_sha",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    }
)
_E52_REPORT_MODEL_KEYS: frozenset[str] = frozenset(
    {
        "model_id",
        "revision_sha",
        "num_hidden_layers",
        "sigma_perp_max_over_min_ratio",
        "ppl_by_arm",
        "v2_dissection",
        "niah_hits",
        "niah_total",
    }
)
_E52_REPORT_V2_DISSECTION_KEYS: frozenset[str] = frozenset(
    {
        "ppl_v2_share_pct",
        "ppl_k2_share_pct",
        "nll_v2_share_pct",
        "nll_k2_share_pct",
        "kl_v2_share_pct",
        "kl_k2_share_pct",
    }
)
_VALID_PPL_VERDICTS: frozenset[str] = frozenset(
    {"A_BETTER", "B_BETTER", "CI_CROSSES_ZERO"}
)
_E51_METRICS_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "compile_wall_s",
        "nvcc_version",
        "cuda_src_sha256",
        "num_sm",
        "ptxas_total_kernels",
        "ptxas_zero_spill_kernels",
        "ptxas_total_spill_bytes",
        "ptxas_all_zero_spill",
        "runtime_total_kernels",
        "runtime_zero_local_mem_kernels",
        "runtime_total_local_bytes",
        "runtime_all_zero_local_mem",
        "suite1_lop3_max_err",
        "suite1_exactness_pass_cells",
        "suite1_exactness_total_cells",
        "suite1_exactness_min_cosine",
        "suite1_all_4_formats_cos_ge_0p99999",
        "suite1_neg_controls_degraded",
        "suite1_neg_controls_max_cos",
        "suite1_768k_k3v2_m1_ms",
        "suite1_768k_k3v2_m16_ms",
        "suite1_768k_k2v2_m1_ms",
        "suite1_768k_k2v2_m16_ms",
        "suite1_768k_k1v1_cn_m1_ms",
        "suite1_768k_k1v1_cn_m16_ms",
        "suite2_qwen25_1p5b_sigma_perp_ratio",
        "suite2_qwen25_1p5b_top37p5_avg_bytes_per_kv",
        "suite2_qwen25_1p5b_ppl_fp16",
        "suite2_qwen25_1p5b_ppl_uip_raw",
        "suite2_qwen25_1p5b_ppl_cn_g90",
        "suite2_qwen25_1p5b_ppl_bottom25",
        "suite2_qwen25_1p5b_ppl_top25",
        "suite2_qwen25_1p5b_ppl_top50",
        "suite2_qwen25_1p5b_ppl_uniform_k2v2",
        "suite2_qwen25_1p5b_ppl_top25_vs_k2v2_wins",
        "suite2_qwen25_1p5b_ppl_top50_vs_k2v2_wins",
        "suite2_qwen25_1p5b_ppl_top25_vs_k2v2_verdict",
        "suite2_qwen25_1p5b_ppl_top50_vs_k2v2_verdict",
        "suite2_qwen25_1p5b_ppl_top25_vs_bottom25_verdict",
        "suite2_qwen25_1p5b_ppl_w0_min_cos",
        "suite2_qwen25_1p5b_niah_uip_raw",
        "suite2_qwen25_1p5b_niah_cn_g90",
        "suite2_qwen25_1p5b_niah_bottom25",
        "suite2_qwen25_1p5b_niah_top25",
        "suite2_qwen25_1p5b_niah_top50",
        "suite2_qwen25_1p5b_niah_uniform_k2v2",
        "suite2_qwen25_1p5b_niah_top25_vs_bottom25_p",
        "suite2_qwen25_1p5b_niah_trial0_cos",
        "suite2_qwen25_3b_sigma_perp_ratio",
        "suite2_qwen25_3b_top37p5_avg_bytes_per_kv",
        "suite2_qwen25_3b_ppl_fp16",
        "suite2_qwen25_3b_ppl_uip_raw",
        "suite2_qwen25_3b_ppl_cn_g90",
        "suite2_qwen25_3b_ppl_bottom25",
        "suite2_qwen25_3b_ppl_top25",
        "suite2_qwen25_3b_ppl_top50",
        "suite2_qwen25_3b_ppl_uniform_k2v2",
        "suite2_qwen25_3b_ppl_top25_vs_k2v2_wins",
        "suite2_qwen25_3b_ppl_top50_vs_k2v2_wins",
        "suite2_qwen25_3b_ppl_top25_vs_k2v2_verdict",
        "suite2_qwen25_3b_ppl_top50_vs_k2v2_verdict",
        "suite2_qwen25_3b_ppl_top25_vs_bottom25_verdict",
        "suite2_qwen25_3b_ppl_w0_min_cos",
        "suite2_qwen25_3b_niah_uip_raw",
        "suite2_qwen25_3b_niah_cn_g90",
        "suite2_qwen25_3b_niah_bottom25",
        "suite2_qwen25_3b_niah_top25",
        "suite2_qwen25_3b_niah_top50",
        "suite2_qwen25_3b_niah_uniform_k2v2",
        "suite2_qwen25_3b_niah_top25_vs_bottom25_p",
        "suite2_qwen25_3b_niah_trial0_cos",
        "suite2_total_real_layers",
        "suite2_niah_combined_n",
        "suite2_niah_combined_top25",
        "suite2_niah_combined_bottom25",
        "suite2_niah_combined_cn_g90",
        "suite2_niah_combined_uip_raw",
        "suite2_niah_combined_top50",
        "suite2_niah_combined_uniform_k2v2",
        "suite2_niah_combined_top25_vs_bottom25_p",
        "suite2_niah_combined_top25_vs_cn_g90_p",
        "suite2_niah_combined_top25_vs_uip_raw_p",
        "suite2_niah_combined_top25_vs_k2v2_p",
        "suite3_residency_label",
        "suite3_fits_live_16gb_t4",
        "suite3_avg_bytes_per_kv",
        "suite3_kv_cold_768k_32l_gib",
        "suite3_kv_vram_savings_vs_k2v2_pct",
        "suite3_uniform_k2v2_768k_oom",
        "suite3_post_alloc_nvml_used_mib",
        "suite3_post_alloc_nvml_free_mib",
        "suite3_peak_nvml_used_mib",
        "suite3_peak_nvml_free_mib",
        "suite3_post_free_nvml_used_mib",
        "suite3_excluded_fp16_embeddings_mib",
        "suite3_projected_with_fp16_embeddings_mib",
        "suite3_m1_live_ms",
        "suite3_m1_live_tok_s",
        "suite3_m1_projected_tok_s",
        "suite3_m16_live_ms",
        "suite3_m16_live_tok_s",
        "suite3_m16_projected_tok_s",
    }
)
_E51_METRICS_BOOL_KEYS: tuple[str, ...] = (
    "ptxas_all_zero_spill",
    "runtime_all_zero_local_mem",
    "suite1_all_4_formats_cos_ge_0p99999",
    "suite1_neg_controls_degraded",
    "suite3_fits_live_16gb_t4",
    "suite3_uniform_k2v2_768k_oom",
)
_E51_METRICS_VERDICT_KEYS: tuple[str, ...] = (
    "suite2_qwen25_1p5b_ppl_top25_vs_k2v2_verdict",
    "suite2_qwen25_1p5b_ppl_top50_vs_k2v2_verdict",
    "suite2_qwen25_1p5b_ppl_top25_vs_bottom25_verdict",
    "suite2_qwen25_3b_ppl_top25_vs_k2v2_verdict",
    "suite2_qwen25_3b_ppl_top50_vs_k2v2_verdict",
    "suite2_qwen25_3b_ppl_top25_vs_bottom25_verdict",
)
_E51_METRICS_INT_BOUNDS: tuple[tuple[str, int, int], ...] = (
    ("num_sm", 1, 1024),
    ("ptxas_total_kernels", 1, 1024),
    ("ptxas_zero_spill_kernels", 0, 1024),
    ("ptxas_total_spill_bytes", 0, INT64_MAX),
    ("runtime_total_kernels", 1, 1024),
    ("runtime_zero_local_mem_kernels", 0, 1024),
    ("runtime_total_local_bytes", 0, INT64_MAX),
    ("suite1_exactness_pass_cells", 0, 1024),
    ("suite1_exactness_total_cells", 1, 1024),
    ("suite2_qwen25_1p5b_ppl_top25_vs_k2v2_wins", 0, 100),
    ("suite2_qwen25_1p5b_ppl_top50_vs_k2v2_wins", 0, 100),
    ("suite2_qwen25_1p5b_niah_uip_raw", 0, 1000),
    ("suite2_qwen25_1p5b_niah_cn_g90", 0, 1000),
    ("suite2_qwen25_1p5b_niah_bottom25", 0, 1000),
    ("suite2_qwen25_1p5b_niah_top25", 0, 1000),
    ("suite2_qwen25_1p5b_niah_top50", 0, 1000),
    ("suite2_qwen25_1p5b_niah_uniform_k2v2", 0, 1000),
    ("suite2_qwen25_3b_ppl_top25_vs_k2v2_wins", 0, 100),
    ("suite2_qwen25_3b_ppl_top50_vs_k2v2_wins", 0, 100),
    ("suite2_qwen25_3b_niah_uip_raw", 0, 1000),
    ("suite2_qwen25_3b_niah_cn_g90", 0, 1000),
    ("suite2_qwen25_3b_niah_bottom25", 0, 1000),
    ("suite2_qwen25_3b_niah_top25", 0, 1000),
    ("suite2_qwen25_3b_niah_top50", 0, 1000),
    ("suite2_qwen25_3b_niah_uniform_k2v2", 0, 1000),
    ("suite2_total_real_layers", 1, 1024),
    ("suite2_niah_combined_n", 1, 1000),
    ("suite2_niah_combined_top25", 0, 1000),
    ("suite2_niah_combined_bottom25", 0, 1000),
    ("suite2_niah_combined_cn_g90", 0, 1000),
    ("suite2_niah_combined_uip_raw", 0, 1000),
    ("suite2_niah_combined_top50", 0, 1000),
    ("suite2_niah_combined_uniform_k2v2", 0, 1000),
)
_E51_METRICS_FLOAT_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("compile_wall_s", 0.0, 1e6),
    ("suite1_lop3_max_err", 0.0, 1e6),
    ("suite1_exactness_min_cosine", -1.0, 1.0001),
    ("suite1_neg_controls_max_cos", -1.0, 1.0001),
    ("suite1_768k_k3v2_m1_ms", 1e-6, 1e7),
    ("suite1_768k_k3v2_m16_ms", 1e-6, 1e7),
    ("suite1_768k_k2v2_m1_ms", 1e-6, 1e7),
    ("suite1_768k_k2v2_m16_ms", 1e-6, 1e7),
    ("suite1_768k_k1v1_cn_m1_ms", 1e-6, 1e7),
    ("suite1_768k_k1v1_cn_m16_ms", 1e-6, 1e7),
    ("suite2_qwen25_1p5b_sigma_perp_ratio", 0.0, 1e6),
    ("suite2_qwen25_1p5b_top37p5_avg_bytes_per_kv", 1.0, 512.0),
    ("suite2_qwen25_1p5b_ppl_fp16", 1.0, 1e9),
    ("suite2_qwen25_1p5b_ppl_uip_raw", 1.0, 1e9),
    ("suite2_qwen25_1p5b_ppl_cn_g90", 1.0, 1e9),
    ("suite2_qwen25_1p5b_ppl_bottom25", 1.0, 1e9),
    ("suite2_qwen25_1p5b_ppl_top25", 1.0, 1e9),
    ("suite2_qwen25_1p5b_ppl_top50", 1.0, 1e9),
    ("suite2_qwen25_1p5b_ppl_uniform_k2v2", 1.0, 1e9),
    ("suite2_qwen25_1p5b_ppl_w0_min_cos", -1.0, 1.0001),
    ("suite2_qwen25_1p5b_niah_top25_vs_bottom25_p", 0.0, 1.0),
    ("suite2_qwen25_1p5b_niah_trial0_cos", -1.0, 1.0001),
    ("suite2_qwen25_3b_sigma_perp_ratio", 0.0, 1e6),
    ("suite2_qwen25_3b_top37p5_avg_bytes_per_kv", 1.0, 512.0),
    ("suite2_qwen25_3b_ppl_fp16", 1.0, 1e9),
    ("suite2_qwen25_3b_ppl_uip_raw", 1.0, 1e9),
    ("suite2_qwen25_3b_ppl_cn_g90", 1.0, 1e9),
    ("suite2_qwen25_3b_ppl_bottom25", 1.0, 1e9),
    ("suite2_qwen25_3b_ppl_top25", 1.0, 1e9),
    ("suite2_qwen25_3b_ppl_top50", 1.0, 1e9),
    ("suite2_qwen25_3b_ppl_uniform_k2v2", 1.0, 1e9),
    ("suite2_qwen25_3b_ppl_w0_min_cos", -1.0, 1.0001),
    ("suite2_qwen25_3b_niah_top25_vs_bottom25_p", 0.0, 1.0),
    ("suite2_qwen25_3b_niah_trial0_cos", -1.0, 1.0001),
    ("suite2_niah_combined_top25_vs_bottom25_p", 0.0, 1.0),
    ("suite2_niah_combined_top25_vs_cn_g90_p", 0.0, 1.0),
    ("suite2_niah_combined_top25_vs_uip_raw_p", 0.0, 1.0),
    ("suite2_niah_combined_top25_vs_k2v2_p", 0.0, 1.0),
    ("suite3_avg_bytes_per_kv", 1.0, 512.0),
    ("suite3_kv_cold_768k_32l_gib", 0.0, 1e4),
    ("suite3_kv_vram_savings_vs_k2v2_pct", -100.0, 100.0),
    ("suite3_post_alloc_nvml_used_mib", 0.0, 1e6),
    ("suite3_post_alloc_nvml_free_mib", 0.0, 1e6),
    ("suite3_peak_nvml_used_mib", 0.0, 1e6),
    ("suite3_peak_nvml_free_mib", 0.0, 1e6),
    ("suite3_post_free_nvml_used_mib", 0.0, 1e6),
    ("suite3_excluded_fp16_embeddings_mib", 0.0, 1e6),
    ("suite3_projected_with_fp16_embeddings_mib", 0.0, 1e6),
    ("suite3_m1_live_ms", 1e-6, 1e7),
    ("suite3_m1_live_tok_s", 1e-6, 1e7),
    ("suite3_m1_projected_tok_s", 1e-6, 1e7),
    ("suite3_m16_live_ms", 1e-6, 1e7),
    ("suite3_m16_live_tok_s", 1e-6, 1e7),
    ("suite3_m16_projected_tok_s", 1e-6, 1e7),
)
_E52_METRICS_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "compile_wall_s",
        "nvcc_version",
        "cuda_src_sha256",
        "num_sm",
        "ptxas_total_kernels",
        "ptxas_zero_spill_kernels",
        "ptxas_total_spill_bytes",
        "ptxas_all_zero_spill",
        "runtime_total_kernels",
        "runtime_zero_local_mem_kernels",
        "runtime_total_local_bytes",
        "runtime_all_zero_local_mem",
        "suite1_lop3_max_err",
        "suite1_k1v2_deq_k_cos",
        "suite1_k1v2_deq_v_cos",
        "suite1_exactness_pass_cells",
        "suite1_exactness_total_cells",
        "suite1_exactness_min_cosine",
        "suite1_all_4_formats_cos_ge_0p999998",
        "suite1_neg_controls_count",
        "suite1_neg_controls_degraded",
        "suite1_neg_controls_max_cos",
        "suite2_total_real_layers",
        "suite2_pooled_v2_nll_share_pct",
        "suite2_pooled_k2_nll_share_pct",
        "suite2_pooled_v2_nll_p_wilc",
        "suite2_pooled_k2_nll_p_wilc",
        "suite2_pooled_v2_niah_share_pct",
        "suite2_pooled_k2_niah_share_pct",
        "suite2_pooled_v2_niah_p_mcnemar",
        "suite2_pooled_k2_niah_p_mcnemar",
        "suite2_niah_combined_n",
        "suite2_niah_combined_k1v1_cn_g90",
        "suite2_niah_combined_hetero_25_50_25_top",
        "suite2_niah_combined_hetero_50_50_top",
        "suite2_niah_combined_hetero_64b",
        "suite2_niah_combined_uniform_k2v2",
        "suite2_niah_combined_hetero_50_50_bot",
        "suite2_niah_combined_50_50_top_vs_bot_a_only",
        "suite2_niah_combined_50_50_top_vs_bot_b_only",
        "suite2_niah_combined_50_50_top_vs_bot_p",
        "suite2_ppl_pooled_25_50_25_vs_k2v2_wins_a",
        "suite2_ppl_pooled_25_50_25_vs_k2v2_p_wilc",
        "suite2_ppl_pooled_50_50_vs_k2v2_wins_a",
        "suite2_ppl_pooled_50_50_vs_k2v2_p_wilc",
        "suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_wilc",
        "suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_boot",
        "suite3a_uniform_k2v2_m1_tok_s",
        "suite3a_hetero_25_50_25_m1_tok_s",
        "suite3a_hetero_50_50_m1_tok_s",
        "suite3a_uniform_k2v2_m16sp_tok_s",
        "suite3a_hetero_25_50_25_m16sp_tok_s",
        "suite3a_hetero_50_50_m16sp_tok_s",
        "suite3a_hetero_25_50_25_m1_delta_pct",
        "suite3a_hetero_25_50_25_m16sp_delta_pct",
        "suite3a_hetero_50_50_m1_delta_pct",
        "suite3a_hetero_50_50_m16sp_delta_pct",
        "suite3b_residency_label",
        "suite3b_achieved_label",
        "suite3b_fits_768k_live_t4",
        "suite3b_avg_bytes_per_kv",
        "suite3b_kv_cold_32l_gib",
        "suite3b_post_alloc_nvml_used_mib",
        "suite3b_post_alloc_nvml_free_mib",
        "suite3b_peak_nvml_used_mib",
        "suite3b_m1_live_tok_s",
        "suite3b_m16sp_live_tok_s",
        "suite3b_excluded_fp16_embeddings_mib",
        "suite3b_projected_with_fp16_embeddings_mib",
    }
)
_E52_METRICS_BOOL_KEYS: tuple[str, ...] = (
    "ptxas_all_zero_spill",
    "runtime_all_zero_local_mem",
    "suite1_all_4_formats_cos_ge_0p999998",
    "suite1_neg_controls_degraded",
    "suite3b_fits_768k_live_t4",
)
_E52_METRICS_INT_BOUNDS: tuple[tuple[str, int, int], ...] = (
    ("num_sm", 1, 1024),
    ("ptxas_total_kernels", 1, 1024),
    ("ptxas_zero_spill_kernels", 0, 1024),
    ("ptxas_total_spill_bytes", 0, INT64_MAX),
    ("runtime_total_kernels", 1, 1024),
    ("runtime_zero_local_mem_kernels", 0, 1024),
    ("runtime_total_local_bytes", 0, INT64_MAX),
    ("suite1_exactness_pass_cells", 0, 1024),
    ("suite1_exactness_total_cells", 1, 1024),
    ("suite1_neg_controls_count", 0, 1024),
    ("suite2_total_real_layers", 1, 1024),
    ("suite2_niah_combined_n", 1, 1000),
    ("suite2_niah_combined_k1v1_cn_g90", 0, 1000),
    ("suite2_niah_combined_hetero_25_50_25_top", 0, 1000),
    ("suite2_niah_combined_hetero_50_50_top", 0, 1000),
    ("suite2_niah_combined_hetero_64b", 0, 1000),
    ("suite2_niah_combined_uniform_k2v2", 0, 1000),
    ("suite2_niah_combined_hetero_50_50_bot", 0, 1000),
    ("suite2_niah_combined_50_50_top_vs_bot_a_only", 0, 1000),
    ("suite2_niah_combined_50_50_top_vs_bot_b_only", 0, 1000),
    ("suite2_ppl_pooled_25_50_25_vs_k2v2_wins_a", 0, 100),
    ("suite2_ppl_pooled_50_50_vs_k2v2_wins_a", 0, 100),
)
_E52_METRICS_FLOAT_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("compile_wall_s", 0.0, 1e6),
    ("suite1_lop3_max_err", 0.0, 1e6),
    ("suite1_k1v2_deq_k_cos", -1.0, 1.0001),
    ("suite1_k1v2_deq_v_cos", -1.0, 1.0001),
    ("suite1_exactness_min_cosine", -1.0, 1.0001),
    ("suite1_neg_controls_max_cos", -1.0, 1.0001),
    ("suite2_pooled_v2_nll_share_pct", -1000.0, 1000.0),
    ("suite2_pooled_k2_nll_share_pct", -1000.0, 1000.0),
    ("suite2_pooled_v2_nll_p_wilc", 0.0, 1.0),
    ("suite2_pooled_k2_nll_p_wilc", 0.0, 1.0),
    ("suite2_pooled_v2_niah_share_pct", -1000.0, 1000.0),
    ("suite2_pooled_k2_niah_share_pct", -1000.0, 1000.0),
    ("suite2_pooled_v2_niah_p_mcnemar", 0.0, 1.0),
    ("suite2_pooled_k2_niah_p_mcnemar", 0.0, 1.0),
    ("suite2_niah_combined_50_50_top_vs_bot_p", 0.0, 1.0),
    ("suite2_ppl_pooled_25_50_25_vs_k2v2_p_wilc", 0.0, 1.0),
    ("suite2_ppl_pooled_50_50_vs_k2v2_p_wilc", 0.0, 1.0),
    ("suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_wilc", 0.0, 1.0),
    ("suite2_ppl_qwen3b_25_50_25_vs_k2v2_p_boot", 0.0, 1.0),
    ("suite3a_uniform_k2v2_m1_tok_s", 1e-6, 1e7),
    ("suite3a_hetero_25_50_25_m1_tok_s", 1e-6, 1e7),
    ("suite3a_hetero_50_50_m1_tok_s", 1e-6, 1e7),
    ("suite3a_uniform_k2v2_m16sp_tok_s", 1e-6, 1e7),
    ("suite3a_hetero_25_50_25_m16sp_tok_s", 1e-6, 1e7),
    ("suite3a_hetero_50_50_m16sp_tok_s", 1e-6, 1e7),
    ("suite3a_hetero_25_50_25_m1_delta_pct", -100.0, 1000.0),
    ("suite3a_hetero_25_50_25_m16sp_delta_pct", -100.0, 1000.0),
    ("suite3a_hetero_50_50_m1_delta_pct", -100.0, 1000.0),
    ("suite3a_hetero_50_50_m16sp_delta_pct", -100.0, 1000.0),
    ("suite3b_avg_bytes_per_kv", 1.0, 512.0),
    ("suite3b_kv_cold_32l_gib", 0.0, 1e4),
    ("suite3b_post_alloc_nvml_used_mib", 0.0, 1e6),
    ("suite3b_post_alloc_nvml_free_mib", 0.0, 1e6),
    ("suite3b_peak_nvml_used_mib", 0.0, 1e6),
    ("suite3b_m1_live_tok_s", 1e-6, 1e7),
    ("suite3b_m16sp_live_tok_s", 1e-6, 1e7),
    ("suite3b_excluded_fp16_embeddings_mib", 0.0, 1e6),
    ("suite3b_projected_with_fp16_embeddings_mib", 0.0, 1e6),
)


def _verify_report_metadata(
    exp_key: str,
    software: Any,
    dataset: Any,
    models: Any,
    *,
    require_pass_match: bool,
) -> None:
    if not isinstance(software, Mapping) or frozenset(software.keys()) != (
        _SOFTWARE_FIELDS
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.software missing or invalid keys")
    if any(not _is_valid_ascii_nonempty(software.get(k)) for k in _SOFTWARE_FIELDS):
        _fail("REPORT_SEAL_MISMATCH", "report.software values invalid")

    if not isinstance(dataset, Mapping) or frozenset(dataset.keys()) != _DATASET_FIELDS:
        _fail("REPORT_SEAL_MISMATCH", "report.dataset missing or invalid keys")
    if (
        not _is_valid_ascii_nonempty(dataset.get("dataset_id"))
        or not _is_valid_ascii_nonempty(dataset.get("dataset_file"))
        or not _is_valid_ascii_nonempty(dataset.get("dataset_sha"))
        or not _is_bounded_int(dataset.get("num_nonempty_lines"), lo=1, hi=10**8)
        or not _is_bounded_int(dataset.get("num_chars"), lo=1, hi=10**10)
        or not _is_valid_sha256_str(dataset.get("text_sha256"))
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.dataset values invalid")
    if require_pass_match and (
        dataset["dataset_id"] != DATASET_ID
        or dataset["dataset_file"] != DATASET_FILE
        or dataset["dataset_sha"] != DATASET_SHA
        or int(dataset["num_nonempty_lines"]) != DATASET_NUM_NONEMPTY_LINES
        or int(dataset["num_chars"]) != DATASET_NUM_CHARS
        or dataset["text_sha256"] != DATASET_TEXT_SHA256
    ):
        _fail("REPORT_SEAL_MISMATCH", "PASS report.dataset mismatch")

    exp_model_keys = frozenset(_MODEL_KEYS)
    if not isinstance(models, Mapping) or frozenset(models.keys()) != exp_model_keys:
        _fail("REPORT_SEAL_MISMATCH", "report.models missing or invalid keys")
    for mkey in _MODEL_KEYS:
        ment = models.get(mkey)
        req_mkeys = (
            _E51_REPORT_MODEL_KEYS if exp_key == "e51" else _E52_REPORT_MODEL_KEYS
        )
        if not isinstance(ment, Mapping) or frozenset(ment.keys()) != req_mkeys:
            _fail("REPORT_SEAL_MISMATCH", f"report.models.{mkey} invalid keys")
        if (
            not _is_valid_ascii_nonempty(ment.get("model_id"))
            or not _is_valid_ascii_nonempty(ment.get("revision_sha"))
            or not _is_bounded_int(ment.get("num_hidden_layers"), lo=1, hi=1024)
        ):
            _fail("REPORT_SEAL_MISMATCH", f"report.models.{mkey} invalid")
        exp_m = EXPECTED_MODELS[mkey]
        if require_pass_match and (
            ment["model_id"] != exp_m["model_id"]
            or ment["revision_sha"] != exp_m["revision_sha"]
            or int(ment["num_hidden_layers"]) != int(exp_m["num_hidden_layers"])
        ):
            _fail("REPORT_SEAL_MISMATCH", f"PASS report.models.{mkey} mismatch")
        if exp_key == "e51":
            if (
                not _is_bounded_int(ment.get("num_attention_heads"), lo=1, hi=1024)
                or not _is_bounded_int(ment.get("num_key_value_heads"), lo=1, hi=1024)
                or not _is_bounded_int(ment.get("head_dim"), lo=1, hi=1024)
            ):
                _fail("REPORT_SEAL_MISMATCH", f"report.models.{mkey} dims invalid")
            if require_pass_match and (
                int(ment["num_attention_heads"]) != int(exp_m["num_attention_heads"])
                or int(ment["num_key_value_heads"]) != int(exp_m["num_key_value_heads"])
                or int(ment["head_dim"]) != int(exp_m["head_dim"])
            ):
                _fail("REPORT_SEAL_MISMATCH", f"PASS report.models.{mkey} dims")
        else:
            if not _is_finite_number(
                ment.get("sigma_perp_max_over_min_ratio"), lo=0.0, hi=1e6
            ) or not _is_bounded_int(ment.get("niah_total"), lo=1, hi=1000):
                _fail("REPORT_SEAL_MISMATCH", f"report.models.{mkey} stats invalid")
            ppl_map = ment.get("ppl_by_arm")
            v2d = ment.get("v2_dissection")
            nhits = ment.get("niah_hits")
            if (
                not isinstance(ppl_map, Mapping)
                or not ppl_map
                or any(
                    not isinstance(pk, str) or not _is_finite_number(pv, lo=1.0, hi=1e9)
                    for pk, pv in ppl_map.items()
                )
            ):
                _fail("REPORT_SEAL_MISMATCH", f"report.models.{mkey}.ppl_by_arm")
            if (
                not isinstance(v2d, Mapping)
                or frozenset(v2d.keys()) != _E52_REPORT_V2_DISSECTION_KEYS
                or any(
                    not _is_finite_number(vv, lo=-1000.0, hi=1000.0)
                    for vv in v2d.values()
                )
            ):
                _fail("REPORT_SEAL_MISMATCH", f"report.models.{mkey}.v2_dissection")
            ntot = int(ment["niah_total"])
            if (
                not isinstance(nhits, Mapping)
                or not nhits
                or any(
                    not isinstance(nk, str) or not _is_bounded_int(nv, lo=0, hi=ntot)
                    for nk, nv in nhits.items()
                )
            ):
                _fail("REPORT_SEAL_MISMATCH", f"report.models.{mkey}.niah_hits")


def _verify_hw_snap_structure(
    hw_snap: Any, hw_key: str, *, require_pass_t4: bool
) -> None:
    if (
        not isinstance(hw_snap, Mapping)
        or frozenset(hw_snap.keys()) != _HW_SNAP_REQUIRED_KEYS
    ):
        _fail("REPORT_SEAL_MISMATCH", f"report.{hw_key} missing or invalid keys")
    if (
        not _is_valid_ascii_nonempty(hw_snap.get("gpu_name"))
        or not _is_valid_ascii_nonempty(hw_snap.get("driver_version"))
        or not _is_finite_number(hw_snap.get("enforced_power_cap_w"), lo=1.0, hi=500.0)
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
        or not _is_finite_number(hw_snap.get("torch_reserved_mib"), lo=0.0, hi=1e6)
        or not _is_finite_number(hw_snap.get("power_draw_w"), lo=0.0, hi=500.0)
        or not _is_bounded_int(hw_snap.get("temp_c"), lo=-20, hi=150)
        or not _is_bounded_int(hw_snap.get("sm_clock_mhz"), lo=1, hi=5000)
        or not _is_bounded_int(hw_snap.get("mem_clock_mhz"), lo=1, hi=20000)
    ):
        _fail("REPORT_SEAL_MISMATCH", f"report.{hw_key} invalid")
    if (
        abs(
            float(hw_snap["nvml_vram_used_mib"])
            + float(hw_snap["nvml_vram_free_mib"])
            - float(hw_snap["nvml_vram_total_mib"])
        )
        > 0.15
        or abs(
            float(hw_snap["cuda_mem_get_info_used_mib"])
            + float(hw_snap["cuda_mem_get_info_free_mib"])
            - float(hw_snap["cuda_mem_get_info_total_mib"])
        )
        > 0.15
        or float(hw_snap["torch_allocated_mib"])
        > float(hw_snap["torch_reserved_mib"]) + 1.0
    ):
        _fail("REPORT_SEAL_MISMATCH", f"report.{hw_key} VRAM invariants invalid")
    if require_pass_t4 and (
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
        _fail("REPORT_SEAL_MISMATCH", f"PASS report.{hw_key} violates hardware gate")


def _feasible_mcnemar_discordances(
    a_hits: int,
    b_hits: int,
    n: int,
    *,
    expected_p: float | None = None,
    max_p_exclusive: float | None = None,
    require_a_gt_b: bool = False,
    abs_tol: float = 1e-12,
) -> tuple[tuple[int, int], ...]:
    """Return all feasible (a_only, b_only) pairs for an n-trial paired binary table."""
    if not (0 <= a_hits <= n and 0 <= b_hits <= n):
        return ()
    diff = a_hits - b_hits
    if require_a_gt_b and diff <= 0:
        return ()
    lo_a = max(0, diff)
    hi_a = min(a_hits, n - b_hits)
    out: list[tuple[int, int]] = []
    for a_only in range(lo_a, hi_a + 1):
        b_only = a_only - diff
        pval = mcnemar_exact_two_sided_p(a_only, b_only)
        if expected_p is not None and not math.isclose(
            pval, expected_p, abs_tol=abs_tol, rel_tol=0.0
        ):
            continue
        if max_p_exclusive is not None and pval >= max_p_exclusive:
            continue
        out.append((a_only, b_only))
    return tuple(out)


def _is_feasible_mcnemar_p(
    a_hits: int,
    b_hits: int,
    n: int,
    p_val: float,
    *,
    require_a_gt_b: bool = False,
) -> bool:
    """Return True iff p_val matches exact two-sided McNemar for some paired table."""
    return bool(
        _feasible_mcnemar_discordances(
            a_hits,
            b_hits,
            n,
            expected_p=p_val,
            require_a_gt_b=require_a_gt_b,
        )
    )


def _is_jointly_feasible_pooled_mcnemar_p(
    a1: int,
    b1: int,
    n1: int,
    a2: int,
    b2: int,
    n2: int,
    pooled_p: float,
    *,
    p1: float | None = None,
    p2: float | None = None,
    max_p1_exclusive: float | None = None,
    max_p2_exclusive: float | None = None,
    require_a1_gt_b1: bool = False,
    require_pooled_gt: bool = False,
    abs_tol: float = 1e-12,
) -> bool:
    """Return True iff two per-model paired tables sum to pooled_p."""
    d1 = _feasible_mcnemar_discordances(
        a1,
        b1,
        n1,
        expected_p=p1,
        max_p_exclusive=max_p1_exclusive,
        require_a_gt_b=require_a1_gt_b1,
        abs_tol=abs_tol,
    )
    if not d1:
        return False
    d2 = _feasible_mcnemar_discordances(
        a2,
        b2,
        n2,
        expected_p=p2,
        max_p_exclusive=max_p2_exclusive,
        abs_tol=abs_tol,
    )
    if not d2:
        return False
    seen_sums: set[tuple[int, int]] = set()
    for a1_only, b1_only in d1:
        for a2_only, b2_only in d2:
            pair = (a1_only + a2_only, b1_only + b2_only)
            if pair in seen_sums:
                continue
            seen_sums.add(pair)
            if require_pooled_gt and pair[0] <= pair[1]:
                continue
            if math.isclose(
                mcnemar_exact_two_sided_p(pair[0], pair[1]),
                pooled_p,
                abs_tol=abs_tol,
                rel_tol=0.0,
            ):
                return True
    return False


def _verify_e52_pass_models_vs_metrics(
    models: Mapping[str, Any], m: Mapping[str, Any]
) -> None:
    """Enforce exact consistency between PASS E52 report.models and report.metrics."""
    m1 = models["qwen25_1p5b"]
    m2 = models["qwen25_3b"]
    for mkey, ment in (("qwen25_1p5b", m1), ("qwen25_3b", m2)):
        if (
            int(ment["niah_total"]) != 24
            or float(ment["sigma_perp_max_over_min_ratio"]) < 2.0
            or frozenset(ment["niah_hits"].keys()) != _E52_NIAH_METHODS
            or frozenset(ment["ppl_by_arm"].keys()) != _E52_PPL_METHODS
        ):
            _fail(
                "REPORT_SEAL_MISMATCH",
                f"PASS E52 report.models.{mkey} violates Suite 2 gate",
            )
        v2d = ment["v2_dissection"]
        for pref in ("nll", "ppl", "kl"):
            if not math.isclose(
                float(v2d[f"{pref}_v2_share_pct"]) + float(v2d[f"{pref}_k2_share_pct"]),
                100.0,
                abs_tol=1e-9,
                rel_tol=0.0,
            ):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"PASS E52 report.models.{mkey}.v2_dissection.{pref} != 100%",
                )

    nh1 = m1["niah_hits"]
    nh2 = m2["niah_hits"]
    if (
        int(nh1["fp16_ref"]) + int(nh2["fp16_ref"]) != 48
        or int(nh1["sanity_neg_ctrl_zero_cold"]) + int(nh2["sanity_neg_ctrl_zero_cold"])
        != 0
    ):
        _fail("REPORT_SEAL_MISMATCH", "PASS E52 report.models NIAH controls failed")
    for arm, mkey_comb in (
        ("uniform_k1v1_cn_g90", "suite2_niah_combined_k1v1_cn_g90"),
        ("uniform_k2v2", "suite2_niah_combined_uniform_k2v2"),
        ("hetero_25_50_25_top", "suite2_niah_combined_hetero_25_50_25_top"),
        ("hetero_50_50_top", "suite2_niah_combined_hetero_50_50_top"),
        ("hetero_50_50_bot", "suite2_niah_combined_hetero_50_50_bot"),
        (
            "hetero_64b_top25_k3v2_mid50_k2v2_bot25_k1v1",
            "suite2_niah_combined_hetero_64b",
        ),
    ):
        if int(nh1[arm]) + int(nh2[arm]) != int(m[mkey_comb]):
            _fail(
                "REPORT_SEAL_MISMATCH",
                f"PASS E52 report.models NIAH sum mismatch for {arm}",
            )

    k1v1_comb = int(nh1["uniform_k1v1_cn_g90"]) + int(nh2["uniform_k1v1_cn_g90"])
    k1v2_comb = int(nh1["uniform_k1v2_cn_g90"]) + int(nh2["uniform_k1v2_cn_g90"])
    k2v2_comb = int(nh1["uniform_k2v2"]) + int(nh2["uniform_k2v2"])
    niah_gap_tot = k2v2_comb - k1v1_comb
    if (
        niah_gap_tot <= 0
        or not (k1v1_comb < k1v2_comb < k2v2_comb)
        or not math.isclose(
            float(m["suite2_pooled_v2_niah_share_pct"]),
            100.0 * (k1v2_comb - k1v1_comb) / niah_gap_tot,
            abs_tol=1e-9,
            rel_tol=0.0,
        )
        or not math.isclose(
            float(m["suite2_pooled_k2_niah_share_pct"]),
            100.0 * (k2v2_comb - k1v2_comb) / niah_gap_tot,
            abs_tol=1e-9,
            rel_tol=0.0,
        )
        or not _is_jointly_feasible_pooled_mcnemar_p(
            int(nh1["uniform_k1v2_cn_g90"]),
            int(nh1["uniform_k1v1_cn_g90"]),
            24,
            int(nh2["uniform_k1v2_cn_g90"]),
            int(nh2["uniform_k1v1_cn_g90"]),
            24,
            float(m["suite2_pooled_v2_niah_p_mcnemar"]),
            require_pooled_gt=True,
        )
        or not _is_jointly_feasible_pooled_mcnemar_p(
            int(nh1["uniform_k2v2"]),
            int(nh1["uniform_k1v2_cn_g90"]),
            24,
            int(nh2["uniform_k2v2"]),
            int(nh2["uniform_k1v2_cn_g90"]),
            24,
            float(m["suite2_pooled_k2_niah_p_mcnemar"]),
            require_pooled_gt=True,
        )
        or not _is_jointly_feasible_pooled_mcnemar_p(
            int(nh1["hetero_50_50_top"]),
            int(nh1["hetero_50_50_bot"]),
            24,
            int(nh2["hetero_50_50_top"]),
            int(nh2["hetero_50_50_bot"]),
            24,
            float(m["suite2_niah_combined_50_50_top_vs_bot_p"]),
            require_pooled_gt=True,
        )
    ):
        _fail(
            "REPORT_SEAL_MISMATCH",
            "PASS E52 report.models disagrees with V2 NIAH dissection gate",
        )

    p1 = m1["ppl_by_arm"]
    p2 = m2["ppl_by_arm"]
    for mkey, pmap in (("qwen25_1p5b", p1), ("qwen25_3b", p2)):
        if float(pmap["hetero_25_50_25_top"]) <= float(pmap["uniform_k2v2"]) or float(
            pmap["hetero_50_50_top"]
        ) <= float(pmap["uniform_k2v2"]):
            _fail(
                "REPORT_SEAL_MISMATCH",
                f"PASS E52 report.models.{mkey} violates byte-iso PPL falsification",
            )
    nll_gap_tot = 0.5 * sum(
        math.log(float(p["uniform_k1v1_cn_g90"])) - math.log(float(p["uniform_k2v2"]))
        for p in (p1, p2)
    )
    nll_gap_v2 = 0.5 * sum(
        math.log(float(p["uniform_k1v1_cn_g90"]))
        - math.log(float(p["uniform_k1v2_cn_g90"]))
        for p in (p1, p2)
    )
    nll_gap_k2 = 0.5 * sum(
        math.log(float(p["uniform_k1v2_cn_g90"])) - math.log(float(p["uniform_k2v2"]))
        for p in (p1, p2)
    )
    dnll_25_bot = sum(
        math.log(float(p["hetero_25_50_25_top"]))
        - math.log(float(p["hetero_25_50_25_bot"]))
        for p in (p1, p2)
    )
    dnll_50_bot = sum(
        math.log(float(p["hetero_50_50_top"])) - math.log(float(p["hetero_50_50_bot"]))
        for p in (p1, p2)
    )
    dnll_25_50 = sum(
        math.log(float(p["hetero_25_50_25_top"]))
        - math.log(float(p["hetero_50_50_top"]))
        for p in (p1, p2)
    )
    if (
        nll_gap_tot <= 0.0
        or nll_gap_v2 <= 0.0
        or nll_gap_k2 <= 0.0
        or not math.isclose(
            float(m["suite2_pooled_v2_nll_share_pct"]),
            100.0 * nll_gap_v2 / nll_gap_tot,
            abs_tol=1e-6,
            rel_tol=0.0,
        )
        or dnll_25_bot >= 0.0
        or dnll_50_bot >= 0.0
        or dnll_25_50 >= 0.0
    ):
        _fail(
            "REPORT_SEAL_MISMATCH",
            "PASS E52 report.models violates pooled NLL dissection or falsification",
        )


def _verify_single_metrics_bounds(
    exp_key: str,
    m: Mapping[str, Any],
    *,
    exp_verdict: str,
    expected_cuda_src_sha256: str,
) -> None:
    if exp_key == "e51":
        req_keys = _E51_METRICS_REQUIRED_KEYS
        bool_keys = _E51_METRICS_BOOL_KEYS
        int_bounds = _E51_METRICS_INT_BOUNDS
        flt_bounds = _E51_METRICS_FLOAT_BOUNDS
    else:
        req_keys = _E52_METRICS_REQUIRED_KEYS
        bool_keys = _E52_METRICS_BOOL_KEYS
        int_bounds = _E52_METRICS_INT_BOUNDS
        flt_bounds = _E52_METRICS_FLOAT_BOUNDS

    if frozenset(m.keys()) != req_keys:
        _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics keys invalid")
    if not _is_valid_ascii_nonempty(m.get("nvcc_version")):
        _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics.nvcc_version invalid")
    cuda_sha = m.get("cuda_src_sha256")
    if not _is_valid_sha256_str(cuda_sha) or not hmac.compare_digest(
        str(cuda_sha), expected_cuda_src_sha256
    ):
        _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics.cuda_src_sha256 mismatch")
    for bkey in bool_keys:
        if not isinstance(m.get(bkey), bool):
            _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics.{bkey} must be bool")
    if exp_key == "e51":
        for vkey in _E51_METRICS_VERDICT_KEYS:
            vval = m.get(vkey)
            if not isinstance(vval, str) or vval not in _VALID_PPL_VERDICTS:
                _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics.{vkey} invalid")
        if not _is_valid_ascii_nonempty(m.get("suite3_residency_label")):
            _fail(
                "REPORT_SEAL_MISMATCH",
                f"{exp_key}.metrics.suite3_residency_label invalid",
            )
    else:
        if not _is_valid_ascii_nonempty(
            m.get("suite3b_residency_label")
        ) or not _is_valid_ascii_nonempty(m.get("suite3b_achieved_label")):
            _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics.suite3b labels invalid")

    for k, lo, hi in int_bounds:
        if not _is_bounded_int(m.get(k), lo=lo, hi=hi):
            _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics.{k} out of domain")
    if (
        int(m["ptxas_zero_spill_kernels"]) > int(m["ptxas_total_kernels"])
        or int(m["runtime_zero_local_mem_kernels"]) > int(m["runtime_total_kernels"])
        or int(m["suite1_exactness_pass_cells"])
        > int(m["suite1_exactness_total_cells"])
    ):
        _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics count exceeds total")
    for k, flo, fhi in flt_bounds:
        if not _is_finite_number(m.get(k), lo=flo, hi=fhi):
            _fail("REPORT_SEAL_MISMATCH", f"{exp_key}.metrics.{k} out of domain")

    if exp_verdict != "PASS":
        return

    if exp_key == "e51":
        if (
            int(m["num_sm"]) != T4_NUM_SM
            or m["ptxas_all_zero_spill"] is not True
            or int(m["ptxas_total_kernels"]) != len(_E51_EXPECTED_PTXAS_KERNELS)
            or int(m["ptxas_zero_spill_kernels"]) != int(m["ptxas_total_kernels"])
            or int(m["ptxas_total_spill_bytes"]) != 0
            or m["runtime_all_zero_local_mem"] is not True
            or int(m["runtime_total_kernels"]) != len(_E51_EXPECTED_RUNTIME_KERNELS)
            or int(m["runtime_zero_local_mem_kernels"])
            != int(m["runtime_total_kernels"])
            or int(m["runtime_total_local_bytes"]) != 0
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates build gate")
        if (
            float(m["suite1_lop3_max_err"]) != 0.0
            or m["suite1_all_4_formats_cos_ge_0p99999"] is not True
            or int(m["suite1_exactness_pass_cells"])
            != int(m["suite1_exactness_total_cells"])
            or int(m["suite1_exactness_total_cells"]) != 24
            or float(m["suite1_exactness_min_cosine"]) < 0.99999
            or m["suite1_neg_controls_degraded"] is not True
            or float(m["suite1_neg_controls_max_cos"]) >= 0.5
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates Suite 1 gate")
        if (
            int(m["suite2_total_real_layers"]) != EXPECTED_TOTAL_REAL_LAYERS
            or float(m["suite2_qwen25_1p5b_sigma_perp_ratio"]) <= 1.5
            or float(m["suite2_qwen25_3b_sigma_perp_ratio"]) <= 1.5
            or float(m["suite2_qwen25_1p5b_ppl_w0_min_cos"]) < 0.999
            or float(m["suite2_qwen25_3b_ppl_w0_min_cos"]) < 0.999
            or float(m["suite2_qwen25_1p5b_niah_trial0_cos"]) < 0.9999
            or float(m["suite2_qwen25_3b_niah_trial0_cos"]) < 0.9999
            or m["suite2_qwen25_1p5b_ppl_top25_vs_k2v2_verdict"] != "B_BETTER"
            or m["suite2_qwen25_1p5b_ppl_top50_vs_k2v2_verdict"] != "B_BETTER"
            or m["suite2_qwen25_1p5b_ppl_top25_vs_bottom25_verdict"]
            != "CI_CROSSES_ZERO"
            or m["suite2_qwen25_3b_ppl_top25_vs_k2v2_verdict"] != "B_BETTER"
            or m["suite2_qwen25_3b_ppl_top50_vs_k2v2_verdict"] != "B_BETTER"
            or m["suite2_qwen25_3b_ppl_top25_vs_bottom25_verdict"] != "CI_CROSSES_ZERO"
            or int(m["suite2_qwen25_1p5b_ppl_top25_vs_k2v2_wins"]) != 0
            or int(m["suite2_qwen25_1p5b_ppl_top50_vs_k2v2_wins"]) != 0
            or int(m["suite2_qwen25_3b_ppl_top25_vs_k2v2_wins"]) != 0
            or int(m["suite2_qwen25_3b_ppl_top50_vs_k2v2_wins"]) != 0
            or int(m["suite2_niah_combined_n"]) != 48
            or int(m["suite2_niah_combined_top25"])
            <= int(m["suite2_niah_combined_bottom25"])
            or float(m["suite2_niah_combined_top25_vs_bottom25_p"]) >= 0.05
            or float(m["suite2_niah_combined_top25_vs_cn_g90_p"]) >= 1e-4
            or float(m["suite2_niah_combined_top25_vs_uip_raw_p"]) >= 1e-8
            or int(m["suite2_niah_combined_top50"]) < 46
            or float(m["suite2_qwen25_1p5b_niah_top25_vs_bottom25_p"]) >= 0.05
            or int(m["suite2_qwen25_3b_niah_top25"]) < 23
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates Suite 2 gate")
        for mkey, n_layers in (("qwen25_1p5b", 28), ("qwen25_3b", 36)):
            k375 = round(0.375 * n_layers)
            exp_top375_b = (
                k375 * BYTES_PER_KV_K3V2 + (n_layers - k375) * BYTES_PER_KV_K1V1
            ) / n_layers
            if not math.isclose(
                float(m[f"suite2_{mkey}_top37p5_avg_bytes_per_kv"]),
                exp_top375_b,
                abs_tol=1e-4,
                rel_tol=0.0,
            ):
                _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates Suite 2 gate")
            if (
                float(m[f"suite2_{mkey}_ppl_top25"])
                <= float(m[f"suite2_{mkey}_ppl_uniform_k2v2"])
                or float(m[f"suite2_{mkey}_ppl_top50"])
                <= float(m[f"suite2_{mkey}_ppl_uniform_k2v2"])
                or float(m[f"suite2_{mkey}_ppl_top25"])
                >= float(m[f"suite2_{mkey}_ppl_cn_g90"])
                or float(m[f"suite2_{mkey}_ppl_top25"])
                >= float(m[f"suite2_{mkey}_ppl_uip_raw"])
                or float(m[f"suite2_{mkey}_ppl_cn_g90"])
                >= float(m[f"suite2_{mkey}_ppl_uip_raw"])
                or float(m[f"suite2_{mkey}_ppl_uniform_k2v2"])
                >= float(m[f"suite2_{mkey}_ppl_cn_g90"])
            ):
                _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates Suite 2 gate")
        for niah_arm in (
            "uip_raw",
            "cn_g90",
            "bottom25",
            "top25",
            "top50",
            "uniform_k2v2",
        ):
            n_1p5 = int(m[f"suite2_qwen25_1p5b_niah_{niah_arm}"])
            n_3b = int(m[f"suite2_qwen25_3b_niah_{niah_arm}"])
            n_comb = int(m[f"suite2_niah_combined_{niah_arm}"])
            if not (0 <= n_1p5 <= 24 and 0 <= n_3b <= 24 and n_1p5 + n_3b == n_comb):
                _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates Suite 2 gate")
        m1p5_top25 = int(m["suite2_qwen25_1p5b_niah_top25"])
        m1p5_bot25 = int(m["suite2_qwen25_1p5b_niah_bottom25"])
        m1p5_cn = int(m["suite2_qwen25_1p5b_niah_cn_g90"])
        m1p5_uip = int(m["suite2_qwen25_1p5b_niah_uip_raw"])
        m1p5_k2v2 = int(m["suite2_qwen25_1p5b_niah_uniform_k2v2"])
        m3b_top25 = int(m["suite2_qwen25_3b_niah_top25"])
        m3b_bot25 = int(m["suite2_qwen25_3b_niah_bottom25"])
        m3b_cn = int(m["suite2_qwen25_3b_niah_cn_g90"])
        m3b_uip = int(m["suite2_qwen25_3b_niah_uip_raw"])
        m3b_k2v2 = int(m["suite2_qwen25_3b_niah_uniform_k2v2"])
        c_top25 = int(m["suite2_niah_combined_top25"])
        c_bot25 = int(m["suite2_niah_combined_bottom25"])
        c_cn = int(m["suite2_niah_combined_cn_g90"])
        c_uip = int(m["suite2_niah_combined_uip_raw"])
        if (
            m1p5_top25 <= m1p5_bot25
            or c_top25 <= c_bot25
            or c_top25 <= c_cn
            or c_top25 <= c_uip
            or not _is_jointly_feasible_pooled_mcnemar_p(
                m1p5_top25,
                m1p5_bot25,
                24,
                m3b_top25,
                m3b_bot25,
                24,
                float(m["suite2_niah_combined_top25_vs_bottom25_p"]),
                p1=float(m["suite2_qwen25_1p5b_niah_top25_vs_bottom25_p"]),
                p2=float(m["suite2_qwen25_3b_niah_top25_vs_bottom25_p"]),
                require_a1_gt_b1=True,
                require_pooled_gt=True,
            )
            or not _is_jointly_feasible_pooled_mcnemar_p(
                m1p5_top25,
                m1p5_cn,
                24,
                m3b_top25,
                m3b_cn,
                24,
                float(m["suite2_niah_combined_top25_vs_cn_g90_p"]),
                max_p1_exclusive=0.05,
                max_p2_exclusive=0.005,
                require_pooled_gt=True,
            )
            or not _is_jointly_feasible_pooled_mcnemar_p(
                m1p5_top25,
                m1p5_uip,
                24,
                m3b_top25,
                m3b_uip,
                24,
                float(m["suite2_niah_combined_top25_vs_uip_raw_p"]),
                max_p1_exclusive=0.001,
                max_p2_exclusive=0.001,
                require_pooled_gt=True,
            )
            or not _is_jointly_feasible_pooled_mcnemar_p(
                m1p5_top25,
                m1p5_k2v2,
                24,
                m3b_top25,
                m3b_k2v2,
                24,
                float(m["suite2_niah_combined_top25_vs_k2v2_p"]),
            )
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates Suite 2 gate")
        if (
            m["suite3_residency_label"] != "live_32l_synthetic_residency"
            or m["suite3_fits_live_16gb_t4"] is not True
            or m["suite3_uniform_k2v2_768k_oom"] is not True
            or not math.isclose(
                float(m["suite3_avg_bytes_per_kv"]),
                float(BYTES_PER_KV_HETERO_TOP25),
                abs_tol=1e-9,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3_kv_cold_768k_32l_gib"]),
                LLAMA3_LAYERS
                * LLAMA3_KV_HEADS
                * SEQ_LEN_768K
                * BYTES_PER_KV_HETERO_TOP25
                / float(1 << 30),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3_kv_vram_savings_vs_k2v2_pct"]),
                (1.0 - float(BYTES_PER_KV_HETERO_TOP25) / float(BYTES_PER_KV_K2V2))
                * 100.0,
                abs_tol=0.01,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3_excluded_fp16_embeddings_mib"]),
                FP16_UNTIED_COMBINED_MIB,
                abs_tol=0.5,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3_projected_with_fp16_embeddings_mib"]),
                float(m["suite3_post_alloc_nvml_used_mib"])
                + float(m["suite3_excluded_fp16_embeddings_mib"]),
                abs_tol=0.25,
                rel_tol=0.0,
            )
            or abs(
                float(m["suite3_post_alloc_nvml_used_mib"])
                + float(m["suite3_post_alloc_nvml_free_mib"])
                - T4_MEMORY_TOTAL_MIB
            )
            > 1.15
            or abs(
                float(m["suite3_peak_nvml_used_mib"])
                + float(m["suite3_peak_nvml_free_mib"])
                - T4_MEMORY_TOTAL_MIB
            )
            > 1.15
            or not math.isclose(
                float(m["suite3_m1_live_tok_s"]),
                1000.0 / float(m["suite3_m1_live_ms"]),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3_m16_live_tok_s"]),
                16000.0 / float(m["suite3_m16_live_ms"]),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or float(m["suite3_projected_with_fp16_embeddings_mib"])
            <= T4_MEMORY_TOTAL_MIB
            or float(m["suite3_post_alloc_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
            or float(m["suite3_peak_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
            or float(m["suite3_post_alloc_nvml_used_mib"])
            > float(m["suite3_peak_nvml_used_mib"])
            or float(m["suite3_post_alloc_nvml_free_mib"]) <= 0.0
            or float(m["suite3_peak_nvml_free_mib"]) <= 0.0
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E51 report violates Suite 3 gate")
    else:
        if (
            int(m["num_sm"]) != T4_NUM_SM
            or m["ptxas_all_zero_spill"] is not True
            or int(m["ptxas_total_kernels"]) != len(_E52_EXPECTED_PTXAS_KERNELS)
            or int(m["ptxas_zero_spill_kernels"]) != int(m["ptxas_total_kernels"])
            or int(m["ptxas_total_spill_bytes"]) != 0
            or m["runtime_all_zero_local_mem"] is not True
            or int(m["runtime_total_kernels"]) != len(_E52_EXPECTED_RUNTIME_KERNELS)
            or int(m["runtime_zero_local_mem_kernels"])
            != int(m["runtime_total_kernels"])
            or int(m["runtime_total_local_bytes"]) != 0
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E52 report violates build gate")
        if (
            float(m["suite1_lop3_max_err"]) != 0.0
            or float(m["suite1_k1v2_deq_k_cos"]) < 0.99999
            or float(m["suite1_k1v2_deq_v_cos"]) < 0.999999
            or m["suite1_all_4_formats_cos_ge_0p999998"] is not True
            or int(m["suite1_exactness_pass_cells"])
            != int(m["suite1_exactness_total_cells"])
            or int(m["suite1_exactness_total_cells"]) != 24
            or float(m["suite1_exactness_min_cosine"]) < 0.999998
            or int(m["suite1_neg_controls_count"]) != 8
            or m["suite1_neg_controls_degraded"] is not True
            or float(m["suite1_neg_controls_max_cos"]) >= 0.5
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E52 report violates Suite 1 gate")
        if (
            int(m["suite2_total_real_layers"]) != EXPECTED_TOTAL_REAL_LAYERS
            or not (20.0 <= float(m["suite2_pooled_v2_nll_share_pct"]) <= 65.0)
            or not (20.0 <= float(m["suite2_pooled_v2_niah_share_pct"]) <= 65.0)
            or float(m["suite2_pooled_v2_nll_p_wilc"]) >= 0.01
            or float(m["suite2_pooled_k2_nll_p_wilc"]) >= 0.01
            or float(m["suite2_pooled_v2_niah_p_mcnemar"]) >= 0.05
            or float(m["suite2_pooled_k2_niah_p_mcnemar"]) >= 0.05
            or int(m["suite2_niah_combined_n"]) != 48
            or int(m["suite2_niah_combined_hetero_25_50_25_top"]) != 48
            or int(m["suite2_niah_combined_hetero_50_50_top"]) != 48
            or int(m["suite2_niah_combined_hetero_64b"]) != 48
            or int(m["suite2_niah_combined_50_50_top_vs_bot_b_only"]) != 0
            or float(m["suite2_niah_combined_50_50_top_vs_bot_p"]) >= 0.01
            or int(m["suite2_ppl_pooled_25_50_25_vs_k2v2_wins_a"]) >= 8
            or float(m["suite2_ppl_pooled_25_50_25_vs_k2v2_p_wilc"]) >= 0.05
            or int(m["suite2_ppl_pooled_50_50_vs_k2v2_wins_a"]) != 0
            or float(m["suite2_ppl_pooled_50_50_vs_k2v2_p_wilc"]) >= 0.001
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E52 report violates Suite 2 gate")
        v2_nll_share = float(m["suite2_pooled_v2_nll_share_pct"])
        k2_nll_share = float(m["suite2_pooled_k2_nll_share_pct"])
        v2_niah_share = float(m["suite2_pooled_v2_niah_share_pct"])
        k2_niah_share = float(m["suite2_pooled_k2_niah_share_pct"])
        k1v1_comb = int(m["suite2_niah_combined_k1v1_cn_g90"])
        k2v2_comb = int(m["suite2_niah_combined_uniform_k2v2"])
        h50_top = int(m["suite2_niah_combined_hetero_50_50_top"])
        h50_bot = int(m["suite2_niah_combined_hetero_50_50_bot"])
        a_only_50 = int(m["suite2_niah_combined_50_50_top_vs_bot_a_only"])
        niah_gap_tot = k2v2_comb - k1v1_comb
        k1v2_share_ok = False
        if 0 <= k1v1_comb < k2v2_comb <= 48:
            for k1v2_cand in range(k1v1_comb + 1, k2v2_comb):
                if (
                    math.isclose(
                        v2_niah_share,
                        100.0 * (k1v2_cand - k1v1_comb) / niah_gap_tot,
                        abs_tol=1e-9,
                        rel_tol=0.0,
                    )
                    and _is_feasible_mcnemar_p(
                        k1v2_cand,
                        k1v1_comb,
                        48,
                        float(m["suite2_pooled_v2_niah_p_mcnemar"]),
                        require_a_gt_b=True,
                    )
                    and _is_feasible_mcnemar_p(
                        k2v2_comb,
                        k1v2_cand,
                        48,
                        float(m["suite2_pooled_k2_niah_p_mcnemar"]),
                        require_a_gt_b=True,
                    )
                ):
                    k1v2_share_ok = True
                    break
        if (
            not math.isclose(
                v2_nll_share + k2_nll_share, 100.0, abs_tol=1e-9, rel_tol=0.0
            )
            or not math.isclose(
                v2_niah_share + k2_niah_share, 100.0, abs_tol=1e-9, rel_tol=0.0
            )
            or not k1v2_share_ok
            or not (0 <= h50_bot < h50_top)
            or a_only_50 != h50_top - h50_bot
            or not math.isclose(
                float(m["suite2_niah_combined_50_50_top_vs_bot_p"]),
                mcnemar_exact_two_sided_p(a_only_50, 0),
                abs_tol=1e-12,
                rel_tol=0.0,
            )
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E52 report violates Suite 2 gate")
        if (
            float(m["suite3a_hetero_25_50_25_m1_delta_pct"]) <= 0.0
            or float(m["suite3a_hetero_25_50_25_m16sp_delta_pct"]) <= 0.0
            or float(m["suite3a_hetero_50_50_m1_delta_pct"]) <= 0.0
            or float(m["suite3a_hetero_50_50_m16sp_delta_pct"]) <= 0.0
            or not math.isclose(
                float(m["suite3a_hetero_25_50_25_m1_delta_pct"]),
                100.0
                * (
                    float(m["suite3a_uniform_k2v2_m1_tok_s"])
                    / float(m["suite3a_hetero_25_50_25_m1_tok_s"])
                    - 1.0
                ),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3a_hetero_25_50_25_m16sp_delta_pct"]),
                100.0
                * (
                    float(m["suite3a_uniform_k2v2_m16sp_tok_s"])
                    / float(m["suite3a_hetero_25_50_25_m16sp_tok_s"])
                    - 1.0
                ),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3a_hetero_50_50_m1_delta_pct"]),
                100.0
                * (
                    float(m["suite3a_uniform_k2v2_m1_tok_s"])
                    / float(m["suite3a_hetero_50_50_m1_tok_s"])
                    - 1.0
                ),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3a_hetero_50_50_m16sp_delta_pct"]),
                100.0
                * (
                    float(m["suite3a_uniform_k2v2_m16sp_tok_s"])
                    / float(m["suite3a_hetero_50_50_m16sp_tok_s"])
                    - 1.0
                ),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or m["suite3b_residency_label"] != "live_32l_synthetic_residency"
            or m["suite3b_achieved_label"] != "768K"
            or m["suite3b_fits_768k_live_t4"] is not True
            or not math.isclose(
                float(m["suite3b_avg_bytes_per_kv"]),
                float(BYTES_PER_KV_K1V2),
                abs_tol=1e-9,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3b_kv_cold_32l_gib"]),
                LLAMA3_LAYERS
                * LLAMA3_KV_HEADS
                * SEQ_LEN_768K
                * BYTES_PER_KV_K1V2
                / float(1 << 30),
                abs_tol=1e-6,
                rel_tol=0.0,
            )
            or abs(
                float(m["suite3b_post_alloc_nvml_used_mib"])
                + float(m["suite3b_post_alloc_nvml_free_mib"])
                - T4_MEMORY_TOTAL_MIB
            )
            > 1.15
            or float(m["suite3b_post_alloc_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
            or float(m["suite3b_peak_nvml_used_mib"]) >= T4_MEMORY_TOTAL_MIB
            or float(m["suite3b_post_alloc_nvml_used_mib"])
            > float(m["suite3b_peak_nvml_used_mib"])
            or float(m["suite3b_post_alloc_nvml_free_mib"]) <= 0.0
            or not math.isclose(
                float(m["suite3b_excluded_fp16_embeddings_mib"]),
                FP16_UNTIED_COMBINED_MIB,
                abs_tol=0.5,
                rel_tol=0.0,
            )
            or not math.isclose(
                float(m["suite3b_projected_with_fp16_embeddings_mib"]),
                float(m["suite3b_post_alloc_nvml_used_mib"])
                + float(m["suite3b_excluded_fp16_embeddings_mib"]),
                abs_tol=0.25,
                rel_tol=0.0,
            )
            or float(m["suite3b_projected_with_fp16_embeddings_mib"])
            <= T4_MEMORY_TOTAL_MIB
        ):
            _fail("REPORT_SEAL_MISMATCH", "PASS E52 report violates Suite 3 gate")


def _verify_report_seal(
    report: Mapping[str, Any], *, require_present: bool, require_paired: bool = False
) -> None:
    """Authenticate paired or single report seal, schema, hardware, PASS gates, holds, and caveats."""
    if not isinstance(report, Mapping):
        _fail("NOT_OBJECT", "report must be a mapping")
    try:
        if "report_sha256" in report:
            seal = _req_sha256(report, "report_sha256", "report")
            expected = canonical_sha256(report, "report_sha256")
            if not hmac.compare_digest(seal, expected):
                _fail("REPORT_SEAL_MISMATCH", "report_sha256 mismatch")
        elif require_present:
            _fail("REPORT_SEAL_MISMATCH", "report missing report_sha256")
    except (ValidationError, TypeError, ValueError, OverflowError) as exc:
        detail = exc.detail if isinstance(exc, ValidationError) else str(exc)
        _fail("REPORT_SEAL_MISMATCH", detail)
    if not require_present:
        return

    schema = report.get("schema_version")
    if not isinstance(schema, str) or schema not in (
        REPORT_SCHEMA,
        SINGLE_REPORT_SCHEMA,
    ):
        _fail("REPORT_SEAL_MISMATCH", f"invalid schema_version {schema!r}")
    if require_paired and schema != REPORT_SCHEMA:
        _fail("REPORT_SEAL_MISMATCH", f"paired REPORT_SCHEMA required, got {schema!r}")
    req_rep_keys = (
        _PAIRED_REPORT_REQUIRED_KEYS
        if schema == REPORT_SCHEMA
        else _SINGLE_REPORT_REQUIRED_KEYS
    )
    if frozenset(report.keys()) != req_rep_keys:
        missing = sorted(req_rep_keys - frozenset(report.keys()))
        extra = sorted(frozenset(report.keys()) - req_rep_keys)
        _fail(
            "REPORT_SEAL_MISMATCH",
            f"report keys invalid (missing={missing}, extra={extra})",
        )
    if report.get("mode") != MODE:
        _fail("REPORT_SEAL_MISMATCH", f"invalid mode {report.get('mode')!r}")
    if (
        report.get("live_gpu_activation") is not False
        or not _is_exact_zero_number(report.get("fleet_watt_credit_w"))
        or not _is_exact_zero_number(report.get("speculative_watt_credit_w"))
    ):
        _fail("REPORT_SEAL_MISMATCH", "policy flags invalid")

    holds_raw = report.get("holds")
    if (
        not isinstance(holds_raw, list)
        or any(not isinstance(h, str) or h not in ALL_HOLD_CODES for h in holds_raw)
        or holds_raw != sorted(set(holds_raw))
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.holds invalid")
    exp_verdict = "PASS" if not holds_raw else "HOLD"
    if report.get("verdict") != exp_verdict:
        _fail("REPORT_SEAL_MISMATCH", "report.verdict disagrees with holds")

    caveats_raw = report.get("caveats")
    if (
        not isinstance(caveats_raw, list)
        or not caveats_raw
        or any(not isinstance(c, str) for c in caveats_raw)
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.caveats missing or invalid")

    try:
        if schema == SINGLE_REPORT_SCHEMA:
            exp_id = report.get("experiment")
            if not isinstance(exp_id, str):
                _fail("REPORT_SEAL_MISMATCH", f"unknown experiment {exp_id!r}")
            if exp_id == E51_EXPERIMENT_ID:
                exp_key = "e51"
                allowed_h = E51_ALL_HOLD_CODES
                allowed_src = _E51_VALID_SCRIPT_SHA_SOURCES
            elif exp_id == E52_EXPERIMENT_ID:
                exp_key = "e52"
                allowed_h = E52_ALL_HOLD_CODES
                allowed_src = _E52_VALID_SCRIPT_SHA_SOURCES
            else:
                _fail("REPORT_SEAL_MISMATCH", f"unknown experiment {exp_id!r}")
            if any(h not in allowed_h for h in holds_raw):
                _fail("REPORT_SEAL_MISMATCH", "foreign hold code in single report")
            status_val = report.get("status")
            if not _is_valid_ascii_nonempty(status_val) or (
                exp_verdict == "PASS" and status_val != "OK"
            ):
                _fail("REPORT_SEAL_MISMATCH", f"report.status invalid: {status_val!r}")
            ts_val = report.get("timestamp_utc")
            if not isinstance(ts_val, str) or _UTC_RE.fullmatch(ts_val) is None:
                _fail("REPORT_SEAL_MISMATCH", "report.timestamp_utc invalid")
            datetime.strptime(ts_val, "%Y-%m-%dT%H:%M:%SZ")
            if not _is_finite_number(report.get("total_wall_s"), lo=0.01, hi=1e6):
                _fail("REPORT_SEAL_MISMATCH", "report.total_wall_s out of domain")
            for sha_key in ("receipt_sha256", "script_sha256", "cuda_source_sha256"):
                if not _is_valid_sha256_str(report.get(sha_key)):
                    _fail("REPORT_SEAL_MISMATCH", f"report.{sha_key} invalid")
            opt_fsha = report.get("receipt_file_sha256")
            if opt_fsha is not None and not _is_valid_sha256_str(opt_fsha):
                _fail("REPORT_SEAL_MISMATCH", "report.receipt_file_sha256 invalid")
            script_src_val = report.get("script_sha256_source")
            if not isinstance(script_src_val, str) or script_src_val not in allowed_src:
                _fail("REPORT_SEAL_MISMATCH", "script_sha256_source invalid")
            _verify_report_metadata(
                exp_key,
                report.get("software"),
                report.get("dataset"),
                report.get("models"),
                require_pass_match=(exp_verdict == "PASS"),
            )
            _verify_hw_snap_structure(
                report.get("hardware_start"),
                "hardware_start",
                require_pass_t4=(exp_verdict == "PASS"),
            )
            _verify_hw_snap_structure(
                report.get("hardware_end"),
                "hardware_end",
                require_pass_t4=(exp_verdict == "PASS"),
            )
            m = report.get("metrics")
            if not isinstance(m, Mapping):
                _fail("REPORT_SEAL_MISMATCH", "metrics invalid")
            _verify_single_metrics_bounds(
                exp_key,
                m,
                exp_verdict=exp_verdict,
                expected_cuda_src_sha256=str(report["cuda_source_sha256"]),
            )
            if exp_key == "e52" and exp_verdict == "PASS":
                _verify_e52_pass_models_vs_metrics(report["models"], m)
            exp_caveats = _build_single_caveats(exp_key, exp_verdict, report, holds_raw)
        else:
            for flag in ("manifest_verified", "root_sha256sums_verified"):
                if not isinstance(report.get(flag), bool):
                    _fail("REPORT_SEAL_MISMATCH", f"report.{flag} must be bool")
            e51_r = report.get("e51")
            e52_r = report.get("e52")
            if not isinstance(e51_r, Mapping) or not isinstance(e52_r, Mapping):
                _fail("REPORT_SEAL_MISMATCH", "paired report missing e51/e52")
            _verify_report_seal(e51_r, require_present=True)
            _verify_report_seal(e52_r, require_present=True)
            if (
                e51_r.get("schema_version") != SINGLE_REPORT_SCHEMA
                or e52_r.get("schema_version") != SINGLE_REPORT_SCHEMA
                or e51_r.get("experiment") != E51_EXPERIMENT_ID
                or e52_r.get("experiment") != E52_EXPERIMENT_ID
            ):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    "sub-reports must be E51 and E52 SINGLE_REPORT_SCHEMA",
                )
            union_h = sorted(set(e51_r["holds"]) | set(e52_r["holds"]))
            if holds_raw != union_h:
                _fail("REPORT_SEAL_MISMATCH", "paired holds != union of e51/e52 holds")
            xref = report.get("cross_receipt_consistency")
            if (
                not isinstance(xref, Mapping)
                or frozenset(xref.keys()) != _XREF_REQUIRED_KEYS
                or xref.get("shared_dataset_exact_match") is not True
                or xref.get("shared_sigma_perp_rankings_exact_match") is not True
                or not _is_finite_number(
                    xref.get("max_sigma_perp_abs_diff"), lo=0.0, hi=1e-9
                )
                or not _is_finite_number(
                    xref.get("max_shared_ppl_abs_diff"), lo=0.0, hi=1e-7
                )
                or not _is_finite_number(
                    xref.get("max_shared_per_window_nll_abs_diff"), lo=0.0, hi=1e-9
                )
            ):
                _fail("REPORT_SEAL_MISMATCH", "cross_receipt_consistency invalid")
            exp_caveats = _build_paired_caveats(exp_verdict, report, holds_raw)
    except ValidationError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        _fail("REPORT_SEAL_MISMATCH", f"report invalid: {exc}")

    if list(caveats_raw) != exp_caveats:
        _fail("REPORT_SEAL_MISMATCH", "report.caveats disagrees with report body")


# ---------------------------------------------------------------- manifest checks
def _normalize_prose(text: str) -> str:
    """NFKC + zero-width strip + symbol/number fold in strict O(n) time (no regexes)."""
    norm = unicodedata.normalize("NFKC", text)
    folded: list[str] = []
    for ch in norm:
        if ch in _MANIFEST_ZERO_WIDTH_SET:
            continue
        if ch in _MANIFEST_UNICODE_SPACE_SET or ch in (" ", "\t"):
            if folded and folded[-1] != " ":
                folded.append(" ")
        elif ch in ("\u2212", "\ufe63", "\uff0d", "\u2010", "\u2011"):
            folded.append("-")
        elif ch in ("\uff05", "\ufe6a"):
            folded.append("%")
        elif ch in ("\u2044", "\u2215", "\uff0f"):
            folded.append("/")
        elif ch in ("\ufe62", "\uff0b"):
            folded.append("+")
        elif ch == "\u2192":
            folded.append("->")
        elif ch == "\u00d7":
            folded.append("x")
        elif ch.isdecimal() and not ch.isascii():
            folded.append(str(unicodedata.digit(ch)))
        else:
            folded.append(ch)
    s = "".join(folded)
    n = len(s)
    out: list[str] = []
    for i, ch in enumerate(s):
        if (
            ch == "\u2013"
            and i > 0
            and (s[i - 1].isspace() or s[i - 1] in "(,[")
            and i + 1 < n
            and "0" <= s[i + 1] <= "9"
        ):
            out.append("-")
        elif (
            ch == ","
            and i > 0
            and "0" <= s[i - 1] <= "9"
            and i + 3 < n
            and "0" <= s[i + 1] <= "9"
            and "0" <= s[i + 2] <= "9"
            and "0" <= s[i + 3] <= "9"
            and (i + 4 == n or not ("0" <= s[i + 4] <= "9"))
        ):
            continue
        else:
            out.append(ch)
    return "".join(out)


def _check_manifest_prose(
    manifest: Mapping[str, Any], m51: Mapping[str, Any], m52: Mapping[str, Any]
) -> None:
    title = _normalize_prose(_req_str(manifest, "title", "$manifest"))
    if _MANIFEST_TITLE_FORBIDDEN_RE.search(title) is not None:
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

    allowed_ptx = {
        (int(m51["ptxas_zero_spill_kernels"]), int(m51["ptxas_total_kernels"])),
        (int(m52["ptxas_zero_spill_kernels"]), int(m52["ptxas_total_kernels"])),
    }
    allowed_rt = {
        (int(m51["runtime_zero_local_mem_kernels"]), int(m51["runtime_total_kernels"])),
        (int(m52["runtime_zero_local_mem_kernels"]), int(m52["runtime_total_kernels"])),
    }
    for where, text in prose_blobs:
        for match in _PROSE_PTXAS_RE.finditer(text):
            if (int(match.group(1)), int(match.group(2))) not in allowed_ptx:
                _fail("MANIFEST_MISMATCH", f"{where}: PTXAS claim {match.group(0)!r}")
        for match in _PROSE_RUNTIME_RE.finditer(text):
            if (int(match.group(1)), int(match.group(2))) not in allowed_rt:
                _fail("MANIFEST_MISMATCH", f"{where}: runtime claim {match.group(0)!r}")
        for match in _PROSE_E51_PTXAS_RE.finditer(text):
            if (int(match.group(1)), int(match.group(2))) != (25, 25):
                _fail(
                    "MANIFEST_MISMATCH", f"{where}: E51 PTXAS claim {match.group(0)!r}"
                )
        for match in _PROSE_E52_PTXAS_RE.finditer(text):
            if (int(match.group(1)), int(match.group(2))) != (30, 30):
                _fail(
                    "MANIFEST_MISMATCH", f"{where}: E52 PTXAS claim {match.group(0)!r}"
                )
        for match in _PROSE_BYTES_PER_KV_RE.finditer(text):
            if float(match.group(1)) not in _ALLOWED_B_PER_KV:
                _fail("MANIFEST_MISMATCH", f"{where}: B/kv claim {match.group(0)!r}")
        for match in _PROSE_EXCL_EMB_RE.finditer(text):
            if not math.isclose(
                float(match.group(1)),
                FP16_UNTIED_COMBINED_MIB,
                abs_tol=0.1,
                rel_tol=0.0,
            ):
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}: excluded embeddings claim {match.group(0)!r}",
                )
        for match in _PROSE_WATT_CREDIT_RE.finditer(text):
            if float(match.group(1)) != 0.0:
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}: non-zero watt credit claim {match.group(0)!r}",
                )
        for match in _PROSE_REAL_LAYERS_RE.finditer(text):
            if int(match.group(1)) != EXPECTED_TOTAL_REAL_LAYERS:
                _fail("MANIFEST_MISMATCH", f"{where}: layers claim {match.group(0)!r}")
        for match in _PROSE_E51_TOP25_NIAH_RE.finditer(text):
            if (int(match.group(1)), int(match.group(2))) != (
                int(m51["suite2_niah_combined_top25"]),
                48,
            ):
                _fail("MANIFEST_MISMATCH", f"{where}: E51 top25 NIAH mismatch")
        for match in _PROSE_E52_K1V1_NIAH_RE.finditer(text):
            if (int(match.group(1)), int(match.group(2))) != (
                int(m52["suite2_niah_combined_k1v1_cn_g90"]),
                48,
            ):
                _fail("MANIFEST_MISMATCH", f"{where}: E52 k1v1 NIAH mismatch")

    joined_cross = _normalize_prose(
        " ".join(str(v) for v in cross.values() if isinstance(v, str))
    )
    for token in ("53.14", "54.67", "0.05469", "0.00131", "27/48", "21/48", "2004.0"):
        if token not in joined_cross:
            _fail(
                "MANIFEST_MISMATCH",
                f"$manifest.cross_references missing required precision disclosure token {token!r}",
            )


def validate_bundle_manifest(
    manifest: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    e51_file_bytes: int | None = None,
    e52_file_bytes: int | None = None,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
) -> None:
    """Cross-check ``BUNDLE_MANIFEST.json`` against a sealed paired Bundle 20 report."""
    _verify_report_seal(report, require_present=True, require_paired=True)
    if not isinstance(manifest, Mapping):
        _fail("NOT_OBJECT", "manifest must be a mapping")
    _scan_doc(manifest, "$manifest")

    if _req_str(manifest, "schema", "$manifest") != MANIFEST_SCHEMA:
        _fail("MANIFEST_MISMATCH", "manifest.schema mismatch")
    if _req_str(manifest, "bundle_id", "$manifest") != EXPECTED_BUNDLE_ID:
        _fail("MANIFEST_MISMATCH", "manifest.bundle_id mismatch")
    _req_utc(manifest, "generated_utc", "$manifest")

    policy = _req_dict(manifest, "policy", "$manifest")
    if (
        _req_str(policy, "classification", "$manifest.policy")
        != "PUBLIC_REPRODUCIBILITY_BUNDLE"
        or _req_str(policy, "license", "$manifest.policy") != "Apache-2.0"
    ):
        _fail("MANIFEST_MISMATCH", "manifest.policy mismatch")
    if _req_list(manifest, "bundle_documents", "$manifest") != [
        BUNDLED_MANIFEST_NAME,
        BUNDLED_README_NAME,
    ]:
        _fail("MANIFEST_MISMATCH", "manifest.bundle_documents unexpected")

    raw_list = _req_list(manifest, "raw_receipts", "$manifest")
    if len(raw_list) != 2 or any(not isinstance(e, Mapping) for e in raw_list):
        _fail("MANIFEST_MISMATCH", "manifest.raw_receipts must contain 2 entries")
    by_name: dict[str, Mapping[str, Any]] = {}
    for entry in raw_list:
        fn = _req_str(entry, "filename", "$manifest.raw_receipts")
        if fn in by_name:
            _fail("MANIFEST_MISMATCH", f"duplicate raw_receipts entry {fn!r}")
        by_name[fn] = entry
    expected_entries = (
        (
            BUNDLED_E51_RECEIPT_NAME,
            report["e51"],
            e51_file_bytes,
            EXPECTED_E51_UNBUNDLED_SCRIPT_SHA256,
        ),
        (
            BUNDLED_E52_RECEIPT_NAME,
            report["e52"],
            e52_file_bytes,
            EXPECTED_E52_UNBUNDLED_SCRIPT_SHA256,
        ),
    )
    for fname, sub_rep, act_bytes, exp_script_sha in expected_entries:
        rec = by_name.get(fname)
        if rec is None:
            _fail("MANIFEST_MISMATCH", f"missing raw_receipts entry for {fname}")
        rwhere = f"$manifest.raw_receipts[{fname}]"
        if _req_str(rec, "bundled_path", rwhere) != f"receipts/{fname}":
            _fail("MANIFEST_MISMATCH", f"{rwhere}.bundled_path mismatch")
        rb = _req_int(rec, "bytes", rwhere, lo=1)
        if act_bytes is not None and rb != act_bytes:
            _fail("MANIFEST_MISMATCH", f"{rwhere}.bytes mismatch")
        if _req_int(rec, "original_verbatim_bytes", rwhere, lo=1) != rb:
            _fail("MANIFEST_MISMATCH", f"{rwhere}.original_verbatim_bytes mismatch")
        rsha = _req_sha256(rec, "sha256", rwhere)
        osha = _req_sha256(rec, "original_verbatim_file_sha256", rwhere)
        if sub_rep["receipt_file_sha256"] is not None:
            _check_pin(f"{rwhere}.sha256", str(sub_rep["receipt_file_sha256"]), rsha)
            _check_pin(f"{rwhere}.orig_sha", str(sub_rep["receipt_file_sha256"]), osha)
        _check_pin(
            f"{rwhere}.embedded_receipt_sha256",
            str(sub_rep["receipt_sha256"]),
            _req_sha256(rec, "embedded_receipt_sha256", rwhere),
        )
        _check_pin(
            f"{rwhere}.recorded_cuda_source_sha256",
            str(sub_rep["cuda_source_sha256"]),
            _req_sha256(rec, "recorded_cuda_source_sha256", rwhere),
        )
        _check_pin(
            f"{rwhere}.recorded_receipt_script_sha256",
            str(sub_rep["script_sha256"]),
            _req_sha256(rec, "recorded_receipt_script_sha256", rwhere),
        )
        _check_pin(
            f"{rwhere}.recorded_script_sha256",
            exp_script_sha,
            _req_sha256(rec, "recorded_script_sha256", rwhere),
        )
        if _req_str(rec, "recorded_script_sha256_source", rwhere) != str(
            sub_rep["script_sha256_source"]
        ):
            _fail("MANIFEST_MISMATCH", f"{rwhere}.recorded_script_sha256_source")
        if _req_list(rec, "redacted_fields", rwhere) != []:
            _fail("MANIFEST_MISMATCH", f"{rwhere}.redacted_fields must be empty")

    rd = _req_dict(manifest, "readme_document", "$manifest")
    rd_b = _req_int(rd, "bytes", "$manifest.readme_document", lo=1)
    rd_s = _req_sha256(rd, "sha256", "$manifest.readme_document")
    if _req_str(rd, "bundled_path", "$manifest.readme_document") != BUNDLED_README_NAME:
        _fail("MANIFEST_MISMATCH", "readme_document.bundled_path mismatch")
    if readme_path is not None:
        as_, ab_, _ = load_file_sha256(readme_path)
        if ab_ != rd_b or not hmac.compare_digest(as_, rd_s):
            _fail("MANIFEST_MISMATCH", "README.md bytes/sha256 mismatch")

    an = _req_dict(manifest, "companion_analyzer", "$manifest")
    if (
        _req_str(an, "repo_relative_path", "$manifest.companion_analyzer")
        != COMPANION_ANALYZER_REL.as_posix()
        or _req_str(an, "test_suite", "$manifest.companion_analyzer")
        != COMPANION_TEST_SUITE_REL.as_posix()
    ):
        _fail("MANIFEST_MISMATCH", "companion_analyzer paths mismatch")
    an_b = _req_int(an, "bytes", "$manifest.companion_analyzer", lo=1)
    an_s = _req_sha256(an, "sha256", "$manifest.companion_analyzer")
    if analyzer_path is not None:
        as_, ab_, _ = load_file_sha256(analyzer_path)
        if ab_ != an_b or not hmac.compare_digest(as_, an_s):
            _fail("MANIFEST_MISMATCH", "companion analyzer bytes/sha256 mismatch")
    ts_b = _req_int(an, "test_suite_bytes", "$manifest.companion_analyzer", lo=1)
    ts_s = _req_sha256(an, "test_suite_sha256", "$manifest.companion_analyzer")
    if test_suite_path is not None:
        as_, ab_, _ = load_file_sha256(test_suite_path)
        if ab_ != ts_b or not hmac.compare_digest(as_, ts_s):
            _fail("MANIFEST_MISMATCH", "test suite bytes/sha256 mismatch")

    m51, m52 = report["e51"]["metrics"], report["e52"]["metrics"]
    hm = _req_dict(manifest, "headline_verified_metrics", "$manifest")
    if not _is_exact_zero_number(hm.get("fleet_watt_credit_w")) or not (
        _is_exact_zero_number(hm.get("speculative_watt_credit_w"))
    ):
        _fail("MANIFEST_MISMATCH", "headline watt credits must be exact 0.0")
    for k, exp in (
        ("e51_ptxas_zero_spill_kernels", m51["ptxas_zero_spill_kernels"]),
        ("e51_runtime_zero_local_mem_kernels", m51["runtime_zero_local_mem_kernels"]),
        ("e51_niah_combined_top25", m51["suite2_niah_combined_top25"]),
        ("e51_niah_combined_bottom25", m51["suite2_niah_combined_bottom25"]),
        ("e51_niah_combined_cn_g90", m51["suite2_niah_combined_cn_g90"]),
        ("e52_ptxas_zero_spill_kernels", m52["ptxas_zero_spill_kernels"]),
        ("e52_runtime_zero_local_mem_kernels", m52["runtime_zero_local_mem_kernels"]),
        ("e52_niah_combined_k1v1_cn_g90", m52["suite2_niah_combined_k1v1_cn_g90"]),
        (
            "e52_niah_combined_hetero_25_50_25_top",
            m52["suite2_niah_combined_hetero_25_50_25_top"],
        ),
        (
            "e52_niah_combined_hetero_50_50_top",
            m52["suite2_niah_combined_hetero_50_50_top"],
        ),
        ("e52_niah_combined_hetero_64b", m52["suite2_niah_combined_hetero_64b"]),
        ("total_real_layers", m51["suite2_total_real_layers"]),
    ):
        if _req_int(hm, k, "$manifest.headline_verified_metrics") != int(exp):
            _fail("MANIFEST_MISMATCH", f"headline.{k} mismatch")

    for k, exp, tol in (
        (
            "e51_suite3_post_alloc_nvml_used_mib",
            m51["suite3_post_alloc_nvml_used_mib"],
            0.01,
        ),
        ("e51_suite3_m1_live_tok_s", m51["suite3_m1_live_tok_s"], 0.01),
        ("e51_suite3_m16_live_tok_s", m51["suite3_m16_live_tok_s"], 0.01),
        ("e52_pooled_v2_nll_share_pct", m52["suite2_pooled_v2_nll_share_pct"], 0.01),
        ("e52_pooled_v2_niah_share_pct", m52["suite2_pooled_v2_niah_share_pct"], 0.01),
        (
            "e52_suite3b_post_alloc_nvml_used_mib",
            m52["suite3b_post_alloc_nvml_used_mib"],
            0.01,
        ),
        ("e52_suite3b_m1_live_tok_s", m52["suite3b_m1_live_tok_s"], 0.01),
        ("e52_suite3b_m16sp_live_tok_s", m52["suite3b_m16sp_live_tok_s"], 0.01),
        ("excluded_fp16_embeddings_mib", FP16_UNTIED_COMBINED_MIB, 0.01),
    ):
        if not math.isclose(
            _req_float(hm, k, "$manifest.headline_verified_metrics"),
            float(exp),
            abs_tol=tol,
            rel_tol=0.0,
        ):
            _fail("MANIFEST_MISMATCH", f"headline.{k} mismatch")

    _check_manifest_prose(manifest, m51, m52)


# ---------------------------------------------------------------- top-level API
def _validate_e51_core(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    script_sha256_actual: str | None = None,
    expected_script_sha256: str | None = None,
    cuda_source_sha256_actual: str | None = None,
    expected_cuda_source_sha256: str | None = None,
    readme_sha256_actual: str | None = None,
    expected_readme_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "E51 receipt must be a mapping")
    _scan_doc(doc, "$e51")
    _req_exact_keys(doc, _E51_TOP_FIELDS, "$e51")
    holds: list[str] = []
    if _req_str(doc, "experiment", "$e51") != E51_EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"unexpected E51 experiment {doc['experiment']!r}")
    timestamp_utc = _req_utc(doc, "timestamp_utc", "$e51")
    if _req_bool(doc, "simulation_only", "$e51"):
        holds.append("E51_SIMULATION_ONLY")
    if _req_float(doc, "fleet_watt_credit_w", "$e51") != 0.0:
        _fail("WATT_CREDIT_NONZERO", "$e51.fleet_watt_credit_w != 0.0")
    status = _req_str(doc, "status", "$e51")
    if status != "OK":
        holds.append("E51_STATUS_NOT_OK")
    script_sha = _req_sha256(doc, "script_sha256", "$e51")
    script_sha_src = _req_str(doc, "script_sha256_source", "$e51")
    if script_sha_src not in _E51_VALID_SCRIPT_SHA_SOURCES:
        _fail("BAD_SCRIPT_SOURCE", f"unexpected E51 source {script_sha_src!r}")
    seal = _req_sha256(doc, "receipt_sha256", "$e51")
    if not hmac.compare_digest(canonical_sha256(doc, "receipt_sha256"), seal):
        _fail("BAD_SELF_SEAL", "E51 receipt_sha256 mismatch")

    sw = _req_dict(doc, "software", "$e51")
    _req_exact_keys(sw, _SOFTWARE_FIELDS, "$e51.software")
    sw_out = {k: _req_str(sw, k, "$e51.software") for k in sorted(_SOFTWARE_FIELDS)}
    hw_start = _validate_telemetry_snapshot(
        _req_dict(doc, "hardware_start", "$e51"),
        "$e51.hardware_start",
        holds,
        "E51",
        expect_native=False,
    )
    hw_end = _validate_telemetry_snapshot(
        _req_dict(doc, "hardware_end", "$e51"),
        "$e51.hardware_end",
        holds,
        "E51",
        expect_native=True,
    )
    wall_s = _req_float(doc, "total_wall_s", "$e51", lo=0.01, hi=1e6)
    build_m = _validate_build_and_spill(
        _req_dict(doc, "cuda_build_and_spill_proof", "$e51"),
        "$e51.cuda_build_and_spill_proof",
        "E51",
        _E51_EXPECTED_PTXAS_KERNELS,
        _E51_EXPECTED_RUNTIME_KERNELS,
        holds,
    )
    _verify_file_and_script_pins(
        "e51",
        script_sha=script_sha,
        script_sha_src=script_sha_src,
        cuda_sha=str(build_m["cuda_src_sha256"]),
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        seal=seal,
        expected_receipt_sha256=expected_receipt_sha256,
        script_sha256_actual=script_sha256_actual,
        expected_script_sha256=expected_script_sha256,
        cuda_source_sha256_actual=cuda_source_sha256_actual,
        expected_cuda_source_sha256=expected_cuda_source_sha256,
        readme_sha256_actual=readme_sha256_actual,
        expected_readme_sha256=expected_readme_sha256,
    )
    s1_m, s1_base = _validate_e51_suite1(
        _req_dict(doc, "suite1_unified_sm75_kernels", "$e51"), holds
    )
    s2_m, models_out, ds_out, s2_verdict, cross_ref = _validate_e51_suite2(
        _req_dict(doc, "suite2_real_llm_compiled_eval", "$e51"), holds
    )
    s3_m = _validate_e51_suite3(
        _req_dict(doc, "suite3_live_32l_768k_hetero_residency", "$e51"), s1_base, holds
    )
    _validate_e51_verdict_summary(
        _req_dict(doc, "verdict_summary", "$e51"), build_m, s1_m, s2_verdict, s3_m
    )

    unique_holds = sorted(set(holds))
    verdict = "PASS" if not unique_holds else "HOLD"
    body: dict[str, Any] = {
        "schema_version": SINGLE_REPORT_SCHEMA,
        "verdict": verdict,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "holds": unique_holds,
        "experiment": E51_EXPERIMENT_ID,
        "timestamp_utc": timestamp_utc,
        "status": status,
        "total_wall_s": wall_s,
        "receipt_file_sha256": receipt_file_sha256,
        "receipt_sha256": seal,
        "script_sha256": script_sha,
        "script_sha256_source": script_sha_src,
        "cuda_source_sha256": str(build_m["cuda_src_sha256"]),
        "software": sw_out,
        "hardware_start": hw_start,
        "hardware_end": hw_end,
        "models": models_out,
        "dataset": ds_out,
        "metrics": {**build_m, **s1_m, **s2_m, **s3_m},
    }
    body["caveats"] = _build_single_caveats("e51", verdict, body, unique_holds)
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    return body, ds_out, cross_ref


def validate_e51_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    script_sha256_actual: str | None = None,
    expected_script_sha256: str | None = None,
    cuda_source_sha256_actual: str | None = None,
    expected_cuda_source_sha256: str | None = None,
    readme_sha256_actual: str | None = None,
    expected_readme_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a standalone SILICON E51 receipt and return a sealed single report."""
    report, _, _ = _validate_e51_core(
        doc,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        script_sha256_actual=script_sha256_actual,
        expected_script_sha256=expected_script_sha256,
        cuda_source_sha256_actual=cuda_source_sha256_actual,
        expected_cuda_source_sha256=expected_cuda_source_sha256,
        readme_sha256_actual=readme_sha256_actual,
        expected_readme_sha256=expected_readme_sha256,
    )
    return report


def _validate_e52_core(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    script_sha256_actual: str | None = None,
    expected_script_sha256: str | None = None,
    cuda_source_sha256_actual: str | None = None,
    expected_cuda_source_sha256: str | None = None,
    readme_sha256_actual: str | None = None,
    expected_readme_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "E52 receipt must be a mapping")
    _scan_doc(doc, "$e52")
    _req_exact_keys(doc, _E52_TOP_FIELDS, "$e52")
    holds: list[str] = []
    if _req_str(doc, "experiment", "$e52") != E52_EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"unexpected E52 experiment {doc['experiment']!r}")
    timestamp_utc = _req_utc(doc, "timestamp_utc", "$e52")
    if _req_bool(doc, "simulation_only", "$e52"):
        holds.append("E52_SIMULATION_ONLY")
    if _req_float(doc, "fleet_watt_credit_w", "$e52") != 0.0:
        _fail("WATT_CREDIT_NONZERO", "$e52.fleet_watt_credit_w != 0.0")
    status = _req_str(doc, "status", "$e52")
    if status != "OK":
        holds.append("E52_STATUS_NOT_OK")
    script_sha = _req_sha256(doc, "script_sha256", "$e52")
    script_sha_src = _req_str(doc, "script_sha256_source", "$e52")
    if script_sha_src not in _E52_VALID_SCRIPT_SHA_SOURCES:
        _fail("BAD_SCRIPT_SOURCE", f"unexpected E52 source {script_sha_src!r}")
    seal = _req_sha256(doc, "receipt_sha256", "$e52")
    if not hmac.compare_digest(canonical_sha256(doc, "receipt_sha256"), seal):
        _fail("BAD_SELF_SEAL", "E52 receipt_sha256 mismatch")

    sw = _req_dict(doc, "software", "$e52")
    _req_exact_keys(sw, _SOFTWARE_FIELDS, "$e52.software")
    sw_out = {k: _req_str(sw, k, "$e52.software") for k in sorted(_SOFTWARE_FIELDS)}
    hw_start = _validate_telemetry_snapshot(
        _req_dict(doc, "hardware_start", "$e52"),
        "$e52.hardware_start",
        holds,
        "E52",
        expect_native=False,
    )
    hw_end = _validate_telemetry_snapshot(
        _req_dict(doc, "hardware_end", "$e52"),
        "$e52.hardware_end",
        holds,
        "E52",
        expect_native=True,
    )
    wall_s = _req_float(doc, "total_wall_s", "$e52", lo=0.01, hi=1e6)
    build_m = _validate_build_and_spill(
        _req_dict(doc, "cuda_build_and_spill_proof", "$e52"),
        "$e52.cuda_build_and_spill_proof",
        "E52",
        _E52_EXPECTED_PTXAS_KERNELS,
        _E52_EXPECTED_RUNTIME_KERNELS,
        holds,
    )
    _verify_file_and_script_pins(
        "e52",
        script_sha=script_sha,
        script_sha_src=script_sha_src,
        cuda_sha=str(build_m["cuda_src_sha256"]),
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        seal=seal,
        expected_receipt_sha256=expected_receipt_sha256,
        script_sha256_actual=script_sha256_actual,
        expected_script_sha256=expected_script_sha256,
        cuda_source_sha256_actual=cuda_source_sha256_actual,
        expected_cuda_source_sha256=expected_cuda_source_sha256,
        readme_sha256_actual=readme_sha256_actual,
        expected_readme_sha256=expected_readme_sha256,
    )
    s1_m = _validate_e52_suite1(
        _req_dict(doc, "suite1_unified_sm75_kernels", "$e52"), holds
    )
    s2_m, models_out, ds_out, s2_verdict, cross_ref = _validate_e52_suite2(
        _req_dict(doc, "suite2_real_llm_compiled_eval", "$e52"), holds
    )
    s3_m = _validate_e52_suite3(
        _req_dict(doc, "suite3_live_32l_residency_and_latency", "$e52"), hw_end, holds
    )
    _validate_e52_verdict_summary(
        _req_dict(doc, "verdict_summary", "$e52"), build_m, s1_m, s2_verdict, s3_m
    )

    unique_holds = sorted(set(holds))
    verdict = "PASS" if not unique_holds else "HOLD"
    body: dict[str, Any] = {
        "schema_version": SINGLE_REPORT_SCHEMA,
        "verdict": verdict,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "holds": unique_holds,
        "experiment": E52_EXPERIMENT_ID,
        "timestamp_utc": timestamp_utc,
        "status": status,
        "total_wall_s": wall_s,
        "receipt_file_sha256": receipt_file_sha256,
        "receipt_sha256": seal,
        "script_sha256": script_sha,
        "script_sha256_source": script_sha_src,
        "cuda_source_sha256": str(build_m["cuda_src_sha256"]),
        "software": sw_out,
        "hardware_start": hw_start,
        "hardware_end": hw_end,
        "models": models_out,
        "dataset": ds_out,
        "metrics": {**build_m, **s1_m, **s2_m, **s3_m},
    }
    body["caveats"] = _build_single_caveats("e52", verdict, body, unique_holds)
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    return body, ds_out, cross_ref


def validate_e52_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    script_sha256_actual: str | None = None,
    expected_script_sha256: str | None = None,
    cuda_source_sha256_actual: str | None = None,
    expected_cuda_source_sha256: str | None = None,
    readme_sha256_actual: str | None = None,
    expected_readme_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a standalone SILICON E52 receipt and return a sealed single report."""
    report, _, _ = _validate_e52_core(
        doc,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        script_sha256_actual=script_sha256_actual,
        expected_script_sha256=expected_script_sha256,
        cuda_source_sha256_actual=cuda_source_sha256_actual,
        expected_cuda_source_sha256=expected_cuda_source_sha256,
        readme_sha256_actual=readme_sha256_actual,
        expected_readme_sha256=expected_readme_sha256,
    )
    return report


def validate_bundle20(
    e51_doc: Mapping[str, Any],
    e52_doc: Mapping[str, Any],
    *,
    e51_file_sha256: str | None = None,
    e52_file_sha256: str | None = None,
    e51_file_bytes: int | None = None,
    e52_file_bytes: int | None = None,
    pin_archived: bool = False,
    expected_e51_file_sha256: str | None = None,
    expected_e51_receipt_sha256: str | None = None,
    expected_e51_script_sha256: str | None = None,
    expected_e51_cuda_source_sha256: str | None = None,
    e51_script_sha256_actual: str | None = None,
    e51_cuda_source_sha256_actual: str | None = None,
    expected_e52_file_sha256: str | None = None,
    expected_e52_receipt_sha256: str | None = None,
    expected_e52_script_sha256: str | None = None,
    expected_e52_cuda_source_sha256: str | None = None,
    e52_script_sha256_actual: str | None = None,
    e52_cuda_source_sha256_actual: str | None = None,
    manifest_doc: Mapping[str, Any] | None = None,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
    manifest_verified: bool = False,
    root_sha256sums_verified: bool = False,
) -> dict[str, Any]:
    """Validate paired SILICON E51 + E52 receipts with cross-receipt consistency."""
    e51_rep, e51_ds, e51_xref = _validate_e51_core(
        e51_doc,
        receipt_file_sha256=e51_file_sha256,
        expected_receipt_file_sha256=(
            EXPECTED_E51_RECEIPT_FILE_SHA256
            if pin_archived
            else expected_e51_file_sha256
        ),
        expected_receipt_sha256=(
            EXPECTED_E51_RECEIPT_SHA256 if pin_archived else expected_e51_receipt_sha256
        ),
        script_sha256_actual=e51_script_sha256_actual,
        expected_script_sha256=expected_e51_script_sha256,
        cuda_source_sha256_actual=e51_cuda_source_sha256_actual,
        expected_cuda_source_sha256=(
            EXPECTED_E51_CUDA_SOURCE_SHA256
            if pin_archived
            else expected_e51_cuda_source_sha256
        ),
    )
    e52_rep, e52_ds, e52_xref = _validate_e52_core(
        e52_doc,
        receipt_file_sha256=e52_file_sha256,
        expected_receipt_file_sha256=(
            EXPECTED_E52_RECEIPT_FILE_SHA256
            if pin_archived
            else expected_e52_file_sha256
        ),
        expected_receipt_sha256=(
            EXPECTED_E52_RECEIPT_SHA256 if pin_archived else expected_e52_receipt_sha256
        ),
        script_sha256_actual=e52_script_sha256_actual,
        expected_script_sha256=(
            EXPECTED_E52_UNBUNDLED_SCRIPT_SHA256
            if pin_archived
            else expected_e52_script_sha256
        ),
        cuda_source_sha256_actual=e52_cuda_source_sha256_actual,
        expected_cuda_source_sha256=(
            EXPECTED_E52_CUDA_SOURCE_SHA256
            if pin_archived
            else expected_e52_cuda_source_sha256
        ),
    )
    xref = _check_cross_receipt_consistency(e51_ds, e52_ds, e51_xref, e52_xref)
    holds = sorted(set(e51_rep["holds"]) | set(e52_rep["holds"]))
    verdict = "PASS" if not holds else "HOLD"
    body: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "verdict": verdict,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "manifest_verified": manifest_verified or (manifest_doc is not None),
        "root_sha256sums_verified": root_sha256sums_verified,
        "holds": holds,
        "cross_receipt_consistency": xref,
        "e51": e51_rep,
        "e52": e52_rep,
    }
    body["caveats"] = _build_paired_caveats(verdict, body, holds)
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    if manifest_doc is not None:
        validate_bundle_manifest(
            manifest_doc,
            body,
            e51_file_bytes=e51_file_bytes,
            e52_file_bytes=e52_file_bytes,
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
) -> dict[str, Any]:
    """Validate a Bundle 20 directory (with optional manifest and root SHA256SUMS)."""
    bdir = check_regular_directory(bundle_dir)
    rdir = check_regular_directory(bdir / "receipts")
    e51_doc, e51_sha, e51_bytes, _ = load_receipt(rdir / BUNDLED_E51_RECEIPT_NAME)
    e52_doc, e52_sha, e52_bytes, _ = load_receipt(rdir / BUNDLED_E52_RECEIPT_NAME)

    manifest_path = bdir / BUNDLED_MANIFEST_NAME
    manifest_doc: dict[str, Any] | None = None
    manifest_fsha: str | None = None
    readme_path: Path | None = None
    analyzer_path: Path | None = None
    test_suite_path: Path | None = None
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
            _verify_archived_bundle20_root(
                bdir.parent,
                e51_fsha=e51_sha,
                e52_fsha=e52_sha,
                manifest_fsha=manifest_fsha,
            )
        )

    return validate_bundle20(
        e51_doc,
        e52_doc,
        e51_file_sha256=e51_sha,
        e52_file_sha256=e52_sha,
        e51_file_bytes=e51_bytes,
        e52_file_bytes=e52_bytes,
        pin_archived=pin_archived,
        manifest_doc=manifest_doc,
        readme_path=readme_path,
        analyzer_path=analyzer_path,
        test_suite_path=test_suite_path,
        manifest_verified=manifest_doc is not None,
        root_sha256sums_verified=root_ok,
    )


def validate_archived_bundle20(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate archived Bundle 20 with all canonical digests and root SHA256SUMS locked."""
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
    """Compact pure-ASCII summary of a sealed paired or single Bundle 20 report."""
    _verify_report_seal(report, require_present=True)
    if report["schema_version"] == SINGLE_REPORT_SCHEMA:
        m = report["metrics"]
        lines = [
            f"SILICON {report['experiment']} {report['verdict']} [{report['mode']}]",
            (
                f"Build: PTXAS {m['ptxas_zero_spill_kernels']}/{m['ptxas_total_kernels']} "
                f"zero-spill | Runtime {m['runtime_zero_local_mem_kernels']}/"
                f"{m['runtime_total_kernels']} zero-local"
            ),
            f"Holds: {', '.join(report['holds']) or 'none'}",
        ]
        lines.extend(f"Caveat: {c}" for c in report["caveats"])
        lines.append(f"Report SHA-256: {report['report_sha256']}")
        return "\n".join(lines)

    m51 = report["e51"]["metrics"]
    m52 = report["e52"]["metrics"]
    lines = [
        f"SILICON BUNDLE 20 (E51 + E52) {report['verdict']} [{report['mode']}]",
        (
            f"E51: PTXAS {m51['ptxas_zero_spill_kernels']}/{m51['ptxas_total_kernels']} | "
            f"NIAH top25={m51['suite2_niah_combined_top25']}/48 vs "
            f"bot25={m51['suite2_niah_combined_bottom25']}/48 "
            f"(p={m51['suite2_niah_combined_top25_vs_bottom25_p']:.6f}) | "
            f"768K NVML={m51['suite3_post_alloc_nvml_used_mib']:.2f} MiB "
            f"(M1={m51['suite3_m1_live_tok_s']:.2f}, M16={m51['suite3_m16_live_tok_s']:.2f} tok/s)"
        ),
        (
            f"E52: PTXAS {m52['ptxas_zero_spill_kernels']}/{m52['ptxas_total_kernels']} | "
            f"V1->V2={m52['suite2_pooled_v2_nll_share_pct']:.2f}% NLL / "
            f"{m52['suite2_pooled_v2_niah_share_pct']:.2f}% NIAH | "
            f"NIAH 25/50/25={m52['suite2_niah_combined_hetero_25_50_25_top']}/48 | "
            f"768K 52B NVML={m52['suite3b_post_alloc_nvml_used_mib']:.2f} MiB "
            f"(M1={m52['suite3b_m1_live_tok_s']:.2f}, M16sp={m52['suite3b_m16sp_live_tok_s']:.2f} tok/s)"
        ),
        (
            f"Cross-receipt match: dataset=True, sigma_perp=True "
            f"(max_diff={report['cross_receipt_consistency']['max_sigma_perp_abs_diff']:.2e}), "
            f"shared_ppl_max_diff={report['cross_receipt_consistency']['max_shared_ppl_abs_diff']:.2e}"
        ),
        (
            f"Manifest: {report['manifest_verified']} | "
            f"Root SHA256SUMS: {report['root_sha256sums_verified']} | "
            f"Holds: {', '.join(report['holds']) or 'none'}"
        ),
    ]
    lines.extend(f"Caveat: {c}" for c in report["caveats"])
    lines.append(f"Report SHA-256: {report['report_sha256']}")
    return "\n".join(lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Pure-ASCII Markdown summary of a sealed paired or single Bundle 20 report."""
    _verify_report_seal(report, require_present=True)
    if report["schema_version"] == SINGLE_REPORT_SCHEMA:
        lines = [
            f"# {report['experiment']} Validation Report -- {report['verdict']}",
            "",
            f"- **Mode:** `{report['mode']}`",
            f"- **Holds:** `{', '.join(report['holds']) or 'none'}`",
            "",
            "## Caveats",
            "",
        ]
        lines.extend(f"- {c}" for c in report["caveats"])
        lines.extend(["", f"**Report SHA-256:** `{report['report_sha256']}`"])
        return "\n".join(lines)

    m51 = report["e51"]["metrics"]
    m52 = report["e52"]["metrics"]
    lines = [
        f"# Bundle 20 (SILICON E51 + E52) Validation Report -- {report['verdict']}",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Manifest Verified:** `{report['manifest_verified']}` | **Root SHA256SUMS:** `{report['root_sha256sums_verified']}`",
        f"- **Holds:** `{', '.join(report['holds']) or 'none'}`",
        "",
        "| Experiment | Zero-Spill | Key Confirmed | Key Falsified | Live 32L 768K NVML |",
        "|---|---|---|---|---|",
        (
            f"| E51 | {m51['ptxas_zero_spill_kernels']}/{m51['ptxas_total_kernels']} | "
            f"48 B/kv NIAH {m51['suite2_niah_combined_top25']}/48 vs {m51['suite2_niah_combined_bottom25']}/48 | "
            "PPL parity vs K2V2 (0/8 both models) | "
            f"{m51['suite3_post_alloc_nvml_used_mib']:.2f} MiB |"
        ),
        (
            f"| E52 | {m52['ptxas_zero_spill_kernels']}/{m52['ptxas_total_kernels']} | "
            f"V1->V2 {m52['suite2_pooled_v2_nll_share_pct']:.2f}% NLL & 48/48 NIAH | "
            f"68 B/kv PPL ({m52['suite2_ppl_pooled_25_50_25_vs_k2v2_wins_a']}/16) & 512K latency | "
            f"{m52['suite3b_post_alloc_nvml_used_mib']:.2f} MiB |"
        ),
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {c}" for c in report["caveats"])
    lines.extend(["", f"**Report SHA-256:** `{report['report_sha256']}`"])
    return "\n".join(lines)


# ---------------------------------------------------------------- atomic output
class _StagedWrite:
    __slots__ = (
        "backup_bytes",
        "backup_name",
        "committed",
        "dir_fd",
        "existed",
        "existing_id",
        "path",
        "rollback_failed",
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
        self.rollback_failed = False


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
    temp = f".silicon-e51-e52-{secrets.token_hex(12)}.tmp"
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
    bak = f".silicon-e51-e52-bak-{secrets.token_hex(12)}.tmp"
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
            try:
                os.replace(
                    entry.backup_name,
                    entry.path.name,
                    src_dir_fd=entry.dir_fd,
                    dst_dir_fd=entry.dir_fd,
                )
            except OSError:
                entry.rollback_failed = True
            else:
                entry.backup_name = None
                with contextlib.suppress(OSError):
                    os.fsync(entry.dir_fd)
        elif entry.backup_bytes is not None:
            restore_tmp = f".silicon-e51-e52-rst-{secrets.token_hex(12)}.tmp"
            try:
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
            except OSError:
                entry.rollback_failed = True
            else:
                with contextlib.suppress(OSError):
                    os.fsync(entry.dir_fd)
        else:
            entry.rollback_failed = True
    else:
        try:
            current = os.stat(
                entry.path.name, dir_fd=entry.dir_fd, follow_symlinks=False
            )
            if (current.st_dev, current.st_ino) == entry.written_id:
                os.unlink(entry.path.name, dir_fd=entry.dir_fd)
                with contextlib.suppress(OSError):
                    os.fsync(entry.dir_fd)
        except OSError:
            entry.rollback_failed = True


def _rollback_staged_writes(committed: Sequence[_StagedWrite]) -> None:
    for entry in reversed(committed):
        _restore_staged_entry(entry)


def _commit_staged_writes(
    staged: Sequence[_StagedWrite], *, backup_all_existing: bool = False
) -> list[_StagedWrite]:
    committed: list[_StagedWrite] = []
    last_idx = len(staged) - 1
    try:
        for idx, entry in enumerate(staged):
            try:
                if (backup_all_existing or idx < last_idx) and entry.existed:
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
        _rollback_staged_writes(committed)
        raise
    return committed


def _cleanup_staged_writes(staged: Sequence[_StagedWrite]) -> None:
    for entry in staged:
        if entry.dir_fd < 0:
            continue
        if entry.temp_present:
            with contextlib.suppress(OSError):
                os.unlink(entry.temp_name, dir_fd=entry.dir_fd)
                entry.temp_present = False
        if entry.backup_name is not None and not entry.rollback_failed:
            with contextlib.suppress(OSError):
                os.unlink(entry.backup_name, dir_fd=entry.dir_fd)
                entry.backup_name = None
        with contextlib.suppress(OSError):
            os.close(entry.dir_fd)
            entry.dir_fd = -1


def _write_atomic_bytes(
    path: str | os.PathLike[str],
    payload: bytes,
    inputs: Sequence[str | os.PathLike[str]] = (),
    input_ids: Sequence[tuple[int, int]] = (),
) -> tuple[int, int]:
    entry = _stage_atomic_bytes(path, payload, inputs=inputs, input_ids=input_ids)
    try:
        _commit_staged_writes((entry,))
        return entry.written_id
    finally:
        _cleanup_staged_writes((entry,))


def write_report(
    path: str | os.PathLike[str],
    report: Mapping[str, Any],
    inputs: Sequence[str | os.PathLike[str]] = (),
    input_ids: Sequence[tuple[int, int]] = (),
) -> tuple[int, int]:
    """Atomically write a sealed report; refuse symlinks, non-files, and any input/self."""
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


# ---------------------------------------------------------------- strict CLI
EXIT_PASS = 0
EXIT_HOLD = 1
EXIT_ERROR = 2


class _ByteWritable(Protocol):
    def write(self, b: memoryview, /) -> int | None: ...
    def flush(self) -> None: ...


def _discard(stream: TextIO) -> None:
    try:
        fd = stream.fileno()
        if type(fd) is not int or fd < 0:
            return
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            if null != fd:
                os.dup2(null, fd)
        finally:
            if null != fd:
                os.close(null)
    except (AttributeError, OSError, ValueError):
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
        description="Validate Bundle 20 (SILICON E51 + E52) receipts offline.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help="validate archived Bundle 20 with locked digests and root SHA256SUMS.txt",
    )
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--e51-receipt", type=Path, default=None)
    parser.add_argument("--e52-receipt", type=Path, default=None)
    parser.add_argument("--script-e51", type=Path, default=None)
    parser.add_argument("--script-e52", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("summary", "markdown", "json"),
        default="summary",
    )
    parser.add_argument("--json", dest="json_flag", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.json_flag and args.fmt not in ("summary", "json"):
        parser.error("--json cannot be combined with --format " + str(args.fmt))
    fmt = "json" if args.json_flag else str(args.fmt)
    as_json = fmt == "json"

    has_receipt = args.e51_receipt is not None or args.e52_receipt is not None
    modes = (
        int(bool(args.archived)) + int(args.bundle_dir is not None) + int(has_receipt)
    )
    if modes != 1:
        parser.error(
            "give exactly one of --archived/--pinned, --bundle-dir DIR, "
            "or --e51-receipt/--e52-receipt"
        )
    if not has_receipt and (
        args.script_e51 is not None
        or args.script_e52 is not None
        or args.manifest is not None
    ):
        parser.error("--script-* and --manifest require receipt mode")
    if args.manifest is not None and not (
        args.e51_receipt is not None and args.e52_receipt is not None
    ):
        parser.error("--manifest requires both --e51-receipt and --e52-receipt")

    try:
        if (
            args.out is not None
            and args.markdown_out is not None
            and os.path.realpath(args.out) == os.path.realpath(args.markdown_out)
        ):
            _fail("OUTPUT_CLOBBERS_INPUT", "--out and --markdown-out must differ")
        input_paths: list[Path] = []
        input_ids: list[tuple[int, int]] = []
        self_path = Path(__file__).resolve()
        _, self_id = _read_regular_file(self_path)
        input_paths.append(self_path)
        input_ids.append(self_id)

        repo_root = self_path.parents[2]
        if args.archived:
            bdir = check_regular_directory(repo_root / BUNDLED_DIR_REL)
            rdir = check_regular_directory(bdir / "receipts")
            e51_p = rdir / BUNDLED_E51_RECEIPT_NAME
            e52_p = rdir / BUNDLED_E52_RECEIPT_NAME
            e51_doc, e51_sha, e51_bytes, e51_id = load_receipt(e51_p)
            e52_doc, e52_sha, e52_bytes, e52_id = load_receipt(e52_p)
            man_p = bdir / BUNDLED_MANIFEST_NAME
            man_doc, man_sha, _, man_id = load_receipt(man_p)
            root_ok, rd_p, an_p, ts_p, xpaths, xids = _verify_archived_bundle20_root(
                repo_root, e51_fsha=e51_sha, e52_fsha=e52_sha, manifest_fsha=man_sha
            )
            input_paths.extend([e51_p, e52_p, man_p, *xpaths])
            input_ids.extend([e51_id, e52_id, man_id, *xids])
            report = validate_bundle20(
                e51_doc,
                e52_doc,
                e51_file_sha256=e51_sha,
                e52_file_sha256=e52_sha,
                e51_file_bytes=e51_bytes,
                e52_file_bytes=e52_bytes,
                pin_archived=True,
                manifest_doc=man_doc,
                readme_path=rd_p,
                analyzer_path=an_p,
                test_suite_path=ts_p,
                manifest_verified=True,
                root_sha256sums_verified=root_ok,
            )
        elif args.bundle_dir is not None:
            bdir = check_regular_directory(args.bundle_dir)
            rdir = check_regular_directory(bdir / "receipts")
            e51_p = rdir / BUNDLED_E51_RECEIPT_NAME
            e52_p = rdir / BUNDLED_E52_RECEIPT_NAME
            e51_doc, e51_sha, e51_bytes, e51_id = load_receipt(e51_p)
            e52_doc, e52_sha, e52_bytes, e52_id = load_receipt(e52_p)
            input_paths.extend([e51_p, e52_p])
            input_ids.extend([e51_id, e52_id])
            man_doc_opt: dict[str, Any] | None = None
            rd_opt: Path | None = None
            an_opt: Path | None = None
            ts_opt: Path | None = None
            man_cand = bdir / BUNDLED_MANIFEST_NAME
            try:
                os.lstat(man_cand)
            except FileNotFoundError:
                pass
            except OSError as exc:
                _fail("UNREADABLE", f"{man_cand}: {exc.strerror}")
            else:
                man_doc_opt, _, _, mid = load_receipt(man_cand)
                input_paths.append(man_cand)
                input_ids.append(mid)
                rd_cand = bdir / BUNDLED_README_NAME
                _, rd_id = _read_regular_file(rd_cand)
                input_paths.append(rd_cand)
                input_ids.append(rd_id)
                rd_opt = rd_cand
                an_cand = bdir.parent / COMPANION_ANALYZER_REL
                ts_cand = bdir.parent / COMPANION_TEST_SUITE_REL
                if an_cand.exists() or an_cand.is_symlink():
                    _, aid = _read_regular_file(an_cand)
                    input_paths.append(an_cand)
                    input_ids.append(aid)
                    an_opt = an_cand
                if ts_cand.exists() or ts_cand.is_symlink():
                    _, tid = _read_regular_file(ts_cand)
                    input_paths.append(ts_cand)
                    input_ids.append(tid)
                    ts_opt = ts_cand
            report = validate_bundle20(
                e51_doc,
                e52_doc,
                e51_file_sha256=e51_sha,
                e52_file_sha256=e52_sha,
                e51_file_bytes=e51_bytes,
                e52_file_bytes=e52_bytes,
                manifest_doc=man_doc_opt,
                readme_path=rd_opt,
                analyzer_path=an_opt,
                test_suite_path=ts_opt,
                manifest_verified=man_doc_opt is not None,
                root_sha256sums_verified=False,
            )
        else:
            s51_sha: str | None = None
            c51_sha: str | None = None
            s52_sha: str | None = None
            c52_sha: str | None = None
            if args.script_e51 is not None:
                s51_sha, c51_sha, sid51 = load_script_info(args.script_e51)
                input_paths.append(args.script_e51)
                input_ids.append(sid51)
            if args.script_e52 is not None:
                s52_sha, c52_sha, sid52 = load_script_info(args.script_e52)
                input_paths.append(args.script_e52)
                input_ids.append(sid52)
            if args.e51_receipt is not None and args.e52_receipt is not None:
                e51_doc, e51_sha, e51_bytes, e51_id = load_receipt(args.e51_receipt)
                e52_doc, e52_sha, e52_bytes, e52_id = load_receipt(args.e52_receipt)
                input_paths.extend([args.e51_receipt, args.e52_receipt])
                input_ids.extend([e51_id, e52_id])
                man_doc_opt = None
                if args.manifest is not None:
                    man_doc_opt, _, _, mid = load_receipt(args.manifest)
                    input_paths.append(args.manifest)
                    input_ids.append(mid)
                report = validate_bundle20(
                    e51_doc,
                    e52_doc,
                    e51_file_sha256=e51_sha,
                    e52_file_sha256=e52_sha,
                    e51_file_bytes=e51_bytes,
                    e52_file_bytes=e52_bytes,
                    e51_script_sha256_actual=s51_sha,
                    e51_cuda_source_sha256_actual=c51_sha,
                    e52_script_sha256_actual=s52_sha,
                    e52_cuda_source_sha256_actual=c52_sha,
                    manifest_doc=man_doc_opt,
                    manifest_verified=man_doc_opt is not None,
                )
            elif args.e51_receipt is not None:
                e51_doc, e51_sha, _, e51_id = load_receipt(args.e51_receipt)
                input_paths.append(args.e51_receipt)
                input_ids.append(e51_id)
                report = validate_e51_receipt(
                    e51_doc,
                    receipt_file_sha256=e51_sha,
                    script_sha256_actual=s51_sha,
                    cuda_source_sha256_actual=c51_sha,
                )
            else:
                e52_doc, e52_sha, _, e52_id = load_receipt(args.e52_receipt)
                input_paths.append(args.e52_receipt)
                input_ids.append(e52_id)
                report = validate_e52_receipt(
                    e52_doc,
                    receipt_file_sha256=e52_sha,
                    script_sha256_actual=s52_sha,
                    cuda_source_sha256_actual=c52_sha,
                )

        if fmt == "json":
            rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        elif fmt == "markdown":
            rendered = render_markdown(report)
        else:
            rendered = render_summary(report)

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
            md_payload = (render_markdown(report) + "\n").encode("ascii")

        staged: list[_StagedWrite] = []
        committed: list[_StagedWrite] = []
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
            committed = _commit_staged_writes(staged, backup_all_existing=True)
            try:
                stdout_ok = _write(sys.stdout, rendered + "\n")
            except BaseException:
                _rollback_staged_writes(committed)
                raise
            if not stdout_ok:
                _rollback_staged_writes(committed)
                _write(
                    sys.stderr,
                    "ERROR STDOUT: the report could not be written to stdout\n",
                )
                return EXIT_ERROR
        finally:
            _cleanup_staged_writes(staged)
        return EXIT_PASS if report["verdict"] == "PASS" else EXIT_HOLD
    except ValidationError as exc:
        return _refuse(exc.code, exc.detail, as_json)
    except Exception as exc:  # noqa: BLE001 -- fail closed on unexpected fault
        return _refuse("INTERNAL", f"{type(exc).__name__}: {exc}", as_json)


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
    raise SystemExit(main())
