"""SILICON E43 + E43b: Real Pretrained Qwen2.5-1.5B-Instruct KV Quantization validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe, ``mypy --strict`` clean) validator for the paired Operation
SILICON E43 and E43b Tesla T4 (``sm_75``) receipts packaged in Bundle 15
(``15_colab_t4_real_llm_kv_e43_e43b/``), validating the ``SignFWHT128`` KV-cache
quantization family on real pretrained ``Qwen/Qwen2.5-1.5B-Instruct`` weights
(revision ``989aa7980e4cf806f80c7fef2b1adb7bc71aa306``, Apache-2.0, ``28`` layers,
``12`` Q / ``2`` KV heads, ``head_dim = 128``) evaluated on the real
``Salesforce/wikitext`` ``wikitext-2-raw-v1`` test split
(``b08601e04326c79dfdd32d625aee71d232d685c3``).

What this module independently verifies:
  * Exact published file SHA-256 digests, internal canonical compact-ASCII
    ``receipt_sha256`` self-seals, and recorded ``script_sha256`` pins for both E43 and
    E43b receipts, plus ``BUNDLE_MANIFEST.json`` cross-checks and root
    ``SHA256SUMS.txt`` verification in ``--archived`` / ``--pinned`` mode.
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict int64 & finite float parsing (rejecting ``NaN``/``Infinity``/overflow),
    unpaired UTF-16 surrogate rejection, bool-as-int/float rejection across all numeric
    checks, in-memory finiteness checks, structural RFC1918 private-IP scan, and zero
    watt credit (rejecting any non-zero or non-numeric ``*credit*`` fields).
  * Hardware & provenance checks for both runs: Tesla T4 (``sm_75``), ``70.0 W +- 0.5 W``
    enforced & management power caps, exact model ID/revision/architecture, exact
    ``SHA-256("SILICON-E39-RADEMACHER-128")`` sign mask, and exact WikiText-2 pin.
  * E43 checks: 25-method catalog arithmetic, bit-exact ``uint8`` packing (``0`` int
    error across ``u1/u2/u4/u3_2plus1/u6_4plus2``), Layer-0 ``k_proj.bias`` anomaly &
    ``41.7223x`` ``||k_mc||`` norm reduction, ``85.46x-377.10x`` 4K ``raw/mc`` KL
    reduction bounds, kurtosis collapse (``k_raw``, ``k_mc``, ``v``), empirical
    ``s_uip / s_l2`` vs Gaussian theory (``1.1348`` / ``1.5708``), bottom-up Suite A/B/C
    recomputation, and ``negative_controls_summary`` cross-checks.
  * E43b checks: 18-method catalog & ``84 B/kv`` byte-iso parity, bit-exact packing &
    Gaussian IP preservation, dual-KV & static-cache runtime equivalence, 16
    non-overlapping WikiText-2 windows (``4,096`` eval tokens) bottom-up
    NLL/PPL/CI/paired-contrast & win-count recomputation, ``~4.55x`` matched 4-bit
    rotation win, ``K3V2_uip`` < ``K2V3_uip`` PPL & KL win, honest ``MMSE*1.1348`` vs
    ``UIP`` decomposition, 100-trial Passkey NIAH bottom-up Wilson 95% CIs & exact
    two-sided McNemar tests (``K3V2_uip`` ``100/100``, ``K2V2_uip`` ``100/100``,
    ``K2V2_l2`` ``98/100``, ``K1V1_l2`` ``0/100``, ``K1V1_uip`` honest negative result
    ``15/100`` NIAH + WikiText-2 PPL regression), fixed-FP16-``V`` alignment sweep, and
    ``negative_controls_summary`` cross-checks.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import stat
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, Protocol, TextIO

__all__ = [
    "BUNDLED_DIR_REL",
    "BUNDLED_E43B_RECEIPT_REL",
    "BUNDLED_E43_RECEIPT_REL",
    "BUNDLED_MANIFEST_REL",
    "DATASET_ID",
    "DATASET_SHA",
    "DATASET_TEXT_SHA256",
    "E43B_EXPERIMENT_ID",
    "E43_EXPERIMENT_ID",
    "EXIT_ERROR",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXPECTED_BUNDLE_ID",
    "EXPECTED_E43B_RECEIPT_FILE_SHA256",
    "EXPECTED_E43B_RECEIPT_SHA256",
    "EXPECTED_E43B_SCRIPT_SHA256",
    "EXPECTED_E43_ORIGINAL_VERBATIM_FILE_SHA256",
    "EXPECTED_E43_RECEIPT_FILE_SHA256",
    "EXPECTED_E43_RECEIPT_SHA256",
    "EXPECTED_E43_SCRIPT_SHA256",
    "EXPECTED_RADEMACHER_MASK_HEX",
    "MANIFEST_SCHEMA",
    "MODE",
    "MODEL_ID",
    "MODEL_REVISION_SHA",
    "REPORT_SCHEMA",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "check_regular_directory",
    "default_bundle_dir",
    "default_e43_receipt_path",
    "default_e43b_receipt_path",
    "default_manifest_path",
    "load_receipt",
    "main",
    "mcnemar_exact_two_sided",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_archived_bundle15",
    "validate_bundle_dir",
    "validate_bundle_manifest",
    "validate_e43_bundle",
    "validate_e43_receipt",
    "validate_e43b_receipt",
    "wilson_ci95",
    "write_report",
]

REPORT_SCHEMA = "boylenet.silicon.e43_e43b.real_llm_kv_validator_report.v1"
MANIFEST_SCHEMA = "boylenet.silicon.bundle_manifest.v1"
EXPECTED_BUNDLE_ID = "BUNDLE-15-CLOUD-T4-E43-E43B-REAL-LLM-KV"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

E43_EXPERIMENT_ID = "SILICON-E43-REAL-LLM-KV-VALIDATION-T4"
E43B_EXPERIMENT_ID = "E43B-REAL-LLM-KV-ABLATION-CI-T4"

BUNDLED_DIR_REL = Path("15_colab_t4_real_llm_kv_e43_e43b")
BUNDLED_MANIFEST_NAME = "BUNDLE_MANIFEST.json"
BUNDLED_E43_RECEIPT_NAME = "e43_real_llm_kv_validation_t4_receipt.json"
BUNDLED_E43B_RECEIPT_NAME = "e43b_real_llm_ablation_ci_t4_receipt.json"
BUNDLED_MANIFEST_REL = BUNDLED_DIR_REL / BUNDLED_MANIFEST_NAME
BUNDLED_E43_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E43_RECEIPT_NAME
BUNDLED_E43B_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E43B_RECEIPT_NAME

EXPECTED_E43_SCRIPT_SHA256 = (
    "5ecbb8abd68c369c8fec0886cffefbe52e6a37300215939da629a3ca3b3a72fb"
)
EXPECTED_E43_ORIGINAL_VERBATIM_FILE_SHA256 = (
    "7569af0ee77f47d8c214100cdf8882cb23ffa8ce5f73ebacd2bea6d221256279"
)
EXPECTED_E43_RECEIPT_FILE_SHA256 = (
    "f211834ca259edc357cb81c22853bd156b5f9dc95b934fa2a37e20bfaf54912c"
)
EXPECTED_E43_RECEIPT_SHA256 = (
    "c6ee7824975be9135f47d41434f2475684741260adffc0311f97a8a4696b555d"
)

EXPECTED_E43B_SCRIPT_SHA256 = (
    "4ac6b73da3e13bae6873eff236ad75b9d8f85e6f58be58136df7f98a11dc1893"
)
EXPECTED_E43B_RECEIPT_FILE_SHA256 = (
    "794a062096fae19e706506f1af8f72f1728614a7463d099f2bbd195b3730991a"
)
EXPECTED_E43B_RECEIPT_SHA256 = (
    "0016c4554c24cc83eee3297eaa8b5d04a11dc4aa75f8aefbe918583aaa003a36"
)

MAX_BYTES = 4 << 20  # 4 MiB ceiling
MAX_DEPTH = 64
MAX_STRING = 8192
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY: tuple[int, int] = (7, 5)
T4_POWER_LIMIT_W = 70.0
T4_POWER_LIMIT_TOL_W = 0.5

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION_SHA = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL_LICENSE = "apache-2.0"
MODEL_DTYPE = "torch.float16"
MODEL_NUM_PARAMS = 1543714304
MODEL_NUM_LAYERS = 28
MODEL_NUM_Q_HEADS = 12
MODEL_NUM_KV_HEADS = 2
MODEL_HEAD_DIM = 128
MODEL_HIDDEN_SIZE = 1536
MODEL_INTERMEDIATE_SIZE = 8960
MODEL_VOCAB_SIZE = 151936
MODEL_MAX_POS = 32768
MODEL_ROPE_THETA = 1000000.0

RADEMACHER_SEED_LABEL = b"SILICON-E39-RADEMACHER-128"
_RAD_DIGEST = hashlib.sha256(RADEMACHER_SEED_LABEL).digest()
EXPECTED_RADEMACHER_MASK_HEX: tuple[str, ...] = tuple(
    f"0x{int.from_bytes(_RAD_DIGEST[i : i + 4], 'little'):08X}" for i in range(0, 16, 4)
)

DATASET_ID = "Salesforce/wikitext"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
DATASET_SHA = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_NUM_NONEMPTY_LINES = 2891
DATASET_NUM_CHARS = 1288512
DATASET_TEXT_SHA256 = "430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9"

EXPECTED_PACK_BYTES: dict[str, int] = {
    "u1": 16,
    "u2": 32,
    "u4": 64,
    "u3_2plus1": 48,
    "u6_4plus2": 96,
}

THEORY_UIP_L2_2BIT = 1.1348
THEORY_UIP_L2_1BIT = 1.5708
WILSON_Z_95 = 1.959963984540054
RAW_MC_4K_KL_MIN_RATIO = 50.0

_E43_METHODS: tuple[str, ...] = (
    "fp16_ref",
    "fp16_mc_invariance_check",
    "unrot_k4v4",
    "e39_fwht_k4v4",
    "e40_fwht_k4v6",
    "unrot_k2v2_l2__s0r0",
    "unrot_k2v2_l2__s4r64",
    "e41_fwht_k2v3_l2__s0r0",
    "e41_fwht_k2v3_l2__s4r64",
    "e41_fwht_k2v3_uip__s0r0",
    "e41_fwht_k2v3_uip__s4r64",
    "e41_fwht_k2v2_l2__s0r0",
    "e41_fwht_k2v2_l2__s4r64",
    "e41_fwht_k2v2_uip__s0r0",
    "e41_fwht_k2v2_uip__s4r64",
    "e42_fwht_k1v1_l2__s0r0",
    "e42_fwht_k1v1_l2__s4r64",
    "e42_fwht_k1v1_uip__s0r0",
    "e42_fwht_k1v1_uip__s4r64",
    "raw_unrot_k4v4__s0r0",
    "raw_e39_fwht_k4v4__s0r0",
    "raw_e40_fwht_k4v6__s0r0",
    "raw_e41_fwht_k2v3_uip__s4r64",
    "neg_ctrl_zero_kv",
    "neg_ctrl_rand_kv",
)

_E43_RAW_MC_PAIRS: tuple[tuple[str, str], ...] = (
    ("raw_unrot_k4v4__s0r0", "unrot_k4v4"),
    ("raw_e39_fwht_k4v4__s0r0", "e39_fwht_k4v4"),
    ("raw_e40_fwht_k4v6__s0r0", "e40_fwht_k4v6"),
    ("raw_e41_fwht_k2v3_uip__s4r64", "e41_fwht_k2v3_uip__s4r64"),
)

_E43_RAW_METHODS: tuple[str, ...] = tuple(raw_m for raw_m, _ in _E43_RAW_MC_PAIRS)

_E43B_METHODS: tuple[str, ...] = (
    "fp16_ref",
    "unrot_k4v4_sym",
    "unrot_k4v4_asym",
    "e39_fwht_k4v4_l2",
    "e39_fwht_k4v4_uip",
    "e40_fwht_k4v6",
    "e41_fwht_k3v2_l2__s4r64",
    "e41_fwht_k3v2_uip__s4r64",
    "e41_fwht_k2v3_l2__s4r64",
    "e41_fwht_k2v3_l2_const__s4r64",
    "e41_fwht_k2v3_uip__s4r64",
    "e41_fwht_k2v2_l2__s4r64",
    "e41_fwht_k2v2_l2_const__s4r64",
    "e41_fwht_k2v2_uip__s4r64",
    "e42_fwht_k1v1_l2__s4r64",
    "e42_fwht_k1v1_l2_const__s4r64",
    "e42_fwht_k1v1_uip__s4r64",
    "neg_ctrl_zero_kv",
)

_E43B_NIAH_ARMS: tuple[str, ...] = (
    "fp16_ref",
    "unrot_k4v4_asym",
    "e39_fwht_k4v4_l2",
    "e39_fwht_k4v4_uip",
    "e41_fwht_k3v2_l2__s4r64",
    "e41_fwht_k3v2_uip__s4r64",
    "e41_fwht_k2v3_l2__s4r64",
    "e41_fwht_k2v3_l2_const__s4r64",
    "e41_fwht_k2v3_uip__s4r64",
    "e41_fwht_k2v2_l2__s4r64",
    "e41_fwht_k2v2_l2_const__s4r64",
    "e41_fwht_k2v2_uip__s4r64",
    "e42_fwht_k1v1_l2__s4r64",
    "e42_fwht_k1v1_l2_const__s4r64",
    "e42_fwht_k1v1_uip__s4r64",
    "neg_ctrl_zero_kv",
)

_E43B_SUITE1_CONTRAST_ARMS: dict[str, tuple[str, str]] = {
    "rotation_k4v4_asym_fwht_vs_unrot": ("e39_fwht_k4v4_l2", "unrot_k4v4_asym"),
    "unrot_k4v4_asym_vs_sym": ("unrot_k4v4_asym", "unrot_k4v4_sym"),
    "k4v4_uip_vs_l2": ("e39_fwht_k4v4_uip", "e39_fwht_k4v4_l2"),
    "iso84B_k2v3_uip_vs_k3v2_uip": (
        "e41_fwht_k2v3_uip__s4r64",
        "e41_fwht_k3v2_uip__s4r64",
    ),
    "iso84B_k2v3_l2_vs_k3v2_l2": (
        "e41_fwht_k2v3_l2__s4r64",
        "e41_fwht_k3v2_l2__s4r64",
    ),
    "k3v2_uip_vs_l2": ("e41_fwht_k3v2_uip__s4r64", "e41_fwht_k3v2_l2__s4r64"),
    "k2v3_uip_vs_l2": ("e41_fwht_k2v3_uip__s4r64", "e41_fwht_k2v3_l2__s4r64"),
    "k2v3_uip_vs_l2_const": (
        "e41_fwht_k2v3_uip__s4r64",
        "e41_fwht_k2v3_l2_const__s4r64",
    ),
    "k2v3_l2_const_vs_l2": (
        "e41_fwht_k2v3_l2_const__s4r64",
        "e41_fwht_k2v3_l2__s4r64",
    ),
    "k2v2_uip_vs_l2": ("e41_fwht_k2v2_uip__s4r64", "e41_fwht_k2v2_l2__s4r64"),
    "k2v2_uip_vs_l2_const": (
        "e41_fwht_k2v2_uip__s4r64",
        "e41_fwht_k2v2_l2_const__s4r64",
    ),
    "k2v2_l2_const_vs_l2": (
        "e41_fwht_k2v2_l2_const__s4r64",
        "e41_fwht_k2v2_l2__s4r64",
    ),
    "k1v1_uip_vs_l2": ("e42_fwht_k1v1_uip__s4r64", "e42_fwht_k1v1_l2__s4r64"),
    "k1v1_uip_vs_l2_const": (
        "e42_fwht_k1v1_uip__s4r64",
        "e42_fwht_k1v1_l2_const__s4r64",
    ),
    "k1v1_l2_const_vs_l2": (
        "e42_fwht_k1v1_l2_const__s4r64",
        "e42_fwht_k1v1_l2__s4r64",
    ),
    "v_bits_k2v3_uip_vs_k2v2_uip": (
        "e41_fwht_k2v3_uip__s4r64",
        "e41_fwht_k2v2_uip__s4r64",
    ),
}

_E43B_SUITE1_CONTRASTS: tuple[str, ...] = tuple(_E43B_SUITE1_CONTRAST_ARMS)

_E43B_MCNEMAR_CONTRAST_ARMS: dict[str, tuple[str, str]] = {
    "rotation_k4v4_fwht_vs_unrot": ("e39_fwht_k4v4_l2", "unrot_k4v4_asym"),
    "k4v4_uip_vs_l2": ("e39_fwht_k4v4_uip", "e39_fwht_k4v4_l2"),
    "iso84B_k2v3_uip_vs_k3v2_uip": (
        "e41_fwht_k2v3_uip__s4r64",
        "e41_fwht_k3v2_uip__s4r64",
    ),
    "iso84B_k2v3_l2_vs_k3v2_l2": (
        "e41_fwht_k2v3_l2__s4r64",
        "e41_fwht_k3v2_l2__s4r64",
    ),
    "k3v2_uip_vs_l2": ("e41_fwht_k3v2_uip__s4r64", "e41_fwht_k3v2_l2__s4r64"),
    "k2v3_uip_vs_l2": ("e41_fwht_k2v3_uip__s4r64", "e41_fwht_k2v3_l2__s4r64"),
    "k2v3_uip_vs_l2_const": (
        "e41_fwht_k2v3_uip__s4r64",
        "e41_fwht_k2v3_l2_const__s4r64",
    ),
    "k2v3_l2_const_vs_l2": (
        "e41_fwht_k2v3_l2_const__s4r64",
        "e41_fwht_k2v3_l2__s4r64",
    ),
    "k2v2_uip_vs_l2": ("e41_fwht_k2v2_uip__s4r64", "e41_fwht_k2v2_l2__s4r64"),
    "k2v2_uip_vs_l2_const": (
        "e41_fwht_k2v2_uip__s4r64",
        "e41_fwht_k2v2_l2_const__s4r64",
    ),
    "k2v2_l2_const_vs_l2": (
        "e41_fwht_k2v2_l2_const__s4r64",
        "e41_fwht_k2v2_l2__s4r64",
    ),
    "k1v1_uip_vs_l2": ("e42_fwht_k1v1_uip__s4r64", "e42_fwht_k1v1_l2__s4r64"),
    "k1v1_uip_vs_l2_const": (
        "e42_fwht_k1v1_uip__s4r64",
        "e42_fwht_k1v1_l2_const__s4r64",
    ),
    "k1v1_l2_const_vs_l2": (
        "e42_fwht_k1v1_l2_const__s4r64",
        "e42_fwht_k1v1_l2__s4r64",
    ),
}

_E43B_MCNEMAR_CONTRASTS: tuple[str, ...] = tuple(_E43B_MCNEMAR_CONTRAST_ARMS)

_E43B_ALIGNMENTS: tuple[str, ...] = (
    "cos_1.0",
    "cos_0.9",
    "cos_0.8",
    "cos_0.7",
    "cos_0.6",
    "cos_0.0",
)

_E43B_SUITE3_METHODS: tuple[str, ...] = (
    "k2_fixed_rms",
    "k2_mmse",
    "k2_mmse_const",
    "k2_uip",
    "k1_mmse",
    "k1_mmse_const",
    "k1_uip",
    "k3_mmse",
    "k3_uip",
    "k4_asym",
    "k4_asym_uip",
)

_E43B_SUITE3_CONTRAST_ARMS: dict[str, tuple[str, str]] = {
    "k2_uip_vs_mmse": ("k2_uip", "k2_mmse"),
    "k2_uip_vs_const": ("k2_uip", "k2_mmse_const"),
    "k2_const_vs_mmse": ("k2_mmse_const", "k2_mmse"),
    "k2_mmse_vs_fixed": ("k2_mmse", "k2_fixed_rms"),
    "k1_uip_vs_mmse": ("k1_uip", "k1_mmse"),
    "k1_uip_vs_const": ("k1_uip", "k1_mmse_const"),
    "k1_const_vs_mmse": ("k1_mmse_const", "k1_mmse"),
    "k3_uip_vs_mmse": ("k3_uip", "k3_mmse"),
    "k4_asym_uip_vs_asym": ("k4_asym_uip", "k4_asym"),
}

_E43B_SUITE3_CONTRASTS: tuple[str, ...] = tuple(_E43B_SUITE3_CONTRAST_ARMS)

_KURTOSIS_DIST_FIELDS = frozenset({"mean", "std", "median", "p95", "p99", "max"})
_UIP_RATIO_FIELDS = frozenset(
    {"mean", "std", "median", "p05", "p95", "theoretical_gaussian"}
)
_ROPE_SPECTRUM_FIELDS = frozenset(
    {
        "high_freq_pairs_0_16_rms_norm",
        "mid_hi_pairs_16_32_rms_norm",
        "mid_lo_pairs_32_48_rms_norm",
        "low_freq_pairs_48_64_rms_norm",
        "low_freq_energy_fraction",
    }
)
_E43_SB_EQ_FIELDS = frozenset(
    {
        "fp16_vs_native_max_logit_diff",
        "fp16_vec_vs_native_max_logit_diff",
        "fp16_vec_vs_native_kl",
        "fp16_mc_invariance_max_logit_diff",
        "fp16_mc_invariance_kl",
        "fp16_mc_invariance_cos",
        "s0r0_chunked_vs_sequential_max_logit_diff",
        "s0r0_chunked_vs_sequential_kl",
        "s0r0_chunked_vs_sequential_cos",
        "fp16_top1_agree_pct",
        "fp16_vec_top1_agree_pct",
        "fp16_mc_top1_agree_pct",
        "s0r0_chunked_vs_seq_top1_agree_pct",
    }
)
_SUITE3_METRIC_BOUNDS: dict[str, tuple[float, float]] = {
    "softmax_l1": (0.0, 2.0),
    "attn_out_cosine": (-1.0001, 1.0001),
    "attn_out_rel_l2": (0.0, 100.0),
    "max_logit_err": (0.0, 1000.0),
    "needle_mass_abs_err": (0.0, 2.0),
    "needle_logit_ratio": (-100.0, 100.0),
}
_SUITE3_STAT_FIELDS = frozenset({"mean", "ci95", "p_boot_two_sided", "n", "resamples"})

_E43B_IP_FORMATS: tuple[str, ...] = (
    "i4_asym",
    "i4_asym_uip",
    "i3_mmse",
    "i3_uip",
    "i2_l2",
    "i2_l2_const",
    "i2_uip",
    "i1_l2",
    "i1_l2_const",
    "i1_uip",
)

_E43_TOP_FIELDS = frozenset(
    {
        "experiment",
        "timestamp_utc",
        "script_sha256",
        "script_sha256_source",
        "hardware_start",
        "software",
        "method_catalog",
        "bit_exact_verification",
        "dataset",
        "model",
        "suite_a_activation_and_attention",
        "suite_b_ppl_kl_top1",
        "suite_c_passkey_niah",
        "negative_controls_summary",
        "status",
        "hardware_end",
        "total_wall_s",
        "receipt_sha256",
    }
)

_E43B_TOP_FIELDS = frozenset(
    {
        "experiment",
        "timestamp_utc",
        "script_sha256",
        "script_sha256_source",
        "hardware_start",
        "software",
        "method_catalog",
        "bit_exact_verification",
        "dataset",
        "model",
        "runtime_equivalence_check",
        "suite_1_multiwindow_ppl_ci",
        "suite_2_high_n_passkey_niah",
        "suite_3_alignment_sweep_fixed_v",
        "negative_controls_summary",
        "status",
        "hardware_end",
        "total_wall_s",
        "receipt_sha256",
    }
)

_HW_FIELDS = frozenset(
    {
        "gpu_name",
        "driver_version",
        "vram_total_mib",
        "vram_used_mib",
        "power_draw_w",
        "enforced_power_cap_w",
        "mgmt_power_cap_w",
        "power_cap_70w_ok",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)

_SW_FIELDS = frozenset(
    {
        "python_version",
        "torch_version",
        "cuda_version_torch",
        "transformers_version",
        "compute_capability",
    }
)

_DATASET_FIELDS = frozenset(
    {
        "dataset_id",
        "dataset_file",
        "dataset_sha",
        "num_nonempty_lines",
        "num_chars",
        "text_sha256",
    }
)

_E43_MODEL_FIELDS = frozenset(
    {
        "model_id",
        "revision_sha",
        "license",
        "dtype",
        "num_parameters",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_size",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
        "rope_theta",
        "rad_mask_hex",
    }
)

_E43B_MODEL_FIELDS = frozenset({*_E43_MODEL_FIELDS, "attn_implementation"})

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA_PREFIX_RE = re.compile(r"^[0-9a-f]{16}$")
_UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_RFC1918_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")\b"
)


def default_bundle_dir(repo_root: str | os.PathLike[str] | None = None) -> Path:
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    return root / BUNDLED_DIR_REL


def default_e43_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E43_RECEIPT_NAME


def default_e43b_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E43B_RECEIPT_NAME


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


def _cmp_op(lhs: float, rhs: float) -> str:
    if lhs < rhs:
        return "<"
    if lhs > rhs:
        return ">"
    return "=="


def _build_caveats(
    verdict: str,
    r43: Mapping[str, Any],
    r43b: Mapping[str, Any],
    holds: Sequence[str],
) -> list[str]:
    """Build dynamic, pure-ASCII scientific caveats from validated receipt metrics."""
    if verdict == "PASS":
        opening = (
            "PASS certifies offline receipt integrity, cross-receipt provenance parity, "
            "Qwen2.5-1.5B-Instruct Layer-0 bias collapse & softmax-invariant K-mu_k fix, "
            "4K raw/mc KL reduction, kurtosis collapse, empirical s_uip/s_l2 theory "
            "match, 16-window WikiText-2 bootstrap CIs, 100-trial NIAH Wilson CIs & "
            "McNemar tests (K3V2_uip 100/100, K2V2_l2 98/100, K1V1_l2 0/100), and "
            "honest negative results (MMSE*1.1348 vs UIP, K1V1_uip 15/100 NIAH with "
            "WikiText-2 PPL regression). It is not a production deployment approval and "
            "grants 0.0 W fleet watt credit."
        )
    else:
        hold_list = ", ".join(holds) if holds else "unknown"
        opening = (
            f"HOLD: validation failed -- {len(holds)} gate(s) not met ({hold_list}). "
            "Offline receipt schema and self-seals parsed cleanly, but this bundle is "
            "NOT certified; it is not a production deployment approval and grants "
            "0.0 W fleet watt credit."
        )

    m43 = r43["metrics"]
    m43b = r43b["metrics"]
    l0_red = float(m43["l0_norm_reduction_x"])
    s0r0_kl = float(m43["s0r0_chunked_vs_sequential_kl"])
    s0r0_cos = float(m43["s0r0_chunked_vs_sequential_cos"])
    dual_kv_max_kl = float(m43b["dual_kv_max_kl"])
    dual_kv_min_cos = float(m43b["dual_kv_min_cos"])

    hold_set = set(holds)
    if "E43_SUITE_B_S0R0_CHUNKED_EQUIV_FAILED" in hold_set:
        s0r0_clause = (
            "E43 Suite B s0r0 chunked-vs-sequential FAILED equivalence at "
            f"KL={s0r0_kl:.6g} (cos={s0r0_cos:.6g})"
        )
    else:
        s0r0_clause = (
            "E43 Suite B s0r0 chunked-vs-sequential KL is "
            f"{s0r0_kl:.6g} (cos={s0r0_cos:.6g})"
        )
    if "E43B_DUAL_KV_EQUIV_FAILED" in hold_set:
        dual_clause = (
            "whereas E43b dual-KV hooks FAILED equivalence at "
            f"max KL={dual_kv_max_kl:.6g} (min cos={dual_kv_min_cos:.6g})."
        )
    else:
        dual_clause = (
            "whereas E43b uses dual-KV hooks verified to "
            f"max KL={dual_kv_max_kl:.6g} (min cos={dual_kv_min_cos:.6g})."
        )

    caveats = [
        opening,
        (
            "E43 and E43b execute PyTorch FP16-simulated KV quantization via bit-exact "
            "uint8 pack/unpack after FP16 prefill on live Tesla T4 to measure real-LLM "
            "numerical accuracy, not custom fused CUDA kernel latency (see Bundles "
            "12-14 for live SM75 CUDA decode kernels)."
        ),
        (
            "The internal receipt_sha256 self-seals prove internal canonical "
            "consistency, not cryptographic GPU hardware execution attestation."
        ),
        (
            "E43 script header docstring roughly estimated Layer-0 norm crush as 43.2x; "
            f"the measured receipt value is {l0_red:.6g}x. {s0r0_clause}, {dual_clause}"
        ),
        (
            "Receipt floats are serialized at 6 significant digits (%.6g), so bottom-up "
            "arithmetic re-verification uses tight rounding tolerances."
        ),
    ]

    power_holds = [h for h in holds if "POWER_LIMIT_NOT_70W" in h]
    if power_holds:
        caps = sorted(
            {
                float(r43["hardware_start"]["enforced_power_cap_w"]),
                float(r43["hardware_end"]["enforced_power_cap_w"]),
                float(r43b["hardware_start"]["enforced_power_cap_w"]),
                float(r43b["hardware_end"]["enforced_power_cap_w"]),
            }
        )
        cap_desc = ", ".join(f"{c:.1f} W" for c in caps)
        caveats.append(
            f"Telemetry power-cap anomaly detected ({', '.join(power_holds)}): "
            f"observed enforced power cap(s) [{cap_desc}] deviate from the pinned "
            f"Tesla T4 {T4_POWER_LIMIT_W:.1f} W +- {T4_POWER_LIMIT_TOL_W:.1f} W "
            "board limit."
        )
    return caveats


# ---------------------------------------------------------------- canonical / math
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


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Wilson score interval for k successes in n Bernoulli trials."""
    if n <= 0 or k < 0 or k > n:
        _fail("BAD_RANGE", f"invalid binomial counts k={k}, n={n}")
    p = k / n
    z = WILSON_Z_95
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_two_sided(a_only: int, b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pair counts."""
    if a_only < 0 or b_only < 0:
        _fail("BAD_RANGE", f"negative McNemar counts: {a_only}, {b_only}")
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    denom = float(1 << n) if n < 1024 else math.ldexp(1.0, n)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / denom
    return min(1.0, 2.0 * tail)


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


def _verify_root_sha256sums(
    root: Path,
    expected_digests: Mapping[str, str],
) -> bool:
    """Verify root ``SHA256SUMS.txt`` entries for Bundle 15 when the root manifest exists."""
    sums_path = root / "SHA256SUMS.txt"
    try:
        os.lstat(sums_path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        _fail("UNREADABLE", f"{sums_path}: {exc.strerror}")
    raw, _ = _read_regular_file(sums_path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_MANIFEST", "SHA256SUMS.txt is not valid UTF-8")
    found: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split("  ", 1)
        if len(parts) == 2 and parts[1] in expected_digests:
            if parts[1] in found:
                _fail("BAD_MANIFEST", f"duplicate entry in SHA256SUMS.txt: {parts[1]}")
            found[parts[1]] = parts[0]
    if len(found) != len(expected_digests):
        return False
    for rel, exp in expected_digests.items():
        if not hmac.compare_digest(found[rel], exp):
            _fail(
                "MANIFEST_MISMATCH",
                f"{rel}: SHA256SUMS.txt has {found[rel]}, actual {exp}",
            )
    return True


# ---------------------------------------------------------------- typed helpers
def _scan_doc(obj: Any, where: str = "$") -> None:
    """Reject non-finite floats, surrogates, depth overflow, RFC1918 IPs, & credits."""
    stack: list[tuple[Any, str, int]] = [(obj, where, 1)]
    while stack:
        cur, path, depth = stack.pop()
        if depth > MAX_DEPTH:
            _fail("TOO_DEEP", f"{path}: nesting exceeds {MAX_DEPTH}")
        if isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    _fail("BAD_TYPE", f"{path}: non-string key")
                if len(k) > MAX_STRING or _SURROGATE_RE.search(k):
                    _fail("BAD_STRING", f"{path}: invalid key {k[:64]!r}")
                if "credit" in k.lower():
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        _fail("UNEXPECTED_CREDIT", f"{path}.{k}: non-numeric credit")
                    fv = float(v)
                    if not math.isfinite(fv) or fv != 0.0:
                        _fail("WATT_CREDIT_NONZERO", f"{path}.{k}={v!r}")
                stack.append((v, f"{path}.{k}", depth + 1))
        elif isinstance(cur, list):
            for idx, item in enumerate(cur):
                stack.append((item, f"{path}[{idx}]", depth + 1))
        elif isinstance(cur, bool) or cur is None:
            continue
        elif isinstance(cur, int):
            if not (INT64_MIN <= cur <= INT64_MAX):
                _fail("INT_OUT_OF_RANGE", f"{path}: {cur}")
        elif isinstance(cur, float):
            if not math.isfinite(cur):
                _fail("NON_FINITE", f"{path}: {cur!r}")
        elif isinstance(cur, str):
            if len(cur) > MAX_STRING or _SURROGATE_RE.search(cur):
                _fail("BAD_STRING", f"{path}: invalid string")
            if _RFC1918_RE.search(cur) is not None:
                _fail("PRIVATE_IP_DETECTED", f"{path}: RFC1918 address detected")
        else:
            _fail("BAD_TYPE", f"{path}: unsupported type {type(cur).__name__}")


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
    if _SHA_RE.match(val) is None:
        _fail("BAD_DIGEST", f"{where}.{key}: not 64 lowercase hex")
    return val


def _req_utc(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(obj, key, where)
    if _UTC_RE.match(val) is None:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: invalid UTC timestamp {val!r}")
    return val


def _check_pin(label: str, actual: str, expected: str | None) -> None:
    if expected is None:
        return
    if _SHA_RE.match(expected) is None:
        _fail("BAD_PIN", f"{label}: pin must be 64 lowercase hex")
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
    if lo > hi + 1e-12:
        _fail("BAD_CI", f"{where}: lo={lo} > hi={hi}")
    return lo, hi


# ---------------------------------------------------------------- shared sections
def _validate_hw_block(
    hw: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> dict[str, Any]:
    _req_exact_keys(hw, _HW_FIELDS, where)
    gpu_name = _req_str(hw, "gpu_name", where)
    driver = _req_str(hw, "driver_version", where)
    vram_total = _req_float(hw, "vram_total_mib", where, lo=100.0, hi=1e7)
    _req_float(hw, "vram_used_mib", where, lo=0.0, hi=vram_total + 100.0)
    _req_float(hw, "power_draw_w", where, lo=0.0, hi=1000.0)
    enf_cap = _req_float(hw, "enforced_power_cap_w", where, lo=1.0, hi=1000.0)
    mgmt_cap = _req_float(hw, "mgmt_power_cap_w", where, lo=1.0, hi=1000.0)
    cap_ok = _req_bool(hw, "power_cap_70w_ok", where)
    temp_c = _req_float(hw, "temp_c", where, lo=-20.0, hi=150.0)
    _req_float(hw, "sm_clock_mhz", where, lo=1.0, hi=5000.0)
    _req_float(hw, "mem_clock_mhz", where, lo=1.0, hi=20000.0)
    if gpu_name != GPU_NAME:
        holds.append(f"{prefix}_NOT_TESLA_T4")
    if (
        not cap_ok
        or abs(enf_cap - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W
        or abs(mgmt_cap - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W
    ):
        holds.append(f"{prefix}_POWER_LIMIT_NOT_70W")
    return {
        "gpu_name": gpu_name,
        "driver_version": driver,
        "vram_total_mib": vram_total,
        "enforced_power_cap_w": enf_cap,
        "mgmt_power_cap_w": mgmt_cap,
        "power_cap_70w_ok": cap_ok,
        "temp_c": temp_c,
    }


def _validate_sw_block(
    sw: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> dict[str, Any]:
    _req_exact_keys(sw, _SW_FIELDS, where)
    py_v = _req_str(sw, "python_version", where)
    torch_v = _req_str(sw, "torch_version", where)
    cuda_v = _req_str(sw, "cuda_version_torch", where)
    tf_v = _req_str(sw, "transformers_version", where)
    cc = _req_list(sw, "compute_capability", where)
    if len(cc) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in cc):
        _fail("BAD_TYPE", f"{where}.compute_capability: expected [int, int]")
    cc_tuple = (cc[0], cc[1])
    if cc_tuple != COMPUTE_CAPABILITY:
        holds.append(f"{prefix}_NOT_SM75")
    return {
        "python_version": py_v,
        "torch_version": torch_v,
        "cuda_version_torch": cuda_v,
        "transformers_version": tf_v,
        "compute_capability": list(cc_tuple),
    }


def _validate_dataset_block(
    ds: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> dict[str, Any]:
    _req_exact_keys(ds, _DATASET_FIELDS, where)
    ds_id = _req_str(ds, "dataset_id", where)
    ds_file = _req_str(ds, "dataset_file", where)
    ds_sha = _req_str(ds, "dataset_sha", where)
    lines = _req_int(ds, "num_nonempty_lines", where, lo=1)
    chars = _req_int(ds, "num_chars", where, lo=1)
    text_sha = _req_sha256(ds, "text_sha256", where)
    if (
        ds_id != DATASET_ID
        or ds_file != DATASET_FILE
        or ds_sha != DATASET_SHA
        or lines != DATASET_NUM_NONEMPTY_LINES
        or chars != DATASET_NUM_CHARS
        or text_sha != DATASET_TEXT_SHA256
    ):
        holds.append(f"{prefix}_DATASET_MISMATCH")
    return {
        "dataset_id": ds_id,
        "dataset_sha": ds_sha,
        "text_sha256": text_sha,
        "num_nonempty_lines": lines,
        "num_chars": chars,
    }


def _validate_model_block(
    model: Mapping[str, Any],
    where: str,
    holds: list[str],
    prefix: str,
    *,
    expect_attn_impl: bool,
) -> dict[str, Any]:
    _req_exact_keys(
        model, _E43B_MODEL_FIELDS if expect_attn_impl else _E43_MODEL_FIELDS, where
    )
    model_id = _req_str(model, "model_id", where)
    rev = _req_str(model, "revision_sha", where)
    lic = _req_str(model, "license", where)
    dtype = _req_str(model, "dtype", where)
    if expect_attn_impl:
        _req_str(model, "attn_implementation", where)
    params = _req_int(model, "num_parameters", where, lo=1)
    layers = _req_int(model, "num_hidden_layers", where, lo=1)
    q_heads = _req_int(model, "num_attention_heads", where, lo=1)
    kv_heads = _req_int(model, "num_key_value_heads", where, lo=1)
    head_dim = _req_int(model, "head_dim", where, lo=1)
    hidden = _req_int(model, "hidden_size", where, lo=1)
    inter = _req_int(model, "intermediate_size", where, lo=1)
    vocab = _req_int(model, "vocab_size", where, lo=1)
    max_pos = _req_int(model, "max_position_embeddings", where, lo=1)
    rope = _req_float(model, "rope_theta", where, lo=1.0, hi=1e12)
    rad_mask = _req_list(model, "rad_mask_hex", where)
    if (
        len(rad_mask) != 4
        or not all(isinstance(x, str) for x in rad_mask)
        or tuple(x.upper().replace("0X", "0x") for x in rad_mask)
        != EXPECTED_RADEMACHER_MASK_HEX
    ):
        _fail("RADEMACHER_MASK_MISMATCH", f"{where}.rad_mask_hex={rad_mask!r}")
    if model_id != MODEL_ID:
        holds.append(f"{prefix}_MODEL_MISMATCH")
    if rev != MODEL_REVISION_SHA:
        holds.append(f"{prefix}_MODEL_REVISION_MISMATCH")
    if (
        lic != MODEL_LICENSE
        or dtype != MODEL_DTYPE
        or params != MODEL_NUM_PARAMS
        or layers != MODEL_NUM_LAYERS
        or q_heads != MODEL_NUM_Q_HEADS
        or kv_heads != MODEL_NUM_KV_HEADS
        or head_dim != MODEL_HEAD_DIM
        or hidden != MODEL_HIDDEN_SIZE
        or inter != MODEL_INTERMEDIATE_SIZE
        or vocab != MODEL_VOCAB_SIZE
        or max_pos != MODEL_MAX_POS
        or abs(rope - MODEL_ROPE_THETA) > 1.0
    ):
        holds.append(f"{prefix}_MODEL_CONFIG_MISMATCH")
    return {
        "model_id": model_id,
        "revision_sha": rev,
        "num_parameters": params,
        "num_hidden_layers": layers,
        "head_dim": head_dim,
        "rad_mask_hex": list(EXPECTED_RADEMACHER_MASK_HEX),
    }


def _validate_kurtosis_dist(obj: Mapping[str, Any], where: str) -> float:
    _req_exact_keys(obj, _KURTOSIS_DIST_FIELDS, where)
    mean = _req_float(obj, "mean", where, lo=1.0, hi=1000.0)
    _req_float(obj, "std", where, lo=0.0, hi=1000.0)
    _req_float(obj, "median", where, lo=1.0, hi=1000.0)
    _req_float(obj, "p95", where, lo=1.0, hi=10000.0)
    _req_float(obj, "p99", where, lo=1.0, hi=10000.0)
    _req_float(obj, "max", where, lo=1.0, hi=100000.0)
    return mean


def _validate_uip_ratio_block(
    obj: Mapping[str, Any], where: str
) -> tuple[float, float]:
    _req_exact_keys(obj, _UIP_RATIO_FIELDS, where)
    mean = _req_float(obj, "mean", where, lo=0.5, hi=3.0)
    _req_float(obj, "std", where, lo=0.0, hi=3.0)
    _req_float(obj, "median", where, lo=0.5, hi=3.0)
    p05 = _req_float(obj, "p05", where, lo=0.0, hi=5.0)
    p95 = _req_float(obj, "p95", where, lo=0.0, hi=5.0)
    if p05 > p95 + 1e-9:
        _fail("BAD_RANGE", f"{where}: p05={p05} > p95={p95}")
    theory = _req_float(obj, "theoretical_gaussian", where, lo=0.5, hi=3.0)
    return mean, theory


def _validate_pack_checks(
    pack: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> None:
    _req_exact_keys(pack, frozenset(EXPECTED_PACK_BYTES.keys()), where)
    for fmt, exp_bytes in EXPECTED_PACK_BYTES.items():
        entry = _req_dict(pack, fmt, where)
        _req_exact_keys(
            entry, frozenset({"packed_bytes_per_row", "max_int_err"}), f"{where}.{fmt}"
        )
        bpr = _req_int(entry, "packed_bytes_per_row", f"{where}.{fmt}", lo=1)
        err = _req_int(entry, "max_int_err", f"{where}.{fmt}", lo=0)
        if bpr != exp_bytes:
            _fail("ARITHMETIC_MISMATCH", f"{where}.{fmt}: bytes={bpr} != {exp_bytes}")
        if err != 0:
            holds.append(f"{prefix}_PACK_UNPACK_ERROR_{fmt.upper()}")


# ---------------------------------------------------------------- E43 validation
def validate_e43_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate an E43 real-LLM validation receipt independently."""
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "E43 receipt must be a mapping")
    _scan_doc(doc, "$e43")
    _req_exact_keys(doc, _E43_TOP_FIELDS, "$e43")

    holds: list[str] = []
    if _req_str(doc, "experiment", "$e43") != E43_EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"unexpected E43 experiment {doc['experiment']!r}")
    ts = _req_utc(doc, "timestamp_utc", "$e43")
    script_sha = _req_sha256(doc, "script_sha256", "$e43")
    _req_str(doc, "script_sha256_source", "$e43")
    seal = _req_sha256(doc, "receipt_sha256", "$e43")
    computed_seal = canonical_sha256(doc, "receipt_sha256")
    if not hmac.compare_digest(computed_seal, seal):
        _fail("BAD_SELF_SEAL", f"E43 expected seal {computed_seal}, got {seal}")

    if receipt_file_sha256 is not None:
        if _SHA_RE.match(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", "invalid E43 receipt_file_sha256")
        _check_pin(
            "e43.receipt_file_sha256", receipt_file_sha256, expected_receipt_file_sha256
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("MISSING_DIGEST", "e43 receipt_file_sha256 required for pin check")
    _check_pin("e43.receipt_sha256", seal, expected_receipt_sha256)
    _check_pin("e43.script_sha256", script_sha, expected_script_sha256)

    status = _req_str(doc, "status", "$e43")
    if status != "OK":
        holds.append("E43_STATUS_NOT_OK")
    wall_s = _req_float(doc, "total_wall_s", "$e43", lo=0.01, hi=1e6)

    hw_start = _validate_hw_block(
        _req_dict(doc, "hardware_start", "$e43"),
        "$e43.hardware_start",
        holds,
        "E43_HW_START",
    )
    hw_end = _validate_hw_block(
        _req_dict(doc, "hardware_end", "$e43"), "$e43.hardware_end", holds, "E43_HW_END"
    )
    if (
        hw_start["gpu_name"] != hw_end["gpu_name"]
        or hw_start["driver_version"] != hw_end["driver_version"]
        or hw_start["vram_total_mib"] != hw_end["vram_total_mib"]
    ):
        holds.append("E43_HW_START_END_MISMATCH")
    sw = _validate_sw_block(
        _req_dict(doc, "software", "$e43"), "$e43.software", holds, "E43"
    )
    dataset = _validate_dataset_block(
        _req_dict(doc, "dataset", "$e43"), "$e43.dataset", holds, "E43"
    )
    model = _validate_model_block(
        _req_dict(doc, "model", "$e43"),
        "$e43.model",
        holds,
        "E43",
        expect_attn_impl=False,
    )

    # Method catalog
    catalog = _req_list(doc, "method_catalog", "$e43")
    if len(catalog) != len(_E43_METHODS):
        _fail(
            "BAD_COUNT",
            f"E43 method_catalog length {len(catalog)} != {len(_E43_METHODS)}",
        )
    cat_bytes: dict[str, int] = {}
    for idx, entry in enumerate(catalog):
        if not isinstance(entry, dict):
            _fail("BAD_TYPE", f"$e43.method_catalog[{idx}] must be object")
        name = _req_str(entry, "name", f"$e43.method_catalog[{idx}]")
        if name in cat_bytes:
            _fail("DUPLICATE_METHOD", f"E43 catalog duplicate {name!r}")
        _req_str(entry, "k_fmt", f"$e43.method_catalog[{idx}]")
        _req_str(entry, "v_fmt", f"$e43.method_catalog[{idx}]")
        _req_bool(entry, "use_fwht", f"$e43.method_catalog[{idx}]")
        _req_bool(entry, "use_mc", f"$e43.method_catalog[{idx}]")
        _req_int(entry, "sink_tokens", f"$e43.method_catalog[{idx}]", lo=0, hi=4096)
        _req_int(entry, "recent_window", f"$e43.method_catalog[{idx}]", lo=0, hi=4096)
        _req_str(entry, "description", f"$e43.method_catalog[{idx}]")
        bkv = _req_int(
            entry, "bytes_per_kv", f"$e43.method_catalog[{idx}]", lo=0, hi=4096
        )
        bpe = _req_float(
            entry, "bits_per_elem_eff", f"$e43.method_catalog[{idx}]", lo=0.0, hi=128.0
        )
        _check_close(
            f"e43.catalog.{name}.bits_per_elem_eff", bpe, bkv / 32.0, abs_tol=1e-4
        )
        comp = entry.get("compression_vs_fp16")
        if bkv == 0:
            if comp is not None:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"e43.catalog.{name}: expected null compression for 0 B",
                )
        else:
            if isinstance(comp, bool) or not isinstance(comp, (int, float)):
                _fail("BAD_TYPE", f"e43.catalog.{name}: expected numeric compression")
            _check_close(
                f"e43.catalog.{name}.compression_vs_fp16",
                float(comp),
                512.0 / bkv,
                abs_tol=1e-4,
                rel_tol=1e-4,
            )
        cat_bytes[name] = bkv
    if set(cat_bytes) != set(_E43_METHODS):
        _fail(
            "SCHEMA_KEYS",
            f"E43 method_catalog mismatch: {sorted(set(cat_bytes) ^ set(_E43_METHODS))}",
        )

    # Bit-exact verification
    bev = _req_dict(doc, "bit_exact_verification", "$e43")
    if not _req_bool(bev, "rad_mask_sha256_verified", "$e43.bev"):
        holds.append("E43_RAD_MASK_UNVERIFIED")
    fwht_err = _req_float(bev, "fwht_orthogonality_max_err", "$e43.bev", lo=0.0, hi=1.0)
    if fwht_err > 1e-5:
        holds.append("E43_FWHT_ORTHO_ERR_HIGH")
    mc_err = _req_float(
        bev, "softmax_mean_centering_invariance_max_err", "$e43.bev", lo=0.0, hi=1.0
    )
    if mc_err > 1e-4:
        holds.append("E43_MC_INVARIANCE_ERR_HIGH")
    _validate_pack_checks(
        _req_dict(bev, "pack_unpack_checks", "$e43.bev"), "$e43.bev.pack", holds, "E43"
    )
    _req_float(bev, "rotated_domain_attn_equiv_max_err", "$e43.bev", lo=0.0, hi=1.0)
    rot_cos = _req_float(
        bev, "rotated_domain_attn_equiv_cos", "$e43.bev", lo=-1.0001, hi=1.0001
    )
    if rot_cos < 0.99999:
        holds.append("E43_ROT_ATTN_EQUIV_LOW")
    syn_uip_2 = _req_float(bev, "gaussian_uip_over_l2_2bit", "$e43.bev", lo=0.5, hi=3.0)
    syn_uip_1 = _req_float(bev, "gaussian_uip_over_l2_1bit", "$e43.bev", lo=0.5, hi=3.0)
    if (
        abs(syn_uip_2 - THEORY_UIP_L2_2BIT) > 0.02
        or abs(syn_uip_1 - THEORY_UIP_L2_1BIT) > 0.03
    ):
        holds.append("E43_SYNTHETIC_UIP_RATIO_MISMATCH")
    if not _req_bool(bev, "all_methods_non_fallback_verified", "$e43.bev"):
        holds.append("E43_FALLBACK_DETECTED")
    if _req_int(bev, "num_methods_verified", "$e43.bev", lo=0) != len(_E43_METHODS):
        holds.append("E43_METHODS_VERIFIED_COUNT_MISMATCH")

    # Suite A
    sa = _req_dict(doc, "suite_a_activation_and_attention", "$e43")
    if _req_int(sa, "seq_len", "$e43.suite_a", lo=1) != 4096:
        _fail("BAD_RANGE", "E43 suite_a seq_len != 4096")
    _req_int(sa, "num_eval_queries", "$e43.suite_a", lo=1)
    _req_sha256(sa, "prompt_tokens_sha256", "$e43.suite_a")
    cv = _req_dict(sa, "capture_verification", "$e43.suite_a")
    if (
        _req_float(
            cv,
            "min_cosine_vs_model_self_attn",
            "$e43.suite_a.cv",
            lo=-1.0001,
            hi=1.0001,
        )
        < 0.9999
    ):
        holds.append("E43_CAPTURE_COSINE_LOW")
    _req_float(
        cv, "max_abs_err_vs_model_self_attn", "$e43.suite_a.cv", lo=0.0, hi=100.0
    )

    per_layer = _req_list(sa, "per_layer_activation_stats", "$e43.suite_a")
    if len(per_layer) != MODEL_NUM_LAYERS:
        _fail(
            "BAD_COUNT",
            f"E43 per_layer_activation_stats len={len(per_layer)} != {MODEL_NUM_LAYERS}",
        )
    for i, row in enumerate(per_layer):
        if not isinstance(row, dict):
            _fail("BAD_TYPE", f"$e43.suite_a.per_layer[{i}]")
        if _req_int(row, "layer", f"$e43.suite_a.per_layer[{i}]", lo=0) != i:
            _fail("BAD_ORDER", f"E43 per_layer layer mismatch at {i}")
        raw_n = _req_float(
            row, "k_raw_l2norm_mean", f"$e43.suite_a.per_layer[{i}]", lo=1e-6, hi=1e6
        )
        mc_n = _req_float(
            row, "k_mc_l2norm_mean", f"$e43.suite_a.per_layer[{i}]", lo=1e-6, hi=1e6
        )
        red = _req_float(
            row,
            "k_mc_norm_reduction_x",
            f"$e43.suite_a.per_layer[{i}]",
            lo=1e-6,
            hi=1e6,
        )
        _check_close(
            f"e43.suite_a.per_layer[{i}].norm_red",
            red,
            raw_n / mc_n,
            abs_tol=1e-3,
            rel_tol=1e-3,
        )
        _req_float(
            row,
            "k_kurt_raw_before_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=1.0,
            hi=1000.0,
        )
        _req_float(
            row,
            "k_kurt_raw_after_fwht_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=1.0,
            hi=1000.0,
        )
        _req_float(
            row,
            "k_kurt_mc_before_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=1.0,
            hi=1000.0,
        )
        _req_float(
            row,
            "k_kurt_mc_after_fwht_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=1.0,
            hi=1000.0,
        )
        _req_float(
            row,
            "v_kurt_before_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=1.0,
            hi=1000.0,
        )
        _req_float(
            row,
            "v_kurt_after_fwht_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=1.0,
            hi=1000.0,
        )
        _req_float(
            row,
            "sink_attn_mass_tok0_3",
            f"$e43.suite_a.per_layer[{i}]",
            lo=0.0,
            hi=1.0,
        )
        _req_float(
            row,
            "k2_s_uip_over_s_l2_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=0.5,
            hi=3.0,
        )
        _req_float(
            row,
            "k1_s_uip_over_s_l2_mean",
            f"$e43.suite_a.per_layer[{i}]",
            lo=0.5,
            hi=3.0,
        )

    ks = _req_dict(sa, "kurtosis_summary", "$e43.suite_a")
    k_raw_b = _validate_kurtosis_dist(
        _req_dict(ks, "k_raw_before_fwht", "$e43.ks"), "$e43.ks.k_raw_before"
    )
    k_raw_a = _validate_kurtosis_dist(
        _req_dict(ks, "k_raw_after_fwht", "$e43.ks"), "$e43.ks.k_raw_after"
    )
    k_mc_b = _validate_kurtosis_dist(
        _req_dict(ks, "k_mc_before_fwht", "$e43.ks"), "$e43.ks.k_mc_before"
    )
    k_mc_a = _validate_kurtosis_dist(
        _req_dict(ks, "k_mc_after_fwht", "$e43.ks"), "$e43.ks.k_mc_after"
    )
    v_b = _validate_kurtosis_dist(
        _req_dict(ks, "v_before_fwht", "$e43.ks"), "$e43.ks.v_before"
    )
    v_a = _validate_kurtosis_dist(
        _req_dict(ks, "v_after_fwht", "$e43.ks"), "$e43.ks.v_after"
    )
    k_raw_red = _req_float(
        ks, "k_raw_kurtosis_reduction_mean", "$e43.ks", lo=0.1, hi=1000.0
    )
    k_mc_red = _req_float(
        ks, "k_mc_kurtosis_reduction_mean", "$e43.ks", lo=0.1, hi=1000.0
    )
    v_red = _req_float(ks, "v_kurtosis_reduction_mean", "$e43.ks", lo=0.1, hi=1000.0)
    _check_close(
        "e43.ks.k_raw_red", k_raw_red, k_raw_b / k_raw_a, abs_tol=1e-3, rel_tol=1e-3
    )
    _check_close(
        "e43.ks.k_mc_red", k_mc_red, k_mc_b / k_mc_a, abs_tol=1e-3, rel_tol=1e-3
    )
    _check_close("e43.ks.v_red", v_red, v_b / v_a, abs_tol=1e-3, rel_tol=1e-3)
    if k_raw_b < 8.0 or not (2.5 <= k_raw_a <= 3.5) or not (2.5 <= v_a <= 3.5):
        holds.append("E43_KURTOSIS_COLLAPSE_FAILED")

    l0_red = _req_float(ks, "l0_norm_reduction_x", "$e43.ks", lo=0.1, hi=1e6)
    _check_close(
        "e43.ks.l0_norm_reduction_x",
        l0_red,
        float(per_layer[0]["k_raw_l2norm_mean"])
        / float(per_layer[0]["k_mc_l2norm_mean"]),
        abs_tol=1e-2,
        rel_tol=1e-3,
    )
    rope_spec = _req_dict(ks, "l0_k_bias_rope_spectrum", "$e43.ks")
    _req_exact_keys(rope_spec, _ROPE_SPECTRUM_FIELDS, "$e43.rope")
    _req_float(rope_spec, "high_freq_pairs_0_16_rms_norm", "$e43.rope", lo=0.0, hi=1e6)
    _req_float(rope_spec, "mid_hi_pairs_16_32_rms_norm", "$e43.rope", lo=0.0, hi=1e6)
    _req_float(rope_spec, "mid_lo_pairs_32_48_rms_norm", "$e43.rope", lo=0.0, hi=1e6)
    _req_float(rope_spec, "low_freq_pairs_48_64_rms_norm", "$e43.rope", lo=0.0, hi=1e6)
    low_freq_frac = _req_float(
        rope_spec, "low_freq_energy_fraction", "$e43.rope", lo=0.0, hi=1.0
    )
    top_bias = _req_list(ks, "top_k_proj_bias_layers", "$e43.ks")
    if not top_bias:
        _fail("BAD_TYPE", "E43 top_k_proj_bias_layers empty or malformed")
    for idx, tb_row in enumerate(top_bias):
        if not isinstance(tb_row, dict):
            _fail("BAD_TYPE", f"E43 top_k_proj_bias_layers[{idx}] malformed")
        _req_int(
            tb_row,
            "layer",
            f"$e43.top_bias[{idx}]",
            lo=0,
            hi=MODEL_NUM_LAYERS - 1,
        )
        _req_float(tb_row, "max_head_l2_norm", f"$e43.top_bias[{idx}]", lo=0.0, hi=1e6)
        _req_float(tb_row, "max_abs", f"$e43.top_bias[{idx}]", lo=0.0, hi=1e6)
    l0_bias_norm = float(top_bias[0]["max_head_l2_norm"])
    if (
        int(top_bias[0]["layer"]) != 0
        or l0_bias_norm < 500.0
        or l0_red < 20.0
        or low_freq_frac < 0.99
    ):
        holds.append("E43_L0_BIAS_ANOMALY_NOT_CONFIRMED")
    sink_mean = _req_float(
        ks, "real_sink_attn_mass_mean_28l", "$e43.ks", lo=0.0, hi=1.0
    )
    sink_max = _req_float(ks, "real_sink_attn_mass_max_28l", "$e43.ks", lo=0.0, hi=1.0)
    sink_min = _req_float(ks, "real_sink_attn_mass_min_28l", "$e43.ks", lo=0.0, hi=1.0)
    if not (sink_min - 1e-6 <= sink_mean <= sink_max + 1e-6):
        _fail("BAD_RANGE", "E43 real_sink_attn_mass min/mean/max ordering invalid")

    uip_sum = _req_dict(sa, "uip_ratio_summary", "$e43.suite_a")
    k2_uip = _req_dict(uip_sum, "k2_fwht_s_uip_over_s_l2", "$e43.uip")
    k1_uip = _req_dict(uip_sum, "k1_fwht_s_uip_over_s_l2", "$e43.uip")
    k2_emp, k2_th = _validate_uip_ratio_block(k2_uip, "$e43.uip.k2")
    k1_emp, k1_th = _validate_uip_ratio_block(k1_uip, "$e43.uip.k1")
    _check_close("e43.uip.k2.theory", k2_th, THEORY_UIP_L2_2BIT, abs_tol=1e-4)
    _check_close("e43.uip.k1.theory", k1_th, THEORY_UIP_L2_1BIT, abs_tol=1e-4)
    if (
        abs(k2_emp - THEORY_UIP_L2_2BIT) > 0.02
        or abs(k1_emp - THEORY_UIP_L2_1BIT) > 0.03
    ):
        holds.append("E43_EMPIRICAL_UIP_RATIO_MISMATCH")

    sa_methods = _req_dict(sa, "methods", "$e43.suite_a")
    _req_exact_keys(sa_methods, frozenset(_E43_METHODS), "$e43.suite_a.methods")
    for m, mv in sa_methods.items():
        if not isinstance(mv, dict):
            _fail("BAD_TYPE", f"$e43.suite_a.methods.{m}")
        if _req_int(mv, "bytes_per_kv", f"$e43.suite_a.{m}", lo=0) != cat_bytes[m]:
            _fail("ARITHMETIC_MISMATCH", f"E43 suite_a.{m} bytes_per_kv mismatch")
        _req_bool(mv, "use_mc", f"$e43.suite_a.{m}")
        _req_int(mv, "sink_tokens", f"$e43.suite_a.{m}", lo=0, hi=4096)
        _req_int(mv, "recent_window", f"$e43.suite_a.{m}", lo=0, hi=4096)
        _req_float(
            mv, "attn_out_cosine_mean_L1_27", f"$e43.suite_a.{m}", lo=-1.0001, hi=1.0001
        )
        _req_float(mv, "attn_out_rel_l2_mean", f"$e43.suite_a.{m}", lo=0.0, hi=100.0)
        _req_float(mv, "attn_out_rel_l2_max", f"$e43.suite_a.{m}", lo=0.0, hi=100.0)
        _req_float(mv, "softmax_l1_err_mean", f"$e43.suite_a.{m}", lo=0.0, hi=2.0)
        _req_float(mv, "softmax_l1_err_max", f"$e43.suite_a.{m}", lo=0.0, hi=2.0)
        _req_float(mv, "softmax_sink_mass_mean", f"$e43.suite_a.{m}", lo=0.0, hi=1.0)
        if mv.get("top_middle_logit_ratio_mean") is not None:
            _req_float(
                mv,
                "top_middle_logit_ratio_mean",
                f"$e43.suite_a.{m}",
                lo=-100.0,
                hi=100.0,
            )
        plc = _req_list(mv, "per_layer_cosine", f"$e43.suite_a.{m}")
        if len(plc) != MODEL_NUM_LAYERS:
            _fail("BAD_COUNT", f"E43 suite_a.{m}.per_layer_cosine len={len(plc)}")
        vals = [
            float(x)
            for x in plc
            if not isinstance(x, bool)
            and isinstance(x, (int, float))
            and math.isfinite(float(x))
        ]
        if len(vals) != MODEL_NUM_LAYERS:
            _fail(
                "BAD_TYPE", f"E43 suite_a.{m}.per_layer_cosine contains invalid entry"
            )
        cmean = _req_float(
            mv, "attn_out_cosine_mean", f"$e43.suite_a.{m}", lo=-1.0001, hi=1.0001
        )
        cmin = _req_float(
            mv, "attn_out_cosine_min", f"$e43.suite_a.{m}", lo=-1.0001, hi=1.0001
        )
        cmin_l = _req_int(
            mv,
            "attn_out_cosine_min_layer",
            f"$e43.suite_a.{m}",
            lo=0,
            hi=MODEL_NUM_LAYERS - 1,
        )
        _check_close(
            f"e43.suite_a.{m}.cos_mean", cmean, statistics.fmean(vals), abs_tol=1e-4
        )
        _check_close(f"e43.suite_a.{m}.cos_min", cmin, min(vals), abs_tol=1e-4)
        if abs(vals[cmin_l] - min(vals)) > 1e-6:
            _fail(
                "ARITHMETIC_MISMATCH", f"E43 suite_a.{m}.cos_min_layer={cmin_l} != min"
            )

    if float(sa_methods["fp16_mc_invariance_check"]["attn_out_cosine_min"]) < 0.9999:
        holds.append("E43_SUITE_A_MC_INVARIANCE_FAILED")
    if (
        float(sa_methods["raw_e40_fwht_k4v6__s0r0"]["attn_out_cosine_min"]) >= 0.6
        or int(sa_methods["raw_e40_fwht_k4v6__s0r0"]["attn_out_cosine_min_layer"]) != 0
    ):
        holds.append("E43_RAW_L0_COLLAPSE_NOT_CONFIRMED")
    if (
        float(sa_methods["neg_ctrl_zero_kv"]["attn_out_cosine_mean"]) > 0.1
        or float(sa_methods["neg_ctrl_rand_kv"]["attn_out_cosine_mean"]) > 0.1
    ):
        holds.append("E43_SUITE_A_NEG_CTRL_FAILED")

    # Suite B
    sb = _req_dict(doc, "suite_b_ppl_kl_top1", "$e43")
    sb_eq = _req_dict(sb, "equivalence_check", "$e43.suite_b")
    _req_exact_keys(sb_eq, _E43_SB_EQ_FIELDS, "$e43.suite_b.eq")
    _req_float(
        sb_eq, "fp16_vs_native_max_logit_diff", "$e43.suite_b.eq", lo=0.0, hi=100.0
    )
    _req_float(
        sb_eq,
        "fp16_vec_vs_native_max_logit_diff",
        "$e43.suite_b.eq",
        lo=0.0,
        hi=100.0,
    )
    _req_float(sb_eq, "fp16_vec_vs_native_kl", "$e43.suite_b.eq", lo=0.0, hi=100.0)
    _req_float(
        sb_eq,
        "fp16_mc_invariance_max_logit_diff",
        "$e43.suite_b.eq",
        lo=0.0,
        hi=100.0,
    )
    fp16_mc_kl = _req_float(
        sb_eq, "fp16_mc_invariance_kl", "$e43.suite_b.eq", lo=0.0, hi=100.0
    )
    fp16_mc_cos = _req_float(
        sb_eq, "fp16_mc_invariance_cos", "$e43.suite_b.eq", lo=-1.0001, hi=1.0001
    )
    if fp16_mc_cos < 0.9999 or fp16_mc_kl > 1e-3:
        holds.append("E43_SUITE_B_MC_INVARIANCE_FAILED")
    _req_float(
        sb_eq,
        "s0r0_chunked_vs_sequential_max_logit_diff",
        "$e43.suite_b.eq",
        lo=0.0,
        hi=100.0,
    )
    s0r0_kl = _req_float(
        sb_eq, "s0r0_chunked_vs_sequential_kl", "$e43.suite_b.eq", lo=0.0, hi=100.0
    )
    s0r0_cos = _req_float(
        sb_eq,
        "s0r0_chunked_vs_sequential_cos",
        "$e43.suite_b.eq",
        lo=-1.0001,
        hi=1.0001,
    )
    _req_float(sb_eq, "fp16_top1_agree_pct", "$e43.suite_b.eq", lo=0.0, hi=100.0)
    _req_float(sb_eq, "fp16_vec_top1_agree_pct", "$e43.suite_b.eq", lo=0.0, hi=100.0)
    _req_float(sb_eq, "fp16_mc_top1_agree_pct", "$e43.suite_b.eq", lo=0.0, hi=100.0)
    s0r0_top1 = _req_float(
        sb_eq,
        "s0r0_chunked_vs_seq_top1_agree_pct",
        "$e43.suite_b.eq",
        lo=0.0,
        hi=100.0,
    )
    if s0r0_kl > 0.05 or s0r0_cos < 0.99 or s0r0_top1 < 95.0:
        holds.append("E43_SUITE_B_S0R0_CHUNKED_EQUIV_FAILED")
    eval_toks = _req_int(sb, "eval_tokens", "$e43.suite_b", lo=1)
    sb_ctx = _req_dict(sb, "contexts", "$e43.suite_b")
    _req_exact_keys(sb_ctx, frozenset({"2048", "4096"}), "$e43.suite_b.contexts")
    for ctx_key in ("2048", "4096"):
        cobj = _req_dict(sb_ctx, ctx_key, "$e43.suite_b.contexts")
        if _req_int(cobj, "context_len", f"$e43.sb.{ctx_key}", lo=1) != int(ctx_key):
            _fail("BAD_RANGE", f"E43 sb.{ctx_key} context_len mismatch")
        if _req_int(cobj, "eval_tokens", f"$e43.sb.{ctx_key}", lo=1) != eval_toks:
            _fail("BAD_RANGE", f"E43 sb.{ctx_key} eval_tokens mismatch")
        _req_sha256(cobj, "tokens_sha256", f"$e43.sb.{ctx_key}")
        _req_float(cobj, "elapsed_s", f"$e43.sb.{ctx_key}", lo=0.0, hi=1e6)
        cm = _req_dict(cobj, "methods", f"$e43.sb.{ctx_key}")
        _req_exact_keys(cm, frozenset(_E43_METHODS), f"$e43.sb.{ctx_key}.methods")
        fp_ppl = _req_float(
            _req_dict(cm, "fp16_ref", f"$e43.sb.{ctx_key}"),
            "ppl",
            f"$e43.sb.{ctx_key}.fp16",
            lo=1.0,
            hi=1e9,
        )
        for m, mv in cm.items():
            if not isinstance(mv, dict):
                _fail("BAD_TYPE", f"$e43.sb.{ctx_key}.{m}")
            if (
                _req_int(mv, "bytes_per_kv", f"$e43.sb.{ctx_key}.{m}", lo=0)
                != cat_bytes[m]
            ):
                _fail("ARITHMETIC_MISMATCH", f"E43 sb.{ctx_key}.{m} bytes mismatch")
            _req_bool(mv, "use_mc", f"$e43.sb.{ctx_key}.{m}")
            _req_int(mv, "sink_tokens", f"$e43.sb.{ctx_key}.{m}", lo=0, hi=4096)
            _req_int(mv, "recent_window", f"$e43.sb.{ctx_key}.{m}", lo=0, hi=4096)
            nll = _req_float(mv, "nll_mean", f"$e43.sb.{ctx_key}.{m}", lo=0.0, hi=100.0)
            ppl = _req_float(mv, "ppl", f"$e43.sb.{ctx_key}.{m}", lo=1.0, hi=1e15)
            dppl = _req_float(
                mv, "delta_ppl_vs_fp16", f"$e43.sb.{ctx_key}.{m}", lo=-1e15, hi=1e15
            )
            pr = _req_float(
                mv, "ppl_ratio_vs_fp16", f"$e43.sb.{ctx_key}.{m}", lo=0.0, hi=1e15
            )
            _req_float(mv, "kl_div_mean", f"$e43.sb.{ctx_key}.{m}", lo=0.0, hi=100.0)
            _req_float(mv, "kl_div_p95", f"$e43.sb.{ctx_key}.{m}", lo=0.0, hi=100.0)
            _req_float(mv, "kl_div_max", f"$e43.sb.{ctx_key}.{m}", lo=0.0, hi=100.0)
            _req_float(mv, "top1_agree_pct", f"$e43.sb.{ctx_key}.{m}", lo=0.0, hi=100.0)
            _req_float(mv, "top5_agree_pct", f"$e43.sb.{ctx_key}.{m}", lo=0.0, hi=100.0)
            _check_close(
                f"e43.sb.{ctx_key}.{m}.ppl",
                ppl,
                math.exp(nll),
                abs_tol=1e-3,
                rel_tol=1e-3,
            )
            _check_close(
                f"e43.sb.{ctx_key}.{m}.dppl",
                dppl,
                ppl - fp_ppl,
                abs_tol=1e-2,
                rel_tol=1e-3,
            )
            _check_close(
                f"e43.sb.{ctx_key}.{m}.ratio",
                pr,
                ppl / fp_ppl,
                abs_tol=1e-3,
                rel_tol=1e-3,
            )

    sb4 = sb_ctx["4096"]["methods"]
    if float(sb4["fp16_mc_invariance_check"]["kl_div_mean"]) > 1e-3:
        holds.append("E43_SUITE_B_4K_MC_KL_HIGH")
    for raw_m in _E43_RAW_METHODS:
        if float(sb4[raw_m]["ppl"]) < 1000.0:
            holds.append("E43_RAW_PPL_COLLAPSE_NOT_CONFIRMED")
            break
    raw_mc_4k_kl_ratios: dict[str, float] = {}
    for raw_m, mc_m in _E43_RAW_MC_PAIRS:
        raw_kl = float(sb4[raw_m]["kl_div_mean"])
        mc_kl = float(sb4[mc_m]["kl_div_mean"])
        if mc_kl <= 0.0:
            _fail("BAD_RANGE", f"E43 sb.4096.{mc_m}.kl_div_mean must be positive")
        ratio = raw_kl / mc_kl
        raw_mc_4k_kl_ratios[mc_m] = round(ratio, 4)
        if ratio < RAW_MC_4K_KL_MIN_RATIO:
            holds.append("E43_RAW_MC_4K_KL_REDUCTION_BELOW_50X")
    raw_mc_4k_min_x = min(raw_mc_4k_kl_ratios.values())
    raw_mc_4k_max_x = max(raw_mc_4k_kl_ratios.values())

    if (
        float(sb4["neg_ctrl_zero_kv"]["ppl"]) < 1e5
        or float(sb4["neg_ctrl_rand_kv"]["ppl"]) < 1e5
    ):
        holds.append("E43_SUITE_B_NEG_CTRL_NOT_EXPLODED")

    # Suite C
    sc = _req_dict(doc, "suite_c_passkey_niah", "$e43")
    depths = _req_list(sc, "depths_pct", "$e43.suite_c")
    if depths != [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]:
        _fail("BAD_RANGE", f"E43 suite_c depths_pct={depths!r}")
    _req_int(sc, "max_new_tokens", "$e43.suite_c", lo=1)
    sc_ctx = _req_dict(sc, "contexts", "$e43.suite_c")
    _req_exact_keys(sc_ctx, frozenset({"4096", "8192"}), "$e43.suite_c.contexts")
    for ctx_key in ("4096", "8192"):
        cobj = _req_dict(sc_ctx, ctx_key, "$e43.suite_c.contexts")
        seq_len_c = _req_int(cobj, "seq_len", f"$e43.sc.{ctx_key}", lo=1)
        if seq_len_c != int(ctx_key):
            _fail("BAD_RANGE", f"E43 sc.{ctx_key} seq_len mismatch")
        if _req_int(cobj, "num_depths", f"$e43.sc.{ctx_key}", lo=1) != 10:
            _fail("BAD_COUNT", f"E43 sc.{ctx_key} num_depths != 10")
        _req_float(cobj, "elapsed_s", f"$e43.sc.{ctx_key}", lo=0.0, hi=1e6)
        if not _req_bool(
            cobj, "needle_bounds_verified_all_inside_quant_region", f"$e43.sc.{ctx_key}"
        ):
            holds.append(f"E43_SUITE_C_{ctx_key}_NEEDLE_BOUNDS_UNVERIFIED")
        min_sc = _req_int(cobj, "min_needle_start", f"$e43.sc.{ctx_key}", lo=0)
        max_ec = _req_int(cobj, "max_needle_end", f"$e43.sc.{ctx_key}", lo=0)
        min_ac = _req_int(cobj, "min_tokens_after_needle", f"$e43.sc.{ctx_key}", lo=0)
        if min_sc < 4 or max_ec > seq_len_c - 64 or min_ac < 64:
            holds.append(f"E43_SUITE_C_{ctx_key}_NEEDLE_OUTSIDE_QUANT_REGION")
        cm = _req_dict(cobj, "methods", f"$e43.sc.{ctx_key}")
        _req_exact_keys(cm, frozenset(_E43_METHODS), f"$e43.sc.{ctx_key}.methods")
        for m, mv in cm.items():
            if not isinstance(mv, dict):
                _fail("BAD_TYPE", f"$e43.sc.{ctx_key}.{m}")
            if (
                _req_int(mv, "bytes_per_kv", f"$e43.sc.{ctx_key}.{m}", lo=0)
                != cat_bytes[m]
            ):
                _fail("ARITHMETIC_MISMATCH", f"E43 sc.{ctx_key}.{m} bytes mismatch")
            _req_bool(mv, "use_mc", f"$e43.sc.{ctx_key}.{m}")
            _req_int(mv, "sink_tokens", f"$e43.sc.{ctx_key}.{m}", lo=0, hi=4096)
            _req_int(mv, "recent_window", f"$e43.sc.{ctx_key}.{m}", lo=0, hi=4096)
            total = _req_int(mv, "total", f"$e43.sc.{ctx_key}.{m}", lo=1)
            exact = _req_int(
                mv, "exact_matches", f"$e43.sc.{ctx_key}.{m}", lo=0, hi=total
            )
            _req_int(mv, "substring_matches", f"$e43.sc.{ctx_key}.{m}", lo=0, hi=total)
            rate = _req_float(
                mv, "exact_match_rate", f"$e43.sc.{ctx_key}.{m}", lo=0.0, hi=1.0
            )
            pde = _req_list(mv, "per_depth_exact", f"$e43.sc.{ctx_key}.{m}")
            samples = _req_list(mv, "samples", f"$e43.sc.{ctx_key}.{m}")
            if total != 10 or len(pde) != 10 or len(samples) != 10:
                _fail("BAD_COUNT", f"E43 sc.{ctx_key}.{m} count != 10")
            if any(
                isinstance(x, bool) or not isinstance(x, int) or x not in (0, 1)
                for x in pde
            ):
                _fail("BAD_TYPE", f"E43 sc.{ctx_key}.{m}.per_depth_exact invalid")
            samp_exact = [
                _req_bool(s, "exact", f"$e43.sc.{ctx_key}.{m}.samples[{idx}]")
                for idx, s in enumerate(samples)
                if isinstance(s, dict)
            ]
            if len(samp_exact) != 10:
                _fail("BAD_TYPE", f"E43 sc.{ctx_key}.{m}.samples malformed")
            if sum(pde) != exact or sum(1 for x in samp_exact if x) != exact:
                _fail(
                    "ARITHMETIC_MISMATCH", f"E43 sc.{ctx_key}.{m} exact count mismatch"
                )
            _check_close(
                f"e43.sc.{ctx_key}.{m}.rate", rate, exact / total, abs_tol=1e-4
            )

        for ok_m in ("fp16_ref", "fp16_mc_invariance_check"):
            if int(cm[ok_m]["exact_matches"]) != 10:
                holds.append(f"E43_SUITE_C_{ctx_key}_{ok_m.upper()}_NOT_10")
        for zero_m in (*_E43_RAW_METHODS, "neg_ctrl_zero_kv", "neg_ctrl_rand_kv"):
            if int(cm[zero_m]["exact_matches"]) != 0:
                holds.append(f"E43_SUITE_C_{ctx_key}_{zero_m.upper()}_NOT_ZERO")

    # Negative controls summary cross-check
    nc = _req_dict(doc, "negative_controls_summary", "$e43")
    _check_close(
        "e43.nc.fp16_ppl",
        _req_float(nc, "suite_b_4k_fp16_ppl", "$e43.nc", lo=1.0),
        float(sb4["fp16_ref"]["ppl"]),
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        "e43.nc.fp16_mc_ppl",
        _req_float(nc, "suite_b_4k_fp16_mc_ppl", "$e43.nc", lo=1.0),
        float(sb4["fp16_mc_invariance_check"]["ppl"]),
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        "e43.nc.fp16_mc_kl",
        _req_float(nc, "suite_b_4k_fp16_mc_kl", "$e43.nc", lo=0.0),
        float(sb4["fp16_mc_invariance_check"]["kl_div_mean"]),
        abs_tol=1e-6,
        rel_tol=1e-3,
    )
    _check_close(
        "e43.nc.neg_zero_ppl",
        _req_float(nc, "suite_b_4k_neg_zero_ppl", "$e43.nc", lo=1.0),
        float(sb4["neg_ctrl_zero_kv"]["ppl"]),
        abs_tol=1.0,
        rel_tol=1e-4,
    )
    _check_close(
        "e43.nc.neg_rand_ppl",
        _req_float(nc, "suite_b_4k_neg_rand_ppl", "$e43.nc", lo=1.0),
        float(sb4["neg_ctrl_rand_kv"]["ppl"]),
        abs_tol=1.0,
        rel_tol=1e-4,
    )
    if not _req_bool(nc, "suite_b_neg_controls_exploded", "$e43.nc"):
        holds.append("E43_NC_SUITE_B_NOT_EXPLODED")
    if not _req_bool(nc, "suite_c_neg_controls_all_zero", "$e43.nc"):
        holds.append("E43_NC_SUITE_C_NOT_ZERO")
    for ctx_key in ("4096", "8192"):
        tag = "4k" if ctx_key == "4096" else "8k"
        cm = sc_ctx[ctx_key]["methods"]
        for nc_key, m_key in (
            (f"suite_c_{tag}_fp16_exact", "fp16_ref"),
            (f"suite_c_{tag}_fp16_mc_exact", "fp16_mc_invariance_check"),
            (f"suite_c_{tag}_neg_zero_exact", "neg_ctrl_zero_kv"),
            (f"suite_c_{tag}_neg_rand_exact", "neg_ctrl_rand_kv"),
        ):
            if _req_int(nc, nc_key, "$e43.nc", lo=0, hi=10) != int(
                cm[m_key]["exact_matches"]
            ):
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"E43 nc.{nc_key} != suite_c.{ctx_key}.{m_key}",
                )

    unique_holds = sorted(set(holds))
    return {
        "verdict": "PASS" if not unique_holds else "HOLD",
        "holds": unique_holds,
        "experiment": E43_EXPERIMENT_ID,
        "timestamp_utc": ts,
        "status": status,
        "total_wall_s": wall_s,
        "receipt_file_sha256": receipt_file_sha256,
        "receipt_sha256": seal,
        "script_sha256": script_sha,
        "hardware_start": hw_start,
        "hardware_end": hw_end,
        "software": sw,
        "dataset": dataset,
        "model": model,
        "methods_count": len(_E43_METHODS),
        "metrics": {
            "l0_k_bias_max_head_l2_norm": l0_bias_norm,
            "l0_k_bias_low_freq_energy_fraction": low_freq_frac,
            "l0_norm_reduction_x": l0_red,
            "raw_mc_4k_kl_ratios": raw_mc_4k_kl_ratios,
            "raw_mc_4k_kl_reduction_min_x": raw_mc_4k_min_x,
            "raw_mc_4k_kl_reduction_max_x": raw_mc_4k_max_x,
            "raw_e40_k4v6_suite_a_min_cos": float(
                sa_methods["raw_e40_fwht_k4v6__s0r0"]["attn_out_cosine_min"]
            ),
            "raw_e40_k4v6_suite_b_4k_ppl": float(sb4["raw_e40_fwht_k4v6__s0r0"]["ppl"]),
            "k_raw_kurtosis_before_mean": k_raw_b,
            "k_raw_kurtosis_after_mean": k_raw_a,
            "k_raw_kurtosis_reduction_mean": k_raw_red,
            "k_mc_kurtosis_before_mean": k_mc_b,
            "k_mc_kurtosis_after_mean": k_mc_a,
            "v_kurtosis_before_mean": v_b,
            "v_kurtosis_after_mean": v_a,
            "sink_attn_mass_mean_28l": sink_mean,
            "k2_s_uip_over_s_l2_mean": k2_emp,
            "k1_s_uip_over_s_l2_mean": k1_emp,
            "s0r0_chunked_vs_sequential_kl": s0r0_kl,
            "s0r0_chunked_vs_sequential_cos": s0r0_cos,
        },
    }


# ---------------------------------------------------------------- E43b validation
def validate_e43b_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate an E43b controlled-ablation & CI receipt independently."""
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "E43b receipt must be a mapping")
    _scan_doc(doc, "$e43b")
    _req_exact_keys(doc, _E43B_TOP_FIELDS, "$e43b")

    holds: list[str] = []
    if _req_str(doc, "experiment", "$e43b") != E43B_EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"unexpected E43b experiment {doc['experiment']!r}")
    ts = _req_utc(doc, "timestamp_utc", "$e43b")
    script_sha = _req_sha256(doc, "script_sha256", "$e43b")
    _req_str(doc, "script_sha256_source", "$e43b")
    seal = _req_sha256(doc, "receipt_sha256", "$e43b")
    computed_seal = canonical_sha256(doc, "receipt_sha256")
    if not hmac.compare_digest(computed_seal, seal):
        _fail("BAD_SELF_SEAL", f"E43b expected seal {computed_seal}, got {seal}")

    if receipt_file_sha256 is not None:
        if _SHA_RE.match(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", "invalid E43b receipt_file_sha256")
        _check_pin(
            "e43b.receipt_file_sha256",
            receipt_file_sha256,
            expected_receipt_file_sha256,
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("MISSING_DIGEST", "e43b receipt_file_sha256 required for pin check")
    _check_pin("e43b.receipt_sha256", seal, expected_receipt_sha256)
    _check_pin("e43b.script_sha256", script_sha, expected_script_sha256)

    status = _req_str(doc, "status", "$e43b")
    if status != "OK":
        holds.append("E43B_STATUS_NOT_OK")
    wall_s = _req_float(doc, "total_wall_s", "$e43b", lo=0.01, hi=1e6)

    hw_start = _validate_hw_block(
        _req_dict(doc, "hardware_start", "$e43b"),
        "$e43b.hardware_start",
        holds,
        "E43B_HW_START",
    )
    hw_end = _validate_hw_block(
        _req_dict(doc, "hardware_end", "$e43b"),
        "$e43b.hardware_end",
        holds,
        "E43B_HW_END",
    )
    if (
        hw_start["gpu_name"] != hw_end["gpu_name"]
        or hw_start["driver_version"] != hw_end["driver_version"]
        or hw_start["vram_total_mib"] != hw_end["vram_total_mib"]
    ):
        holds.append("E43B_HW_START_END_MISMATCH")
    sw = _validate_sw_block(
        _req_dict(doc, "software", "$e43b"), "$e43b.software", holds, "E43B"
    )
    dataset = _validate_dataset_block(
        _req_dict(doc, "dataset", "$e43b"), "$e43b.dataset", holds, "E43B"
    )
    model = _validate_model_block(
        _req_dict(doc, "model", "$e43b"),
        "$e43b.model",
        holds,
        "E43B",
        expect_attn_impl=True,
    )

    # Catalog & byte-iso 84B verification
    catalog = _req_list(doc, "method_catalog", "$e43b")
    if len(catalog) != len(_E43B_METHODS):
        _fail(
            "BAD_COUNT",
            f"E43b method_catalog length {len(catalog)} != {len(_E43B_METHODS)}",
        )
    cat_bytes: dict[str, int] = {}
    for idx, entry in enumerate(catalog):
        if not isinstance(entry, dict):
            _fail("BAD_TYPE", f"$e43b.method_catalog[{idx}]")
        name = _req_str(entry, "name", f"$e43b.method_catalog[{idx}]")
        if name in cat_bytes:
            _fail("DUPLICATE_METHOD", f"E43b catalog duplicate {name!r}")
        _req_str(entry, "k_fmt", f"$e43b.method_catalog[{idx}]")
        _req_str(entry, "v_fmt", f"$e43b.method_catalog[{idx}]")
        _req_bool(entry, "use_fwht", f"$e43b.method_catalog[{idx}]")
        _req_bool(entry, "use_mc", f"$e43b.method_catalog[{idx}]")
        _req_int(entry, "sink_tokens", f"$e43b.method_catalog[{idx}]", lo=0, hi=4096)
        _req_int(entry, "recent_window", f"$e43b.method_catalog[{idx}]", lo=0, hi=4096)
        _req_float(
            entry,
            "effective_bytes_per_kv_at_4096",
            f"$e43b.method_catalog[{idx}]",
            lo=0.0,
            hi=4096.0,
        )
        _req_float(
            entry,
            "effective_bytes_per_kv_at_8192",
            f"$e43b.method_catalog[{idx}]",
            lo=0.0,
            hi=4096.0,
        )
        _req_str(entry, "description", f"$e43b.method_catalog[{idx}]")
        bkv = _req_int(
            entry, "bytes_per_kv", f"$e43b.method_catalog[{idx}]", lo=0, hi=4096
        )
        bpe = _req_float(
            entry,
            "bits_per_elem_eff_asymptotic",
            f"$e43b.method_catalog[{idx}]",
            lo=0.0,
            hi=128.0,
        )
        _check_close(f"e43b.catalog.{name}.bits", bpe, bkv / 32.0, abs_tol=1e-4)
        comp = entry.get("compression_vs_fp16_asymptotic")
        if bkv == 0:
            if comp is not None:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"e43b.catalog.{name}: expected null compression for 0 B",
                )
        else:
            if isinstance(comp, bool) or not isinstance(comp, (int, float)):
                _fail("BAD_TYPE", f"e43b.catalog.{name}: expected numeric compression")
            _check_close(
                f"e43b.catalog.{name}.comp",
                float(comp),
                512.0 / bkv,
                abs_tol=1e-4,
                rel_tol=1e-4,
            )
        cat_bytes[name] = bkv
    if set(cat_bytes) != set(_E43B_METHODS):
        _fail(
            "SCHEMA_KEYS",
            f"E43b method_catalog mismatch: {sorted(set(cat_bytes) ^ set(_E43B_METHODS))}",
        )
    for iso_arm in (
        "e41_fwht_k3v2_l2__s4r64",
        "e41_fwht_k3v2_uip__s4r64",
        "e41_fwht_k2v3_l2__s4r64",
        "e41_fwht_k2v3_l2_const__s4r64",
        "e41_fwht_k2v3_uip__s4r64",
    ):
        if cat_bytes[iso_arm] != 84:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"E43b {iso_arm} bytes_per_kv={cat_bytes[iso_arm]} != 84",
            )

    # Bit-exact verification
    bev = _req_dict(doc, "bit_exact_verification", "$e43b")
    rad_hex = _req_list(bev, "rad_mask_hex", "$e43b.bev")
    if (
        len(rad_hex) != 4
        or not all(isinstance(x, str) for x in rad_hex)
        or tuple(x.upper().replace("0X", "0x") for x in rad_hex)
        != EXPECTED_RADEMACHER_MASK_HEX
    ):
        _fail("RADEMACHER_MASK_MISMATCH", f"e43b.bev.rad_mask_hex={rad_hex!r}")
    if (
        _req_float(bev, "fwht_orthogonality_max_err", "$e43b.bev", lo=0.0, hi=1.0)
        > 1e-5
    ):
        holds.append("E43B_FWHT_ORTHO_ERR_HIGH")
    if (
        _req_float(
            bev,
            "softmax_mean_centering_invariance_max_err",
            "$e43b.bev",
            lo=0.0,
            hi=1.0,
        )
        > 1e-4
    ):
        holds.append("E43B_MC_INVARIANCE_ERR_HIGH")
    _validate_pack_checks(
        _req_dict(bev, "pack_unpack_checks", "$e43b.bev"),
        "$e43b.bev.pack",
        holds,
        "E43B",
    )
    gip = _req_dict(bev, "gaussian_ip_preservation", "$e43b.bev")
    _req_exact_keys(
        gip, frozenset(_E43B_IP_FORMATS), "$e43b.bev.gaussian_ip_preservation"
    )
    for fmt in _E43B_IP_FORMATS:
        fobj = _req_dict(gip, fmt, "$e43b.bev.gip")
        mu = _req_float(fobj, "mean_ip_over_xx", f"$e43b.gip.{fmt}", lo=0.0, hi=5.0)
        _req_float(fobj, "std_ip_over_xx", f"$e43b.gip.{fmt}", lo=0.0, hi=5.0)
        if fmt.endswith("_uip") and abs(mu - 1.0) > 0.005:
            holds.append(f"E43B_GIP_UIP_BIASED_{fmt.upper()}")
    if not _req_bool(bev, "k3v2_k2v3_byte_iso_84B_verified", "$e43b.bev"):
        holds.append("E43B_BYTE_ISO_UNVERIFIED")
    if not _req_bool(bev, "all_methods_non_fallback_verified", "$e43b.bev"):
        holds.append("E43B_FALLBACK_DETECTED")
    if _req_int(bev, "num_methods_verified", "$e43b.bev", lo=0) != len(_E43B_METHODS):
        holds.append("E43B_METHODS_VERIFIED_COUNT_MISMATCH")

    # Runtime equivalence check
    req = _req_dict(doc, "runtime_equivalence_check", "$e43b")
    if _req_int(req, "dual_kv_hook_layer_calls", "$e43b.req", lo=1) != MODEL_NUM_LAYERS:
        holds.append("E43B_DUAL_KV_LAYER_COUNT_MISMATCH")
    dual_kv_kls: list[float] = []
    dual_kv_coss: list[float] = []
    for k in (
        "dual_kv_vs_sequential_q72_k2v3_uip",
        "dual_kv_vs_sequential_q72_k3v2_uip",
    ):
        eq = _req_dict(req, k, "$e43b.req")
        eq_cos = _req_float(eq, "cos", f"$e43b.req.{k}", lo=-1.0001, hi=1.0001)
        eq_kl = _req_float(eq, "kl", f"$e43b.req.{k}", lo=0.0, hi=10.0)
        eq_top1 = _req_float(eq, "top1_pct", f"$e43b.req.{k}", lo=0.0, hi=100.0)
        _req_float(eq, "max_abs_diff", f"$e43b.req.{k}", lo=0.0, hi=100.0)
        dual_kv_kls.append(eq_kl)
        dual_kv_coss.append(eq_cos)
        if eq_cos < 0.9999 or eq_kl > 1e-4 or eq_top1 < 99.0:
            holds.append("E43B_DUAL_KV_EQUIV_FAILED")
    dual_kv_max_kl = max(dual_kv_kls)
    dual_kv_min_cos = min(dual_kv_coss)
    if (
        not _req_bool(
            req, "static_cache_vs_dynamic_10step_exact_token_match", "$e43b.req"
        )
        or _req_float(
            req,
            "static_cache_vs_dynamic_10step_max_logit_diff",
            "$e43b.req",
            lo=0.0,
            hi=10.0,
        )
        > 1e-2
    ):
        holds.append("E43B_STATIC_DYNAMIC_EQUIV_FAILED")

    # Suite 1: 16-window 4,096-token WikiText-2 bootstrap CIs
    s1 = _req_dict(doc, "suite_1_multiwindow_ppl_ci", "$e43b")
    n_win = _req_int(s1, "num_windows", "$e43b.s1", lo=1)
    prefill = _req_int(s1, "prefill_len", "$e43b.s1", lo=1)
    eval_pw = _req_int(s1, "eval_tokens_per_window", "$e43b.s1", lo=1)
    total_tok = _req_int(s1, "total_eval_tokens", "$e43b.s1", lo=1)
    if (n_win, prefill, eval_pw, total_tok) != (16, 1792, 256, 4096):
        _fail(
            "BAD_RANGE",
            f"E43b suite_1 window geometry mismatch: {(n_win, prefill, eval_pw, total_tok)}",
        )
    if not _req_bool(s1, "non_overlapping_verified", "$e43b.s1"):
        holds.append("E43B_SUITE1_OVERLAPPING_WINDOWS")
    starts = _req_list(s1, "window_starts", "$e43b.s1")
    pfxs = _req_list(s1, "window_sha256_prefixes", "$e43b.s1")
    if len(starts) != 16 or len(pfxs) != 16:
        _fail("BAD_COUNT", "E43b suite_1 window_starts/prefixes len != 16")
    for idx, st in enumerate(starts):
        if isinstance(st, bool) or not isinstance(st, int) or st < 0:
            _fail("BAD_TYPE", f"E43b window_starts[{idx}]")
        if idx > 0 and st - int(starts[idx - 1]) < prefill + eval_pw:
            holds.append("E43B_SUITE1_WINDOWS_OVERLAP")
    for idx, pfx in enumerate(pfxs):
        if not isinstance(pfx, str) or _SHA_PREFIX_RE.match(pfx) is None:
            _fail("BAD_DIGEST", f"E43b window_sha256_prefixes[{idx}]")
    if _req_int(s1, "bootstrap_resamples", "$e43b.s1", lo=1) != 10000:
        holds.append("E43B_SUITE1_BOOTSTRAP_NOT_10000")
    _req_int(s1, "window_stride_tokens", "$e43b.s1", lo=1)
    _req_float(s1, "elapsed_s", "$e43b.s1", lo=0.0, hi=1e6)

    s1_methods = _req_dict(s1, "methods", "$e43b.s1")
    _req_exact_keys(s1_methods, frozenset(_E43B_METHODS), "$e43b.s1.methods")
    fp16_win = _req_list(s1_methods["fp16_ref"], "per_window_nll", "$e43b.s1.fp16_ref")
    if len(fp16_win) != 16 or any(
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not math.isfinite(float(x))
        for x in fp16_win
    ):
        _fail("BAD_TYPE", "E43b suite_1 fp16_ref.per_window_nll invalid")
    fp16_win_f = [float(x) for x in fp16_win]
    fp16_ppl = _req_float(
        s1_methods["fp16_ref"], "ppl", "$e43b.s1.fp16_ref", lo=1.0, hi=1e9
    )

    win_nlls: dict[str, list[float]] = {}
    for m, mv in s1_methods.items():
        if not isinstance(mv, dict):
            _fail("BAD_TYPE", f"$e43b.s1.methods.{m}")
        if _req_int(mv, "bytes_per_kv", f"$e43b.s1.{m}", lo=0) != cat_bytes[m]:
            _fail("ARITHMETIC_MISMATCH", f"E43b s1.{m} bytes mismatch")
        _req_float(
            mv, "effective_bytes_per_kv_at_1920", f"$e43b.s1.{m}", lo=0.0, hi=4096.0
        )
        _req_bool(mv, "use_mc", f"$e43b.s1.{m}")
        _req_int(mv, "sink_tokens", f"$e43b.s1.{m}", lo=0, hi=4096)
        _req_int(mv, "recent_window", f"$e43b.s1.{m}", lo=0, hi=4096)
        wn = _req_list(mv, "per_window_nll", f"$e43b.s1.{m}")
        if len(wn) != 16 or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(float(x))
            for x in wn
        ):
            _fail("BAD_TYPE", f"E43b s1.{m}.per_window_nll invalid")
        wf = [float(x) for x in wn]
        win_nlls[m] = wf
        nll = _req_float(mv, "nll_mean", f"$e43b.s1.{m}", lo=0.0, hi=100.0)
        ppl = _req_float(mv, "ppl", f"$e43b.s1.{m}", lo=1.0, hi=1e15)
        dppl = _req_float(mv, "delta_ppl_vs_fp16", f"$e43b.s1.{m}", lo=-1e15, hi=1e15)
        pr = _req_float(mv, "ppl_ratio_vs_fp16", f"$e43b.s1.{m}", lo=0.0, hi=1e15)
        dnll = _req_float(mv, "delta_nll_vs_fp16", f"$e43b.s1.{m}", lo=-100.0, hi=100.0)
        kl = _req_float(mv, "kl_div_mean", f"$e43b.s1.{m}", lo=0.0, hi=100.0)
        top1 = _req_float(mv, "top1_agree_pct", f"$e43b.s1.{m}", lo=0.0, hi=100.0)
        _req_float(mv, "top5_agree_pct", f"$e43b.s1.{m}", lo=0.0, hi=100.0)
        _check_close(f"e43b.s1.{m}.nll_mean", nll, statistics.fmean(wf), abs_tol=1e-4)
        _check_close(
            f"e43b.s1.{m}.ppl",
            ppl,
            math.exp(statistics.fmean(wf)),
            abs_tol=1e-3,
            rel_tol=1e-3,
        )
        _check_close(
            f"e43b.s1.{m}.dppl", dppl, ppl - fp16_ppl, abs_tol=1e-2, rel_tol=1e-3
        )
        _check_close(
            f"e43b.s1.{m}.ratio", pr, ppl / fp16_ppl, abs_tol=1e-3, rel_tol=1e-3
        )
        exp_dnll = statistics.fmean(a - b for a, b in zip(wf, fp16_win_f, strict=True))
        _check_close(f"e43b.s1.{m}.dnll", dnll, exp_dnll, abs_tol=2e-4)
        wlo, whi = _check_ci_pair(
            mv.get("delta_nll_vs_fp16_window_ci95"), f"$e43b.s1.{m}.dnll_wci"
        )
        tlo_dnll, thi_dnll = _check_ci_pair(
            mv.get("delta_nll_vs_fp16_token_ci95"), f"$e43b.s1.{m}.dnll_tci"
        )
        klo, khi = _check_ci_pair(mv.get("kl_div_window_ci95"), f"$e43b.s1.{m}.kl_wci")
        tlo, thi = _check_ci_pair(
            mv.get("top1_agree_window_ci95"), f"$e43b.s1.{m}.t1_wci"
        )
        if not (wlo - 1e-4 <= dnll <= whi + 1e-4):
            _fail("BAD_CI", f"e43b.s1.{m}.delta_nll outside window CI")
        if not (tlo_dnll - 1e-4 <= dnll <= thi_dnll + 1e-4):
            _fail("BAD_CI", f"e43b.s1.{m}.delta_nll outside token CI")
        if not (klo - 1e-4 <= kl <= khi + 1e-4):
            _fail("BAD_CI", f"e43b.s1.{m}.kl outside window CI")
        if not (tlo - 1e-2 <= top1 <= thi + 1e-2):
            _fail("BAD_CI", f"e43b.s1.{m}.top1 outside window CI")

    contrasts = _req_dict(s1, "paired_contrasts", "$e43b.s1")
    _req_exact_keys(
        contrasts, frozenset(_E43B_SUITE1_CONTRASTS), "$e43b.s1.paired_contrasts"
    )
    for cname, cv in contrasts.items():
        if not isinstance(cv, dict):
            _fail("BAD_TYPE", f"$e43b.s1.paired_contrasts.{cname}")
        arm_a = _req_str(cv, "arm_a", f"$e43b.s1.c.{cname}")
        arm_b = _req_str(cv, "arm_b", f"$e43b.s1.c.{cname}")
        exp_a, exp_b = _E43B_SUITE1_CONTRAST_ARMS[cname]
        if (arm_a, arm_b) != (exp_a, exp_b):
            _fail(
                "BAD_ARM",
                f"E43b contrast {cname}: expected ({exp_a!r}, {exp_b!r}), "
                f"got ({arm_a!r}, {arm_b!r})",
            )
        wa, wb = win_nlls[arm_a], win_nlls[arm_b]
        dnll = _req_float(
            cv, "delta_nll_a_minus_b", f"$e43b.s1.c.{cname}", lo=-100.0, hi=100.0
        )
        _check_close(
            f"e43b.s1.c.{cname}.dnll",
            dnll,
            statistics.fmean(a - b for a, b in zip(wa, wb, strict=True)),
            abs_tol=2e-4,
        )
        wins = _req_int(cv, "window_wins_a_of_16", f"$e43b.s1.c.{cname}", lo=0, hi=16)
        if wins != sum(1 for a, b in zip(wa, wb, strict=True) if a < b):
            _fail("ARITHMETIC_MISMATCH", f"E43b contrast {cname} window_wins mismatch")
        for pfx in ("window", "token"):
            lo, hi = _check_ci_pair(
                cv.get(f"{pfx}_boot_ci95"), f"$e43b.s1.c.{cname}.{pfx}_ci"
            )
            if not (lo - 1e-4 <= dnll <= hi + 1e-4):
                _fail(
                    "BAD_CI",
                    f"E43b contrast {cname}.{pfx}_boot_ci95=[{lo}, {hi}] "
                    f"does not bracket delta={dnll}",
                )
            _req_float(
                cv, f"{pfx}_p_boot_two_sided", f"$e43b.s1.c.{cname}", lo=0.0, hi=1.0
            )
            verdict = _req_str(cv, f"{pfx}_ci95_verdict", f"$e43b.s1.c.{cname}")
            exp_v = (
                "A_BETTER"
                if hi < 0.0
                else ("B_BETTER" if lo > 0.0 else "CI_CROSSES_ZERO")
            )
            if verdict != exp_v:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"E43b contrast {cname}.{pfx}_verdict={verdict} != {exp_v}",
                )

    # Suite 1 scientific gates
    rot_dppl_gain = float(s1_methods["unrot_k4v4_asym"]["delta_ppl_vs_fp16"]) / max(
        1e-9, float(s1_methods["e39_fwht_k4v4_l2"]["delta_ppl_vs_fp16"])
    )
    rot_dnll_gain = float(s1_methods["unrot_k4v4_asym"]["delta_nll_vs_fp16"]) / max(
        1e-9, float(s1_methods["e39_fwht_k4v4_l2"]["delta_nll_vs_fp16"])
    )
    if (
        rot_dppl_gain < 4.0
        or rot_dnll_gain < 4.0
        or contrasts["rotation_k4v4_asym_fwht_vs_unrot"]["window_ci95_verdict"]
        != "A_BETTER"
    ):
        holds.append("E43B_ROTATION_4BIT_GAIN_BELOW_4X")
    if not (
        float(s1_methods["e41_fwht_k3v2_uip__s4r64"]["ppl"])
        < float(s1_methods["e41_fwht_k2v3_uip__s4r64"]["ppl"])
        and float(s1_methods["e41_fwht_k3v2_uip__s4r64"]["kl_div_mean"])
        < float(s1_methods["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"])
        and contrasts["iso84B_k2v3_uip_vs_k3v2_uip"]["token_ci95_verdict"] == "B_BETTER"
    ):
        holds.append("E43B_K3V2_UIP_BYTE_ISO_WIN_FAILED")
    if not (
        contrasts["k2v3_l2_const_vs_l2"]["window_ci95_verdict"] == "A_BETTER"
        and contrasts["k2v3_uip_vs_l2_const"]["window_ci95_verdict"]
        == "CI_CROSSES_ZERO"
    ):
        holds.append("E43B_MMSE_CONST_DECOMPOSITION_CHANGED")
    if not (
        float(s1_methods["e42_fwht_k1v1_uip__s4r64"]["ppl"])
        > float(s1_methods["e42_fwht_k1v1_l2__s4r64"]["ppl"])
        and contrasts["k1v1_uip_vs_l2"]["window_ci95_verdict"] == "B_BETTER"
    ):
        holds.append("E43B_K1V1_UIP_PPL_REGRESSION_NOT_CONFIRMED")
    if float(s1_methods["neg_ctrl_zero_kv"]["ppl"]) < 1e5:
        holds.append("E43B_SUITE1_NEG_CTRL_NOT_EXPLODED")

    # Suite 2: 100-trial Passkey NIAH + exact Wilson CIs + exact McNemar
    s2 = _req_dict(doc, "suite_2_high_n_passkey_niah", "$e43b")
    if _req_int(s2, "trials_per_length", "$e43b.s2", lo=1) != 50:
        _fail("BAD_COUNT", "E43b suite_2 trials_per_length != 50")
    if _req_int(s2, "total_trials_per_arm", "$e43b.s2", lo=1) != 100:
        _fail("BAD_COUNT", "E43b suite_2 total_trials_per_arm != 100")
    _req_int(s2, "max_new_tokens", "$e43b.s2", lo=1)
    s2_depths = _req_list(s2, "depths_pct", "$e43b.s2")
    if len(s2_depths) != 50 or any(
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not math.isfinite(float(x))
        or not (0.0 <= float(x) <= 100.0)
        for x in s2_depths
    ):
        _fail("BAD_TYPE", "E43b suite_2 depths_pct invalid")
    s2_arms = _req_list(s2, "arms", "$e43b.s2")
    if s2_arms != list(_E43B_NIAH_ARMS):
        _fail("SCHEMA_KEYS", "E43b suite_2 arms list mismatch")
    s2_ctx = _req_dict(s2, "contexts", "$e43b.s2")
    _req_exact_keys(s2_ctx, frozenset({"4096", "8192"}), "$e43b.s2.contexts")

    trial_bits: dict[str, dict[str, list[int]]] = {"4096": {}, "8192": {}}
    for ctx_key in ("4096", "8192"):
        cobj = _req_dict(s2_ctx, ctx_key, "$e43b.s2.contexts")
        seq_len = _req_int(cobj, "seq_len", f"$e43b.s2.{ctx_key}", lo=1)
        if (
            seq_len != int(ctx_key)
            or _req_int(cobj, "num_trials", f"$e43b.s2.{ctx_key}", lo=1) != 50
        ):
            _fail("BAD_RANGE", f"E43b s2.{ctx_key} geometry mismatch")
        _req_float(cobj, "elapsed_s", f"$e43b.s2.{ctx_key}", lo=0.0, hi=1e6)
        if not _req_bool(
            cobj,
            "needle_bounds_verified_all_inside_quant_region",
            f"$e43b.s2.{ctx_key}",
        ):
            holds.append(f"E43B_SUITE2_{ctx_key}_NEEDLE_BOUNDS_UNVERIFIED")
        min_s = _req_int(cobj, "min_needle_start", f"$e43b.s2.{ctx_key}", lo=0)
        max_e = _req_int(cobj, "max_needle_end", f"$e43b.s2.{ctx_key}", lo=0)
        min_after = _req_int(
            cobj, "min_tokens_after_needle", f"$e43b.s2.{ctx_key}", lo=0
        )
        if min_s < 4 or max_e > seq_len - 64 or min_after < 64:
            holds.append(f"E43B_SUITE2_{ctx_key}_NEEDLE_OUTSIDE_QUANT_REGION")
        pfxs2 = _req_list(cobj, "prompt_sha256_prefixes", f"$e43b.s2.{ctx_key}")
        if len(pfxs2) != 50 or any(
            not isinstance(p, str) or _SHA_PREFIX_RE.match(p) is None for p in pfxs2
        ):
            _fail("BAD_DIGEST", f"E43b s2.{ctx_key}.prompt_sha256_prefixes invalid")
        cm = _req_dict(cobj, "methods", f"$e43b.s2.{ctx_key}")
        _req_exact_keys(cm, frozenset(_E43B_NIAH_ARMS), f"$e43b.s2.{ctx_key}.methods")
        for m, mv in cm.items():
            if not isinstance(mv, dict):
                _fail("BAD_TYPE", f"$e43b.s2.{ctx_key}.{m}")
            if (
                _req_int(mv, "bytes_per_kv", f"$e43b.s2.{ctx_key}.{m}", lo=0)
                != cat_bytes[m]
            ):
                _fail("ARITHMETIC_MISMATCH", f"E43b s2.{ctx_key}.{m} bytes mismatch")
            _req_float(
                mv,
                "effective_bytes_per_kv",
                f"$e43b.s2.{ctx_key}.{m}",
                lo=0.0,
                hi=4096.0,
            )
            _req_bool(mv, "use_mc", f"$e43b.s2.{ctx_key}.{m}")
            _req_int(mv, "sink_tokens", f"$e43b.s2.{ctx_key}.{m}", lo=0, hi=4096)
            _req_int(mv, "recent_window", f"$e43b.s2.{ctx_key}.{m}", lo=0, hi=4096)
            total = _req_int(mv, "total", f"$e43b.s2.{ctx_key}.{m}", lo=1)
            exact = _req_int(
                mv, "exact_matches", f"$e43b.s2.{ctx_key}.{m}", lo=0, hi=total
            )
            _req_int(mv, "substring_matches", f"$e43b.s2.{ctx_key}.{m}", lo=0, hi=total)
            rate = _req_float(
                mv, "exact_match_rate", f"$e43b.s2.{ctx_key}.{m}", lo=0.0, hi=1.0
            )
            pte = _req_list(mv, "per_trial_exact", f"$e43b.s2.{ctx_key}.{m}")
            if (
                total != 50
                or len(pte) != 50
                or any(
                    isinstance(x, bool) or not isinstance(x, int) or x not in (0, 1)
                    for x in pte
                )
            ):
                _fail("BAD_TYPE", f"E43b s2.{ctx_key}.{m}.per_trial_exact invalid")
            if sum(pte) != exact:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"E43b s2.{ctx_key}.{m} exact != sum(per_trial_exact)",
                )
            _check_close(
                f"e43b.s2.{ctx_key}.{m}.rate", rate, exact / 50.0, abs_tol=1e-4
            )
            wlo, whi = _check_ci_pair(
                mv.get("wilson_ci95"), f"$e43b.s2.{ctx_key}.{m}.wilson"
            )
            elo, ehi = wilson_ci95(exact, 50)
            _check_close(f"e43b.s2.{ctx_key}.{m}.wilson_lo", wlo, elo, abs_tol=1e-5)
            _check_close(f"e43b.s2.{ctx_key}.{m}.wilson_hi", whi, ehi, abs_tol=1e-5)
            ft = _req_list(mv, "failed_trials", f"$e43b.s2.{ctx_key}.{m}")
            if len(ft) != min(15, 50 - exact):
                _fail("BAD_COUNT", f"E43b s2.{ctx_key}.{m}.failed_trials len={len(ft)}")
            for fitem in ft:
                if not isinstance(fitem, dict):
                    _fail("BAD_TYPE", f"E43b s2.{ctx_key}.{m}.failed_trials item")
                tidx = _req_int(
                    fitem, "trial_idx", f"$e43b.s2.{ctx_key}.{m}.ft", lo=0, hi=49
                )
                if pte[tidx] != 0:
                    _fail(
                        "ARITHMETIC_MISMATCH",
                        f"E43b s2.{ctx_key}.{m}.failed_trials[{tidx}] marked exact",
                    )
            trial_bits[ctx_key][m] = [int(x) for x in pte]

    comb = _req_dict(s2, "combined_100_trials", "$e43b.s2")
    _req_exact_keys(comb, frozenset(_E43B_NIAH_ARMS), "$e43b.s2.combined_100_trials")
    for m, mv in comb.items():
        if not isinstance(mv, dict):
            _fail("BAD_TYPE", f"$e43b.s2.comb.{m}")
        if _req_int(mv, "bytes_per_kv", f"$e43b.s2.comb.{m}", lo=0) != cat_bytes[m]:
            _fail("ARITHMETIC_MISMATCH", f"E43b s2.comb.{m} bytes mismatch")
        total = _req_int(mv, "total", f"$e43b.s2.comb.{m}", lo=1)
        exact = _req_int(mv, "exact_matches_100", f"$e43b.s2.comb.{m}", lo=0, hi=100)
        rate = _req_float(mv, "exact_match_rate", f"$e43b.s2.comb.{m}", lo=0.0, hi=1.0)
        exp_exact = sum(trial_bits["4096"][m]) + sum(trial_bits["8192"][m])
        if total != 100 or exact != exp_exact:
            _fail(
                "ARITHMETIC_MISMATCH", f"E43b s2.comb.{m}: exact={exact} != {exp_exact}"
            )
        _check_close(f"e43b.s2.comb.{m}.rate", rate, exact / 100.0, abs_tol=1e-4)
        wlo, whi = _check_ci_pair(mv.get("wilson_ci95"), f"$e43b.s2.comb.{m}.wilson")
        elo, ehi = wilson_ci95(exact, 100)
        _check_close(f"e43b.s2.comb.{m}.wilson_lo", wlo, elo, abs_tol=1e-5)
        _check_close(f"e43b.s2.comb.{m}.wilson_hi", whi, ehi, abs_tol=1e-5)

    mcn = _req_dict(s2, "paired_mcnemar_tests", "$e43b.s2")
    _req_exact_keys(
        mcn, frozenset(_E43B_MCNEMAR_CONTRASTS), "$e43b.s2.paired_mcnemar_tests"
    )
    for cname, cv in mcn.items():
        if not isinstance(cv, dict):
            _fail("BAD_TYPE", f"$e43b.s2.mcn.{cname}")
        arm_a = _req_str(cv, "arm_a", f"$e43b.s2.mcn.{cname}")
        arm_b = _req_str(cv, "arm_b", f"$e43b.s2.mcn.{cname}")
        exp_a, exp_b = _E43B_MCNEMAR_CONTRAST_ARMS[cname]
        if (arm_a, arm_b) != (exp_a, exp_b):
            _fail(
                "BAD_ARM",
                f"E43b mcnemar {cname}: expected ({exp_a!r}, {exp_b!r}), "
                f"got ({arm_a!r}, {arm_b!r})",
            )
        for bucket, ctx_pair in (
            ("at_4096", ("4096",)),
            ("at_8192", ("8192",)),
            ("combined_100", ("4096", "8192")),
        ):
            bk = _req_dict(cv, bucket, f"$e43b.s2.mcn.{cname}")
            bits_a = [b for ck in ctx_pair for b in trial_bits[ck][arm_a]]
            bits_b = [b for ck in ctx_pair for b in trial_bits[ck][arm_b]]
            ao = sum(
                1 for a, b in zip(bits_a, bits_b, strict=True) if a == 1 and b == 0
            )
            bo = sum(
                1 for a, b in zip(bits_a, bits_b, strict=True) if a == 0 and b == 1
            )
            bp = sum(
                1 for a, b in zip(bits_a, bits_b, strict=True) if a == 1 and b == 1
            )
            bf = sum(
                1 for a, b in zip(bits_a, bits_b, strict=True) if a == 0 and b == 0
            )
            if (
                _req_int(bk, "a_only_wins", f"$e43b.mcn.{cname}.{bucket}", lo=0) != ao
                or _req_int(bk, "b_only_wins", f"$e43b.mcn.{cname}.{bucket}", lo=0)
                != bo
                or _req_int(bk, "both_pass", f"$e43b.mcn.{cname}.{bucket}", lo=0) != bp
                or _req_int(bk, "both_fail", f"$e43b.mcn.{cname}.{bucket}", lo=0) != bf
                or _req_int(bk, "discordant_total", f"$e43b.mcn.{cname}.{bucket}", lo=0)
                != ao + bo
            ):
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"E43b mcnemar {cname}.{bucket} contingency mismatch",
                )
            pval = _req_float(
                bk,
                "p_mcnemar_exact_two_sided",
                f"$e43b.mcn.{cname}.{bucket}",
                lo=0.0,
                hi=1.0,
            )
            _check_close(
                f"e43b.mcn.{cname}.{bucket}.p",
                pval,
                mcnemar_exact_two_sided(ao, bo),
                abs_tol=1e-5,
            )

    # Suite 2 scientific gates
    if int(comb["fp16_ref"]["exact_matches_100"]) != 100:
        holds.append("E43B_SUITE2_FP16_NOT_100")
    if int(comb["neg_ctrl_zero_kv"]["exact_matches_100"]) != 0:
        holds.append("E43B_SUITE2_NEG_CTRL_NOT_ZERO")
    if (
        int(comb["e41_fwht_k3v2_uip__s4r64"]["exact_matches_100"]) != 100
        or int(comb["e41_fwht_k2v3_uip__s4r64"]["exact_matches_100"]) != 100
    ):
        holds.append("E43B_SUITE2_84B_UIP_NOT_100")
    if int(comb["e42_fwht_k1v1_l2__s4r64"]["exact_matches_100"]) != 0:
        holds.append("E43B_SUITE2_K1V1_L2_NOT_ZERO")
    k1_mcn = mcn.get("k1v1_uip_vs_l2")
    k1_uip_hits = int(comb["e42_fwht_k1v1_uip__s4r64"]["exact_matches_100"])
    if not (
        isinstance(k1_mcn, dict)
        and k1_uip_hits > int(comb["e42_fwht_k1v1_l2__s4r64"]["exact_matches_100"])
        and k1_uip_hits < 50
        and float(k1_mcn["combined_100"]["p_mcnemar_exact_two_sided"]) < 0.001
    ):
        holds.append("E43B_K1V1_UIP_NIAH_GAIN_NOT_CONFIRMED")

    # Suite 3: fixed-FP16-V synthetic alignment sweep
    s3 = _req_dict(doc, "suite_3_alignment_sweep_fixed_v", "$e43b")
    if _req_int(s3, "num_seeds", "$e43b.s3", lo=1) != 20:
        _fail("BAD_COUNT", "E43b suite_3 num_seeds != 20")
    if _req_int(s3, "seq_len", "$e43b.s3", lo=1) != 4096:
        _fail("BAD_RANGE", "E43b suite_3 seq_len != 4096")
    _req_int(s3, "heads_per_seed", "$e43b.s3", lo=1)
    _req_int(s3, "queries_per_head", "$e43b.s3", lo=1)
    _req_int(s3, "queries_per_seed", "$e43b.s3", lo=1)
    if _req_str(s3, "value_precision", "$e43b.s3") != "exact_fp16_unquantized":
        holds.append("E43B_SUITE3_V_NOT_EXACT_FP16")
    _req_str(s3, "key_rotation", "$e43b.s3")
    _req_str(s3, "needle_norm_policy", "$e43b.s3")
    if _req_int(s3, "bootstrap_resamples", "$e43b.s3", lo=1) != 10000:
        holds.append("E43B_SUITE3_BOOTSTRAP_NOT_10000")
    _req_float(s3, "elapsed_s", "$e43b.s3", lo=0.0, hi=1e6)
    aligns = _req_dict(s3, "alignments", "$e43b.s3")
    _req_exact_keys(aligns, frozenset(_E43B_ALIGNMENTS), "$e43b.s3.alignments")
    for al in _E43B_ALIGNMENTS:
        av = _req_dict(aligns, al, "$e43b.s3.alignments")
        _req_float(av, "cos_q_k_needle", f"$e43b.s3.{al}", lo=-1.0001, hi=1.0001)
        _req_float(av, "fp16_needle_mass_mean", f"$e43b.s3.{al}", lo=0.0, hi=1.0)
        am = _req_dict(av, "methods", f"$e43b.s3.{al}")
        _req_exact_keys(am, frozenset(_E43B_SUITE3_METHODS), f"$e43b.s3.{al}.methods")
        expected_metrics = (
            frozenset(
                {"softmax_l1", "attn_out_cosine", "attn_out_rel_l2", "max_logit_err"}
            )
            if al == "cos_0.0"
            else frozenset(_SUITE3_METRIC_BOUNDS)
        )
        for m in _E43B_SUITE3_METHODS:
            mv = _req_dict(am, m, f"$e43b.s3.{al}.methods")
            _req_exact_keys(mv, expected_metrics, f"$e43b.s3.{al}.{m}")
            for metric_name in expected_metrics:
                lo_b, hi_b = _SUITE3_METRIC_BOUNDS[metric_name]
                mobj = _req_dict(mv, metric_name, f"$e43b.s3.{al}.{m}")
                _req_exact_keys(
                    mobj, _SUITE3_STAT_FIELDS, f"$e43b.s3.{al}.{m}.{metric_name}"
                )
                mu = _req_float(
                    mobj,
                    "mean",
                    f"$e43b.s3.{al}.{m}.{metric_name}",
                    lo=lo_b,
                    hi=hi_b,
                )
                lo, hi = _check_ci_pair(
                    mobj.get("ci95"), f"$e43b.s3.{al}.{m}.{metric_name}.ci"
                )
                if not (lo - 1e-4 <= mu <= hi + 1e-4):
                    _fail(
                        "BAD_CI",
                        f"E43b s3.{al}.{m}.{metric_name} mean outside CI",
                    )
                _req_float(
                    mobj,
                    "p_boot_two_sided",
                    f"$e43b.s3.{al}.{m}.{metric_name}",
                    lo=0.0,
                    hi=1.0,
                )
                _req_int(mobj, "n", f"$e43b.s3.{al}.{m}.{metric_name}", lo=1)
                _req_int(mobj, "resamples", f"$e43b.s3.{al}.{m}.{metric_name}", lo=1)
        ac = _req_dict(av, "paired_contrasts_softmax_l1", f"$e43b.s3.{al}")
        _req_exact_keys(
            ac, frozenset(_E43B_SUITE3_CONTRASTS), f"$e43b.s3.{al}.contrasts"
        )
        for cname in _E43B_SUITE3_CONTRASTS:
            cv = _req_dict(ac, cname, f"$e43b.s3.{al}.contrasts")
            arm_a = _req_str(cv, "arm_a", f"$e43b.s3.{al}.c.{cname}")
            arm_b = _req_str(cv, "arm_b", f"$e43b.s3.{al}.c.{cname}")
            delta = _req_float(
                cv,
                "delta_softmax_l1_a_minus_b",
                f"$e43b.s3.{al}.c.{cname}",
                lo=-2.0,
                hi=2.0,
            )
            ratio = _req_float(
                cv,
                "error_reduction_b_over_a",
                f"$e43b.s3.{al}.c.{cname}",
                lo=0.0,
                hi=1000.0,
            )
            _req_float(
                cv, "p_boot_two_sided", f"$e43b.s3.{al}.c.{cname}", lo=0.0, hi=1.0
            )
            dlo, dhi = _check_ci_pair(cv.get("ci95"), f"$e43b.s3.{al}.c.{cname}.ci")
            if not (dlo - 1e-4 <= delta <= dhi + 1e-4):
                _fail("BAD_CI", f"E43b s3.{al}.c.{cname} delta outside CI")
            if arm_a not in am or arm_b not in am:
                holds.append("E43B_SUITE3_UNKNOWN_CONTRAST_ARM")
                continue
            exp_a, exp_b = _E43B_SUITE3_CONTRAST_ARMS[cname]
            if (arm_a, arm_b) != (exp_a, exp_b):
                _fail(
                    "BAD_ARM",
                    f"E43b s3.{al}.c.{cname}: expected ({exp_a!r}, {exp_b!r}), "
                    f"got ({arm_a!r}, {arm_b!r})",
                )
            ma = float(am[arm_a]["softmax_l1"]["mean"])
            mb = float(am[arm_b]["softmax_l1"]["mean"])
            if ma <= 0.0:
                _fail("BAD_RANGE", f"E43b s3.{al}.c.{cname}: non-positive arm_a mean")
            _check_close(f"e43b.s3.{al}.c.{cname}.d", delta, ma - mb, abs_tol=1e-4)
            _check_close(
                f"e43b.s3.{al}.c.{cname}.r", ratio, mb / ma, abs_tol=1e-3, rel_tol=1e-3
            )

    c1_uip = float(
        aligns["cos_1.0"]["paired_contrasts_softmax_l1"]["k2_uip_vs_const"][
            "error_reduction_b_over_a"
        ]
    )
    c0_uip = float(
        aligns["cos_0.0"]["paired_contrasts_softmax_l1"]["k2_uip_vs_mmse"][
            "error_reduction_b_over_a"
        ]
    )
    if c1_uip <= 1.0 or c0_uip >= 1.0:
        holds.append("E43B_SUITE3_ALIGNMENT_TRADEOFF_NOT_CONFIRMED")

    # Negative controls summary cross-check
    nc = _req_dict(doc, "negative_controls_summary", "$e43b")
    _check_close(
        "e43b.nc.fp16_ppl",
        _req_float(nc, "suite_1_fp16_ppl", "$e43b.nc", lo=1.0),
        float(s1_methods["fp16_ref"]["ppl"]),
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        "e43b.nc.neg_zero_ppl",
        _req_float(nc, "suite_1_neg_zero_ppl", "$e43b.nc", lo=1.0),
        float(s1_methods["neg_ctrl_zero_kv"]["ppl"]),
        abs_tol=1.0,
        rel_tol=1e-4,
    )
    if not _req_bool(nc, "suite_1_neg_zero_exploded", "$e43b.nc"):
        holds.append("E43B_NC_SUITE1_NOT_EXPLODED")
    if not _req_bool(nc, "suite_2_neg_zero_all_zero", "$e43b.nc"):
        holds.append("E43B_NC_SUITE2_NOT_ZERO")
    for ctx_key, tag in (("4096", "4k"), ("8192", "8k")):
        if _req_int(
            nc, f"suite_2_{tag}_fp16_exact_of_50", "$e43b.nc", lo=0, hi=50
        ) != sum(trial_bits[ctx_key]["fp16_ref"]):
            _fail("ARITHMETIC_MISMATCH", f"E43b nc.suite_2_{tag}_fp16 mismatch")
        if _req_int(
            nc, f"suite_2_{tag}_neg_zero_exact_of_50", "$e43b.nc", lo=0, hi=50
        ) != sum(trial_bits[ctx_key]["neg_ctrl_zero_kv"]):
            _fail("ARITHMETIC_MISMATCH", f"E43b nc.suite_2_{tag}_neg_zero mismatch")

    unique_holds = sorted(set(holds))
    return {
        "verdict": "PASS" if not unique_holds else "HOLD",
        "holds": unique_holds,
        "experiment": E43B_EXPERIMENT_ID,
        "timestamp_utc": ts,
        "status": status,
        "total_wall_s": wall_s,
        "receipt_file_sha256": receipt_file_sha256,
        "receipt_sha256": seal,
        "script_sha256": script_sha,
        "hardware_start": hw_start,
        "hardware_end": hw_end,
        "software": sw,
        "dataset": dataset,
        "model": model,
        "methods_count": len(_E43B_METHODS),
        "metrics": {
            "fp16_ppl": fp16_ppl,
            "rotation_4bit_dppl_gain_x": round(rot_dppl_gain, 5),
            "rotation_4bit_dnll_gain_x": round(rot_dnll_gain, 5),
            "k3v2_uip_ppl": float(s1_methods["e41_fwht_k3v2_uip__s4r64"]["ppl"]),
            "k2v3_uip_ppl": float(s1_methods["e41_fwht_k2v3_uip__s4r64"]["ppl"]),
            "k3v2_uip_kl": float(s1_methods["e41_fwht_k3v2_uip__s4r64"]["kl_div_mean"]),
            "k2v3_uip_kl": float(s1_methods["e41_fwht_k2v3_uip__s4r64"]["kl_div_mean"]),
            "k2v3_uip_vs_l2_const_window_verdict": contrasts["k2v3_uip_vs_l2_const"][
                "window_ci95_verdict"
            ],
            "k2v3_l2_const_vs_l2_window_verdict": contrasts["k2v3_l2_const_vs_l2"][
                "window_ci95_verdict"
            ],
            "k1v1_l2_ppl": float(s1_methods["e42_fwht_k1v1_l2__s4r64"]["ppl"]),
            "k1v1_uip_ppl": float(s1_methods["e42_fwht_k1v1_uip__s4r64"]["ppl"]),
            "k1v1_l2_const_ppl": float(
                s1_methods["e42_fwht_k1v1_l2_const__s4r64"]["ppl"]
            ),
            "k3v2_uip_niah_100": int(
                comb["e41_fwht_k3v2_uip__s4r64"]["exact_matches_100"]
            ),
            "k2v3_uip_niah_100": int(
                comb["e41_fwht_k2v3_uip__s4r64"]["exact_matches_100"]
            ),
            "k2v2_uip_niah_100": int(
                comb["e41_fwht_k2v2_uip__s4r64"]["exact_matches_100"]
            ),
            "k2v2_l2_niah_100": int(
                comb["e41_fwht_k2v2_l2__s4r64"]["exact_matches_100"]
            ),
            "k1v1_l2_niah_100": int(
                comb["e42_fwht_k1v1_l2__s4r64"]["exact_matches_100"]
            ),
            "k1v1_uip_niah_100": int(
                comb["e42_fwht_k1v1_uip__s4r64"]["exact_matches_100"]
            ),
            "k1v1_l2_const_niah_100": int(
                comb["e42_fwht_k1v1_l2_const__s4r64"]["exact_matches_100"]
            ),
            "neg_ctrl_zero_kv_niah_100": int(
                comb["neg_ctrl_zero_kv"]["exact_matches_100"]
            ),
            "k1v1_uip_vs_l2_mcnemar_p": float(
                mcn["k1v1_uip_vs_l2"]["combined_100"]["p_mcnemar_exact_two_sided"]
            ),
            "suite3_cos1_k2_uip_over_const": c1_uip,
            "suite3_cos0_k2_uip_over_mmse": c0_uip,
            "dual_kv_max_kl": dual_kv_max_kl,
            "dual_kv_min_cos": dual_kv_min_cos,
        },
    }


# ---------------------------------------------------------------- manifest check
def validate_bundle_manifest(
    manifest_doc: Mapping[str, Any],
    r43: Mapping[str, Any],
    r43b: Mapping[str, Any],
    *,
    e43_file_bytes: int | None = None,
    e43b_file_bytes: int | None = None,
) -> None:
    """Cross-check Bundle 15 ``BUNDLE_MANIFEST.json`` against both validated receipts."""
    if not isinstance(manifest_doc, Mapping):
        _fail("NOT_OBJECT", "BUNDLE_MANIFEST must be a JSON object")
    _scan_doc(manifest_doc, "$manifest")
    if _req_str(manifest_doc, "schema", "$manifest") != MANIFEST_SCHEMA:
        _fail("BAD_MANIFEST", f"unexpected manifest schema {manifest_doc['schema']!r}")
    if _req_str(manifest_doc, "bundle_id", "$manifest") != EXPECTED_BUNDLE_ID:
        _fail(
            "BAD_MANIFEST",
            f"unexpected manifest bundle_id {manifest_doc['bundle_id']!r}",
        )
    policy = _req_dict(manifest_doc, "policy", "$manifest")
    if _req_str(policy, "classification", "$manifest.policy") != (
        "PUBLIC_REPRODUCIBILITY_BUNDLE"
    ):
        _fail("BAD_MANIFEST", "manifest classification mismatch")
    if _req_str(policy, "license", "$manifest.policy") != "Apache-2.0":
        _fail("BAD_MANIFEST", "manifest license must be Apache-2.0")

    raw_receipts = _req_list(manifest_doc, "raw_receipts", "$manifest")
    if len(raw_receipts) != 2:
        _fail(
            "BAD_MANIFEST", f"expected 2 raw_receipts entries, got {len(raw_receipts)}"
        )
    by_path: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(raw_receipts):
        if not isinstance(entry, dict):
            _fail("BAD_MANIFEST", f"raw_receipts[{idx}] must be object")
        bpath = _req_str(entry, "bundled_path", f"$manifest.raw_receipts[{idx}]")
        if bpath in by_path:
            _fail("BAD_MANIFEST", f"duplicate raw_receipts entry {bpath!r}")
        by_path[bpath] = entry

    expected_paths = {
        f"receipts/{BUNDLED_E43_RECEIPT_NAME}": (r43, e43_file_bytes),
        f"receipts/{BUNDLED_E43B_RECEIPT_NAME}": (r43b, e43b_file_bytes),
    }
    if set(by_path) != set(expected_paths):
        _fail("BAD_MANIFEST", f"raw_receipts paths mismatch: {sorted(by_path)}")

    for rel, (res, fbytes) in expected_paths.items():
        ent = by_path[rel]
        m_sha = _req_sha256(ent, "sha256", f"$manifest.{rel}")
        m_seal = _req_sha256(ent, "embedded_receipt_sha256", f"$manifest.{rel}")
        m_script = _req_sha256(ent, "recorded_script_sha256", f"$manifest.{rel}")
        m_orig = _req_sha256(ent, "original_verbatim_file_sha256", f"$manifest.{rel}")
        m_bytes = _req_int(ent, "bytes", f"$manifest.{rel}", lo=1)
        if res["receipt_file_sha256"] is not None:
            _check_pin(f"manifest.{rel}.sha256", res["receipt_file_sha256"], m_sha)
        _check_pin(
            f"manifest.{rel}.embedded_receipt_sha256", res["receipt_sha256"], m_seal
        )
        _check_pin(
            f"manifest.{rel}.recorded_script_sha256", res["script_sha256"], m_script
        )
        if fbytes is not None and m_bytes != fbytes:
            _fail(
                "MANIFEST_MISMATCH",
                f"manifest.{rel}.bytes={m_bytes} != actual {fbytes}",
            )
        if rel.endswith(BUNDLED_E43_RECEIPT_NAME):
            _check_pin(
                f"manifest.{rel}.original_verbatim_file_sha256",
                m_orig,
                EXPECTED_E43_ORIGINAL_VERBATIM_FILE_SHA256,
            )
        else:
            _check_pin(
                f"manifest.{rel}.original_verbatim_file_sha256",
                m_orig,
                m_sha,
            )

    hm = _req_dict(manifest_doc, "headline_verified_metrics", "$manifest")
    m43 = r43["metrics"]
    m43b = r43b["metrics"]
    if _req_str(hm, "status", "$manifest.hm") != "OK":
        _fail("MANIFEST_MISMATCH", "manifest headline_verified_metrics.status != OK")
    _check_close(
        "manifest.hm.fleet_watt_credit_w",
        _req_float(hm, "fleet_watt_credit_w", "$manifest.hm"),
        0.0,
        abs_tol=0.0,
    )
    _check_close(
        "manifest.hm.speculative_watt_credit_w",
        _req_float(hm, "speculative_watt_credit_w", "$manifest.hm"),
        0.0,
        abs_tol=0.0,
    )

    float_checks = [
        (
            "e43_l0_k_bias_max_head_l2_norm",
            float(m43["l0_k_bias_max_head_l2_norm"]),
            1e-3,
        ),
        ("e43_l0_norm_reduction_x", float(m43["l0_norm_reduction_x"]), 1e-3),
        (
            "e43_raw_mc_4k_kl_reduction_min_x",
            float(m43["raw_mc_4k_kl_reduction_min_x"]),
            1e-2,
        ),
        (
            "e43_raw_mc_4k_kl_reduction_max_x",
            float(m43["raw_mc_4k_kl_reduction_max_x"]),
            1e-2,
        ),
        ("e43b_fp16_ppl", float(m43b["fp16_ppl"]), 1e-4),
        (
            "e43b_rotation_4bit_dppl_gain_x",
            float(m43b["rotation_4bit_dppl_gain_x"]),
            1e-3,
        ),
        ("e43b_k3v2_uip_ppl", float(m43b["k3v2_uip_ppl"]), 1e-4),
        ("e43b_k2v3_uip_ppl", float(m43b["k2v3_uip_ppl"]), 1e-4),
        ("e43b_k3v2_uip_kl", float(m43b["k3v2_uip_kl"]), 1e-5),
        ("e43b_k2v3_uip_kl", float(m43b["k2v3_uip_kl"]), 1e-5),
        ("e43b_k1v1_l2_ppl", float(m43b["k1v1_l2_ppl"]), 1e-3),
        ("e43b_k1v1_uip_ppl", float(m43b["k1v1_uip_ppl"]), 1e-3),
        (
            "e43b_k1v1_uip_vs_l2_mcnemar_p",
            float(m43b["k1v1_uip_vs_l2_mcnemar_p"]),
            1e-6,
        ),
    ]
    for key, exp_val, tol in float_checks:
        actual = _req_float(hm, key, "$manifest.hm")
        _check_close(f"manifest.hm.{key}", actual, exp_val, abs_tol=tol)

    int_checks = [
        ("e43b_k3v2_uip_niah_100", int(m43b["k3v2_uip_niah_100"])),
        ("e43b_k2v3_uip_niah_100", int(m43b["k2v3_uip_niah_100"])),
        ("e43b_k2v2_uip_niah_100", int(m43b["k2v2_uip_niah_100"])),
        ("e43b_k2v2_l2_niah_100", int(m43b["k2v2_l2_niah_100"])),
        ("e43b_k1v1_uip_niah_100", int(m43b["k1v1_uip_niah_100"])),
        ("e43b_k1v1_l2_const_niah_100", int(m43b["k1v1_l2_const_niah_100"])),
        ("e43b_k1v1_l2_niah_100", int(m43b["k1v1_l2_niah_100"])),
        ("e43b_neg_ctrl_zero_kv_niah_100", int(m43b["neg_ctrl_zero_kv_niah_100"])),
    ]
    for key, exp_int in int_checks:
        actual_i = _req_int(hm, key, "$manifest.hm", lo=0, hi=100)
        if actual_i != exp_int:
            _fail(
                "MANIFEST_MISMATCH",
                f"manifest.hm.{key}={actual_i} != receipt {exp_int}",
            )


# ---------------------------------------------------------------- bundle & API
def validate_e43_bundle(
    e43_doc: Mapping[str, Any],
    e43b_doc: Mapping[str, Any],
    *,
    e43_receipt_file_sha256: str | None = None,
    e43b_receipt_file_sha256: str | None = None,
    e43_file_bytes: int | None = None,
    e43b_file_bytes: int | None = None,
    expected_e43_receipt_file_sha256: str | None = None,
    expected_e43_receipt_sha256: str | None = None,
    expected_e43_script_sha256: str | None = None,
    expected_e43b_receipt_file_sha256: str | None = None,
    expected_e43b_receipt_sha256: str | None = None,
    expected_e43b_script_sha256: str | None = None,
    manifest_doc: Mapping[str, Any] | None = None,
    root_sha256sums_verified: bool = False,
) -> dict[str, Any]:
    """Validate paired E43 + E43b receipts, optional manifest, and cross-receipt parity."""
    r43 = validate_e43_receipt(
        e43_doc,
        receipt_file_sha256=e43_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e43_receipt_file_sha256,
        expected_receipt_sha256=expected_e43_receipt_sha256,
        expected_script_sha256=expected_e43_script_sha256,
    )
    r43b = validate_e43b_receipt(
        e43b_doc,
        receipt_file_sha256=e43b_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e43b_receipt_file_sha256,
        expected_receipt_sha256=expected_e43b_receipt_sha256,
        expected_script_sha256=expected_e43b_script_sha256,
    )
    manifest_verified = False
    if manifest_doc is not None:
        validate_bundle_manifest(
            manifest_doc,
            r43,
            r43b,
            e43_file_bytes=e43_file_bytes,
            e43b_file_bytes=e43b_file_bytes,
        )
        manifest_verified = True

    holds = [*r43["holds"], *r43b["holds"]]
    if (
        r43["model"] != r43b["model"]
        or r43["dataset"] != r43b["dataset"]
        or r43["hardware_start"]["gpu_name"] != r43b["hardware_start"]["gpu_name"]
        or r43["hardware_start"]["driver_version"]
        != r43b["hardware_start"]["driver_version"]
        or r43["software"]["compute_capability"]
        != r43b["software"]["compute_capability"]
    ):
        holds.append("CROSS_RECEIPT_PROVENANCE_MISMATCH")
    unique_holds = sorted(set(holds))
    verdict = "PASS" if not unique_holds else "HOLD"
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "verdict": verdict,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "manifest_verified": manifest_verified,
        "root_sha256sums_verified": root_sha256sums_verified,
        "holds": unique_holds,
        "e43": r43,
        "e43b": r43b,
        "caveats": _build_caveats(verdict, r43, r43b, unique_holds),
    }
    report["report_sha256"] = canonical_sha256(report, "report_sha256")
    return report


def validate_bundle_dir(
    bundle_dir: str | os.PathLike[str],
    *,
    pin_archived: bool = False,
    require_manifest: bool = True,
    root_for_sha256sums: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate a Bundle 15 directory containing ``receipts/`` and ``BUNDLE_MANIFEST.json``."""
    base = check_regular_directory(bundle_dir)
    receipts_dir = check_regular_directory(base / "receipts")

    e43_doc, e43_fsha, e43_bytes, _ = load_receipt(
        receipts_dir / BUNDLED_E43_RECEIPT_NAME
    )
    e43b_doc, e43b_fsha, e43b_bytes, _ = load_receipt(
        receipts_dir / BUNDLED_E43B_RECEIPT_NAME
    )

    manifest_path = base / BUNDLED_MANIFEST_NAME
    manifest_doc: dict[str, Any] | None = None
    manifest_fsha: str | None = None
    try:
        os.lstat(manifest_path)
    except FileNotFoundError:
        if require_manifest:
            _fail("MANIFEST_MISSING", f"{manifest_path} not found")
    except OSError as exc:
        _fail("UNREADABLE", f"{manifest_path}: {exc.strerror}")
    else:
        manifest_doc, manifest_fsha, _, _ = load_receipt(manifest_path)

    root_sums_ok = False
    if root_for_sha256sums is not None:
        want = {
            BUNDLED_E43_RECEIPT_REL.as_posix(): e43_fsha,
            BUNDLED_E43B_RECEIPT_REL.as_posix(): e43b_fsha,
        }
        if manifest_fsha is not None:
            want[BUNDLED_MANIFEST_REL.as_posix()] = manifest_fsha
        root_sums_ok = _verify_root_sha256sums(Path(root_for_sha256sums), want)

    return validate_e43_bundle(
        e43_doc,
        e43b_doc,
        e43_receipt_file_sha256=e43_fsha,
        e43b_receipt_file_sha256=e43b_fsha,
        e43_file_bytes=e43_bytes,
        e43b_file_bytes=e43b_bytes,
        expected_e43_receipt_file_sha256=EXPECTED_E43_RECEIPT_FILE_SHA256
        if pin_archived
        else None,
        expected_e43_receipt_sha256=EXPECTED_E43_RECEIPT_SHA256
        if pin_archived
        else None,
        expected_e43_script_sha256=EXPECTED_E43_SCRIPT_SHA256 if pin_archived else None,
        expected_e43b_receipt_file_sha256=EXPECTED_E43B_RECEIPT_FILE_SHA256
        if pin_archived
        else None,
        expected_e43b_receipt_sha256=EXPECTED_E43B_RECEIPT_SHA256
        if pin_archived
        else None,
        expected_e43b_script_sha256=EXPECTED_E43B_SCRIPT_SHA256
        if pin_archived
        else None,
        manifest_doc=manifest_doc,
        root_sha256sums_verified=root_sums_ok,
    )


def validate_archived_bundle15(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate canonical archived Bundle 15 with all receipt and script digests pinned."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    return validate_bundle_dir(
        root / BUNDLED_DIR_REL,
        pin_archived=True,
        require_manifest=True,
        root_for_sha256sums=root,
    )


# ---------------------------------------------------------------- rendering
def render_summary(report: Mapping[str, Any]) -> str:
    """Compact pure-ASCII summary of a Bundle 15 E43 + E43b validation report."""
    r43 = report["e43"]
    r43b = report["e43b"]
    m43 = r43["metrics"]
    m43b = r43b["metrics"]
    k3_vs_k2_ppl_op = _cmp_op(float(m43b["k3v2_uip_ppl"]), float(m43b["k2v3_uip_ppl"]))
    k3_vs_k2_kl_op = _cmp_op(float(m43b["k3v2_uip_kl"]), float(m43b["k2v3_uip_kl"]))
    k1_ppl_op = _cmp_op(float(m43b["k1v1_uip_ppl"]), float(m43b["k1v1_l2_ppl"]))
    lines = [
        f"SILICON E43+E43b REAL-LLM-KV {report['verdict']} [{report['mode']}]",
        (
            f"Model: {r43['model']['model_id']} rev={r43['model']['revision_sha']} | "
            f"Dataset: {r43['dataset']['dataset_id']} ({r43['dataset']['dataset_sha']}) | "
            f"GPU: {r43['hardware_start']['gpu_name']} "
            f"({r43['hardware_start']['enforced_power_cap_w']} W)"
        ),
        (
            f"E43: L0 bias norm={m43['l0_k_bias_max_head_l2_norm']:.3f} "
            f"collapse={m43['l0_norm_reduction_x']:.4f}x | "
            f"4K raw/mc KL reduction={m43['raw_mc_4k_kl_reduction_min_x']:.2f}x-"
            f"{m43['raw_mc_4k_kl_reduction_max_x']:.2f}x | "
            f"kurtosis k_raw {m43['k_raw_kurtosis_before_mean']:.2f}->"
            f"{m43['k_raw_kurtosis_after_mean']:.2f}, "
            f"v {m43['v_kurtosis_before_mean']:.2f}->{m43['v_kurtosis_after_mean']:.2f} | "
            f"s_uip/s_l2 k2={m43['k2_s_uip_over_s_l2_mean']:.5f} (th 1.1348), "
            f"k1={m43['k1_s_uip_over_s_l2_mean']:.5f} (th 1.5708)"
        ),
        (
            f"E43b: 4-bit rot gain={m43b['rotation_4bit_dppl_gain_x']:.3f}x dPPL "
            f"({m43b['rotation_4bit_dnll_gain_x']:.3f}x dNLL) | "
            f"84B K3V2_uip vs K2V3_uip: PPL {m43b['k3v2_uip_ppl']:.5f} {k3_vs_k2_ppl_op} "
            f"{m43b['k2v3_uip_ppl']:.5f}, KL {m43b['k3v2_uip_kl']:.5f} {k3_vs_k2_kl_op} "
            f"{m43b['k2v3_uip_kl']:.5f} | "
            f"NIAH100: K3V2_uip={m43b['k3v2_uip_niah_100']}/100, "
            f"K2V2_uip={m43b['k2v2_uip_niah_100']}/100, "
            f"K2V2_l2={m43b['k2v2_l2_niah_100']}/100, "
            f"K1V1_uip={m43b['k1v1_uip_niah_100']}/100, "
            f"K1V1_l2={m43b['k1v1_l2_niah_100']}/100 "
            f"(McNemar p={m43b['k1v1_uip_vs_l2_mcnemar_p']:.6g}) | "
            f"K1V1 PPL: UIP {m43b['k1v1_uip_ppl']:.4f} {k1_ppl_op} L2 "
            f"{m43b['k1v1_l2_ppl']:.4f}"
        ),
        (
            f"Digests: e43_seal={r43['receipt_sha256']} "
            f"e43b_seal={r43b['receipt_sha256']} "
            f"(manifest={report['manifest_verified']}, "
            f"root_sums={report['root_sha256sums_verified']})"
        ),
        f"Holds: {', '.join(report['holds']) or 'none'}",
        (
            f"Watt credit: fleet {report['fleet_watt_credit_w']} W, "
            f"speculative {report['speculative_watt_credit_w']} W; "
            "live GPU activation: none"
        ),
    ]
    lines.extend(f"Caveat: {text}" for text in report["caveats"])
    lines.append(f"Report SHA-256: {report['report_sha256']}")
    return "\n".join(lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Pure-ASCII Markdown summary of a Bundle 15 E43 + E43b validation report."""
    r43 = report["e43"]
    r43b = report["e43b"]
    m43 = r43["metrics"]
    m43b = r43b["metrics"]
    lines = [
        f"# SILICON E43 + E43b Real-LLM KV Validation ({report['verdict']})",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Model:** `{r43['model']['model_id']}` (`{r43['model']['revision_sha']}`)",
        f"- **Dataset:** `{r43['dataset']['dataset_id']}` (`{r43['dataset']['dataset_sha']}`)",
        (
            f"- **Hardware:** `{r43['hardware_start']['gpu_name']}` "
            f"(`{r43['hardware_start']['enforced_power_cap_w']} W` cap)"
        ),
        f"- **Holds:** `{', '.join(report['holds']) or 'none'}`",
        (
            f"- **Watt Credit:** `fleet_watt_credit_w = {report['fleet_watt_credit_w']}`, "
            f"`speculative_watt_credit_w = {report['speculative_watt_credit_w']}`"
        ),
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| E43 Layer-0 `k_proj.bias` max head L2 norm | `{m43['l0_k_bias_max_head_l2_norm']:.3f}` |",
        f"| E43 Layer-0 `||k_mc||` norm reduction | `{m43['l0_norm_reduction_x']:.4f}x` |",
        (
            "| E43 4K `raw/mc` KL reduction range | "
            f"`{m43['raw_mc_4k_kl_reduction_min_x']:.2f}x - "
            f"{m43['raw_mc_4k_kl_reduction_max_x']:.2f}x` |"
        ),
        f"| E43b matched 4-bit rotation dPPL gain | `{m43b['rotation_4bit_dppl_gain_x']:.3f}x` |",
        f"| E43b `K3V2_uip` (84 B/kv) WikiText-2 PPL / KL | `{m43b['k3v2_uip_ppl']:.5f}` / `{m43b['k3v2_uip_kl']:.5f}` |",
        f"| E43b `K2V3_uip` (84 B/kv) WikiText-2 PPL / KL | `{m43b['k2v3_uip_ppl']:.5f}` / `{m43b['k2v3_uip_kl']:.5f}` |",
        f"| E43b `K3V2_uip` (84 B/kv) Passkey NIAH | `{m43b['k3v2_uip_niah_100']}/100` |",
        f"| E43b `K2V2_uip` / `K2V2_l2` (68 B/kv) Passkey NIAH | `{m43b['k2v2_uip_niah_100']}/100` / `{m43b['k2v2_l2_niah_100']}/100` |",
        f"| E43b `K1V1_uip` / `K1V1_l2` (36 B/kv) Passkey NIAH | `{m43b['k1v1_uip_niah_100']}/100` / `{m43b['k1v1_l2_niah_100']}/100` |",
        f"| E43b `K1V1_uip` / `K1V1_l2` WikiText-2 PPL | `{m43b['k1v1_uip_ppl']:.4f}` / `{m43b['k1v1_l2_ppl']:.4f}` |",
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {text}" for text in report["caveats"])
    lines.append("")
    lines.append(f"Report SHA-256: `{report['report_sha256']}`")
    return "\n".join(lines)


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
    temp = f".silicon-e43-e43b-{secrets.token_hex(12)}.tmp"
    try:
        payload = (
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode(
                "ascii"
            )
            + b"\n"
        )
        protected = set(input_ids)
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
    """Point the stream's descriptor at /dev/null so a pending flush cannot fail at exit."""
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
    """Write every byte of ``encoded`` and flush; fail closed on None/short/blocked writes."""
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
    """Write and flush ``text``; False if the stream is missing, closed, full, or blocked."""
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
            "Validate paired SILICON E43 + E43b real-LLM Qwen2.5-1.5B-Instruct "
            "KV-cache quantization Tesla T4 (sm_75) receipts offline."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help=(
            "validate bundled Bundle 15 E43 + E43b receipts and BUNDLE_MANIFEST.json "
            "with all canonical SHA-256 digests immutably locked"
        ),
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="path to a Bundle 15 directory containing receipts/ and BUNDLE_MANIFEST.json",
    )
    parser.add_argument(
        "--e43-receipt",
        type=Path,
        default=None,
        help="path to an E43 receipt JSON (must be paired with --e43b-receipt)",
    )
    parser.add_argument(
        "--e43b-receipt",
        type=Path,
        default=None,
        help="path to an E43b receipt JSON (must be paired with --e43-receipt)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="optional BUNDLE_MANIFEST.json path (for --e43-receipt/--e43b-receipt mode)",
    )
    parser.add_argument("--expected-e43-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e43-receipt-sha256", default=None)
    parser.add_argument("--expected-e43-script-sha256", default=None)
    parser.add_argument("--expected-e43b-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e43b-receipt-sha256", default=None)
    parser.add_argument("--expected-e43b-script-sha256", default=None)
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

    pair_mode = args.e43_receipt is not None or args.e43b_receipt is not None
    if pair_mode and (args.e43_receipt is None or args.e43b_receipt is None):
        parser.error("--e43-receipt and --e43b-receipt must be provided together")
    modes_selected = (
        int(bool(args.archived)) + int(args.bundle_dir is not None) + int(pair_mode)
    )
    if modes_selected == 0:
        parser.error(
            "give one of --archived/--pinned, --bundle-dir DIR, or "
            "--e43-receipt PATH --e43b-receipt PATH"
        )
    if modes_selected > 1:
        parser.error(
            "--archived/--pinned, --bundle-dir, and --e43-receipt/--e43b-receipt "
            "are mutually exclusive"
        )
    if not pair_mode and args.manifest is not None:
        parser.error("--manifest can only be used with --e43-receipt/--e43b-receipt")
    expected_flags = (
        args.expected_e43_receipt_file_sha256,
        args.expected_e43_receipt_sha256,
        args.expected_e43_script_sha256,
        args.expected_e43b_receipt_file_sha256,
        args.expected_e43b_receipt_sha256,
        args.expected_e43b_script_sha256,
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
        check_root_manifest = False

        if args.archived:
            e43_path = default_e43_receipt_path(repo_root)
            e43b_path = default_e43b_receipt_path(repo_root)
            manifest_path = default_manifest_path(repo_root)
            exp_e43_file: str | None = EXPECTED_E43_RECEIPT_FILE_SHA256
            exp_e43_seal: str | None = EXPECTED_E43_RECEIPT_SHA256
            exp_e43_script: str | None = EXPECTED_E43_SCRIPT_SHA256
            exp_e43b_file: str | None = EXPECTED_E43B_RECEIPT_FILE_SHA256
            exp_e43b_seal: str | None = EXPECTED_E43B_RECEIPT_SHA256
            exp_e43b_script: str | None = EXPECTED_E43B_SCRIPT_SHA256
            check_root_manifest = True
        elif args.bundle_dir is not None:
            bdir = check_regular_directory(args.bundle_dir)
            rdir = check_regular_directory(bdir / "receipts")
            e43_path = rdir / BUNDLED_E43_RECEIPT_NAME
            e43b_path = rdir / BUNDLED_E43B_RECEIPT_NAME
            cand = bdir / BUNDLED_MANIFEST_NAME
            try:
                os.lstat(cand)
            except FileNotFoundError:
                manifest_path = None
            except OSError as exc:
                raise ValidationError("UNREADABLE", f"{cand}: {exc.strerror}") from exc
            else:
                manifest_path = cand
            exp_e43_file = args.expected_e43_receipt_file_sha256
            exp_e43_seal = args.expected_e43_receipt_sha256
            exp_e43_script = args.expected_e43_script_sha256
            exp_e43b_file = args.expected_e43b_receipt_file_sha256
            exp_e43b_seal = args.expected_e43b_receipt_sha256
            exp_e43b_script = args.expected_e43b_script_sha256
        else:
            e43_path = Path(args.e43_receipt)
            e43b_path = Path(args.e43b_receipt)
            manifest_path = Path(args.manifest) if args.manifest is not None else None
            exp_e43_file = args.expected_e43_receipt_file_sha256
            exp_e43_seal = args.expected_e43_receipt_sha256
            exp_e43_script = args.expected_e43_script_sha256
            exp_e43b_file = args.expected_e43b_receipt_file_sha256
            exp_e43b_seal = args.expected_e43b_receipt_sha256
            exp_e43b_script = args.expected_e43b_script_sha256

        input_paths.extend((e43_path, e43b_path))
        e43_doc, e43_fsha, e43_bytes, e43_id = load_receipt(e43_path)
        e43b_doc, e43b_fsha, e43b_bytes, e43b_id = load_receipt(e43b_path)
        input_ids.extend((e43_id, e43b_id))

        manifest_doc: dict[str, Any] | None = None
        manifest_fsha: str | None = None
        if manifest_path is not None:
            input_paths.append(manifest_path)
            manifest_doc, manifest_fsha, _, m_id = load_receipt(manifest_path)
            input_ids.append(m_id)

        root_sums_ok = False
        if check_root_manifest:
            want = {
                BUNDLED_E43_RECEIPT_REL.as_posix(): e43_fsha,
                BUNDLED_E43B_RECEIPT_REL.as_posix(): e43b_fsha,
            }
            if manifest_fsha is not None:
                want[BUNDLED_MANIFEST_REL.as_posix()] = manifest_fsha
            root_sums_ok = _verify_root_sha256sums(repo_root, want)

        report = validate_e43_bundle(
            e43_doc,
            e43b_doc,
            e43_receipt_file_sha256=e43_fsha,
            e43b_receipt_file_sha256=e43b_fsha,
            e43_file_bytes=e43_bytes,
            e43b_file_bytes=e43b_bytes,
            expected_e43_receipt_file_sha256=exp_e43_file,
            expected_e43_receipt_sha256=exp_e43_seal,
            expected_e43_script_sha256=exp_e43_script,
            expected_e43b_receipt_file_sha256=exp_e43b_file,
            expected_e43b_receipt_sha256=exp_e43b_seal,
            expected_e43b_script_sha256=exp_e43b_script,
            manifest_doc=manifest_doc,
            root_sha256sums_verified=root_sums_ok,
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
    except Exception as exc:  # noqa: BLE001 — fail closed on unexpected fault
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
    except Exception as exc:  # noqa: BLE001 — fail closed on unexpected fault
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
