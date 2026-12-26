"""SILICON E48 + E49 + E49b: Orthogonal Logit-Noise Law & Damped 1-Bit Pareto Validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe, ``mypy --strict`` clean) validator for the three verbatim live
cloud Tesla T4 (``sm_75``) receipts packaged in Bundle 18
(``18_colab_t4_sigma_perp_1bit_pareto_e48_e49/``):

  * **E48 (``E48-UIP-DET-EB-RESCUE-T4``):** 3-model deterministic-gain falsification
    (naive ``uip_det`` worsens point PPL on all 3 models, window CIs crossing zero),
    AM-GM bounded Empirical-Bayes ``uip_eb50`` (``38.9x-51.5x`` key norm-std collapse;
    beats ``uip_raw`` and ``uip_det`` on point PPL across all 3 models, remaining worse
    than ``l2`` on ``Llama-3.2-1B`` and ``Qwen2.5-1.5B``), orthogonal logit-noise law
    ``sigma_perp = sqrt(pi/2 - 1) * q_rms * k_mc_rms`` (``97.50%-99.37%`` match across
    the 3 E48 models), H3 2-bit ``k2v2_uip_det`` ``DIRECTIONAL_CI_CROSSES_ZERO``, and
    zero-bit damped-gain ``uip_alpha75`` / ``uip_alpha50`` findings across
    ``unsloth/Llama-3.2-1B-Instruct`` (``D=64``, ``H_kv=8``),
    ``Qwen/Qwen2.5-1.5B-Instruct`` (``D=128``, ``H_kv=2``), and
    ``unsloth/Llama-3.2-3B-Instruct`` (``D=128``, ``H_kv=8``).
  * **E49 Main (``E49-DAMPED-AMGM-1BIT-PARETO-T4``):** 3-model ``D=128`` damped AM-GM
    (``uip_eb50``) and single-L2-norm constant-norm
    (``s_cn = gamma * sqrt(pi/2) * ||k_mc||_2 / sqrt(D)``) 1-bit study across a
    strictly monotonic orthogonal logit-noise spectrum
    ``sigma_perp in {2.19533, 1.94836, 1.47776}`` (``Qwen/Qwen2.5-1.5B-Instruct``,
    ``Qwen/Qwen2.5-3B-Instruct`` [``99.79%`` match], ``unsloth/Llama-3.2-3B-Instruct``),
    with ``0`` null Suite 0 causal-mask attention KL divergences (fixing E48's causal-mask
    NaN bug), ``51x``/``111x`` norm-std collapse vs ``alpha75``, ``3/3`` lower Suite 0 KL
    vs ``alpha75``, and pre-registered hypothesis verdicts H1-H5. In E49 Main, only
    ``k1v1_eb50_g95`` was evaluated in Suite 1 (PPL) and Suite 2 (NIAH) across all 3
    models (beating ``uip_raw`` on PPL and holding/beating ``uip_raw`` on point NIAH at
    post-hoc ``gamma = 0.95``), while ``k1v1_cn_g95`` ran only in Suite 0 (``i1_cn_g95``).
  * **E49b Supplement (``E49B-LLAMA32-3B-N60-SUPPLEMENT-T4``):** Dedicated full-``N=60``
    (``30@4K + 30@8K``) ``unsloth/Llama-3.2-3B-Instruct`` confirmation (``1/3`` models)
    adding ``k1v1_cn_g95`` to Suite 1+2, honestly refining Main's ``N=20`` H4 ``PASS``
    (``18/20 = 90.0%``) to ``PARTIAL_OR_FAIL`` (``48/60 = 80.0%`` vs ``uip_raw 50/60 =
    83.3%``, ``-3.33 pp``, McNemar ``p = 0.6875`` -- a PPL/NIAH trade-off satisfying the
    receipt's ``-3.5 pp`` ``pareto_dominates_raw`` tolerance rule, not strict point-NIAH
    dominance or proven non-inferiority) while recording ``0/252`` discordant paired
    estimator comparisons between ``s_cn`` and ``s_eb50`` across ``192`` model-run prompt
    instances (``191`` distinct prompt hash prefixes; ``max abs(dNLL) = 0.001324``).

What this module independently verifies:
  * Exact verbatim receipt file SHA-256 digests, canonical compact-ASCII
    ``receipt_sha256`` self-seals, and recorded ``script_sha256`` pins for all three
    receipts, plus ``BUNDLE_MANIFEST.json`` cross-checks (all 3 receipts, ``README.md``,
    companion validator, test suite, and every headline metric) and fail-closed root
    ``SHA256SUMS.txt`` verification across all 7 archived Bundle 18 files.
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict int64 & finite float parsing (rejecting ``NaN``/``Infinity``/overflow),
    unpaired UTF-16 surrogate rejection, bool-as-int/float rejection across all numeric
    fields, calendar-valid UTC timestamps, RFC1918 & Tailscale CGNAT IP scan on BOTH
    keys and values, and zero watt credit enforcement.
  * Bottom-up Suite 0, Suite 1 (16 non-overlapping WikiText-2 windows, exact byte
    accounting, NLL/PPL/delta/ratio/CI bracketing, arm-name binding, win counts,
    p-value vs verdict consistency), Suite 2 (paired 4K+8K Passkey NIAH, needle bounds,
    Wilson 95% CIs, failed_trials integrity, exact two-sided McNemar recomputation),
    negative controls, hypothesis verdicts, monotonic ``gamma*(sigma_perp)`` law,
    ``0/252`` ``s_cn`` vs ``s_eb50`` discordance, and cross-receipt consistency.
  * Hold-aware pure-ASCII dynamic caveats with zero orphaned hold codes, standalone
    ``--bundle-dir`` / ``--receipt`` / ``--e48-receipt --e49-receipt --e49b-receipt``
    modes, atomic ``--out`` writes with stdout-failure retraction, and unconditional
    self-clobber protection in both CLI and ``write_report``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import hashlib
import hmac
import itertools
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
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, NoReturn, Protocol, TextIO

__all__: tuple[str, ...] = (
    "ALL_HOLD_CODES",
    "BUNDLED_DIR_REL",
    "BUNDLED_E48_RECEIPT_REL",
    "BUNDLED_E49B_RECEIPT_REL",
    "BUNDLED_E49_RECEIPT_REL",
    "BUNDLED_MANIFEST_REL",
    "BUNDLED_README_REL",
    "COMPANION_ANALYZER_REL",
    "COMPANION_TEST_SUITE_REL",
    "DATASET_FILE",
    "DATASET_ID",
    "DATASET_SHA",
    "DATASET_TEXT_SHA256",
    "E48_EXPERIMENT_ID",
    "E48_MODEL_KEYS",
    "E49B_EXPERIMENT_ID",
    "E49B_MODEL_KEYS",
    "E49_EXPERIMENT_ID",
    "E49_MODEL_KEYS",
    "EXIT_ERROR",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXPECTED_BUNDLE_ID",
    "EXPECTED_E48_RECEIPT_FILE_SHA256",
    "EXPECTED_E48_RECEIPT_SHA256",
    "EXPECTED_E48_SCRIPT_SHA256",
    "EXPECTED_E49B_RECEIPT_FILE_SHA256",
    "EXPECTED_E49B_RECEIPT_SHA256",
    "EXPECTED_E49B_SCRIPT_SHA256",
    "EXPECTED_E49_RECEIPT_FILE_SHA256",
    "EXPECTED_E49_RECEIPT_SHA256",
    "EXPECTED_E49_SCRIPT_SHA256",
    "EXPECTED_RAD_MASK_64_HEX",
    "EXPECTED_RAD_MASK_128_HEX",
    "MANIFEST_SCHEMA",
    "MODE",
    "REPORT_SCHEMA",
    "SINGLE_REPORT_SCHEMA",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "check_regular_directory",
    "default_bundle_dir",
    "default_e48_receipt_path",
    "default_e49_receipt_path",
    "default_e49b_receipt_path",
    "default_manifest_path",
    "effective_bytes_per_kv",
    "load_receipt",
    "main",
    "mcnemar_exact_two_sided",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_archived_bundle18",
    "validate_bundle18",
    "validate_bundle_dir",
    "validate_bundle_manifest",
    "validate_e48_receipt",
    "validate_e49_main_receipt",
    "validate_e49b_supplement_receipt",
    "validate_single_receipt",
    "wilson_ci95",
    "write_report",
)

REPORT_SCHEMA = "boylenet.silicon.e48_e49.1bit_pareto_validator_report.v1"
SINGLE_REPORT_SCHEMA = "boylenet.silicon.e48_e49.single_receipt_validator_report.v1"
MANIFEST_SCHEMA = "boylenet.silicon.bundle_manifest.v1"
EXPECTED_BUNDLE_ID = "BUNDLE-18-CLOUD-T4-E48-E49-SIGMA-PERP-1BIT-PARETO"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

E48_EXPERIMENT_ID = "E48-UIP-DET-EB-RESCUE-T4"
E49_EXPERIMENT_ID = "E49-DAMPED-AMGM-1BIT-PARETO-T4"
E49B_EXPERIMENT_ID = "E49B-LLAMA32-3B-N60-SUPPLEMENT-T4"

BUNDLED_DIR_REL = Path("18_colab_t4_sigma_perp_1bit_pareto_e48_e49")
BUNDLED_MANIFEST_NAME = "BUNDLE_MANIFEST.json"
BUNDLED_README_NAME = "README.md"
BUNDLED_E48_RECEIPT_NAME = "e48_uip_det_eb_rescue_t4_receipt.json"
BUNDLED_E49_RECEIPT_NAME = "e49_damped_amgm_1bit_pareto_t4_receipt.json"
BUNDLED_E49B_RECEIPT_NAME = "e49_llama32_3b_n60_supplement_t4_receipt.json"
BUNDLED_MANIFEST_REL = BUNDLED_DIR_REL / BUNDLED_MANIFEST_NAME
BUNDLED_README_REL = BUNDLED_DIR_REL / BUNDLED_README_NAME
BUNDLED_E48_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E48_RECEIPT_NAME
BUNDLED_E49_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E49_RECEIPT_NAME
BUNDLED_E49B_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E49B_RECEIPT_NAME
COMPANION_ANALYZER_NAME = "e48_e49_1bit_pareto_validator.py"
COMPANION_ANALYZER_REL = Path("src/silicon_research") / COMPANION_ANALYZER_NAME
COMPANION_TEST_SUITE_NAME = "test_bundle18_e48_e49_validator.py"
COMPANION_TEST_SUITE_REL = Path("tests") / COMPANION_TEST_SUITE_NAME

EXPECTED_E48_SCRIPT_SHA256 = (
    "1b115378175b631c4423a6d35f69993e12cc81dd607606bab9449472fb596e3f"
)
EXPECTED_E48_RECEIPT_FILE_SHA256 = (
    "92f4e8ab8486a7cfbe129e7fb92f1e9b19fdf913f0e9b4296097a2607b37230f"
)
EXPECTED_E48_RECEIPT_SHA256 = (
    "8cd2d0c8e1a1af2367d4dc5f473d86f0de4d9cb80ff50ed39cbd0409ef95f2c1"
)

EXPECTED_E49_SCRIPT_SHA256 = (
    "090715f96d35b1003b0b66a01877033d119622889580c2ffe118a0a58b4c5458"
)
EXPECTED_E49_RECEIPT_FILE_SHA256 = (
    "f5c901b0619981eb7ab0e59fc8f77ea40362cf85793ad8a498b94bc373789982"
)
EXPECTED_E49_RECEIPT_SHA256 = (
    "ac3cc1133c2ec569cc456f3499fc35f67ba8a51078e0d165209082ab39a8b8d0"
)

EXPECTED_E49B_SCRIPT_SHA256 = (
    "e79a0af53ff8a715349b93955a46611d8b7c848b9049e0e72492166c6053bf98"
)
EXPECTED_E49B_RECEIPT_FILE_SHA256 = (
    "61b792b842ba1e8ff262583467b9c06e50df09ee8d89b0b7bae0e73f09571a90"
)
EXPECTED_E49B_RECEIPT_SHA256 = (
    "52a51b26e7a6389d9d3d7ec81fb5776f8abdd6c429cab9df6f28aceee82f34b7"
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

HEAD_DIM_128 = 128
RHO_SQ_THEORY_1BIT = 2.0 / math.pi
INV_RHO_SQ_1BIT = math.pi / 2.0
SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)
CLIP_RATIO_1BIT = 1.80
ALPHA_75_MULT = 1.0 + 0.75 * (INV_RHO_SQ_1BIT - 1.0)
ALPHA_50_MULT = 1.0 + 0.50 * (INV_RHO_SQ_1BIT - 1.0)
ALPHA_25_MULT = 1.0 + 0.25 * (INV_RHO_SQ_1BIT - 1.0)
CONST_SCALE_2BIT_DET = 1.0 / 0.882518
CONST_SCALE_2BIT_UNIFORM = 1.134875

GAMMA_90 = ALPHA_75_MULT / INV_RHO_SQ_1BIT
GAMMA_100 = 1.0
GAMMA_95 = 0.95
GAMMA_85 = 0.85
GAMMA_75 = 0.75

EXPECTED_GAMMA_GRID: tuple[float, ...] = (
    RHO_SQ_THEORY_1BIT,
    GAMMA_75,
    GAMMA_85,
    GAMMA_90,
    GAMMA_95,
    GAMMA_100,
)

RAD_MASK_64_SEED = "SILICON-E46-RADEMACHER-64"
_RAD64_DIGEST = hashlib.sha256(RAD_MASK_64_SEED.encode("ascii")).digest()
EXPECTED_RAD_MASK_64_HEX: tuple[str, ...] = tuple(
    f"0x{int.from_bytes(_RAD64_DIGEST[i : i + 4], 'little'):08X}"
    for i in range(0, 8, 4)
)
_RAD128_DIGEST = hashlib.sha256(b"SILICON-E39-RADEMACHER-128").digest()
EXPECTED_RAD_MASK_128_HEX: tuple[str, ...] = tuple(
    f"0x{int.from_bytes(_RAD128_DIGEST[i : i + 4], 'little'):08X}"
    for i in range(0, 16, 4)
)

DATASET_ID = "Salesforce/wikitext"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
DATASET_SHA = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_NUM_NONEMPTY_LINES = 2891
DATASET_NUM_CHARS = 1288512
DATASET_TEXT_SHA256 = "430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9"

WILSON_Z_95 = 1.959963984540054

SUITE0_SEQ_LEN = 2048
SUITE0_TAIL_Q = 64
SUITE0_INTERIOR_TOKS = SUITE0_SEQ_LEN - 4
SUITE0_SUBSAMPLE_TOKS = (SUITE0_INTERIOR_TOKS + 3) // 4

SUITE1_NUM_WINDOWS = 16
SUITE1_PREFILL_LEN = 1792
SUITE1_EVAL_TOKENS = 256
SUITE1_TOTAL_EVAL_TOKENS = SUITE1_NUM_WINDOWS * SUITE1_EVAL_TOKENS
SUITE1_EFF_SEQ_LEN = SUITE1_PREFILL_LEN + SUITE1_EVAL_TOKENS // 2
SUITE1_BOOTSTRAP_RESAMPLES = 10000

E48_MODEL_KEYS: tuple[str, ...] = (
    "llama32_1b_d64",
    "qwen25_1p5b_hkv2",
    "llama32_3b_d128_hkv8",
)
E49_MODEL_KEYS: tuple[str, ...] = (
    "qwen25_1p5b_hkv2",
    "qwen25_3b_hkv2",
    "llama32_3b_d128_hkv8",
)
E49B_MODEL_KEYS: tuple[str, ...] = ("llama32_3b_d128_hkv8",)


@dataclasses.dataclass(frozen=True)
class _MethodSpec:
    k_fmt: str
    v_fmt: str
    use_mc: bool
    sink_tokens: int
    recent_window: int


@dataclasses.dataclass(frozen=True)
class _I1FormatSpec:
    family: str
    gamma: float


@dataclasses.dataclass(frozen=True)
class _ModelRunSpec:
    tag: str
    model_id: str
    revision_sha: str
    license_id: str
    model_type: str
    dtype: str
    attn_implementation: str
    num_parameters: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    s1_methods: tuple[str, ...]
    s2_arms: tuple[str, ...]
    expected_tpl: int


# ---------------------------------------------------------------- E48 specs
_E48_I1_FORMATS: tuple[str, ...] = (
    "i1_l2",
    "i1_uip_raw",
    "i1_uip_det",
    "i1_uip_eb50",
    "i1_uip_clip180",
    "i1_uip_alpha75",
    "i1_uip_alpha50",
    "i1_uip_alpha25",
    "i1_uip_norm",
)
_E48_I2_FORMATS: tuple[str, ...] = ("i2_l2", "i2_uip_raw", "i2_uip_det")
_E48_ALL_GAUSS_FORMATS: frozenset[str] = frozenset(_E48_I1_FORMATS + _E48_I2_FORMATS)

_E48_METHOD_META: Mapping[str, _MethodSpec] = MappingProxyType(
    {
        "fp16_ref": _MethodSpec("fp16", "fp16", False, 0, 0),
        "neg_ctrl_zero_kv": _MethodSpec("neg_zero", "neg_zero", False, 0, 0),
        "k1v1_l2": _MethodSpec("i1_l2", "i1_l2", True, 4, 64),
        "k1v1_uip_raw": _MethodSpec("i1_uip_raw", "i1_l2", True, 4, 64),
        "k1v1_uip_det": _MethodSpec("i1_uip_det", "i1_l2", True, 4, 64),
        "k1v1_uip_eb50": _MethodSpec("i1_uip_eb50", "i1_l2", True, 4, 64),
        "k1v1_uip_clip180": _MethodSpec("i1_uip_clip180", "i1_l2", True, 4, 64),
        "k1v1_uip_alpha75": _MethodSpec("i1_uip_alpha75", "i1_l2", True, 4, 64),
        "k1v1_uip_alpha50": _MethodSpec("i1_uip_alpha50", "i1_l2", True, 4, 64),
        "k1v1_uip_alpha25": _MethodSpec("i1_uip_alpha25", "i1_l2", True, 4, 64),
        "k1v1_uip_norm": _MethodSpec("i1_uip_norm", "i1_l2", True, 4, 64),
        "k2v2_uip_raw": _MethodSpec("i2_uip_raw", "i2_l2", True, 4, 64),
        "k2v2_uip_det": _MethodSpec("i2_uip_det", "i2_l2", True, 4, 64),
    }
)

_E48_CONTRAST_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    ("uip_det_vs_uip_raw", "k1v1_uip_det", "k1v1_uip_raw"),
    ("uip_det_vs_l2", "k1v1_uip_det", "k1v1_l2"),
    ("uip_eb50_vs_uip_raw", "k1v1_uip_eb50", "k1v1_uip_raw"),
    ("uip_eb50_vs_l2", "k1v1_uip_eb50", "k1v1_l2"),
    ("uip_eb50_vs_uip_det", "k1v1_uip_eb50", "k1v1_uip_det"),
    ("uip_clip180_vs_uip_raw", "k1v1_uip_clip180", "k1v1_uip_raw"),
    ("uip_clip180_vs_l2", "k1v1_uip_clip180", "k1v1_l2"),
    ("uip_alpha75_vs_uip_raw", "k1v1_uip_alpha75", "k1v1_uip_raw"),
    ("uip_alpha75_vs_l2", "k1v1_uip_alpha75", "k1v1_l2"),
    ("uip_alpha50_vs_uip_raw", "k1v1_uip_alpha50", "k1v1_uip_raw"),
    ("uip_alpha50_vs_l2", "k1v1_uip_alpha50", "k1v1_l2"),
    ("uip_alpha25_vs_uip_raw", "k1v1_uip_alpha25", "k1v1_uip_raw"),
    ("uip_alpha25_vs_l2", "k1v1_uip_alpha25", "k1v1_l2"),
    ("uip_norm_vs_uip_raw", "k1v1_uip_norm", "k1v1_uip_raw"),
    ("uip_norm_vs_uip_det", "k1v1_uip_norm", "k1v1_uip_det"),
    ("uip_norm_vs_l2", "k1v1_uip_norm", "k1v1_l2"),
    ("uip_raw_vs_l2", "k1v1_uip_raw", "k1v1_l2"),
    ("k2v2_uip_det_vs_raw", "k2v2_uip_det", "k2v2_uip_raw"),
)

_E48_MODEL_SPECS: Mapping[str, _ModelRunSpec] = MappingProxyType(
    {
        "llama32_1b_d64": _ModelRunSpec(
            tag="M1",
            model_id="unsloth/Llama-3.2-1B-Instruct",
            revision_sha="5a8abab4a5d6f164389b1079fb721cfab8d7126c",
            license_id="llama-3.2-community",
            model_type="llama",
            dtype="torch.float16",
            attn_implementation="sdpa",
            num_parameters=1235814400,
            num_hidden_layers=16,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=64,
            hidden_size=2048,
            vocab_size=128256,
            s1_methods=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_l2",
                "k1v1_uip_raw",
                "k1v1_uip_det",
                "k1v1_uip_eb50",
                "k1v1_uip_clip180",
                "k1v1_uip_alpha75",
                "k1v1_uip_alpha50",
                "k1v1_uip_alpha25",
                "k1v1_uip_norm",
                "k2v2_uip_raw",
                "k2v2_uip_det",
            ),
            s2_arms=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_l2",
                "k1v1_uip_raw",
                "k1v1_uip_det",
                "k1v1_uip_eb50",
                "k1v1_uip_clip180",
                "k1v1_uip_alpha75",
                "k1v1_uip_alpha50",
                "k1v1_uip_alpha25",
                "k1v1_uip_norm",
            ),
            expected_tpl=30,
        ),
        "qwen25_1p5b_hkv2": _ModelRunSpec(
            tag="M2",
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            revision_sha="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            license_id="apache-2.0",
            model_type="qwen2",
            dtype="torch.float16",
            attn_implementation="sdpa",
            num_parameters=1543714304,
            num_hidden_layers=28,
            num_attention_heads=12,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=1536,
            vocab_size=151936,
            s1_methods=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_l2",
                "k1v1_uip_raw",
                "k1v1_uip_det",
                "k1v1_uip_eb50",
                "k1v1_uip_alpha75",
                "k1v1_uip_alpha50",
            ),
            s2_arms=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_l2",
                "k1v1_uip_raw",
                "k1v1_uip_det",
                "k1v1_uip_eb50",
                "k1v1_uip_alpha75",
                "k1v1_uip_alpha50",
            ),
            expected_tpl=30,
        ),
        "llama32_3b_d128_hkv8": _ModelRunSpec(
            tag="M3",
            model_id="unsloth/Llama-3.2-3B-Instruct",
            revision_sha="006f5dcd1393c3add266de40994ba96225e9689d",
            license_id="llama-3.2-community",
            model_type="llama",
            dtype="torch.float16",
            attn_implementation="sdpa",
            num_parameters=3212749824,
            num_hidden_layers=28,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            hidden_size=3072,
            vocab_size=128256,
            s1_methods=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_l2",
                "k1v1_uip_raw",
                "k1v1_uip_det",
                "k1v1_uip_eb50",
                "k1v1_uip_alpha75",
            ),
            s2_arms=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_l2",
                "k1v1_uip_raw",
                "k1v1_uip_det",
                "k1v1_uip_eb50",
            ),
            expected_tpl=10,
        ),
    }
)

# ---------------------------------------------------------------- E49 + E49b specs
_E49_I1_SPEC_MAP: Mapping[str, _I1FormatSpec] = MappingProxyType(
    {
        "i1_l2": _I1FormatSpec("l2", RHO_SQ_THEORY_1BIT),
        "i1_uip_raw": _I1FormatSpec("uip_raw", GAMMA_100),
        "i1_alpha75": _I1FormatSpec("alpha75", GAMMA_90),
        "i1_eb50_g100": _I1FormatSpec("eb50", GAMMA_100),
        "i1_eb50_g95": _I1FormatSpec("eb50", GAMMA_95),
        "i1_eb50_g90": _I1FormatSpec("eb50", GAMMA_90),
        "i1_eb50_g85": _I1FormatSpec("eb50", GAMMA_85),
        "i1_eb50_g75": _I1FormatSpec("eb50", GAMMA_75),
        "i1_cn_g100": _I1FormatSpec("cn", GAMMA_100),
        "i1_cn_g95": _I1FormatSpec("cn", GAMMA_95),
        "i1_cn_g90": _I1FormatSpec("cn", GAMMA_90),
        "i1_cn_g85": _I1FormatSpec("cn", GAMMA_85),
        "i1_cn_g75": _I1FormatSpec("cn", GAMMA_75),
    }
)
_E49_I1_FORMATS: tuple[str, ...] = tuple(_E49_I1_SPEC_MAP.keys())
_CN_KL_GRID_FMTS: tuple[str, ...] = (
    "i1_l2",
    "i1_cn_g75",
    "i1_cn_g85",
    "i1_cn_g90",
    "i1_cn_g95",
    "i1_cn_g100",
)
_EB50_KL_GRID_FMTS: tuple[str, ...] = (
    "i1_l2",
    "i1_eb50_g75",
    "i1_eb50_g85",
    "i1_eb50_g90",
    "i1_eb50_g95",
    "i1_eb50_g100",
)

_E49_METHOD_META: Mapping[str, _MethodSpec] = MappingProxyType(
    {
        "fp16_ref": _MethodSpec("fp16", "fp16", False, 0, 0),
        "neg_ctrl_zero_kv": _MethodSpec("neg_zero", "neg_zero", False, 0, 0),
        "k1v1_l2": _MethodSpec("i1_l2", "i1_l2", True, 4, 64),
        "k1v1_uip_raw": _MethodSpec("i1_uip_raw", "i1_l2", True, 4, 64),
        "k1v1_alpha75": _MethodSpec("i1_alpha75", "i1_l2", True, 4, 64),
        "k1v1_eb50_g100": _MethodSpec("i1_eb50_g100", "i1_l2", True, 4, 64),
        "k1v1_eb50_g95": _MethodSpec("i1_eb50_g95", "i1_l2", True, 4, 64),
        "k1v1_eb50_g90": _MethodSpec("i1_eb50_g90", "i1_l2", True, 4, 64),
        "k1v1_eb50_g85": _MethodSpec("i1_eb50_g85", "i1_l2", True, 4, 64),
        "k1v1_eb50_g75": _MethodSpec("i1_eb50_g75", "i1_l2", True, 4, 64),
        "k1v1_cn_g100": _MethodSpec("i1_cn_g100", "i1_l2", True, 4, 64),
        "k1v1_cn_g95": _MethodSpec("i1_cn_g95", "i1_l2", True, 4, 64),
        "k1v1_cn_g90": _MethodSpec("i1_cn_g90", "i1_l2", True, 4, 64),
        "k1v1_cn_g85": _MethodSpec("i1_cn_g85", "i1_l2", True, 4, 64),
        "k1v1_cn_g75": _MethodSpec("i1_cn_g75", "i1_l2", True, 4, 64),
    }
)

_E49_CONTRAST_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    ("eb50_g90_vs_uip_raw", "k1v1_eb50_g90", "k1v1_uip_raw"),
    ("eb50_g85_vs_uip_raw", "k1v1_eb50_g85", "k1v1_uip_raw"),
    ("eb50_g95_vs_uip_raw", "k1v1_eb50_g95", "k1v1_uip_raw"),
    ("eb50_g75_vs_uip_raw", "k1v1_eb50_g75", "k1v1_uip_raw"),
    ("eb50_g100_vs_uip_raw", "k1v1_eb50_g100", "k1v1_uip_raw"),
    ("cn_g95_vs_uip_raw", "k1v1_cn_g95", "k1v1_uip_raw"),
    ("cn_g95_vs_alpha75", "k1v1_cn_g95", "k1v1_alpha75"),
    ("cn_g95_vs_eb50_g95", "k1v1_cn_g95", "k1v1_eb50_g95"),
    ("cn_g95_vs_cn_g90", "k1v1_cn_g95", "k1v1_cn_g90"),
    ("cn_g90_vs_uip_raw", "k1v1_cn_g90", "k1v1_uip_raw"),
    ("cn_g85_vs_uip_raw", "k1v1_cn_g85", "k1v1_uip_raw"),
    ("alpha75_vs_uip_raw", "k1v1_alpha75", "k1v1_uip_raw"),
    ("eb50_g90_vs_alpha75", "k1v1_eb50_g90", "k1v1_alpha75"),
    ("cn_g90_vs_alpha75", "k1v1_cn_g90", "k1v1_alpha75"),
    ("eb50_g85_vs_alpha75", "k1v1_eb50_g85", "k1v1_alpha75"),
    ("eb50_g95_vs_alpha75", "k1v1_eb50_g95", "k1v1_alpha75"),
    ("cn_g90_vs_eb50_g90", "k1v1_cn_g90", "k1v1_eb50_g90"),
    ("cn_g85_vs_eb50_g85", "k1v1_cn_g85", "k1v1_eb50_g85"),
    ("eb50_g95_vs_eb50_g100", "k1v1_eb50_g95", "k1v1_eb50_g100"),
    ("eb50_g90_vs_eb50_g100", "k1v1_eb50_g90", "k1v1_eb50_g100"),
    ("eb50_g85_vs_eb50_g100", "k1v1_eb50_g85", "k1v1_eb50_g100"),
    ("eb50_g85_vs_eb50_g90", "k1v1_eb50_g85", "k1v1_eb50_g90"),
    ("eb50_g95_vs_eb50_g90", "k1v1_eb50_g95", "k1v1_eb50_g90"),
    ("eb50_g90_vs_l2", "k1v1_eb50_g90", "k1v1_l2"),
    ("cn_g90_vs_l2", "k1v1_cn_g90", "k1v1_l2"),
    ("eb50_g85_vs_l2", "k1v1_eb50_g85", "k1v1_l2"),
    ("alpha75_vs_l2", "k1v1_alpha75", "k1v1_l2"),
    ("uip_raw_vs_l2", "k1v1_uip_raw", "k1v1_l2"),
)

_E49_MAIN_S1_METHODS: tuple[str, ...] = (
    "fp16_ref",
    "neg_ctrl_zero_kv",
    "k1v1_l2",
    "k1v1_uip_raw",
    "k1v1_alpha75",
    "k1v1_eb50_g100",
    "k1v1_eb50_g95",
    "k1v1_eb50_g90",
    "k1v1_eb50_g85",
    "k1v1_eb50_g75",
    "k1v1_cn_g90",
    "k1v1_cn_g85",
)

_E49B_SUPP_S1_METHODS: tuple[str, ...] = (
    "fp16_ref",
    "neg_ctrl_zero_kv",
    "k1v1_l2",
    "k1v1_uip_raw",
    "k1v1_alpha75",
    "k1v1_eb50_g100",
    "k1v1_eb50_g95",
    "k1v1_cn_g95",
    "k1v1_eb50_g90",
    "k1v1_cn_g90",
)

_E49_MAIN_MODEL_SPECS: Mapping[str, _ModelRunSpec] = MappingProxyType(
    {
        "qwen25_1p5b_hkv2": _ModelRunSpec(
            tag="M1",
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            revision_sha="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            license_id="apache-2.0",
            model_type="qwen2",
            dtype="torch.float16",
            attn_implementation="sdpa",
            num_parameters=1543714304,
            num_hidden_layers=28,
            num_attention_heads=12,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=1536,
            vocab_size=151936,
            s1_methods=_E49_MAIN_S1_METHODS,
            s2_arms=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_l2",
                "k1v1_uip_raw",
                "k1v1_alpha75",
                "k1v1_eb50_g95",
                "k1v1_eb50_g90",
                "k1v1_eb50_g85",
                "k1v1_cn_g90",
            ),
            expected_tpl=30,
        ),
        "qwen25_3b_hkv2": _ModelRunSpec(
            tag="M2",
            model_id="Qwen/Qwen2.5-3B-Instruct",
            revision_sha="aa8e72537993ba99e69dfaafa59ed015b17504d1",
            license_id="qwen-research",
            model_type="qwen2",
            dtype="torch.float16",
            attn_implementation="sdpa",
            num_parameters=3085938688,
            num_hidden_layers=36,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=2048,
            vocab_size=151936,
            s1_methods=_E49_MAIN_S1_METHODS,
            s2_arms=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_uip_raw",
                "k1v1_alpha75",
                "k1v1_eb50_g95",
                "k1v1_eb50_g90",
                "k1v1_eb50_g85",
                "k1v1_cn_g90",
            ),
            expected_tpl=26,
        ),
        "llama32_3b_d128_hkv8": _ModelRunSpec(
            tag="M3",
            model_id="unsloth/Llama-3.2-3B-Instruct",
            revision_sha="006f5dcd1393c3add266de40994ba96225e9689d",
            license_id="llama-3.2-community",
            model_type="llama",
            dtype="torch.float16",
            attn_implementation="sdpa",
            num_parameters=3212749824,
            num_hidden_layers=28,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            hidden_size=3072,
            vocab_size=128256,
            s1_methods=_E49_MAIN_S1_METHODS,
            s2_arms=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_uip_raw",
                "k1v1_alpha75",
                "k1v1_eb50_g95",
                "k1v1_eb50_g90",
                "k1v1_eb50_g85",
                "k1v1_cn_g90",
            ),
            expected_tpl=10,
        ),
    }
)

_E49B_SUPP_MODEL_SPECS: Mapping[str, _ModelRunSpec] = MappingProxyType(
    {
        "llama32_3b_d128_hkv8": _ModelRunSpec(
            tag="M3",
            model_id="unsloth/Llama-3.2-3B-Instruct",
            revision_sha="006f5dcd1393c3add266de40994ba96225e9689d",
            license_id="llama-3.2-community",
            model_type="llama",
            dtype="torch.float16",
            attn_implementation="sdpa",
            num_parameters=3212749824,
            num_hidden_layers=28,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            hidden_size=3072,
            vocab_size=128256,
            s1_methods=_E49B_SUPP_S1_METHODS,
            s2_arms=(
                "fp16_ref",
                "neg_ctrl_zero_kv",
                "k1v1_uip_raw",
                "k1v1_alpha75",
                "k1v1_eb50_g95",
                "k1v1_cn_g95",
                "k1v1_eb50_g90",
                "k1v1_cn_g90",
            ),
            expected_tpl=30,
        ),
    }
)

# ---------------------------------------------------------------- schema key sets
_TOP_FIELDS: frozenset[str] = frozenset(
    {
        "experiment",
        "timestamp_utc",
        "script_sha256",
        "script_sha256_source",
        "hardware_start",
        "software",
        "constants",
        "models",
        "bit_exact_verification",
        "dataset",
        "hypothesis_verdicts",
        "status",
        "hardware_end",
        "total_wall_s",
        "receipt_sha256",
    }
)
_HW_FIELDS: frozenset[str] = frozenset(
    {
        "gpu_name",
        "driver_version",
        "vram_total_mib",
        "vram_used_mib",
        "power_draw_w",
        "enforced_power_cap_w",
        "power_cap_70w_ok",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)
_SW_FIELDS: frozenset[str] = frozenset(
    {
        "python_version",
        "torch_version",
        "cuda_version_torch",
        "transformers_version",
        "compute_capability",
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
_E48_CONST_FIELDS: frozenset[str] = frozenset(
    {
        "rho_sq_theory_1bit",
        "inv_rho_sq_1bit_pi_over_2",
        "sqrt_pi_over_2",
        "clip_ratio_1bit",
        "alpha75_mult",
        "alpha50_mult",
        "alpha25_mult",
        "k2v2_uip_det_mult_prereg",
        "k2v2_uip_det_uniform_theory",
        "rad_mask_64_seed",
        "rad_mask_64_hex",
        "rad_mask_128_hex",
    }
)
_E49_CONST_FIELDS: frozenset[str] = frozenset(
    {
        "rho_sq_theory_1bit",
        "inv_rho_sq_1bit_pi_over_2",
        "sqrt_pi_over_2",
        "alpha75_mult",
        "gamma_90_exact_match_alpha75",
        "gamma_grid",
        "rad_mask_128_hex",
    }
)
_E48_BEV_DIM_FIELDS: frozenset[str] = frozenset(
    {
        "head_dim",
        "fwht_orthogonality_max_err",
        "pack_unpack_checks",
        "gaussian_estimator_checks",
        "am_gm_bound_eb50_verified",
        "num_methods_verified",
    }
)
_E48_GAUSS_EST_FIELDS: frozenset[str] = frozenset(
    {
        "ip_over_xx_mean",
        "ip_over_xx_std",
        "norm_ratio_mean",
        "norm_ratio_std",
        "norm_ratio_max",
    }
)
_E49_BEV_FIELDS: frozenset[str] = frozenset(
    {
        "head_dim",
        "fwht_orthogonality_max_err",
        "u1_pack_unpack_bytes_per_row",
        "u1_pack_unpack_max_int_err",
        "i1_precomp_bit_exact_verified",
        "causal_kl_finite_regression_guard_verified",
        "am_gm_and_cn_bounds_verified",
        "alpha75_to_eb50_g90_norm_std_reduction_x",
        "alpha75_to_cn_g90_norm_std_reduction_x",
        "gaussian_estimator_checks",
        "num_methods_verified",
    }
)
_E49_GAUSS_EST_FIELDS: frozenset[str] = frozenset(
    {
        "family",
        "gamma",
        "ip_over_xx_mean",
        "ip_over_xx_std",
        "norm_ratio_mean",
        "norm_ratio_std",
        "norm_ratio_max",
    }
)
_E48_MODEL_ENTRY_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "suite_0_tail_and_softmax_audit",
        "suite_1_multiwindow_ppl_ci",
        "suite_2_passkey_niah",
        "negative_controls_summary",
        "model_wall_s",
        "global_elapsed_after_model_s",
    }
)
_E49_MODEL_ENTRY_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "suite_0_geometry_kl_and_gamma_pred",
        "suite_1_multiwindow_ppl_ci",
        "suite_2_passkey_niah",
        "negative_controls_summary",
        "model_wall_s",
        "global_elapsed_after_model_s",
    }
)
_E48_MODEL_META_FIELDS: frozenset[str] = frozenset(
    {
        "model_id",
        "revision_sha",
        "license",
        "candidate_fallback_errors",
        "model_type",
        "dtype",
        "attn_implementation",
        "num_parameters",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_size",
        "vocab_size",
        "load_s",
    }
)
_E49_MODEL_META_FIELDS: frozenset[str] = _E48_MODEL_META_FIELDS | frozenset(
    {"prefetched_on_disk", "prefetch_download_s"}
)
_QUANTILE_STAT_KEYS: tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "p05",
    "p50",
    "p90",
    "p95",
    "p99",
    "p99_9",
    "max",
)
_QUANTILE_ORDER_KEYS: tuple[str, ...] = (
    "min",
    "p05",
    "p50",
    "p90",
    "p95",
    "p99",
    "p99_9",
    "max",
)
_QUANTILE_FIELDS: frozenset[str] = frozenset((*_QUANTILE_STAT_KEYS, "n"))
_QUANTILE_ALPHA_MAP: tuple[tuple[str, float], ...] = (
    ("p05", 0.05),
    ("p50", 0.50),
    ("p90", 0.90),
    ("p95", 0.95),
    ("p99", 0.99),
    ("p99_9", 0.999),
)
_QUANTILE_PERMILLE_MAP: tuple[tuple[str, int], ...] = (
    ("p05", 50),
    ("p50", 500),
    ("p90", 900),
    ("p95", 950),
    ("p99", 990),
    ("p99_9", 999),
)

_E48_S0_FIELDS: frozenset[str] = frozenset(
    {
        "seq_len_audited",
        "tail_queries_audited",
        "head_dim",
        "num_layers",
        "q_heads",
        "kv_heads",
        "q_rms_mean_across_layers",
        "k_mc_rms_mean_across_layers",
        "pred_uip_orthogonal_logit_noise_std_mean",
        "s_uip_over_s_l2_bit1",
        "s_uip_over_s_l2_bit2",
        "softmax_tail_audit_1bit",
        "elapsed_s",
    }
)
_E48_S0_R1_FIELDS: frozenset[str] = frozenset(
    (*_QUANTILE_FIELDS, "theory_ratio", "frac_gt_1p80", "frac_gt_2p00", "frac_gt_2p20")
)
_E48_S0_R2_FIELDS: frozenset[str] = frozenset(
    (*_QUANTILE_FIELDS, "theory_ratio_prereg_lloydmax", "theory_ratio_uniform_midriser")
)
_E48_S0_SOFTMAX_FMT_FIELDS: frozenset[str] = frozenset(
    {
        "key_norm_ratio_hat_over_true",
        "max_logit_spike_quant_region",
        "attn_kl_div",
        "logit_err_std_mean_across_layers",
        "logit_err_p999_abs_mean_across_layers",
        "logit_err_max_abs_across_layers",
        "attn_argmax_flip_rate_mean",
    }
)

_E49_S0_FIELDS: frozenset[str] = frozenset(
    {
        "seq_len_audited",
        "tail_queries_audited",
        "head_dim",
        "num_layers",
        "q_heads",
        "kv_heads",
        "q_rms_mean_across_layers",
        "k_mc_rms_mean_across_layers",
        "pred_uip_orthogonal_logit_noise_std_mean",
        "attn_kl_all_finite_verified",
        "gamma_predictions",
        "s_uip_over_s_l2_bit1",
        "softmax_tail_audit_1bit",
        "elapsed_s",
    }
)
_E49_S0_R1_FIELDS: frozenset[str] = frozenset(
    (*_QUANTILE_FIELDS, "theory_ratio", "frac_gt_1p80", "frac_gt_2p00")
)
_E49_S0_SOFTMAX_FMT_FIELDS: frozenset[str] = _E48_S0_SOFTMAX_FMT_FIELDS | frozenset(
    {"family", "gamma"}
)
_E49_S0_GAMMA_PRED_FIELDS: frozenset[str] = frozenset(
    {
        "sigma_perp_at_gamma1_mean",
        "fisher_v_sig_mean",
        "fisher_v_noise_mean",
        "rem_delta_eff_mean",
        "mean_quant_region_attn_mass",
        "gamma_pred_fisher_kl",
        "gamma_pred_rem_margin",
        "gamma_pred_s0_kl_argmin_cn_fmt",
        "gamma_pred_s0_kl_argmin_cn_gamma",
        "gamma_pred_s0_kl_argmin_eb50_fmt",
        "gamma_pred_s0_kl_argmin_eb50_gamma",
    }
)

_E48_S1_FIELDS: frozenset[str] = frozenset(
    {
        "num_windows",
        "prefill_len",
        "eval_tokens_per_window",
        "total_eval_tokens",
        "non_overlapping_verified",
        "window_stride_tokens",
        "window_starts",
        "window_sha256_prefixes",
        "bootstrap_resamples",
        "elapsed_s",
        "methods",
        "paired_contrasts",
    }
)
_E49_S1_FIELDS: frozenset[str] = _E48_S1_FIELDS | frozenset({"s4r64_batch_size_used"})
_S1_METHOD_FIELDS: frozenset[str] = frozenset(
    {
        "bytes_per_kv",
        "effective_bytes_per_kv_at_1920",
        "use_mc",
        "sink_tokens",
        "recent_window",
        "nll_mean",
        "ppl",
        "delta_ppl_vs_fp16",
        "ppl_ratio_vs_fp16",
        "delta_nll_vs_fp16",
        "delta_nll_vs_fp16_window_ci95",
        "delta_nll_vs_fp16_token_ci95",
        "kl_div_mean",
        "kl_div_window_ci95",
        "top1_agree_pct",
        "top1_agree_window_ci95",
        "top5_agree_pct",
        "per_window_nll",
    }
)
_S1_CONTRAST_FIELDS: frozenset[str] = frozenset(
    {
        "arm_a",
        "arm_b",
        "delta_nll_a_minus_b",
        "window_boot_ci95",
        "window_p_boot_two_sided",
        "window_ci95_verdict",
        "window_wins_a_of_16",
        "token_boot_ci95",
        "token_p_boot_two_sided",
        "token_ci95_verdict",
    }
)
_S2_ACTIVE_FIELDS: frozenset[str] = frozenset(
    {
        "skipped_due_to_time_budget",
        "profile_single_trial_s",
        "trials_per_length",
        "total_trials_per_arm",
        "max_new_tokens",
        "batch_sizes_by_length",
        "arms",
        "contexts",
        "combined_all_trials",
        "paired_mcnemar_tests",
    }
)
_S2_SKIPPED_FIELDS: frozenset[str] = frozenset(
    {"skipped_due_to_time_budget", "elapsed_at_decision_s", "cutoff_s"}
)
_S2_CTX_FIELDS: frozenset[str] = frozenset(
    {
        "seq_len",
        "num_trials",
        "elapsed_s",
        "needle_bounds_verified_all_inside_quant_region",
        "min_needle_start",
        "max_needle_end",
        "min_tokens_after_needle",
        "prompt_sha256_prefixes",
        "methods",
    }
)
_S2_CTX_METHOD_FIELDS: frozenset[str] = frozenset(
    {
        "bytes_per_kv",
        "effective_bytes_per_kv",
        "use_mc",
        "sink_tokens",
        "recent_window",
        "exact_matches",
        "total",
        "exact_match_rate",
        "wilson_ci95",
        "substring_matches",
        "per_trial_exact",
        "failed_trials",
    }
)
_S2_FAILED_FIELDS: frozenset[str] = frozenset(
    {"trial_idx", "depth_pct", "passkey", "extracted"}
)
_S2_COMB_FIELDS: frozenset[str] = frozenset(
    {"bytes_per_kv", "exact_matches", "total", "exact_match_rate", "wilson_ci95"}
)
_S2_MCN_FIELDS: frozenset[str] = frozenset(
    {"arm_a", "arm_b", "combined", "at_4096", "at_8192"}
)
_S2_MCN_BUCKET_FIELDS: frozenset[str] = frozenset(
    {
        "a_only_wins",
        "b_only_wins",
        "both_pass",
        "both_fail",
        "discordant_total",
        "p_mcnemar_exact_two_sided",
    }
)
_NC_SKIPPED_FIELDS: frozenset[str] = frozenset(
    {"suite_1_fp16_ppl", "suite_1_neg_zero_ppl", "suite_1_neg_zero_exploded"}
)
_NC_FULL_FIELDS: frozenset[str] = _NC_SKIPPED_FIELDS | frozenset(
    {
        "suite_2_trials_per_length",
        "suite_2_4k_fp16_exact",
        "suite_2_8k_fp16_exact",
        "suite_2_4k_neg_zero_exact",
        "suite_2_8k_neg_zero_exact",
        "suite_2_neg_zero_all_zero",
    }
)

# E48 hypothesis verdict schemas
_E48_HV_TOP_FIELDS: frozenset[str] = frozenset(
    {
        "H1_d64_llama32_1b_rescue",
        "H3_d64_k2v2_uip_det_vs_raw",
        "H2_qwen_hkv2_and_llama3b_preservation",
    }
)
_E48_H1_FIELDS: frozenset[str] = frozenset(
    {
        "verdict",
        "baseline_uip_raw_ppl",
        "baseline_l2_ppl",
        "baseline_uip_raw_niah",
        "baseline_l2_niah",
        "per_estimator",
    }
)
_E48_H1_EST_SPEC: tuple[tuple[str, str], ...] = (
    ("k1v1_uip_det", "uip_det_vs_uip_raw"),
    ("k1v1_uip_eb50", "uip_eb50_vs_uip_raw"),
    ("k1v1_uip_clip180", "uip_clip180_vs_uip_raw"),
    ("k1v1_uip_alpha75", "uip_alpha75_vs_uip_raw"),
    ("k1v1_uip_alpha50", "uip_alpha50_vs_uip_raw"),
    ("k1v1_uip_alpha25", "uip_alpha25_vs_uip_raw"),
    ("k1v1_uip_norm", "uip_norm_vs_uip_raw"),
)
_E48_H1_EST_FIELDS: frozenset[str] = frozenset(
    {
        "ppl",
        "niah_rate",
        "niah_exact",
        "ppl_rescued_lt25_and_sig",
        "niah_rescued_ge15pp_and_sig",
        "both_rescued",
    }
)
_E48_H3_FIELDS: frozenset[str] = frozenset(
    {
        "verdict",
        "k2v2_uip_raw_ppl",
        "k2v2_uip_det_ppl",
        "delta_nll",
        "window_ci95",
        "window_ci95_verdict",
        "token_ci95_verdict",
    }
)
_E48_H2_QWEN_FIELDS: frozenset[str] = frozenset(
    {
        "l2_ppl",
        "uip_raw_ppl",
        "uip_det_ppl",
        "uip_eb50_ppl",
        "uip_alpha75_ppl",
        "uip_alpha50_ppl",
        "uip_raw_niah",
        "uip_det_niah",
        "uip_eb50_niah",
        "uip_alpha75_niah",
        "uip_alpha50_niah",
        "det_vs_raw_mcnemar_p",
        "eb50_vs_raw_mcnemar_p",
    }
)
_E48_H2_LLAMA3B_SKIPPED_FIELDS: frozenset[str] = frozenset(
    {
        "l2_ppl",
        "uip_raw_ppl",
        "uip_det_ppl",
        "uip_eb50_ppl",
        "uip_alpha75_ppl",
        "suite2_skipped",
    }
)
_E48_H2_LLAMA3B_FULL_FIELDS: frozenset[str] = (
    _E48_H2_LLAMA3B_SKIPPED_FIELDS
    | frozenset(
        {
            "trials_per_arm",
            "uip_raw_niah",
            "uip_det_niah",
            "uip_eb50_niah",
            "det_vs_raw_mcnemar_p",
            "eb50_vs_raw_mcnemar_p",
            "det_preserves_llama3b_niah",
            "eb50_preserves_llama3b_niah",
        }
    )
)

# E49 Main + E49b Supplement hypothesis verdict schemas
_E49_MAIN_HV_TOP_FIELDS: frozenset[str] = frozenset(
    {
        "H1_pareto_vs_uip_raw_all_3_models",
        "H2_zero_variance_dominance_over_alpha75",
        "H3_qwen25_1p5b_and_3b_niah_rescue",
        "H4_llama32_3b_simultaneous_90pct_niah_and_10ppl",
        "H5_cn_matches_eb50_simpler_encode",
    }
)
_E49_H1_TOP_FIELDS: frozenset[str] = frozenset(
    {"verdict", "eb50_g90_dominates_all_3", "cn_g90_dominates_all_3", "per_model"}
)
_E49_H1_PARETO_ARMS: tuple[str, ...] = (
    "k1v1_eb50_g95",
    "k1v1_eb50_g90",
    "k1v1_eb50_g85",
    "k1v1_cn_g90",
)
_E49_H1_ARM_FIELDS: frozenset[str] = frozenset(
    {
        "ppl",
        "uip_raw_ppl",
        "ppl_sig_better_vs_raw",
        "niah_rate",
        "uip_raw_niah_rate",
        "niah_mcnemar_p_vs_raw",
        "niah_noninferior_vs_raw",
        "niah_sig_better_vs_raw",
        "pareto_dominates_raw",
    }
)
_E49_H2_TOP_FIELDS: frozenset[str] = frozenset({"verdict", "per_model"})
_E49_H2_MODEL_SKIPPED_FIELDS: frozenset[str] = frozenset(
    {
        "alpha75_ppl",
        "eb50_g90_ppl",
        "cn_g90_ppl",
        "eb50_g90_vs_alpha75_dNLL",
        "eb50_g90_vs_alpha75_ppl_verdict",
        "cn_g90_vs_alpha75_dNLL",
        "cn_g90_vs_alpha75_ppl_verdict",
    }
)
_E49_H2_MODEL_FULL_FIELDS: frozenset[str] = _E49_H2_MODEL_SKIPPED_FIELDS | frozenset(
    {
        "alpha75_niah",
        "eb50_g90_niah",
        "cn_g90_niah",
        "eb50_g90_vs_alpha75_mcnemar_p",
        "cn_g90_vs_alpha75_mcnemar_p",
        "eb50_g90_beats_alpha75_ppl_and_ge_niah",
        "cn_g90_beats_alpha75_ppl_and_ge_niah",
    }
)
_E49_H3_DAMPED_SEARCH_ARMS: tuple[str, ...] = (
    "k1v1_eb50_g95",
    "k1v1_eb50_g90",
    "k1v1_eb50_g85",
    "k1v1_cn_g90",
)
_E49_H3_Q15_FIELDS: frozenset[str] = frozenset(
    {
        "best_damped_arm",
        "best_niah_exact",
        "best_niah_rate",
        "best_ppl",
        "uip_raw_niah_exact",
        "alpha75_niah_exact",
        "beats_e48_35pct_niah_and_10p56_ppl",
    }
)
_E49_H3_Q3_FIELDS: frozenset[str] = frozenset(
    {
        "best_damped_arm",
        "best_niah_exact",
        "best_niah_rate",
        "best_ppl",
        "uip_raw_niah_exact",
        "uip_raw_ppl",
        "alpha75_niah_exact",
        "best_vs_raw_mcnemar_p",
        "sig_rescues_qwen3b_niah",
    }
)
_E49_H4_MAIN_TOP_FIELDS: frozenset[str] = frozenset(
    {"verdict", "trials_per_arm", "uip_raw_ppl", "uip_raw_niah", "per_arm"}
)
_E49_H4_MAIN_ARMS: tuple[str, ...] = (
    "k1v1_eb50_g95",
    "k1v1_eb50_g90",
    "k1v1_cn_g90",
    "k1v1_eb50_g85",
)
_E49_H4_MAIN_ARM_FIELDS: frozenset[str] = frozenset(
    {
        "ppl",
        "ppl_sig_vs_raw",
        "niah_exact",
        "niah_rate",
        "simultaneous_ge90pct_and_ppl_lt10p3",
    }
)
_E49_H5_TOP_FIELDS: frozenset[str] = frozenset({"verdict", "per_model"})
_E49_H5_MODEL_FIELDS: frozenset[str] = frozenset(
    {
        "cn_g90_minus_eb50_g90_dNLL",
        "abs_niah_diff_hits",
        "total_trials",
        "matches_within_tolerance",
    }
)
_E49B_HV_TOP_FIELDS: frozenset[str] = frozenset({"H4_llama32_3b_full_n60_confirmation"})
_E49B_H4_FIELDS: frozenset[str] = frozenset(
    {
        "verdict",
        "trials_per_arm",
        "uip_raw_ppl",
        "uip_raw_niah",
        "uip_raw_niah_rate",
        "cn_g95_vs_eb50_g95_dNLL",
        "cn_g95_vs_eb50_g95_mcnemar",
        "eb50_g95_vs_eb50_g90_mcnemar",
        "cn_g95_vs_cn_g90_mcnemar",
        "per_arm",
    }
)
_E49B_H4_ARMS: tuple[str, ...] = (
    "k1v1_eb50_g95",
    "k1v1_cn_g95",
    "k1v1_eb50_g90",
    "k1v1_cn_g90",
    "k1v1_alpha75",
)
_E49B_H4_ARM_FIELDS: frozenset[str] = frozenset(
    {
        "ppl",
        "delta_nll_vs_raw",
        "ppl_sig_better_vs_raw",
        "niah_exact",
        "niah_rate",
        "niah_wilson_ci95",
        "niah_mcnemar_p_vs_raw",
        "simultaneous_ge90pct_and_ppl_lt10p3",
        "pareto_dominates_raw",
    }
)

# Manifest schema key sets
_README_DOC_FIELDS: frozenset[str] = frozenset(
    {"filename", "bundled_path", "bytes", "sha256"}
)
_COMPANION_ANALYZER_FIELDS: frozenset[str] = frozenset(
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
_MANIFEST_MODEL_FIELDS: frozenset[str] = frozenset(
    {
        "model_id",
        "revision_sha",
        "license",
        "num_parameters",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    }
)


# ---------------------------------------------------------------- Hold Registry
def _build_hold_registry() -> tuple[
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
]:
    cross: set[str] = {
        "BUNDLE18_CROSS_RECEIPT_ENV_INCONSISTENT",
        "BUNDLE18_CROSS_RECEIPT_SHARED_MODEL_INCONSISTENT",
        "E49_CROSS_RECEIPT_M3_INCONSISTENT",
    }
    bev: set[str] = set()
    e48_dom: set[str] = {
        "E48_H1_DET_FALSIFICATION_NOT_CONFIRMED",
        "E48_H3_DIRECTIONAL_VERDICT_MISMATCH",
        "E48_EB50_UNIVERSAL_PPL_WIN_FAILED",
        "E48_QWEN_ALPHA75_BREAKTHROUGH_FAILED",
        "E48_LLAMA3B_PRESERVATION_FAILED",
    }
    e49_law_h2: set[str] = {
        "E49_MONOTONIC_SIGMA_GAMMA_LAW_FAILED",
        "E49_H2_ZERO_VAR_PARTIAL_NOT_CONFIRMED",
    }
    e49_h1_h3: set[str] = {
        "E49_H1_GAMMA95_UNIVERSAL_PARETO_FAILED",
        "E49_H3_QWEN_NIAH_RESCUE_FAILED",
    }
    e49_h4_h5: set[str] = {
        "E49_H4_FULL_N60_HONEST_REFINEMENT_FAILED",
        "E49_H5_CN_EB50_EQUIVALENCE_FAILED",
    }

    for pfx, tags in (
        ("E48", ("M1", "M2", "M3")),
        ("E49", ("M1", "M2", "M3")),
        ("E49B", ("M3",)),
    ):
        cross.update(
            {
                f"{pfx}_STATUS_NOT_OK",
                f"{pfx}_HW_START_NOT_TESLA_T4",
                f"{pfx}_HW_START_POWER_LIMIT_NOT_70W",
                f"{pfx}_HW_END_NOT_TESLA_T4",
                f"{pfx}_HW_END_POWER_LIMIT_NOT_70W",
                f"{pfx}_HW_START_END_MISMATCH",
                f"{pfx}_NOT_SM75",
                f"{pfx}_DATASET_MISMATCH",
            }
        )
        for t in tags:
            cross.update(
                {
                    f"{pfx}_MODEL_{t}_FALLBACK_USED",
                    f"{pfx}_MODEL_{t}_MISMATCH",
                    f"{pfx}_MODEL_{t}_REVISION_MISMATCH",
                    f"{pfx}_MODEL_{t}_CONFIG_MISMATCH",
                }
            )
            s1_s2_codes = {
                f"{pfx}_{t}_S1_OVERLAP_UNVERIFIED",
                f"{pfx}_{t}_S1_WINDOWS_OVERLAP",
                f"{pfx}_{t}_S1_BOOTSTRAP_NOT_10000",
                f"{pfx}_{t}_S1_CI_DOMAIN_OUT_OF_BOUNDS",
                f"{pfx}_{t}_S1_FP16_REF_IDENTITY_VIOLATED",
                f"{pfx}_{t}_S1_BOOTSTRAP_SUPPORT_VIOLATED",
                f"{pfx}_{t}_S1_NEG_CTRL_NOT_EXPLODED",
                f"{pfx}_{t}_NC_S1_NOT_EXPLODED",
                f"{pfx}_{t}_S2_SKIPPED",
                f"{pfx}_{t}_S2_4096_NEEDLE_BOUNDS_UNVERIFIED",
                f"{pfx}_{t}_S2_8192_NEEDLE_BOUNDS_UNVERIFIED",
                f"{pfx}_{t}_S2_4096_NEEDLE_OUTSIDE_QUANT_REGION",
                f"{pfx}_{t}_S2_8192_NEEDLE_OUTSIDE_QUANT_REGION",
                f"{pfx}_{t}_S2_4096_FAILED_TRIAL_MATCHES_PASSKEY",
                f"{pfx}_{t}_S2_8192_FAILED_TRIAL_MATCHES_PASSKEY",
                f"{pfx}_{t}_S2_4096_FAILED_TRIAL_SEQUENCE_MISMATCH",
                f"{pfx}_{t}_S2_8192_FAILED_TRIAL_SEQUENCE_MISMATCH",
                f"{pfx}_{t}_S2_4096_CROSS_ARM_TRIAL_MISMATCH",
                f"{pfx}_{t}_S2_8192_CROSS_ARM_TRIAL_MISMATCH",
                f"{pfx}_{t}_S2_MCNEMAR_PRECISION_MISMATCH",
                f"{pfx}_{t}_S2_FP16_NOT_PERFECT",
                f"{pfx}_{t}_S2_NEG_CTRL_NOT_ZERO",
                f"{pfx}_{t}_NC_S2_NOT_ZERO",
            }
            if pfx == "E48":
                e48_dom.update(s1_s2_codes)
                e48_dom.update(
                    {
                        f"E48_{t}_S0_RATIO_MISMATCH",
                        f"E48_{t}_S0_EB50_NORM_COLLAPSE_FAILED",
                        f"E48_{t}_S0_ORTHO_NOISE_LAW_FAILED",
                        f"E48_{t}_S0_QUANTILE_MOMENT_INFEASIBLE",
                    }
                )
            else:
                e49_law_h2.update(
                    {
                        f"{pfx}_{t}_S0_ATTN_KL_UNVERIFIED",
                        f"{pfx}_{t}_S0_RATIO_MISMATCH",
                        f"{pfx}_{t}_S0_EB50_CN_NORM_COLLAPSE_FAILED",
                        f"{pfx}_{t}_S0_ORTHO_NOISE_LAW_FAILED",
                        f"{pfx}_{t}_S0_ALPHA75_KL_NOT_BEATEN",
                        f"{pfx}_{t}_S0_QUANTILE_MOMENT_INFEASIBLE",
                    }
                )
                e49_law_h2.update(s1_s2_codes)
                e49_h1_h3.update(s1_s2_codes)
                e49_h4_h5.update(s1_s2_codes)

    for dkey in ("D64", "D128"):
        bev.update(
            {
                f"E48_BEV_{dkey}_FWHT_ORTHO_ERR_HIGH",
                f"E48_BEV_{dkey}_PACK_ERROR_U1",
                f"E48_BEV_{dkey}_PACK_ERROR_U2",
                f"E48_BEV_{dkey}_GAUSSIAN_ESTIMATOR_FAILED",
                f"E48_BEV_{dkey}_AM_GM_BOUND_FAILED",
                f"E48_BEV_{dkey}_METHODS_COUNT_MISMATCH",
            }
        )
    for pfx in ("E49", "E49B"):
        bev.update(
            {
                f"{pfx}_BEV_FWHT_ORTHO_ERR_HIGH",
                f"{pfx}_BEV_PACK_ERROR_U1",
                f"{pfx}_BEV_PRECOMP_UNVERIFIED",
                f"{pfx}_BEV_CAUSAL_KL_GUARD_UNVERIFIED",
                f"{pfx}_BEV_AM_GM_CN_BOUND_FAILED",
                f"{pfx}_BEV_GAUSSIAN_ESTIMATOR_FAILED",
                f"{pfx}_BEV_NORM_STD_REDUCTION_FAILED",
                f"{pfx}_BEV_METHODS_COUNT_MISMATCH",
            }
        )

    return (
        frozenset(cross),
        frozenset(bev),
        frozenset(e48_dom),
        frozenset(e49_law_h2),
        frozenset(e49_h1_h3),
        frozenset(e49_h4_h5),
    )


(
    _CROSS_DOMAIN_HOLD_CODES,
    _BEV_HOLD_CODES,
    _E48_DOMAIN_HOLD_CODES,
    _E49_LAW_H2_HOLD_CODES,
    _E49_H1_H3_HOLD_CODES,
    _E49_H4_H5_HOLD_CODES,
) = _build_hold_registry()

ALL_HOLD_CODES: frozenset[str] = (
    _CROSS_DOMAIN_HOLD_CODES
    | _BEV_HOLD_CODES
    | _E48_DOMAIN_HOLD_CODES
    | _E49_LAW_H2_HOLD_CODES
    | _E49_H1_H3_HOLD_CODES
    | _E49_H4_H5_HOLD_CODES
)

# ---------------------------------------------------------------- regexes
_SHA_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_SHA_PREFIX_RE = re.compile(r"[0-9a-f]{16}", re.ASCII)
_HEX_U32_RE = re.compile(r"0[xX][0-9a-fA-F]{1,8}", re.ASCII)
_PASSKEY_RE = re.compile(r"[0-9]{6}", re.ASCII)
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
_MANIFEST_TITLE_FORBIDDEN_RE = re.compile(
    r"\bexact\b|universal pareto dominan|universal pareto dominat", re.IGNORECASE
)
_TOK_PRE_BAD = (
    r"[\w/.,+\-%"
    r"\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\uff0d\ufe62\uff0b"
    r"\uff05\u2030\u2031\ufe6a"
    r"\u00a0\u2007\u2009\u200a\u202f\u205f\u3000]"
)
_TOK_POST_BAD = (
    r"(?:[\w/.%"
    r"\uff05\u2030\u2031\ufe6a"
    r"\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\uff0d"
    r"]|,\d)"
)
_TOK_GROUPED_PRE_RE = re.compile(
    r"(?:\d[ \t\u00a0\u202f\u2007\u2009\u200a\u205f\u3000]*[,\u060c\u066c\u2019']\s*"
    r"|\d[ \t\u00a0\u202f\u2007\u2009\u200a\u205f\u3000]+)$"
)
_TOK_GROUPED_POST_RE = re.compile(
    r"^(?:[,\u060c\u066c\u2019']\s*"
    r"|[ \t\u00a0\u202f\u2007\u2009\u200a\u205f\u3000]+)\d"
)
_TOK_UNIT_POST_RE = re.compile(r"^\s*[%\uff05\u2030\u2031\ufe6a]")
_MANIFEST_SIGN_CHARS = (
    r"+\-\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\uff0d\ufe62\uff0b"
)
_MANIFEST_SIGN_CHARS_SET: frozenset[str] = frozenset(
    "+-\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\uff0d\ufe62\uff0b"
)
_MANIFEST_GROUP_SEP_SET: frozenset[str] = frozenset(",\u060c\u066c\u2019'")
_MANIFEST_INLINE_WS_SET: frozenset[str] = frozenset(
    " \t\u00a0\u202f\u2007\u2009\u200a\u205f\u3000"
)
_MANIFEST_UNIT_CHARS_SET: frozenset[str] = frozenset("%\uff05\u2030\u2031\ufe6a")
_MANIFEST_NUM_PAT = (
    rf"(?:(?<![{_MANIFEST_SIGN_CHARS}])[{_MANIFEST_SIGN_CHARS}]+"
    rf"|(?<![\d{_MANIFEST_SIGN_CHARS}])"
    r"(?<!\d[.,\u060c\u066c\u2019'\u00a0\u202f\u2007\u2009\u200a\u205f\u3000])"
    r"(?<!\d[.,\u060c\u066c\u2019'][ \t\u00a0\u202f\u2007\u2009\u200a\u205f\u3000]))"
    r"\d+(?:(?:[.,\u060c\u066c\u2019']+[ \t\u00a0\u202f\u2007\u2009\u200a\u205f\u3000]*"
    r"|[\u00a0\u202f\u2007\u2009\u200a\u205f\u3000]+)\d+)*"
)
# Coarse O(n) phrase regexes; manifest validation uses exact backwards extraction below.
_MANIFEST_DISTINCT_HASHES_RE = re.compile(r"(?<!\S)(\S+)\s+distinct prompt hashes")
_MANIFEST_PROMPT_INSTANCES_RE = re.compile(r"(?<!\S)(\S+)\s+model-run prompt instances")
_MANIFEST_DISCORDANT_PAIR_RE = re.compile(
    r"(?<!\S)([^\s/]+)\s*/\s*([^\s/]+)\s+discordant paired estimator"
)
_MANIFEST_CI_EXCL_ZERO_RE = re.compile(
    r"(?<!\S)(\S+)\s+small-magnitude PPL CIs excluding zero"
)
_MANIFEST_MCNEMAR_P_RE = re.compile(r"McNemar\s+p\s*=\s*([^\s,;)]+)")
_MANIFEST_SEL_P_RE = re.compile(r"(?<![\w])p\s*=\s*([^\s,;)]+)")
_MANIFEST_PP_RE = re.compile(r"(?<!\S)(\S+)\s+pp(?![A-Za-z0-9_])")
_MANIFEST_SUPP_PAIR_RE = re.compile(
    r"(?<!\S)([^\s/]+)/([^\s/=]+)=([\d.]+)([%\uff05\u2030\u2031\ufe6a])"
    r"\s+Supp for both eb50_g95 and cn_g95 vs\s+"
    r"([^\s/]+)/([^\s/=]+)=([\d.]+)([%\uff05\u2030\u2031\ufe6a])\s+uip_raw"
)
_MANIFEST_SEL_PAIR_RE = re.compile(
    r"(?<!\S)([^\s/]+)/([^\s/]+)\s+vs\s+([^\s/]+)/([^\s/]+)\s+uip_raw"
)


# ---------------------------------------------------------------- default paths
def default_bundle_dir(repo_root: str | os.PathLike[str] | None = None) -> Path:
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    return root / BUNDLED_DIR_REL


def default_e48_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E48_RECEIPT_NAME


def default_e49_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E49_RECEIPT_NAME


def default_e49b_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E49B_RECEIPT_NAME


def default_manifest_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / BUNDLED_MANIFEST_NAME


# ---------------------------------------------------------------- errors & math
class ValidationError(ValueError):
    """Refused/malformed/tampered/contradictory input or output path (CLI exit 2)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _fail(code: str, detail: str) -> NoReturn:
    raise ValidationError(code, detail)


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
    if (
        isinstance(k, bool)
        or isinstance(n, bool)
        or not isinstance(k, int)
        or not isinstance(n, int)
    ):
        _fail("BAD_TYPE", f"binomial counts must be int (not bool): k={k!r}, n={n!r}")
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
    if (
        isinstance(a_only, bool)
        or isinstance(b_only, bool)
        or not isinstance(a_only, int)
        or not isinstance(b_only, int)
    ):
        _fail(
            "BAD_TYPE", f"McNemar counts must be int (not bool): {a_only!r}, {b_only!r}"
        )
    if a_only < 0 or b_only < 0:
        _fail("BAD_RANGE", f"negative McNemar counts: {a_only}, {b_only}")
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    num = 2 * sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, float(Fraction(num, 1 << n)))


def _bytes_per_row(fmt: str, head_dim: int) -> int:
    if fmt == "fp16":
        return head_dim * 2
    if fmt == "neg_zero":
        return 0
    if fmt.startswith("i1_"):
        return head_dim // 8 + 2
    if fmt.startswith("i2_"):
        return head_dim // 4 + 2
    _fail("BAD_FORMAT", f"unknown format {fmt!r}")


def _method_bytes_per_kv(
    method_meta: Mapping[str, _MethodSpec], method_name: str, head_dim: int
) -> int:
    spec = method_meta[method_name]
    return _bytes_per_row(spec.k_fmt, head_dim) + _bytes_per_row(spec.v_fmt, head_dim)


def effective_bytes_per_kv(
    bpkv: int, sink: int, recent: int, seq_len: int, head_dim: int
) -> float:
    """Effective amortized bytes/KV token including FP16 sink/recent tokens."""
    for name, val in (
        ("bpkv", bpkv),
        ("sink", sink),
        ("recent", recent),
        ("seq_len", seq_len),
        ("head_dim", head_dim),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            _fail("BAD_TYPE", f"{name} must be int (not bool), got {val!r}")
    if bpkv < 0 or sink < 0 or recent < 0 or seq_len <= 0 or head_dim <= 0:
        _fail("BAD_RANGE", "invalid effective_bytes_per_kv arguments")
    fp16_bpkv = float(head_dim * 4)
    if bpkv == 0:
        return 0.0
    if bpkv == int(fp16_bpkv) or (sink == 0 and recent == 0):
        return float(bpkv)
    fp16_toks = min(seq_len, sink + recent)
    q_toks = max(0, seq_len - fp16_toks)
    return (fp16_toks * fp16_bpkv + q_toks * float(bpkv)) / float(seq_len)


def _contrast_pairs_for(
    candidates: tuple[tuple[str, str, str], ...], arms: Sequence[str]
) -> dict[str, tuple[str, str]]:
    arm_set = set(arms)
    return {
        cname: (a, b) for cname, a, b in candidates if a in arm_set and b in arm_set
    }


def _cmp_op(lhs: float, rhs: float) -> str:
    if lhs < rhs:
        return "<"
    if lhs > rhs:
        return ">"
    return "=="


def _format_sm_tag(software: Mapping[str, Any]) -> str:
    """Format CUDA compute capability dynamically as ``sm_<major><minor>``."""
    cc = software.get("compute_capability")
    if (
        isinstance(cc, Sequence)
        and not isinstance(cc, (str, bytes))
        and len(cc) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in cc)
    ):
        return f"sm_{cc[0]}{cc[1]}"
    return "sm_??"


def _ascii_safe(text: str) -> str:
    """Escape any non-ASCII characters so rendered reports and caveats stay pure ASCII."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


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


def _reject_surrogates(obj: Any) -> None:
    """Reject unpaired UTF-16 surrogates in any parsed JSON key or string value."""
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str) and _SURROGATE_RE.search(k) is not None:
                    _fail("BAD_STRING", "unpaired UTF-16 surrogate in JSON key")
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, str) and _SURROGATE_RE.search(cur) is not None:
            _fail("BAD_STRING", "unpaired UTF-16 surrogate in JSON string")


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
    _reject_surrogates(doc)
    return doc


def load_receipt(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], str, int, tuple[int, int]]:
    """Read and strictly parse a JSON file; return (doc, file_sha256, nbytes, (dev, ino))."""
    raw, identity = _read_regular_file(path)
    return parse_receipt(raw), hashlib.sha256(raw).hexdigest(), len(raw), identity


def _hash_archived_file(root: Path, rel: Path) -> tuple[str, Path, tuple[int, int]]:
    """Read and SHA-256 hash a required archived Bundle 18 file under ``root``."""
    fpath = root / rel
    try:
        os.lstat(fpath)
    except FileNotFoundError:
        _fail(
            "MANIFEST_MISMATCH",
            f"missing required archived Bundle 18 file: {rel.as_posix()}",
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
            f"SHA256SUMS.txt missing expected Bundle 18 entries: {', '.join(missing)}",
        )
    return True, sums_path, sums_id


def _verify_archived_bundle18_root(
    root: Path,
    *,
    e48_fsha: str,
    e49_fsha: str,
    e49b_fsha: str,
    manifest_fsha: str,
) -> tuple[bool, Path, Path, Path, list[Path], list[tuple[int, int]]]:
    """Verify root ``SHA256SUMS.txt`` covers all 7 archived Bundle 18 files."""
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
            BUNDLED_E48_RECEIPT_REL.as_posix(): e48_fsha,
            BUNDLED_E49_RECEIPT_REL.as_posix(): e49_fsha,
            BUNDLED_E49B_RECEIPT_REL.as_posix(): e49b_fsha,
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


def _scan_doc(obj: Any, where: str = "$") -> None:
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
        _fail("BAD_DIGEST", f"{where}.{key}: not 64 lowercase hex")
    return val


def _req_utc(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(obj, key, where)
    if _UTC_RE.fullmatch(val) is None:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: invalid UTC timestamp {val!r}")
    try:
        datetime.strptime(val, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: impossible calendar UTC {val!r}")
    return val


def _check_pin(label: str, actual: str, expected: str | None) -> None:
    if expected is None:
        return
    if not isinstance(expected, str) or _SHA_RE.fullmatch(expected) is None:
        _fail("BAD_PIN", f"{label}: pin must be 64 lowercase ASCII hex")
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


def _check_mcnemar_prob_match(
    label: str,
    actual: float,
    expected: float,
    *,
    holds: list[str] | None = None,
    hold_code: str | None = None,
) -> None:
    """Enforce exact zero-iff-zero and 1e-4 relative precision on McNemar p-values."""
    _check_close(label, actual, expected, abs_tol=1e-5, rel_tol=1e-3)
    if (expected == 0.0) != (actual == 0.0) or not math.isclose(
        actual, expected, rel_tol=1e-4, abs_tol=0.0
    ):
        if holds is not None and hold_code is not None:
            holds.append(hold_code)
        else:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{label}: actual={actual!r} expected={expected!r} (rel_tol=1e-4, zero-exact)",
            )


def _exact_mcnemar_from_bucket(bucket: Mapping[str, Any]) -> float:
    return mcnemar_exact_two_sided(
        int(bucket["a_only_wins"]), int(bucket["b_only_wins"])
    )


def _exact_rate(entry: Mapping[str, Any]) -> float:
    return int(entry["exact_matches"]) / float(int(entry["total"]))


def _has_bounded_token(text: str, token: str) -> bool:
    """Match ``token`` only when neither side is glued to word/num/sign/unit/sep chars."""
    pat = f"(?<!{_TOK_PRE_BAD})" + re.escape(token) + f"(?!{_TOK_POST_BAD})"
    starts_digit = bool(token) and token[0].isdigit()
    ends_digit = bool(token) and token[-1].isdigit()
    for m_obj in re.finditer(pat, text):
        if (
            starts_digit
            and _TOK_GROUPED_PRE_RE.search(text[: m_obj.start()]) is not None
        ):
            continue
        if ends_digit:
            tail = text[m_obj.end() :]
            if _TOK_GROUPED_POST_RE.search(tail) is not None:
                continue
            if _TOK_UNIT_POST_RE.search(tail) is not None:
                continue
        return True
    return False


def _is_exact_ascii_uint(raw: str, expected: int) -> bool:
    return raw.isascii() and raw.isdigit() and int(raw) == expected


def _skip_ws_back(text: str, pos: int, floor: int) -> int:
    while pos > floor and text[pos - 1].isspace():
        pos -= 1
    return pos


def _iter_phrase_anchors(text: str, phrase: str) -> list[tuple[int, int, int]]:
    """Return disjoint ``(tok_end, phrase_end, floor)`` tuples in strict O(n) time."""
    out: list[tuple[int, int, int]] = []
    n = len(text)
    plen = len(phrase)
    floor = 0
    pos = 0
    while pos < n:
        idx = text.find(phrase, pos)
        if idx < 0:
            break
        end = idx + plen
        tok_end = _skip_ws_back(text, idx, floor)
        if tok_end < idx:
            out.append((tok_end, end, floor))
            floor = end
        pos = end
    return out


def _extract_num_token_before(
    text: str, end: int, floor: int = 0
) -> tuple[str, int, bool] | None:
    """Walk backwards from ``end`` to extract one numeric/grouped token in O(end-floor)."""
    if end <= floor or not text[end - 1].isdigit():
        return None
    i = end
    while i > floor and text[i - 1].isdigit():
        i -= 1
    while i > floor:
        j = i
        had_ws = False
        had_inline_only = True
        while j > floor and text[j - 1].isspace():
            if text[j - 1] not in _MANIFEST_INLINE_WS_SET:
                had_inline_only = False
            j -= 1
            had_ws = True
        had_sep = False
        while j > floor and (
            text[j - 1] in _MANIFEST_GROUP_SEP_SET
            or (text[j - 1] == "." and not had_ws)
        ):
            j -= 1
            had_sep = True
            had_ws = False
        if had_sep:
            while j > floor and text[j - 1] in _MANIFEST_INLINE_WS_SET:
                j -= 1
        if (
            j < i
            and j > floor
            and text[j - 1].isdigit()
            and (had_sep or had_inline_only)
        ):
            i = j
            while i > floor and text[i - 1].isdigit():
                i -= 1
        else:
            break
    has_sign = False
    while i > floor and text[i - 1] in _MANIFEST_SIGN_CHARS_SET:
        i -= 1
        has_sign = True
    digit_before_sign = has_sign and i > 0 and text[i - 1].isdigit()
    return text[i:end], i, digit_before_sign


def _extract_pair_before(
    text: str, end: int, floor: int = 0
) -> tuple[str, str, int] | None:
    """Extract ``num1 / num2`` ending at ``end`` in strict linear time."""
    rhs = _extract_num_token_before(text, end, floor=floor)
    if rhs is None:
        return None
    num2, start2, _ = rhs
    slash_end = _skip_ws_back(text, start2, floor)
    if slash_end <= floor or text[slash_end - 1] != "/":
        return None
    end1 = _skip_ws_back(text, slash_end - 1, floor)
    lhs = _extract_num_token_before(text, end1, floor=floor)
    if lhs is None:
        return None
    num1, start1, _ = lhs
    return num1, num2, start1


def _extract_pct_pair_before(
    text: str, end: int, floor: int = 0
) -> tuple[str, str, str, str, bool, int] | None:
    """Extract ``num1/num2=pct<unit>`` ending at ``end`` in strict linear time."""
    if end <= floor or text[end - 1] not in _MANIFEST_UNIT_CHARS_SET:
        return None
    unit = text[end - 1]
    pct_end = _skip_ws_back(text, end - 1, floor)
    had_unit_ws = pct_end < end - 1
    p = pct_end
    while p > floor and (text[p - 1].isdigit() or text[p - 1] == "."):
        p -= 1
    if p == pct_end or p <= floor or text[p - 1] != "=":
        return None
    pair = _extract_pair_before(text, p - 1, floor=floor)
    if pair is None:
        return None
    num1, num2, start1 = pair
    return num1, num2, text[p:pct_end], unit, had_unit_ws, start1


def _is_nonbool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real_zero(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    if isinstance(val, int):
        return val == 0
    return math.isfinite(val) and val == 0.0


def _to_finite_float_or_none(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _interval_6g(v: float) -> tuple[float, float]:
    """Exact pre-rounding interval for %.6g decimal serialization (asymmetric at 10^k)."""
    av = abs(v)
    if av == 0.0:
        return (0.0, 0.0)
    if av >= 1e-295:
        exp = math.floor(math.log10(av))
        p10 = 10.0**exp
        out_h = 0.5 * (10.0 ** (exp - 5)) + 1e-12 * av
        in_h = (
            0.5 * (10.0 ** (exp - 6)) + 1e-12 * av
            if abs(av - p10) <= 1e-12 * av
            else out_h
        )
        fmax = sys.float_info.max
        if v > 0.0:
            return (max(0.0, v - in_h), min(fmax, v + out_h))
        return (max(-fmax, v - out_h), min(0.0, v + in_h))
    d_av = Decimal(str(av))
    d_exp = d_av.adjusted()
    d_p10 = Decimal(1).scaleb(d_exp)
    d_out = Decimal("0.5").scaleb(d_exp - 5)
    d_in = Decimal("0.5").scaleb(d_exp - 6) if d_av == d_p10 else d_out
    lo_f = float(max(Decimal(0), d_av - d_in))
    hi_f = float(d_av + d_out)
    lo_f = math.nextafter(lo_f, 0.0) if lo_f > 0.0 else 0.0
    hi_f = math.nextafter(hi_f, math.inf)
    if v > 0.0:
        return (lo_f, hi_f)
    return (-hi_f, -lo_f)


def _input_value_interval(v: float) -> tuple[float, float]:
    """Return exact %.6g pre-rounding interval if 6-sig-fig serialized, else float-ULP."""
    if v == 0.0:
        return (0.0, 0.0)
    if v == float(f"{v:.6g}"):
        return _interval_6g(v)
    u = 4.0 * math.ulp(v)
    return (v - u, v + u)


def _fraction_to_float_down(val: Fraction) -> float:
    """Largest IEEE-754 float <= ``val``."""
    f = float(val)
    if Fraction(f) > val:
        f = math.nextafter(f, -math.inf)
    return f


def _fraction_to_float_up(val: Fraction) -> float:
    """Smallest IEEE-754 float >= ``val``."""
    f = float(val)
    if Fraction(f) < val:
        f = math.nextafter(f, math.inf)
    return f


def _quantile_segments(
    n: int, out: Mapping[str, float]
) -> list[tuple[int, float, float]]:
    """Build disjoint order-statistic segments (count, L, U) with linear-interp coupling."""
    mn_lo, mn_hi = _interval_6g(out["min"])
    mx_lo, mx_hi = _interval_6g(out["max"])
    up_con: list[tuple[int, Fraction]] = [(1, Fraction(mn_hi)), (n, Fraction(mx_hi))]
    lo_con: list[tuple[int, Fraction]] = [
        (0, Fraction(mn_lo)),
        (n - 1, Fraction(mx_lo)),
    ]
    interp_cons: list[tuple[int, int, Fraction, Fraction]] = []
    cut_pts: set[int] = {0, 1, n - 1, n}
    for qk, permille in _QUANTILE_PERMILLE_MAP:
        ql, qh = _interval_6g(out[qk])
        ql_f, qh_f = Fraction(ql), Fraction(qh)
        j, rem = divmod((n - 1) * permille, 1000)
        k = j + (1 if rem else 0)
        up_con.append((j + 1, qh_f))
        lo_con.append((k, ql_f))
        cut_pts.update((j, j + 1))
        if rem > 0 and j + 1 < n:
            cut_pts.add(j + 2)
            interp_cons.append((j, rem, ql_f, qh_f))
    pts = sorted(p for p in cut_pts if 0 <= p <= n)
    cnts: list[int] = []
    seg_lo: list[Fraction] = []
    seg_hi: list[Fraction] = []
    seg_of: dict[int, int] = {}
    for p0, p1 in itertools.pairwise(pts):
        cnt = p1 - p0
        if cnt <= 0:
            continue
        idx = len(cnts)
        cnts.append(cnt)
        seg_lo.append(max(lv for start, lv in lo_con if start <= p0))
        seg_hi.append(min(uv for end, uv in up_con if end >= p1))
        if cnt == 1:
            seg_of[p0] = idx
    n_segs = len(cnts)
    if any(seg_lo[i] > seg_hi[i] for i in range(n_segs)):
        return [(cnts[0], 1.0, -1.0)]
    for _ in range(16):
        changed = False
        for j, rem, ql_f, qh_f in interp_cons:
            sj = seg_of[j]
            sj1 = seg_of[j + 1]
            ub = (1000 * qh_f - (1000 - rem) * seg_lo[sj]) / rem
            if ub < seg_hi[sj1]:
                seg_hi[sj1] = ub
                changed = True
            lb = (1000 * ql_f - rem * seg_hi[sj1]) / (1000 - rem)
            if lb > seg_lo[sj]:
                seg_lo[sj] = lb
                changed = True
        for i in range(1, n_segs):
            if seg_lo[i] < seg_lo[i - 1]:
                seg_lo[i] = seg_lo[i - 1]
                changed = True
        for i in range(n_segs - 2, -1, -1):
            if seg_hi[i] > seg_hi[i + 1]:
                seg_hi[i] = seg_hi[i + 1]
                changed = True
        if any(seg_lo[i] > seg_hi[i] for i in range(n_segs)):
            return [(cnts[0], 1.0, -1.0)]
        if not changed:
            break
    return [
        (cnts[i], _fraction_to_float_down(seg_lo[i]), _fraction_to_float_up(seg_hi[i]))
        for i in range(n_segs)
    ]


def _small_n_polytope_feasible(n_val: int, out: Mapping[str, float]) -> bool:
    """Exact joint linear-quantile + moment polytope feasibility for n in {2, 3}."""
    al, ah = _interval_6g(out["min"])
    bl, bh = _interval_6g(out["max"])
    ml, mh = _interval_6g(out["mean"])
    sl_raw, sh = _interval_6g(out["std"])
    sl = max(0.0, sl_raw)
    q_ivs = {qk: _interval_6g(out[qk]) for qk, _ in _QUANTILE_ALPHA_MAP}
    scale = max(
        abs(al),
        abs(ah),
        abs(bl),
        abs(bh),
        abs(ml),
        abs(mh),
        sl,
        sh,
        *(max(abs(ql), abs(qh)) for ql, qh in q_ivs.values()),
    )
    if scale == 0.0:
        return True
    al, ah = al / scale, ah / scale
    bl, bh = bl / scale, bh / scale
    ml, mh = ml / scale, mh / scale
    sl, sh = sl / scale, sh / scale
    q_ivs = {qk: (ql / scale, qh / scale) for qk, (ql, qh) in q_ivs.items()}
    eps = 1e-14

    if n_val == 2:
        cons2: list[tuple[float, float, float]] = [
            (-1.0, 0.0, -al),
            (1.0, 0.0, ah),
            (0.0, -1.0, -bl),
            (0.0, 1.0, bh),
            (1.0, -1.0, 0.0),
            (-0.5, -0.5, -ml),
            (0.5, 0.5, mh),
        ]
        for qk, alpha in _QUANTILE_ALPHA_MAP:
            ql, qh = q_ivs[qk]
            w0, w1 = 1.0 - alpha, alpha
            cons2.append((-w0, -w1, -ql))
            cons2.append((w0, w1, qh))

        def _ok2(x: float, y: float) -> bool:
            return all(a0 * x + a1 * y <= rhs + eps for a0, a1, rhs in cons2)

        pts2: list[tuple[float, float]] = []
        eq_lo = max(al, bl, ml, *(ql for ql, _ in q_ivs.values()))
        eq_hi = min(ah, bh, mh, *(qh for _, qh in q_ivs.values()))
        if eq_lo <= eq_hi + eps:
            eq_v = 0.5 * (eq_lo + eq_hi)
            if _ok2(eq_v, eq_v):
                pts2.append((eq_v, eq_v))
        for i in range(len(cons2)):
            a0, a1, r0 = cons2[i]
            for j in range(i + 1, len(cons2)):
                b0, b1, r1 = cons2[j]
                det = a0 * b1 - a1 * b0
                if abs(det) <= 1e-14:
                    continue
                x = (r0 * b1 - a1 * r1) / det
                y = (a0 * r1 - r0 * b0) / det
                if _ok2(x, y):
                    pts2.append((x, y))
        if not pts2:
            return False
        ds = [max(0.0, y - x) for x, y in pts2]
        d_min, d_max = min(ds), max(ds)
        sd_eps = 1e-14
        pop_ok = sh + sd_eps >= 0.5 * d_min and sl <= 0.5 * d_max + sd_eps
        samp_ok = (
            sh + sd_eps >= d_min / math.sqrt(2.0)
            and sl <= d_max / math.sqrt(2.0) + sd_eps
        )
        return pop_ok or samp_ok

    cl, ch = q_ivs["p50"]
    cons3: list[tuple[float, float, float, float]] = [
        (-1.0, 0.0, 0.0, -al),
        (1.0, 0.0, 0.0, ah),
        (0.0, -1.0, 0.0, -cl),
        (0.0, 1.0, 0.0, ch),
        (0.0, 0.0, -1.0, -bl),
        (0.0, 0.0, 1.0, bh),
        (1.0, -1.0, 0.0, 0.0),
        (0.0, 1.0, -1.0, 0.0),
        (-1.0, -1.0, -1.0, -3.0 * ml),
        (1.0, 1.0, 1.0, 3.0 * mh),
    ]
    for qk, alpha in _QUANTILE_ALPHA_MAP:
        if qk == "p50":
            continue
        ql, qh = q_ivs[qk]
        if alpha < 0.5:
            w = 2.0 * alpha
            cons3.append((-(1.0 - w), -w, 0.0, -ql))
            cons3.append((1.0 - w, w, 0.0, qh))
        else:
            w = 2.0 * alpha - 1.0
            cons3.append((0.0, -(1.0 - w), -w, -ql))
            cons3.append((0.0, 1.0 - w, w, qh))

    def _ok3(a: float, c: float, b: float) -> bool:
        return all(c0 * a + c1 * c + c2 * b <= rhs + eps for c0, c1, c2, rhs in cons3)

    def _s2(a: float, c: float, b: float) -> float:
        m = (a + c + b) / 3.0
        return (a - m) ** 2 + (c - m) ** 2 + (b - m) ** 2

    pts3: list[tuple[float, float, float]] = []
    eq_lo = max(al, cl, bl, ml, *(ql for ql, _ in q_ivs.values()))
    eq_hi = min(ah, ch, bh, mh, *(qh for _, qh in q_ivs.values()))
    if eq_lo <= eq_hi + eps:
        eq_v = 0.5 * (eq_lo + eq_hi)
        if _ok3(eq_v, eq_v, eq_v):
            pts3.append((eq_v, eq_v, eq_v))
    m_c = len(cons3)
    for i in range(m_c):
        a0, a1, a2, r0 = cons3[i]
        for j in range(i + 1, m_c):
            b0, b1, b2, r1 = cons3[j]
            dx = a1 * b2 - a2 * b1
            dy = a2 * b0 - a0 * b2
            dz = a0 * b1 - a1 * b0
            if dx * dx + dy * dy + dz * dz <= 1e-26:
                continue
            p0: tuple[float, float, float] | None = None
            for idx_a, idx_b, dval in (
                (0, 1, a0 * b1 - a1 * b0),
                (0, 2, a0 * b2 - a2 * b0),
                (1, 2, a1 * b2 - a2 * b1),
            ):
                if abs(dval) > 1e-13:
                    ca = (a0, a1, a2)
                    cb = (b0, b1, b2)
                    v_a = (r0 * cb[idx_b] - ca[idx_b] * r1) / dval
                    v_b = (ca[idx_a] * r1 - r0 * cb[idx_a]) / dval
                    coords = [0.0, 0.0, 0.0]
                    coords[idx_a] = v_a
                    coords[idx_b] = v_b
                    p0 = (coords[0], coords[1], coords[2])
                    break
            if p0 is None:
                continue
            t_lo = -1e18
            t_hi = 1e18
            ok_line = True
            for k in range(m_c):
                if k == i or k == j:
                    continue
                c0, c1, c2, rk = cons3[k]
                val0 = c0 * p0[0] + c1 * p0[1] + c2 * p0[2]
                slope = c0 * dx + c1 * dy + c2 * dz
                if abs(slope) <= 1e-14:
                    if val0 > rk + eps:
                        ok_line = False
                        break
                elif slope > 0.0:
                    t_hi = min(t_hi, (rk - val0) / slope)
                else:
                    t_lo = max(t_lo, (rk - val0) / slope)
            if not ok_line or t_lo > t_hi + eps:
                continue
            t_cands = [t_lo, t_hi]
            # Minimize convex quadratic S2(p0 + t*d) along feasible edge [t_lo, t_hi]
            p_m = (p0[0] + p0[1] + p0[2]) / 3.0
            d_m = (dx + dy + dz) / 3.0
            dp = (p0[0] - p_m, p0[1] - p_m, p0[2] - p_m)
            dd = (dx - d_m, dy - d_m, dz - d_m)
            denom = dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2]
            if denom > 1e-26:
                t_star = -(dp[0] * dd[0] + dp[1] * dd[1] + dp[2] * dd[2]) / denom
                if t_lo < t_star < t_hi:
                    t_cands.append(t_star)
            for tv in t_cands:
                pa, pc, pb = p0[0] + tv * dx, p0[1] + tv * dy, p0[2] + tv * dz
                if _ok3(pa, pc, pb):
                    pts3.append((pa, pc, pb))
    if not pts3:
        return False
    s2s = [_s2(a, c, b) for a, c, b in pts3]
    s2_min, s2_max = min(s2s), max(s2s)
    sd_eps = 1e-14
    pop_ok = (
        sh + sd_eps >= math.sqrt(s2_min / 3.0)
        and sl <= math.sqrt(s2_max / 3.0) + sd_eps
    )
    samp_ok = (
        sh + sd_eps >= math.sqrt(s2_min / 2.0)
        and sl <= math.sqrt(s2_max / 2.0) + sd_eps
    )
    return pop_ok or samp_ok


def _max_var_exact(n: int, a: float, b: float, m: float) -> float:
    """Exact maximum finite-sample (n-1)-normalized variance on [a, b] with mean m."""
    span = b - a
    if span <= 0.0 or n <= 1:
        return 0.0
    s_shift = max(0.0, min(float(n) * span, float(n) * (m - a)))
    k = math.floor(s_shift / span)
    if k >= n:
        return 0.0
    r = s_shift - float(k) * span
    sum_sq = float(k) * span * span + r * r
    return max(0.0, sum_sq - (s_shift * s_shift) / float(n)) / float(n - 1)


def _max_std_over_interval(
    n: int, a: float, b: float, mu_lo: float, mu_hi: float
) -> float:
    """Exact maximum sample SD over mean in [mu_lo, mu_hi] for data in [a, b]."""
    span = b - a
    if span <= 0.0 or mu_lo > mu_hi or n <= 1:
        return 0.0
    scale = max(abs(a), abs(b), abs(mu_lo), abs(mu_hi))
    if scale == 0.0:
        return 0.0
    na, nb = a / scale, b / scale
    nml, nmh = mu_lo / scale, mu_hi / scale
    nspan = nb - na
    if nspan <= 0.0:
        return 0.0
    cands: list[float] = [nml, nmh]
    mid = 0.5 * (na + nb)
    if nml < mid < nmh:
        cands.append(mid)
    k_lo = max(1, math.ceil(float(n) * (nml - na) / nspan))
    k_hi = min(n - 1, math.floor(float(n) * (nmh - na) / nspan))
    if k_lo <= k_hi:
        if k_hi - k_lo <= 16:
            for k in range(k_lo, k_hi + 1):
                cands.append(na + float(k) * nspan / float(n))
        else:
            cands.append(na + float(k_lo) * nspan / float(n))
            cands.append(na + float(k_hi) * nspan / float(n))
            k_mid = max(k_lo, min(k_hi, round(0.5 * n)))
            cands.append(na + float(k_mid) * nspan / float(n))
    return scale * math.sqrt(max(_max_var_exact(n, na, nb, m) for m in cands))


def _max_std_segments(
    n: int,
    segs: Sequence[tuple[int, float, float]],
    mu_lo: float,
    mu_hi: float,
) -> float:
    """Mean-coupled upper sample SD envelope via exact global Lagrangian dual minimum."""
    if n <= 1 or not segs or mu_lo > mu_hi:
        return 0.0
    origin = 0.5 * mu_lo + 0.5 * mu_hi
    scale = max(
        abs(mu_lo - origin),
        abs(mu_hi - origin),
        *(max(abs(low_b - origin), abs(up_b - origin)) for _, low_b, up_b in segs),
    )
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        origin = 0.0
        scale = max(
            abs(mu_lo),
            abs(mu_hi),
            *(max(abs(low_b), abs(up_b)) for _, low_b, up_b in segs),
        )
        if not math.isfinite(scale) or scale == 0.0:
            return sys.float_info.max
    n_ml = (mu_lo - origin) / scale
    n_mh = (mu_hi - origin) / scale
    n_segs = [
        (cnt, (low_b - origin) / scale, (up_b - origin) / scale)
        for cnt, low_b, up_b in segs
    ]
    nf = float(n)
    bpts = sorted({n_ml, n_mh, *(0.5 * (low_b + up_b) for _, low_b, up_b in n_segs)})

    def _dual_float(c_val: float) -> float:
        m_star = min(n_mh, max(n_ml, c_val))
        s_term = math.fsum(
            cnt * max((low_b - c_val) ** 2, (up_b - c_val) ** 2)
            for cnt, low_b, up_b in n_segs
        )
        return (s_term - nf * (m_star - c_val) ** 2) / float(n - 1)

    c_cands: list[float] = list(bpts)
    for b0, b1 in itertools.pairwise(bpts):
        if b1 <= n_ml or b0 >= n_mh or b0 == b1:
            continue
        sub_lo = max(b0, n_ml)
        sub_hi = min(b1, n_mh)
        mid = 0.5 * (b0 + b1)
        s_e = math.fsum(
            cnt * (up_b if 0.5 * (low_b + up_b) >= mid else low_b)
            for cnt, low_b, up_b in n_segs
        )
        c_star = min(sub_hi, max(sub_lo, s_e / nf))
        c_cands.append(c_star)

    c_best = min(c_cands, key=_dual_float)
    f_orig = Fraction(origin)
    f_scale = Fraction(scale)
    f_ml = (Fraction(mu_lo) - f_orig) / f_scale
    f_mh = (Fraction(mu_hi) - f_orig) / f_scale
    f_c = Fraction(c_best)
    f_m = min(f_mh, max(f_ml, f_c))
    f_sum = Fraction(0)
    for cnt, low_b, up_b in segs:
        fa = (Fraction(low_b) - f_orig) / f_scale
        fb = (Fraction(up_b) - f_orig) / f_scale
        da = fa - f_c
        db = fb - f_c
        f_sum += cnt * max(da * da, db * db)
    f_var = (f_sum - n * (f_m - f_c) * (f_m - f_c)) / (n - 1)
    if f_var <= 0:
        return 0.0
    vf = math.nextafter(float(f_var), math.inf)
    if not math.isfinite(vf):
        return sys.float_info.max
    sf = math.nextafter(math.sqrt(vf), math.inf)
    out = scale * sf
    if not math.isfinite(out):
        return sys.float_info.max
    return math.nextafter(out, math.inf)


def _min_std_over_interval(
    n: int,
    mn_hi: float,
    mx_lo: float,
    mu_lo: float,
    mu_hi: float,
    segs: Sequence[tuple[int, float, float]],
) -> float:
    """Lower population SD envelope via cone-clamped 2-extreme and KKT coupled water-filling."""
    scale = max(
        abs(mn_hi),
        abs(mx_lo),
        abs(mu_lo),
        abs(mu_hi),
        *(max(abs(low_b), abs(up_b)) for _, low_b, up_b in segs),
    )
    if scale == 0.0:
        return 0.0
    n_mn_hi = mn_hi / scale
    n_mx_lo = mx_lo / scale
    n_ml = mu_lo / scale
    n_mh = mu_hi / scale
    var_lb = 0.0
    if n_mn_hi < n_mx_lo:
        mid = 0.5 * (n_mn_hi + n_mx_lo)
        m_star = min(max(mid, n_ml), n_mh)
        a_eff = min(n_mn_hi, m_star)
        b_eff = max(n_mx_lo, m_star)
        x = m_star - a_eff
        y = b_eff - m_star
        x = max(x, y / float(n - 1))
        y = max(y, x / float(n - 1))
        var_two = (x * x + y * y + ((x - y) * (x - y)) / float(n - 2)) / float(n)
        var_lb = max(var_lb, var_two)

    n_segs = [(cnt, low_b / scale, up_b / scale) for cnt, low_b, up_b in segs]
    if n_segs:
        bpts = sorted({val for _, low_b, up_b in n_segs for val in (low_b, up_b)})

        def _sum_clip(lam: float) -> float:
            return sum(cnt * min(max(lam, low_b), up_b) for cnt, low_b, up_b in n_segs)

        s_vals = [_sum_clip(b) for b in bpts]
        nf = float(n)
        s_min, s_max = s_vals[0], s_vals[-1]

        def _var_at_mean(m: float) -> float:
            target = min(max(nf * m, s_min), s_max)
            lam = bpts[-1]
            if target <= s_min:
                lam = bpts[0]
            elif target < s_max:
                for idx in range(len(bpts) - 1):
                    s0, s1 = s_vals[idx], s_vals[idx + 1]
                    if s0 <= target <= s1:
                        lam = (
                            bpts[idx]
                            if s1 == s0
                            else bpts[idx]
                            + (bpts[idx + 1] - bpts[idx]) * (target - s0) / (s1 - s0)
                        )
                        break
            return (
                sum(
                    cnt * (min(max(lam, low_b), up_b) - m) ** 2
                    for cnt, low_b, up_b in n_segs
                )
                / nf
            )

        m_cands: list[float] = []
        if n_ml * nf <= s_max and n_mh * nf >= s_min:
            eff_ml = max(n_ml, s_min / nf)
            eff_mh = min(n_mh, s_max / nf)
            m_cands.extend((eff_ml, eff_mh))
            # Unconstrained variance minimizer where S(lam) == n * lam (envelope theorem)
            g_vals = [s_v - nf * b for s_v, b in zip(s_vals, bpts, strict=True)]
            for idx in range(len(bpts) - 1):
                g0, g1 = g_vals[idx], g_vals[idx + 1]
                if g0 >= 0.0 >= g1:
                    lam_star = (
                        bpts[idx]
                        if g0 == g1
                        else bpts[idx] + (bpts[idx + 1] - bpts[idx]) * g0 / (g0 - g1)
                    )
                    if eff_ml <= lam_star <= eff_mh:
                        m_cands.append(lam_star)
                    break
        if m_cands:
            var_wf = min(_var_at_mean(m) for m in m_cands)
            var_lb = max(var_lb, var_wf)
    return scale * math.sqrt(max(0.0, var_lb))


def _verify_report_seal(report: Mapping[str, Any], *, require_present: bool) -> None:
    """Authenticate report_sha256, policy flags, verdict/holds, and dynamic caveats."""
    if not isinstance(report, Mapping):
        _fail("NOT_OBJECT", "report must be a mapping")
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
    if not require_present:
        return

    sv = report.get("schema_version")
    if sv not in (REPORT_SCHEMA, SINGLE_REPORT_SCHEMA):
        _fail("REPORT_SEAL_MISMATCH", f"report.schema_version invalid: {sv!r}")
    if report.get("mode") != MODE:
        _fail("REPORT_SEAL_MISMATCH", f"report.mode invalid: {report.get('mode')!r}")
    if (
        report.get("live_gpu_activation") is not False
        or not _is_finite_real_zero(report.get("fleet_watt_credit_w"))
        or not _is_finite_real_zero(report.get("speculative_watt_credit_w"))
    ):
        _fail("REPORT_SEAL_MISMATCH", "report policy flags invalid")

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
    caveats_raw = report.get("caveats")
    if (
        not isinstance(caveats_raw, list)
        or not caveats_raw
        or any(not isinstance(c, str) for c in caveats_raw)
    ):
        _fail("REPORT_SEAL_MISMATCH", "report.caveats missing or invalid")

    if sv == REPORT_SCHEMA:
        if report.get("bundle_id") != EXPECTED_BUNDLE_ID:
            _fail(
                "REPORT_SEAL_MISMATCH",
                f"report.bundle_id invalid: {report.get('bundle_id')!r}",
            )
        if not isinstance(report.get("manifest_verified"), bool) or not isinstance(
            report.get("root_sha256sums_verified"), bool
        ):
            _fail("REPORT_SEAL_MISMATCH", "report verification flags must be booleans")
        for rkey, exp_eid in (
            ("e48", E48_EXPERIMENT_ID),
            ("e49", E49_EXPERIMENT_ID),
            ("e49b", E49B_EXPERIMENT_ID),
        ):
            rsub = report.get(rkey)
            if not isinstance(rsub, Mapping) or rsub.get("experiment") != exp_eid:
                _fail("REPORT_SEAL_MISMATCH", f"report.{rkey} missing or invalid")
            if not isinstance(rsub.get("status"), str) or (
                exp_verdict == "PASS" and rsub.get("status") != "OK"
            ):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.status missing or invalid: {rsub.get('status')!r}",
                )
            ts_sub = rsub.get("timestamp_utc")
            if not isinstance(ts_sub, str) or _UTC_RE.fullmatch(ts_sub) is None:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.timestamp_utc missing or invalid",
                )
            rsha_sub = rsub.get("receipt_sha256")
            if not isinstance(rsha_sub, str) or _SHA_RE.fullmatch(rsha_sub) is None:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.receipt_sha256 missing or invalid",
                )
            ssha_sub = rsub.get("script_sha256")
            if not isinstance(ssha_sub, str) or _SHA_RE.fullmatch(ssha_sub) is None:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.script_sha256 missing or invalid",
                )
            if "receipt_file_sha256" not in rsub:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.receipt_file_sha256 missing",
                )
            fsha_sub = rsub["receipt_file_sha256"]
            if fsha_sub is not None and (
                not isinstance(fsha_sub, str) or _SHA_RE.fullmatch(fsha_sub) is None
            ):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.receipt_file_sha256 invalid",
                )
            if _to_finite_float_or_none(rsub.get("total_wall_s")) is None:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.total_wall_s missing or invalid",
                )
            if not isinstance(rsub.get("dataset"), Mapping) or not isinstance(
                rsub.get("models"), Mapping
            ):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.dataset/models missing or invalid",
                )
            sw_sub = rsub.get("software")
            if (
                not isinstance(sw_sub, Mapping)
                or not isinstance(sw_sub.get("python_version"), str)
                or not isinstance(sw_sub.get("torch_version"), str)
                or not isinstance(sw_sub.get("cuda_version_torch"), str)
                or not isinstance(sw_sub.get("transformers_version"), str)
            ):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.{rkey}.software missing or invalid",
                )
            for hkey in ("hardware_start", "hardware_end"):
                hsub = rsub.get(hkey)
                if (
                    not isinstance(hsub, Mapping)
                    or not isinstance(hsub.get("gpu_name"), str)
                    or not isinstance(hsub.get("driver_version"), str)
                    or _to_finite_float_or_none(hsub.get("enforced_power_cap_w"))
                    is None
                    or _to_finite_float_or_none(hsub.get("vram_total_mib")) is None
                ):
                    _fail(
                        "REPORT_SEAL_MISMATCH",
                        f"report.{rkey}.{hkey} missing or invalid",
                    )
        m48 = report.get("e48_metrics")
        if not isinstance(m48, Mapping):
            _fail("REPORT_SEAL_MISMATCH", "report.e48_metrics missing or invalid")
        for m48_skey in ("h1_verdict", "h3_verdict"):
            if not isinstance(m48.get(m48_skey), str):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.e48_metrics.{m48_skey} missing or invalid",
                )
        for m48_fkey in (
            "m1_pred_ortho_std",
            "m1_obs_uip_raw_logit_std",
            "m1_ortho_match_pct",
            "m1_eb50_norm_std_collapse_x",
            "m1_eb50_norm_max",
            "m1_l2_ppl",
            "m1_uip_raw_ppl",
            "m1_uip_det_ppl",
            "m1_uip_eb50_ppl",
            "m1_alpha75_ppl",
            "m1_alpha50_ppl",
            "m1_k2v2_raw_ppl",
            "m1_k2v2_det_ppl",
            "m2_pred_ortho_std",
            "m2_obs_uip_raw_logit_std",
            "m2_ortho_match_pct",
            "m2_eb50_norm_std_collapse_x",
            "m2_eb50_norm_max",
            "m2_l2_ppl",
            "m2_uip_raw_ppl",
            "m2_uip_det_ppl",
            "m2_uip_eb50_ppl",
            "m2_alpha75_ppl",
            "m2_alpha50_ppl",
            "m2_alpha75_niah_gain_x",
            "m2_alpha75_vs_raw_mcnemar_p",
            "m3_pred_ortho_std",
            "m3_obs_uip_raw_logit_std",
            "m3_ortho_match_pct",
            "m3_eb50_norm_std_collapse_x",
            "m3_eb50_norm_max",
            "m3_l2_ppl",
            "m3_uip_raw_ppl",
            "m3_uip_det_ppl",
            "m3_uip_eb50_ppl",
            "m3_alpha75_ppl",
        ):
            if _to_finite_float_or_none(m48.get(m48_fkey)) is None:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.e48_metrics.{m48_fkey} missing or invalid",
                )
        m49_max_count = 10**9
        for m48_ikey in (
            "m1_uip_raw_niah",
            "m1_uip_det_niah",
            "m1_eb50_niah",
            "m2_uip_raw_niah",
            "m2_uip_det_niah",
            "m2_eb50_niah",
            "m2_alpha75_niah",
            "m2_alpha50_niah",
            "m3_s2_total",
            "m3_uip_raw_niah",
            "m3_uip_det_niah",
            "m3_eb50_niah",
        ):
            iv = m48.get(m48_ikey)
            if (
                not isinstance(iv, int)
                or isinstance(iv, bool)
                or not (0 <= iv <= m49_max_count)
            ):
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.e48_metrics.{m48_ikey} missing or invalid",
                )
        if not isinstance(m48.get("suite0_attn_kl_div_all_null"), bool):
            _fail(
                "REPORT_SEAL_MISMATCH",
                "report.e48_metrics.suite0_attn_kl_div_all_null missing or invalid",
            )
        m49 = report.get("e49_metrics")
        if not isinstance(m49, Mapping):
            _fail("REPORT_SEAL_MISMATCH", "report.e49_metrics missing or invalid")
        try:
            ci_excl = m49["cn_eb50_ci_excl_zero_count"]
            main_hb = m49["main_eb50_g95_hold_or_beat_count"]
            p_dist = m49["e49_distinct_prompt_hashes"]
            p_inst = m49["e49_prompt_instances_total"]
            m1_tot = m49["m1_s2_total"]
            m1_eb = m49["m1_eb50_g95_niah"]
            m1_eb90 = m49["m1_eb50_g90_niah"]
            m1_raw = m49["m1_uip_raw_niah"]
            m2_tot = m49["m2_s2_total"]
            m2_eb = m49["m2_eb50_g95_niah"]
            m2_raw = m49["m2_uip_raw_niah"]
            m3_tot = m49["m3_main_s2_total"]
            m3_eb = m49["m3_main_eb50_g95_niah"]
            m3_raw = m49["m3_main_uip_raw_niah"]
            supp_tot = m49["m3_supp_s2_total"]
            supp_eb = m49["m3_supp_eb50_g95_niah"]
            supp_cn = m49["m3_supp_cn_g95_niah"]
            supp_eb90 = m49["m3_supp_eb50_g90_niah"]
            supp_raw = m49["m3_supp_uip_raw_niah"]
            disc_tot = m49["cn_eb50_discordant_total"]
            trials_tot = m49["cn_eb50_trials_total"]
            kl_nulls = m49["attn_kl_null_count"]
            kl_lower = m49["s0_kl_lower_models_count"]
            supp_dpp_raw = m49["m3_supp_eb95_delta_pp"]
            max_dnll_raw = m49["cn_eb50_max_abs_dnll"]
            m1_p_raw = m49["m1_eb50_g90_vs_raw_p"]
            m2_p_raw = m49["m2_eb50_g95_vs_raw_p"]
            supp_p_raw = m49["m3_supp_eb50_g95_vs_raw_p"]
            m1_sig_raw = m49["m1_sigma_perp"]
            m2_sig_raw = m49["m2_sigma_perp"]
            m3_sig_raw = m49["m3_sigma_perp"]
            m1_fk_raw = m49["m1_gamma_pred_fisher_kl"]
            m2_fk_raw = m49["m2_gamma_pred_fisher_kl"]
            m3_fk_raw = m49["m3_gamma_pred_fisher_kl"]
            supp_eb_ppl_raw = m49["m3_supp_eb50_g95_ppl"]
            supp_cn_ppl_raw = m49["m3_supp_cn_g95_ppl"]
            h1_pareto_all = m49["h1_g95_pareto_all"]
            h1_verdict = m49["h1_verdict"]
            h2_verdict = m49["h2_verdict"]
            h3_verdict = m49["h3_verdict"]
            h4_main_verdict = m49["h4_main_verdict"]
            h4_supp_verdict = m49["h4_supp_verdict"]
            h5_verdict = m49["h5_verdict"]
        except KeyError as exc:
            _fail("REPORT_SEAL_MISMATCH", f"report.e49_metrics missing key: {exc}")
        int_vals = (
            ci_excl,
            main_hb,
            p_dist,
            p_inst,
            m1_tot,
            m1_eb,
            m1_eb90,
            m1_raw,
            m2_tot,
            m2_eb,
            m2_raw,
            m3_tot,
            m3_eb,
            m3_raw,
            supp_tot,
            supp_eb,
            supp_cn,
            supp_eb90,
            supp_raw,
            disc_tot,
            trials_tot,
            kl_nulls,
            kl_lower,
        )
        if any(not _is_nonbool_int(v) for v in int_vals):
            _fail("REPORT_SEAL_MISMATCH", "report.e49_metrics integer field invalid")
        supp_dpp = _to_finite_float_or_none(supp_dpp_raw)
        max_dnll = _to_finite_float_or_none(max_dnll_raw)
        m1_p = _to_finite_float_or_none(m1_p_raw)
        m2_p = _to_finite_float_or_none(m2_p_raw)
        supp_p = _to_finite_float_or_none(supp_p_raw)
        m1_sig = _to_finite_float_or_none(m1_sig_raw)
        m2_sig = _to_finite_float_or_none(m2_sig_raw)
        m3_sig = _to_finite_float_or_none(m3_sig_raw)
        m1_fk = _to_finite_float_or_none(m1_fk_raw)
        m2_fk = _to_finite_float_or_none(m2_fk_raw)
        m3_fk = _to_finite_float_or_none(m3_fk_raw)
        supp_eb_ppl = _to_finite_float_or_none(supp_eb_ppl_raw)
        supp_cn_ppl = _to_finite_float_or_none(supp_cn_ppl_raw)
        if (
            supp_dpp is None
            or max_dnll is None
            or m1_p is None
            or m2_p is None
            or supp_p is None
            or m1_sig is None
            or m2_sig is None
            or m3_sig is None
            or m1_fk is None
            or m2_fk is None
            or m3_fk is None
            or supp_eb_ppl is None
            or supp_cn_ppl is None
            or not isinstance(h1_pareto_all, bool)
            or any(
                not isinstance(sv_i, str)
                for sv_i in (
                    h1_verdict,
                    h2_verdict,
                    h3_verdict,
                    h4_main_verdict,
                    h4_supp_verdict,
                    h5_verdict,
                )
            )
        ):
            _fail("REPORT_SEAL_MISMATCH", "report.e49_metrics numeric/bool invalid")
        if (
            not (0 <= ci_excl <= 8)
            or not (0 <= main_hb <= len(E49_MODEL_KEYS))
            or not (0 <= p_dist <= p_inst <= m49_max_count)
            or not (0 <= m1_tot <= m49_max_count)
            or not (0 <= m2_tot <= m49_max_count)
            or not (0 <= m3_tot <= m49_max_count)
            or not (0 <= supp_tot <= m49_max_count)
            or not (0 <= m1_eb <= m1_tot)
            or not (0 <= m1_eb90 <= m1_tot)
            or not (0 <= m1_raw <= m1_tot)
            or not (0 <= m2_eb <= m2_tot)
            or not (0 <= m2_raw <= m2_tot)
            or not (0 <= m3_eb <= m3_tot)
            or not (0 <= m3_raw <= m3_tot)
            or not (0 <= supp_eb <= supp_tot)
            or not (0 <= supp_cn <= supp_tot)
            or not (0 <= supp_eb90 <= supp_tot)
            or not (0 <= supp_raw <= supp_tot)
            or not (0 <= trials_tot <= m49_max_count)
            or not (0 <= disc_tot <= trials_tot)
            or not (0 <= kl_nulls <= m49_max_count)
            or not (0 <= kl_lower <= len(E49_MODEL_KEYS))
            or not (-100.0 <= supp_dpp <= 100.0)
            or max_dnll < 0.0
            or not (0.0 <= m1_p <= 1.0)
            or not (0.0 <= m2_p <= 1.0)
            or not (0.0 <= supp_p <= 1.0)
        ):
            _fail(
                "REPORT_SEAL_MISMATCH", "report.e49_metrics summary count out of range"
            )
        for m49_fkey in (
            "m1_a75_to_eb90_collapse_x",
            "m2_a75_to_eb90_collapse_x",
            "m3_a75_to_eb90_collapse_x",
            "m1_a75_to_cn90_collapse_x",
            "m2_a75_to_cn90_collapse_x",
            "m3_a75_to_cn90_collapse_x",
            "m1_ortho_match_pct",
            "m2_ortho_match_pct",
            "m3_ortho_match_pct",
            "m2_best_niah_gain_x",
            "m3_supp_uip_raw_ppl",
            "m1_uip_raw_ppl",
            "m1_alpha75_ppl",
            "m1_eb50_g90_ppl",
            "m1_cn_g90_ppl",
            "m1_eb50_g85_ppl",
            "m2_uip_raw_ppl",
            "m2_eb50_g95_ppl",
            "m2_eb50_g90_ppl",
            "m2_cn_g90_ppl",
            "m3_main_uip_raw_ppl",
            "m3_main_eb50_g95_ppl",
            "m1_best_ppl_gamma",
            "m2_best_ppl_gamma",
            "m3_best_ppl_gamma",
            "m1_best_niah_gamma",
            "m2_best_niah_gamma",
            "m3_best_niah_gamma",
        ):
            if _to_finite_float_or_none(m49.get(m49_fkey)) is None:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    f"report.e49_metrics.{m49_fkey} missing or invalid",
                )
        exp_hb = sum(
            1
            for a, b, tot in (
                (m1_eb, m1_raw, m1_tot),
                (m2_eb, m2_raw, m2_tot),
                (m3_eb, m3_raw, m3_tot),
            )
            if tot > 0 and a >= b
        )
        if main_hb != exp_hb:
            _fail(
                "REPORT_SEAL_MISMATCH",
                "report.e49_metrics main_eb50_g95_hold_or_beat_count inconsistent",
            )
        if supp_tot > 0:
            exp_dpp = 100.0 * (supp_eb - supp_raw) / float(supp_tot)
            if abs(supp_dpp - exp_dpp) > 1e-3:
                _fail(
                    "REPORT_SEAL_MISMATCH",
                    "report.e49_metrics m3_supp_eb95_delta_pp inconsistent",
                )
        elif supp_dpp != 0.0:
            _fail(
                "REPORT_SEAL_MISMATCH",
                "report.e49_metrics m3_supp_eb95_delta_pp must be 0 when skipped",
            )
        if exp_verdict == "PASS" and not (
            m1_tot > 0
            and m2_tot > 0
            and m3_tot > 0
            and p_inst > 0
            and m1_sig > m2_sig > m3_sig
            and m1_fk < m2_fk < m3_fk
            and h1_verdict == "PARTIAL_OTHER_GAMMA"
            and h1_pareto_all is True
            and h2_verdict == "PARTIAL_OR_FAIL"
            and kl_lower == len(E49_MODEL_KEYS)
            and h3_verdict == "PARTIAL"
            and m1_eb90 > m1_raw
            and m1_p < 0.05
            and m2_raw > 0
            and 2 * m2_eb >= 3 * m2_raw
            and m2_p < 0.05
            and h4_main_verdict == "PASS"
            and h4_supp_verdict == "PARTIAL_OR_FAIL"
            and supp_tot == 60
            and supp_eb == supp_cn
            and supp_eb > supp_eb90
            and supp_p >= 0.05
            and supp_eb_ppl < 10.3
            and supp_cn_ppl < 10.3
            and h5_verdict == "PASS"
            and kl_nulls == 0
            and trials_tot == 252
            and disc_tot == 0
            and max_dnll < 0.005
        ):
            _fail(
                "REPORT_SEAL_MISMATCH",
                "report.e49_metrics inconsistent with PASS verdict",
            )
        try:
            exp_caveats = _build_bundle_caveats(exp_verdict, report, holds_raw)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            _fail(
                "REPORT_SEAL_MISMATCH", f"report structure invalid for caveats: {exc}"
            )
        if list(caveats_raw) != exp_caveats:
            _fail(
                "REPORT_SEAL_MISMATCH",
                "report.caveats disagrees with validated report metrics/holds",
            )
    else:
        exp_id = report.get("experiment")
        prefix_map = {
            E48_EXPERIMENT_ID: "E48",
            E49_EXPERIMENT_ID: "E49",
            E49B_EXPERIMENT_ID: "E49B",
        }
        if not isinstance(exp_id, str) or exp_id not in prefix_map:
            _fail("REPORT_SEAL_MISMATCH", f"report.experiment invalid: {exp_id!r}")
        if not isinstance(report.get("status"), str):
            _fail("REPORT_SEAL_MISMATCH", "report.status missing or invalid")
        ts_single = report.get("timestamp_utc")
        if not isinstance(ts_single, str) or _UTC_RE.fullmatch(ts_single) is None:
            _fail("REPORT_SEAL_MISMATCH", "report.timestamp_utc missing or invalid")
        if _to_finite_float_or_none(report.get("total_wall_s")) is None:
            _fail("REPORT_SEAL_MISMATCH", "report.total_wall_s missing or invalid")
        rsha_single = report.get("receipt_sha256")
        if not isinstance(rsha_single, str) or _SHA_RE.fullmatch(rsha_single) is None:
            _fail("REPORT_SEAL_MISMATCH", "report.receipt_sha256 missing or invalid")
        ssha_single = report.get("script_sha256")
        if not isinstance(ssha_single, str) or _SHA_RE.fullmatch(ssha_single) is None:
            _fail("REPORT_SEAL_MISMATCH", "report.script_sha256 missing or invalid")
        if "receipt_file_sha256" not in report:
            _fail("REPORT_SEAL_MISMATCH", "report.receipt_file_sha256 missing")
        fsha_single = report["receipt_file_sha256"]
        if fsha_single is not None and (
            not isinstance(fsha_single, str) or _SHA_RE.fullmatch(fsha_single) is None
        ):
            _fail("REPORT_SEAL_MISMATCH", "report.receipt_file_sha256 invalid")
        for mkey_s in ("dataset", "models", "metrics"):
            if not isinstance(report.get(mkey_s), Mapping):
                _fail("REPORT_SEAL_MISMATCH", f"report.{mkey_s} missing or invalid")
        sw_single = report.get("software")
        if (
            not isinstance(sw_single, Mapping)
            or not isinstance(sw_single.get("python_version"), str)
            or not isinstance(sw_single.get("torch_version"), str)
            or not isinstance(sw_single.get("cuda_version_torch"), str)
            or not isinstance(sw_single.get("transformers_version"), str)
        ):
            _fail("REPORT_SEAL_MISMATCH", "report.software missing or invalid")
        for hkey in ("hardware_start", "hardware_end"):
            hsub = report.get(hkey)
            if (
                not isinstance(hsub, Mapping)
                or not isinstance(hsub.get("gpu_name"), str)
                or not isinstance(hsub.get("driver_version"), str)
                or _to_finite_float_or_none(hsub.get("enforced_power_cap_w")) is None
                or _to_finite_float_or_none(hsub.get("vram_total_mib")) is None
            ):
                _fail("REPORT_SEAL_MISMATCH", f"report.{hkey} missing or invalid")
        try:
            exp_caveats = _build_single_caveats(
                exp_verdict,
                exp_id,
                report["hardware_start"],
                report["hardware_end"],
                holds_raw,
                prefix_map[exp_id],
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            _fail(
                "REPORT_SEAL_MISMATCH", f"report structure invalid for caveats: {exc}"
            )
        if list(caveats_raw) != exp_caveats:
            _fail(
                "REPORT_SEAL_MISMATCH",
                "report.caveats disagrees with validated single-receipt metrics/holds",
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


def _check_rad_mask(val: Any, expected: tuple[str, ...], where: str) -> None:
    if (
        not isinstance(val, list)
        or len(val) != len(expected)
        or not all(
            isinstance(x, str) and _HEX_U32_RE.fullmatch(x) is not None for x in val
        )
    ):
        _fail("RADEMACHER_MASK_MISMATCH", f"{where}={val!r}")
    norm = tuple(f"0x{int(x, 16):08X}" for x in val)
    if norm != expected:
        _fail("RADEMACHER_MASK_MISMATCH", f"{where}={val!r}")


def _validate_quantile_block(
    blk: Mapping[str, Any],
    where: str,
    *,
    expected_n: int,
    allow_all_null: bool = False,
    null_error_code: str = "BAD_TYPE",
    lo: float = -1e6,
    hi: float = 1e6,
    holds: list[str] | None = None,
    moment_hold_code: str | None = None,
) -> tuple[dict[str, float] | None, bool]:
    """Validate ordered quantile summary block; return (stats_or_none, is_all_null)."""
    n_val = _req_int(blk, "n", where, lo=1)
    if n_val != expected_n:
        _fail("BAD_COUNT", f"{where}.n={n_val} != {expected_n}")

    raw_stats = [blk.get(k) for k in _QUANTILE_STAT_KEYS]
    if all(v is None for v in raw_stats):
        if not allow_all_null:
            _fail(null_error_code, f"{where}: null quantile statistic disallowed")
        return None, True
    if any(v is None for v in raw_stats):
        _fail(null_error_code, f"{where}: mixed null/non-null quantiles")

    out: dict[str, float] = {}
    for k in _QUANTILE_STAT_KEYS:
        min_bound = 0.0 if k == "std" else lo
        out[k] = _req_float(blk, k, where, lo=min_bound, hi=hi)

    ordered = [out[k] for k in _QUANTILE_ORDER_KEYS]
    for idx in range(len(ordered) - 1):
        if ordered[idx] > ordered[idx + 1]:
            _fail(
                "BAD_RANGE",
                f"{where}: quantiles out of order "
                f"{_QUANTILE_ORDER_KEYS[idx]}={ordered[idx]} > "
                f"{_QUANTILE_ORDER_KEYS[idx + 1]}={ordered[idx + 1]}",
            )
    if not (out["min"] - 1e-5 <= out["mean"] <= out["max"] + 1e-5):
        _fail(
            "BAD_RANGE",
            f"{where}: mean={out['mean']} outside [{out['min']}, {out['max']}]",
        )
    if holds is not None and moment_hold_code is not None:
        mn, mx, mu, sd = out["min"], out["max"], out["mean"], out["std"]
        if sd == 0.0:
            if not all(
                out[k] == mn
                for k in ("max", "mean", "p05", "p50", "p90", "p95", "p99", "p99_9")
            ):
                holds.append(moment_hold_code)
        elif n_val == 1:
            holds.append(moment_hold_code)
        elif n_val in (2, 3):
            if not _small_n_polytope_feasible(n_val, out):
                holds.append(moment_hold_code)
        else:
            mn_lo, mn_hi = _interval_6g(mn)
            mx_lo, mx_hi = _interval_6g(mx)
            mu_lo_raw, mu_hi_raw = _interval_6g(mu)
            sd_lo_raw, sd_hi = _interval_6g(sd)
            sd_lo = max(0.0, sd_lo_raw)
            mu_lo = max(mn_lo, mu_lo_raw)
            mu_hi = min(mx_hi, mu_hi_raw)
            segs = _quantile_segments(n_val, out)
            if mu_lo > mu_hi or any(low_b > up_b for _, low_b, up_b in segs):
                holds.append(moment_hold_code)
            else:
                mean_lb = sum(cnt * low_b for cnt, low_b, _ in segs) / float(n_val)
                mean_ub = sum(cnt * up_b for cnt, _, up_b in segs) / float(n_val)
                if mu_hi < mean_lb or mu_lo > mean_ub:
                    holds.append(moment_hold_code)
                else:
                    ub = min(
                        _max_std_over_interval(n_val, mn_lo, mx_hi, mu_lo, mu_hi),
                        _max_std_segments(n_val, segs, mu_lo, mu_hi),
                    )
                    lb = _min_std_over_interval(n_val, mn_hi, mx_lo, mu_lo, mu_hi, segs)
                    if sd_hi < lb or sd_lo > ub:
                        holds.append(moment_hold_code)
    return out, False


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
    cap_ok = _req_bool(hw, "power_cap_70w_ok", where)
    temp_c = _req_float(hw, "temp_c", where, lo=-20.0, hi=150.0)
    _req_float(hw, "sm_clock_mhz", where, lo=1.0, hi=5000.0)
    _req_float(hw, "mem_clock_mhz", where, lo=1.0, hi=20000.0)
    if gpu_name != GPU_NAME:
        holds.append(f"{prefix}_NOT_TESLA_T4")
    if not cap_ok or abs(enf_cap - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.append(f"{prefix}_POWER_LIMIT_NOT_70W")
    return {
        "gpu_name": gpu_name,
        "driver_version": driver,
        "vram_total_mib": vram_total,
        "enforced_power_cap_w": enf_cap,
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
        "dataset_file": ds_file,
        "dataset_sha": ds_sha,
        "num_nonempty_lines": lines,
        "num_chars": chars,
        "text_sha256": text_sha,
    }


def _validate_model_meta(
    meta: Mapping[str, Any],
    spec: _ModelRunSpec,
    where: str,
    holds: list[str],
    prefix: str,
    *,
    has_prefetch_fields: bool,
) -> dict[str, Any]:
    _req_exact_keys(
        meta,
        _E49_MODEL_META_FIELDS if has_prefetch_fields else _E48_MODEL_META_FIELDS,
        where,
    )
    model_id = _req_str(meta, "model_id", where)
    rev = _req_str(meta, "revision_sha", where)
    lic = _req_str(meta, "license", where)
    fb_errs = _req_list(meta, "candidate_fallback_errors", where)
    if any(not isinstance(x, str) for x in fb_errs):
        _fail("BAD_TYPE", f"{where}.candidate_fallback_errors: expected list[str]")
    if fb_errs:
        holds.append(f"{prefix}_MODEL_{spec.tag}_FALLBACK_USED")
    if has_prefetch_fields:
        prefetched = _req_bool(meta, "prefetched_on_disk", where)
        if prefetched:
            _req_float(meta, "prefetch_download_s", where, lo=0.0, hi=1e5)
        elif meta.get("prefetch_download_s") is not None:
            _fail(
                "BAD_TYPE",
                f"{where}.prefetch_download_s: expected null when prefetched_on_disk=false",
            )
    model_type = _req_str(meta, "model_type", where)
    dtype = _req_str(meta, "dtype", where)
    attn_impl = _req_str(meta, "attn_implementation", where)
    params = _req_int(meta, "num_parameters", where, lo=1)
    layers = _req_int(meta, "num_hidden_layers", where, lo=1)
    q_heads = _req_int(meta, "num_attention_heads", where, lo=1)
    kv_heads = _req_int(meta, "num_key_value_heads", where, lo=1)
    head_dim = _req_int(meta, "head_dim", where, lo=1)
    hidden = _req_int(meta, "hidden_size", where, lo=1)
    vocab = _req_int(meta, "vocab_size", where, lo=1)
    _req_float(meta, "load_s", where, lo=0.0, hi=1e5)

    if model_id != spec.model_id:
        holds.append(f"{prefix}_MODEL_{spec.tag}_MISMATCH")
    if rev != spec.revision_sha:
        holds.append(f"{prefix}_MODEL_{spec.tag}_REVISION_MISMATCH")
    if (
        lic != spec.license_id
        or model_type != spec.model_type
        or dtype != spec.dtype
        or attn_impl != spec.attn_implementation
        or params != spec.num_parameters
        or layers != spec.num_hidden_layers
        or q_heads != spec.num_attention_heads
        or kv_heads != spec.num_key_value_heads
        or head_dim != spec.head_dim
        or hidden != spec.hidden_size
        or vocab != spec.vocab_size
    ):
        holds.append(f"{prefix}_MODEL_{spec.tag}_CONFIG_MISMATCH")

    return {
        "model_id": model_id,
        "revision_sha": rev,
        "license": lic,
        "model_type": model_type,
        "num_parameters": params,
        "num_hidden_layers": layers,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
    }


def _validate_suite1_common(
    s1: Mapping[str, Any],
    spec: _ModelRunSpec,
    method_meta: Mapping[str, _MethodSpec],
    contrast_candidates: tuple[tuple[str, str, str], ...],
    where: str,
    holds: list[str],
    prefix: str,
    *,
    has_batch_size: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    exp_contrasts = _contrast_pairs_for(contrast_candidates, spec.s1_methods)
    _req_exact_keys(s1, _E49_S1_FIELDS if has_batch_size else _E48_S1_FIELDS, where)

    if _req_int(s1, "num_windows", where, lo=1) != SUITE1_NUM_WINDOWS:
        _fail("BAD_COUNT", f"{where}.num_windows != {SUITE1_NUM_WINDOWS}")
    prefill_len = _req_int(s1, "prefill_len", where, lo=1)
    eval_per_win = _req_int(s1, "eval_tokens_per_window", where, lo=1)
    total_eval = _req_int(s1, "total_eval_tokens", where, lo=1)
    if (
        prefill_len != SUITE1_PREFILL_LEN
        or eval_per_win != SUITE1_EVAL_TOKENS
        or total_eval != SUITE1_TOTAL_EVAL_TOKENS
    ):
        _fail("BAD_RANGE", f"{where}: window geometry mismatch")
    if not _req_bool(s1, "non_overlapping_verified", where):
        holds.append(f"{prefix}_{spec.tag}_S1_OVERLAP_UNVERIFIED")
    if has_batch_size:
        _req_int(s1, "s4r64_batch_size_used", where, lo=1, hi=64)
    stride = _req_int(s1, "window_stride_tokens", where, lo=1)
    win_len = prefill_len + eval_per_win
    if stride < win_len:
        holds.append(f"{prefix}_{spec.tag}_S1_WINDOWS_OVERLAP")
    starts = _req_list(s1, "window_starts", where)
    if len(starts) != SUITE1_NUM_WINDOWS or any(
        isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in starts
    ):
        _fail("BAD_TYPE", f"{where}.window_starts invalid")
    for idx, st in enumerate(starts):
        if st != idx * stride:
            _fail("BAD_ORDER", f"{where}.window_starts[{idx}]={st} != {idx * stride}")
        if idx > 0 and st - starts[idx - 1] < win_len:
            holds.append(f"{prefix}_{spec.tag}_S1_WINDOWS_OVERLAP")
    pfxs = _req_list(s1, "window_sha256_prefixes", where)
    if (
        len(pfxs) != SUITE1_NUM_WINDOWS
        or any(
            not isinstance(p, str) or _SHA_PREFIX_RE.fullmatch(p) is None for p in pfxs
        )
        or len(set(pfxs)) != SUITE1_NUM_WINDOWS
    ):
        _fail("BAD_DIGEST", f"{where}.window_sha256_prefixes invalid or duplicate")
    n_boot = _req_int(s1, "bootstrap_resamples", where, lo=1)
    if n_boot != SUITE1_BOOTSTRAP_RESAMPLES:
        holds.append(f"{prefix}_{spec.tag}_S1_BOOTSTRAP_NOT_10000")
    _req_float(s1, "elapsed_s", where, lo=0.0, hi=1e6)

    methods = _req_dict(s1, "methods", where)
    _req_exact_keys(methods, frozenset(spec.s1_methods), f"{where}.methods")

    fp16_raw = _req_dict(methods, "fp16_ref", f"{where}.methods")
    fp16_nll = _req_float(
        fp16_raw, "nll_mean", f"{where}.methods.fp16_ref", lo=0.0, hi=50.0
    )
    fp16_ppl = _req_float(fp16_raw, "ppl", f"{where}.methods.fp16_ref", lo=1.0, hi=1e12)
    fp16_pw_raw = _req_list(fp16_raw, "per_window_nll", f"{where}.methods.fp16_ref")
    if len(fp16_pw_raw) != SUITE1_NUM_WINDOWS or any(
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not math.isfinite(float(x))
        or not (0.0 <= float(x) <= 50.0)
        for x in fp16_pw_raw
    ):
        _fail("BAD_TYPE", f"{where}.methods.fp16_ref.per_window_nll invalid")
    fp16_pw_f = [float(x) for x in fp16_pw_raw]

    parsed_methods: dict[str, dict[str, Any]] = {}
    win_nlls: dict[str, list[float]] = {}
    for m in spec.s1_methods:
        mv = _req_dict(methods, m, f"{where}.methods")
        mw = f"{where}.methods.{m}"
        _req_exact_keys(mv, _S1_METHOD_FIELDS, mw)
        ms = method_meta[m]
        exp_bkv = _method_bytes_per_kv(method_meta, m, spec.head_dim)
        bkv = _req_int(mv, "bytes_per_kv", mw, lo=0)
        use_mc = _req_bool(mv, "use_mc", mw)
        sink = _req_int(mv, "sink_tokens", mw, lo=0, hi=4096)
        recent = _req_int(mv, "recent_window", mw, lo=0, hi=4096)
        if (bkv, use_mc, sink, recent) != (
            exp_bkv,
            ms.use_mc,
            ms.sink_tokens,
            ms.recent_window,
        ):
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{mw}: spec mismatch for head_dim={spec.head_dim}",
            )
        eff1920 = _req_float(
            mv, "effective_bytes_per_kv_at_1920", mw, lo=0.0, hi=4096.0
        )
        _check_close(
            f"{mw}.eff1920",
            eff1920,
            round(
                effective_bytes_per_kv(
                    bkv, sink, recent, SUITE1_EFF_SEQ_LEN, spec.head_dim
                ),
                2,
            ),
            abs_tol=0.015,
        )

        pw = _req_list(mv, "per_window_nll", mw)
        if len(pw) != SUITE1_NUM_WINDOWS or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(float(x))
            or not (0.0 <= float(x) <= 50.0)
            for x in pw
        ):
            _fail("BAD_TYPE", f"{mw}.per_window_nll invalid")
        pw_f = [float(x) for x in pw]
        win_nlls[m] = pw_f

        nll = _req_float(mv, "nll_mean", mw, lo=0.0, hi=50.0)
        ppl = _req_float(mv, "ppl", mw, lo=1.0, hi=1e15)
        dppl = _req_float(mv, "delta_ppl_vs_fp16", mw, lo=-1e15, hi=1e15)
        pratio = _req_float(mv, "ppl_ratio_vs_fp16", mw, lo=0.0, hi=1e15)
        dnll = _req_float(mv, "delta_nll_vs_fp16", mw, lo=-50.0, hi=50.0)
        kl = _req_float(mv, "kl_div_mean", mw, lo=0.0, hi=100.0)
        top1 = _req_float(mv, "top1_agree_pct", mw, lo=0.0, hi=100.0)
        top5 = _req_float(mv, "top5_agree_pct", mw, lo=0.0, hi=100.0)
        if top5 + 1e-4 < top1:
            _fail("BAD_RANGE", f"{mw}: top5={top5} < top1={top1}")

        pw_iv = [_input_value_interval(x) for x in pw_f]
        w_mean_lo = statistics.fmean(a for a, _ in pw_iv)
        w_mean_hi = statistics.fmean(b for _, b in pw_iv)
        nll_lo_r, nll_hi_r = _input_value_interval(nll)
        eff_nll_lo = max(w_mean_lo, nll_lo_r)
        eff_nll_hi = min(w_mean_hi, nll_hi_r)
        if eff_nll_lo > eff_nll_hi + 1e-12:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{mw}.nll={nll} outside window-mean interval [{w_mean_lo}, {w_mean_hi}]",
            )
        ppl_lo_r, ppl_hi_r = _input_value_interval(ppl)
        exp_ppl_lo = math.exp(eff_nll_lo) * (1.0 - 1e-12)
        exp_ppl_hi = math.exp(eff_nll_hi) * (1.0 + 1e-12)
        if ppl_hi_r < exp_ppl_lo or ppl_lo_r > exp_ppl_hi:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{mw}.ppl={ppl} outside exp(nll) interval [{exp_ppl_lo}, {exp_ppl_hi}]",
            )
        _check_close(f"{mw}.dnll", dnll, nll - fp16_nll, abs_tol=1e-4)
        _check_close(f"{mw}.dppl", dppl, ppl - fp16_ppl, abs_tol=2e-3, rel_tol=2e-4)
        _check_close(f"{mw}.pratio", pratio, ppl / fp16_ppl, abs_tol=1e-4, rel_tol=2e-4)
        dnll_cis: dict[str, tuple[float, float]] = {}
        is_6g_fp = all(x == float(f"{x:.6g}") for x in pw_f) and all(
            x == float(f"{x:.6g}") for x in fp16_pw_f
        )
        if is_6g_fp:
            fp_dlos = [
                _interval_6g(a)[0] - _interval_6g(b)[1]
                for a, b in zip(pw_f, fp16_pw_f, strict=True)
            ]
            fp_dhis = [
                _interval_6g(a)[1] - _interval_6g(b)[0]
                for a, b in zip(pw_f, fp16_pw_f, strict=True)
            ]
        else:
            fp_dlos = [
                (a - b) - 2.0 * max(math.ulp(a), math.ulp(b), math.ulp(a - b))
                for a, b in zip(pw_f, fp16_pw_f, strict=True)
            ]
            fp_dhis = [
                (a - b) + 2.0 * max(math.ulp(a), math.ulp(b), math.ulp(a - b))
                for a, b in zip(pw_f, fp16_pw_f, strict=True)
            ]
        w_fp_min_lo = min(fp_dlos)
        w_fp_max_hi = max(fp_dhis)
        dnll_lo_r, dnll_hi_r = _input_value_interval(dnll)
        for ci_key in ("delta_nll_vs_fp16_window_ci95", "delta_nll_vs_fp16_token_ci95"):
            lo, hi = _check_ci_pair(mv.get(ci_key), f"{mw}.{ci_key}")
            lo_lo, lo_hi = _input_value_interval(lo)
            hi_lo, hi_hi = _input_value_interval(hi)
            if dnll_hi_r < lo_lo or dnll_lo_r > hi_hi:
                _fail("BAD_CI", f"{mw}.{ci_key}=[{lo}, {hi}] excludes {dnll}")
            if lo < -50.0 or hi > 50.0:
                holds.append(f"{prefix}_{spec.tag}_S1_CI_DOMAIN_OUT_OF_BOUNDS")
            if ci_key == "delta_nll_vs_fp16_window_ci95" and (
                lo_hi < w_fp_min_lo or hi_lo > w_fp_max_hi
            ):
                holds.append(f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED")
            dnll_cis[ci_key] = (lo, hi)
        kl_lo, kl_hi = _check_ci_pair(mv.get("kl_div_window_ci95"), f"{mw}.kl_ci")
        if not (kl_lo - 1e-4 <= kl <= kl_hi + 1e-4):
            _fail("BAD_CI", f"{mw}.kl_div_window_ci95 excludes {kl}")
        if kl_lo < 0.0 or kl_hi > 100.0:
            holds.append(f"{prefix}_{spec.tag}_S1_CI_DOMAIN_OUT_OF_BOUNDS")
        t1_lo, t1_hi = _check_ci_pair(mv.get("top1_agree_window_ci95"), f"{mw}.t1_ci")
        if not (t1_lo - 1e-3 <= top1 <= t1_hi + 1e-3):
            _fail("BAD_CI", f"{mw}.top1_agree_window_ci95 excludes {top1}")
        if t1_lo < 0.0 or t1_hi > 100.0:
            holds.append(f"{prefix}_{spec.tag}_S1_CI_DOMAIN_OUT_OF_BOUNDS")
        if m == "fp16_ref":
            w_lo, w_hi = dnll_cis["delta_nll_vs_fp16_window_ci95"]
            t_lo, t_hi = dnll_cis["delta_nll_vs_fp16_token_ci95"]
            if (
                abs(top1 - 100.0) > 1e-4
                or abs(top5 - 100.0) > 1e-4
                or abs(t1_lo - 100.0) > 1e-4
                or abs(t1_hi - 100.0) > 1e-4
                or abs(kl) > 1e-6
                or abs(kl_lo) > 1e-6
                or abs(kl_hi) > 1e-6
                or abs(dnll) > 1e-6
                or abs(dppl) > 1e-4
                or abs(pratio - 1.0) > 1e-6
                or abs(w_lo) > 1e-6
                or abs(w_hi) > 1e-6
                or abs(t_lo) > 1e-6
                or abs(t_hi) > 1e-6
            ):
                holds.append(f"{prefix}_{spec.tag}_S1_FP16_REF_IDENTITY_VIOLATED")
        parsed_methods[m] = mv

    contrasts_raw = _req_dict(s1, "paired_contrasts", where)
    _req_exact_keys(
        contrasts_raw, frozenset(exp_contrasts.keys()), f"{where}.paired_contrasts"
    )
    contrasts: dict[str, dict[str, Any]] = {}
    for cname, (exp_a, exp_b) in exp_contrasts.items():
        cv = _req_dict(contrasts_raw, cname, f"{where}.paired_contrasts")
        cw = f"{where}.paired_contrasts.{cname}"
        _req_exact_keys(cv, _S1_CONTRAST_FIELDS, cw)
        arm_a = _req_str(cv, "arm_a", cw)
        arm_b = _req_str(cv, "arm_b", cw)
        if (arm_a, arm_b) != (exp_a, exp_b):
            _fail(
                "BAD_ARM",
                f"{cw}: expected ({exp_a!r}, {exp_b!r}), got ({arm_a!r}, {arm_b!r})",
            )
        wa = win_nlls[arm_a]
        wb = win_nlls[arm_b]
        n_win = len(wa)
        is_6g_pair = all(x == float(f"{x:.6g}") for x in wa) and all(
            x == float(f"{x:.6g}") for x in wb
        )
        if is_6g_pair:
            d_los = [
                _interval_6g(a)[0] - _interval_6g(b)[1]
                for a, b in zip(wa, wb, strict=True)
            ]
            d_his = [
                _interval_6g(a)[1] - _interval_6g(b)[0]
                for a, b in zip(wa, wb, strict=True)
            ]
        else:
            d_los = [
                (a - b) - 2.0 * max(math.ulp(a), math.ulp(b), math.ulp(a - b))
                for a, b in zip(wa, wb, strict=True)
            ]
            d_his = [
                (a - b) + 2.0 * max(math.ulp(a), math.ulp(b), math.ulp(a - b))
                for a, b in zip(wa, wb, strict=True)
            ]
        exact_zero_all = all(
            dl == 0.0 and dh == 0.0 for dl, dh in zip(d_los, d_his, strict=True)
        )
        dnll = _req_float(cv, "delta_nll_a_minus_b", cw, lo=-100.0, hi=100.0)
        dn_lo, dn_hi = _input_value_interval(dnll)
        wins = _req_int(cv, "window_wins_a_of_16", cw, lo=0, hi=SUITE1_NUM_WINDOWS)
        wins_min = sum(1 for dh in d_his if dh < 0.0)
        wins_max = sum(1 for dl in d_los if dl < 0.0)
        if not (wins_min <= wins <= wins_max):
            _fail("ARITHMETIC_MISMATCH", f"{cw}: window_wins mismatch")

        # Exact wins-constrained feasible mean bounds [md_lo_w, md_hi_w] and support bounds
        forced_neg_lo = [dl for dl, dh in zip(d_los, d_his, strict=True) if dh < 0.0]
        forced_neg_hi = [dh for dl, dh in zip(d_los, d_his, strict=True) if dh < 0.0]
        forced_nn_lo = [dl for dl, dh in zip(d_los, d_his, strict=True) if dl >= 0.0]
        forced_nn_hi = [dh for dl, dh in zip(d_los, d_his, strict=True) if dl >= 0.0]
        amb_lo = sorted(
            dl for dl, dh in zip(d_los, d_his, strict=True) if dl < 0.0 <= dh
        )
        amb_hi = sorted(
            dh for dl, dh in zip(d_los, d_his, strict=True) if dl < 0.0 <= dh
        )
        rem_neg = wins - wins_min
        md_lo_terms = [
            *forced_neg_lo,
            *forced_nn_lo,
            *amb_lo[:rem_neg],
            *([0.0] * (len(amb_lo) - rem_neg)),
        ]
        md_hi_terms = [
            *forced_neg_hi,
            *forced_nn_hi,
            *([0.0] * rem_neg),
            *amb_hi[rem_neg:],
        ]
        md_lo_w = statistics.fmean(md_lo_terms)
        md_hi_w = statistics.fmean(md_hi_terms)
        if dn_hi < md_lo_w or dn_lo > md_hi_w:
            _fail(
                "ARITHMETIC_MISMATCH",
                f"{cw}.dnll={dnll} outside wins-constrained mean interval [{md_lo_w}, {md_hi_w}]",
            )
        sup_lo_w = max(0.0, min(d_los)) if wins == 0 else min(d_los)
        sup_hi_w = min(0.0, max(d_his)) if wins == n_win else max(d_his)
        f_md_lo = sum((Fraction(x) for x in md_lo_terms), Fraction(0)) / n_win
        f_md_hi = sum((Fraction(x) for x in md_hi_terms), Fraction(0)) / n_win
        f_m_lo = min(Fraction(dn_hi), max(Fraction(dn_lo), f_md_lo))
        f_m_hi = max(Fraction(dn_lo), min(Fraction(dn_hi), f_md_hi))
        f_s_neg_min = sum(
            (Fraction(x) for x in (*forced_neg_lo, *amb_lo[:rem_neg])), Fraction(0)
        )
        f_s_pos_max = sum(
            (Fraction(x) for x in (*forced_nn_hi, *amb_hi[rem_neg:])), Fraction(0)
        )
        sup_hi_eff_f = min(Fraction(sup_hi_w), n_win * f_m_hi - f_s_neg_min)
        sup_lo_eff_f = max(Fraction(sup_lo_w), n_win * f_m_lo - f_s_pos_max)
        all_strictly_pos = all(dl > 0.0 for dl in d_los)
        bracket_slack = (
            0.0
            if is_6g_pair
            else 2.0
            * max(math.ulp(a) + math.ulp(b) for a, b in zip(wa, wb, strict=True))
        )
        for pfx in ("window", "token"):
            lo, hi = _check_ci_pair(cv.get(f"{pfx}_boot_ci95"), f"{cw}.{pfx}_ci")
            lo_lo, lo_hi = _input_value_interval(lo)
            hi_lo, hi_hi = _input_value_interval(hi)
            if dn_hi + bracket_slack < lo_lo or dn_lo - bracket_slack > hi_hi:
                _fail(
                    "BAD_CI",
                    f"{cw}.{pfx}_boot_ci95=[{lo}, {hi}] does not bracket {dnll}",
                )
            p_boot = _req_float(cv, f"{pfx}_p_boot_two_sided", cw, lo=0.0, hi=1.0)
            verdict = _req_str(cv, f"{pfx}_ci95_verdict", cw)
            exp_v = (
                "A_BETTER"
                if hi < 0.0
                else ("B_BETTER" if lo > 0.0 else "CI_CROSSES_ZERO")
            )
            if verdict != exp_v:
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{cw}.{pfx}_verdict={verdict} != {exp_v}",
                )
            if verdict in ("A_BETTER", "B_BETTER") and p_boot > 0.05 + 1e-4:
                _fail(
                    "BAD_PVALUE",
                    f"{cw}.{pfx}_p_boot_two_sided={p_boot} inconsistent with {verdict}",
                )
            if verdict == "CI_CROSSES_ZERO" and p_boot < 0.05 - 1e-4:
                _fail(
                    "BAD_PVALUE",
                    f"{cw}.{pfx}_p_boot_two_sided={p_boot} inconsistent with {verdict}",
                )
            p_grid = p_boot * float(n_boot) / 2.0
            if abs(p_grid - round(p_grid)) > 1e-7:
                holds.append(f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED")
            if pfx == "window":
                if exact_zero_all:
                    if not (
                        wins == 0
                        and dnll == 0.0
                        and lo == 0.0
                        and hi == 0.0
                        and p_boot == 1.0
                        and verdict == "CI_CROSSES_ZERO"
                    ):
                        holds.append(
                            f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED"
                        )
                else:
                    if (
                        Fraction(lo_hi) < sup_lo_eff_f
                        or lo_lo > md_hi_w
                        or md_lo_w > hi_hi
                        or Fraction(hi_lo) > sup_hi_eff_f
                        or (wins < n_win and sup_hi_eff_f < 0)
                        or (wins > 0 and sup_lo_eff_f > 0)
                    ):
                        holds.append(
                            f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED"
                        )
                    if wins == n_win and (
                        p_boot != 0.0
                        or dnll >= 0.0
                        or hi > 0.0
                        or verdict == "B_BETTER"
                    ):
                        holds.append(
                            f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED"
                        )
                    if wins == 0 and (
                        dnll < 0.0
                        or lo < 0.0
                        or verdict == "A_BETTER"
                        or (all_strictly_pos and (p_boot != 0.0 or dnll <= 0.0))
                        or (dnll == 0.0 and (p_boot != 1.0 or lo != 0.0 or hi != 0.0))
                    ):
                        holds.append(
                            f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED"
                        )
                    if sup_hi_w < 0.0 and (hi_lo > sup_hi_w or p_boot != 0.0):
                        holds.append(
                            f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED"
                        )
                    if sup_lo_w > 0.0 and (lo_hi < sup_lo_w or p_boot != 0.0):
                        holds.append(
                            f"{prefix}_{spec.tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED"
                        )
        contrasts[cname] = cv

    if float(parsed_methods["neg_ctrl_zero_kv"]["ppl"]) <= 10.0 * fp16_ppl:
        holds.append(f"{prefix}_{spec.tag}_S1_NEG_CTRL_NOT_EXPLODED")

    return parsed_methods, contrasts, [str(p) for p in pfxs]


def _validate_suite2_common(
    s2: Mapping[str, Any],
    spec: _ModelRunSpec,
    method_meta: Mapping[str, _MethodSpec],
    contrast_candidates: tuple[tuple[str, str, str], ...],
    where: str,
    holds: list[str],
    prefix: str,
) -> tuple[
    bool,
    int,
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, list[int]]],
    list[str],
]:
    exp_mcn = _contrast_pairs_for(contrast_candidates, spec.s2_arms)
    skipped = _req_bool(s2, "skipped_due_to_time_budget", where)
    if skipped:
        _req_exact_keys(s2, _S2_SKIPPED_FIELDS, where)
        _req_float(s2, "elapsed_at_decision_s", where, lo=0.0, hi=1e6)
        _req_float(s2, "cutoff_s", where, lo=1.0, hi=1e6)
        holds.append(f"{prefix}_{spec.tag}_S2_SKIPPED")
        return True, 0, {}, {}, {"4096": {}, "8192": {}}, []

    _req_exact_keys(s2, _S2_ACTIVE_FIELDS, where)
    prof = _req_dict(s2, "profile_single_trial_s", where)
    _req_exact_keys(
        prof, frozenset({"4096", "8192"}), f"{where}.profile_single_trial_s"
    )
    _req_float(prof, "4096", f"{where}.profile_single_trial_s", lo=0.001, hi=1e5)
    _req_float(prof, "8192", f"{where}.profile_single_trial_s", lo=0.001, hi=1e5)

    tpl = _req_int(s2, "trials_per_length", where, lo=1)
    tot = _req_int(s2, "total_trials_per_arm", where, lo=1)
    if tpl != spec.expected_tpl or tot != 2 * spec.expected_tpl:
        _fail(
            "BAD_COUNT",
            f"{where}: trials mismatch tpl={tpl}, tot={tot} "
            f"(expected {spec.expected_tpl}/{2 * spec.expected_tpl})",
        )
    _req_int(s2, "max_new_tokens", where, lo=1, hi=1024)

    bs = _req_dict(s2, "batch_sizes_by_length", where)
    _req_exact_keys(bs, frozenset({"4096", "8192"}), f"{where}.batch_sizes_by_length")
    _req_int(bs, "4096", f"{where}.batch_sizes_by_length", lo=1, hi=1024)
    _req_int(bs, "8192", f"{where}.batch_sizes_by_length", lo=1, hi=1024)

    arms = _req_list(s2, "arms", where)
    if arms != list(spec.s2_arms):
        _fail("SCHEMA_KEYS", f"{where}.arms list mismatch")

    contexts = _req_dict(s2, "contexts", where)
    _req_exact_keys(contexts, frozenset({"4096", "8192"}), f"{where}.contexts")

    trial_bits: dict[str, dict[str, list[int]]] = {"4096": {}, "8192": {}}
    all_prompt_pfxs: list[str] = []
    for ctx_key in ("4096", "8192"):
        cobj = _req_dict(contexts, ctx_key, f"{where}.contexts")
        cw = f"{where}.contexts.{ctx_key}"
        _req_exact_keys(cobj, _S2_CTX_FIELDS, cw)
        seq_len = _req_int(cobj, "seq_len", cw, lo=1)
        if seq_len != int(ctx_key) or _req_int(cobj, "num_trials", cw, lo=1) != tpl:
            _fail("BAD_RANGE", f"{cw}: geometry mismatch")
        _req_float(cobj, "elapsed_s", cw, lo=0.0, hi=1e6)
        if not _req_bool(cobj, "needle_bounds_verified_all_inside_quant_region", cw):
            holds.append(f"{prefix}_{spec.tag}_S2_{ctx_key}_NEEDLE_BOUNDS_UNVERIFIED")
        min_s = _req_int(cobj, "min_needle_start", cw, lo=0)
        max_e = _req_int(cobj, "max_needle_end", cw, lo=0)
        min_after = _req_int(cobj, "min_tokens_after_needle", cw, lo=0)
        if (
            min_s < 4
            or min_s >= max_e
            or max_e > seq_len - 64
            or min_after < 64
            or max_e + min_after != seq_len
        ):
            holds.append(
                f"{prefix}_{spec.tag}_S2_{ctx_key}_NEEDLE_OUTSIDE_QUANT_REGION"
            )
        pfxs = _req_list(cobj, "prompt_sha256_prefixes", cw)
        if (
            len(pfxs) != tpl
            or any(
                not isinstance(p, str) or _SHA_PREFIX_RE.fullmatch(p) is None
                for p in pfxs
            )
            or len(set(pfxs)) != tpl
        ):
            _fail("BAD_DIGEST", f"{cw}.prompt_sha256_prefixes invalid")
        all_prompt_pfxs.extend(str(p) for p in pfxs)

        cm = _req_dict(cobj, "methods", cw)
        _req_exact_keys(cm, frozenset(spec.s2_arms), f"{cw}.methods")
        ctx_trial_passkeys: dict[int, str] = {}
        ctx_trial_depths: dict[int, list[float]] = {}
        for m in spec.s2_arms:
            mv = _req_dict(cm, m, f"{cw}.methods")
            mw = f"{cw}.methods.{m}"
            _req_exact_keys(mv, _S2_CTX_METHOD_FIELDS, mw)
            ms = method_meta[m]
            exp_bkv = _method_bytes_per_kv(method_meta, m, spec.head_dim)
            bkv = _req_int(mv, "bytes_per_kv", mw, lo=0)
            use_mc = _req_bool(mv, "use_mc", mw)
            sink = _req_int(mv, "sink_tokens", mw, lo=0, hi=4096)
            recent = _req_int(mv, "recent_window", mw, lo=0, hi=4096)
            if (bkv, use_mc, sink, recent) != (
                exp_bkv,
                ms.use_mc,
                ms.sink_tokens,
                ms.recent_window,
            ):
                _fail("ARITHMETIC_MISMATCH", f"{mw}: spec mismatch")
            eff_b = _req_float(mv, "effective_bytes_per_kv", mw, lo=0.0, hi=4096.0)
            _check_close(
                f"{mw}.eff",
                eff_b,
                round(
                    effective_bytes_per_kv(bkv, sink, recent, seq_len, spec.head_dim), 2
                ),
                abs_tol=0.015,
            )
            total = _req_int(mv, "total", mw, lo=1)
            exact = _req_int(mv, "exact_matches", mw, lo=0, hi=total)
            sub_m = _req_int(mv, "substring_matches", mw, lo=0, hi=total)
            if sub_m < exact:
                _fail("BAD_RANGE", f"{mw}: substring_matches={sub_m} < exact={exact}")
            rate = _req_float(mv, "exact_match_rate", mw, lo=0.0, hi=1.0)
            pte = _req_list(mv, "per_trial_exact", mw)
            if (
                total != tpl
                or len(pte) != tpl
                or any(
                    isinstance(x, bool) or not isinstance(x, int) or x not in (0, 1)
                    for x in pte
                )
            ):
                _fail("BAD_TYPE", f"{mw}.per_trial_exact invalid")
            if sum(pte) != exact:
                _fail("ARITHMETIC_MISMATCH", f"{mw}: exact != sum(per_trial_exact)")
            _check_close(f"{mw}.rate", rate, exact / float(tpl), abs_tol=2e-6)
            wlo, whi = _check_ci_pair(mv.get("wilson_ci95"), f"{mw}.wilson_ci95")
            if wlo < 0.0 or whi > 1.0:
                _fail("BAD_CI", f"{mw}.wilson_ci95=[{wlo}, {whi}] outside [0, 1]")
            elo, ehi = wilson_ci95(exact, tpl)
            _check_close(f"{mw}.wilson_lo", wlo, elo, abs_tol=1e-5)
            _check_close(f"{mw}.wilson_hi", whi, ehi, abs_tol=1e-5)

            ft = _req_list(mv, "failed_trials", mw)
            exp_failed_indices = [idx for idx, bit in enumerate(pte) if bit == 0][:10]
            if len(ft) != len(exp_failed_indices):
                _fail("BAD_COUNT", f"{mw}.failed_trials len={len(ft)}")
            seen_tidx: set[int] = set()
            act_failed_indices: list[int] = []
            for j, fitem in enumerate(ft):
                fw = f"{mw}.failed_trials[{j}]"
                if not isinstance(fitem, dict):
                    _fail("BAD_TYPE", fw)
                _req_exact_keys(fitem, _S2_FAILED_FIELDS, fw)
                tidx = _req_int(fitem, "trial_idx", fw, lo=0, hi=tpl - 1)
                if tidx in seen_tidx:
                    _fail("DUPLICATE_KEY", f"{fw}: duplicate trial_idx {tidx}")
                seen_tidx.add(tidx)
                act_failed_indices.append(tidx)
                depth_pct = _req_float(fitem, "depth_pct", fw, lo=0.0, hi=100.0)
                exp_depth = (
                    round(5.0 + float(tidx) * (90.0 / float(tpl - 1)), 3)
                    if tpl > 1
                    else 5.0
                )
                if abs(depth_pct - exp_depth) > 1e-9:
                    holds.append(
                        f"{prefix}_{spec.tag}_S2_{ctx_key}_CROSS_ARM_TRIAL_MISMATCH"
                    )
                pk = _req_str(fitem, "passkey", fw)
                if _PASSKEY_RE.fullmatch(pk) is None:
                    _fail("BAD_FORMAT", f"{fw}.passkey={pk!r} not 6 digits")
                prev_pk = ctx_trial_passkeys.get(tidx)
                if prev_pk is None:
                    ctx_trial_passkeys[tidx] = pk
                elif prev_pk != pk:
                    holds.append(
                        f"{prefix}_{spec.tag}_S2_{ctx_key}_CROSS_ARM_TRIAL_MISMATCH"
                    )
                ctx_trial_depths.setdefault(tidx, []).append(depth_pct)
                ext = fitem.get("extracted")
                if ext is not None and not isinstance(ext, str):
                    _fail("BAD_TYPE", f"{fw}.extracted: expected str or null")
                if ext is not None and ext == pk:
                    holds.append(
                        f"{prefix}_{spec.tag}_S2_{ctx_key}_FAILED_TRIAL_MATCHES_PASSKEY"
                    )
                if pte[tidx] != 0:
                    _fail(
                        "ARITHMETIC_MISMATCH",
                        f"{fw}: trial_idx={tidx} marked exact in per_trial_exact",
                    )
            if act_failed_indices != exp_failed_indices:
                holds.append(
                    f"{prefix}_{spec.tag}_S2_{ctx_key}_FAILED_TRIAL_SEQUENCE_MISMATCH"
                )
            trial_bits[ctx_key][m] = [int(x) for x in pte]
        for depths in ctx_trial_depths.values():
            if len(depths) >= 2 and max(depths) - min(depths) > 1e-9:
                holds.append(
                    f"{prefix}_{spec.tag}_S2_{ctx_key}_CROSS_ARM_TRIAL_MISMATCH"
                )

    comb = _req_dict(s2, "combined_all_trials", where)
    _req_exact_keys(comb, frozenset(spec.s2_arms), f"{where}.combined_all_trials")
    comb_out: dict[str, dict[str, Any]] = {}
    for m in spec.s2_arms:
        mv = _req_dict(comb, m, f"{where}.combined_all_trials")
        mw = f"{where}.combined_all_trials.{m}"
        _req_exact_keys(mv, _S2_COMB_FIELDS, mw)
        if _req_int(mv, "bytes_per_kv", mw, lo=0) != _method_bytes_per_kv(
            method_meta, m, spec.head_dim
        ):
            _fail("ARITHMETIC_MISMATCH", f"{mw}: bytes mismatch")
        total = _req_int(mv, "total", mw, lo=1)
        exact = _req_int(mv, "exact_matches", mw, lo=0, hi=tot)
        rate = _req_float(mv, "exact_match_rate", mw, lo=0.0, hi=1.0)
        exp_exact = sum(trial_bits["4096"][m]) + sum(trial_bits["8192"][m])
        if total != tot or exact != exp_exact:
            _fail("ARITHMETIC_MISMATCH", f"{mw}: exact={exact} != {exp_exact}")
        _check_close(f"{mw}.rate", rate, exact / float(tot), abs_tol=2e-6)
        wlo, whi = _check_ci_pair(mv.get("wilson_ci95"), f"{mw}.wilson_ci95")
        if wlo < 0.0 or whi > 1.0:
            _fail("BAD_CI", f"{mw}.wilson_ci95=[{wlo}, {whi}] outside [0, 1]")
        elo, ehi = wilson_ci95(exact, tot)
        _check_close(f"{mw}.wilson_lo", wlo, elo, abs_tol=1e-5)
        _check_close(f"{mw}.wilson_hi", whi, ehi, abs_tol=1e-5)
        comb_out[m] = mv

    mcn = _req_dict(s2, "paired_mcnemar_tests", where)
    _req_exact_keys(mcn, frozenset(exp_mcn.keys()), f"{where}.paired_mcnemar_tests")
    mcn_out: dict[str, dict[str, Any]] = {}
    for cname, (exp_a, exp_b) in exp_mcn.items():
        cv = _req_dict(mcn, cname, f"{where}.paired_mcnemar_tests")
        cw = f"{where}.paired_mcnemar_tests.{cname}"
        _req_exact_keys(cv, _S2_MCN_FIELDS, cw)
        arm_a = _req_str(cv, "arm_a", cw)
        arm_b = _req_str(cv, "arm_b", cw)
        if (arm_a, arm_b) != (exp_a, exp_b):
            _fail(
                "BAD_ARM",
                f"{cw}: expected ({exp_a!r}, {exp_b!r}), got ({arm_a!r}, {arm_b!r})",
            )
        for bucket, ctx_pair in (
            ("at_4096", ("4096",)),
            ("at_8192", ("8192",)),
            ("combined", ("4096", "8192")),
        ):
            bk = _req_dict(cv, bucket, cw)
            bw = f"{cw}.{bucket}"
            _req_exact_keys(bk, _S2_MCN_BUCKET_FIELDS, bw)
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
                _req_int(bk, "a_only_wins", bw, lo=0) != ao
                or _req_int(bk, "b_only_wins", bw, lo=0) != bo
                or _req_int(bk, "both_pass", bw, lo=0) != bp
                or _req_int(bk, "both_fail", bw, lo=0) != bf
                or _req_int(bk, "discordant_total", bw, lo=0) != ao + bo
            ):
                _fail("ARITHMETIC_MISMATCH", f"{bw}: contingency mismatch")
            pval = _req_float(bk, "p_mcnemar_exact_two_sided", bw, lo=0.0, hi=1.0)
            exact_p = mcnemar_exact_two_sided(ao, bo)
            _check_mcnemar_prob_match(
                f"{bw}.p",
                pval,
                exact_p,
                holds=holds,
                hold_code=f"{prefix}_{spec.tag}_S2_MCNEMAR_PRECISION_MISMATCH",
            )
        mcn_out[cname] = cv

    if int(comb_out["fp16_ref"]["exact_matches"]) != tot:
        holds.append(f"{prefix}_{spec.tag}_S2_FP16_NOT_PERFECT")
    if int(comb_out["neg_ctrl_zero_kv"]["exact_matches"]) != 0:
        holds.append(f"{prefix}_{spec.tag}_S2_NEG_CTRL_NOT_ZERO")

    return False, tpl, comb_out, mcn_out, trial_bits, all_prompt_pfxs


def _validate_nc_common(
    nc: Mapping[str, Any],
    spec: _ModelRunSpec,
    s1_methods: Mapping[str, dict[str, Any]],
    s2_skipped: bool,
    tpl: int,
    trial_bits: Mapping[str, Mapping[str, list[int]]],
    where: str,
    holds: list[str],
    prefix: str,
) -> None:
    _req_exact_keys(nc, _NC_SKIPPED_FIELDS if s2_skipped else _NC_FULL_FIELDS, where)
    fp16_ppl = float(s1_methods["fp16_ref"]["ppl"])
    neg_ppl = float(s1_methods["neg_ctrl_zero_kv"]["ppl"])
    _check_close(
        f"{where}.suite_1_fp16_ppl",
        _req_float(nc, "suite_1_fp16_ppl", where, lo=1.0, hi=1e15),
        fp16_ppl,
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        f"{where}.suite_1_neg_zero_ppl",
        _req_float(nc, "suite_1_neg_zero_ppl", where, lo=1.0, hi=1e15),
        neg_ppl,
        abs_tol=1.0,
        rel_tol=1e-4,
    )
    nc_exp = _req_bool(nc, "suite_1_neg_zero_exploded", where)
    if nc_exp != (neg_ppl > 10.0 * fp16_ppl):
        _fail("ARITHMETIC_MISMATCH", f"{where}.suite_1_neg_zero_exploded disagrees")
    if not nc_exp:
        holds.append(f"{prefix}_{spec.tag}_NC_S1_NOT_EXPLODED")

    if not s2_skipped:
        if _req_int(nc, "suite_2_trials_per_length", where, lo=1) != tpl:
            _fail("ARITHMETIC_MISMATCH", f"{where}.suite_2_trials_per_length mismatch")
        for ctx_key, tag in (("4096", "4k"), ("8192", "8k")):
            if _req_int(nc, f"suite_2_{tag}_fp16_exact", where, lo=0, hi=tpl) != sum(
                trial_bits[ctx_key]["fp16_ref"]
            ):
                _fail(
                    "ARITHMETIC_MISMATCH", f"{where}.suite_2_{tag}_fp16_exact mismatch"
                )
            if _req_int(
                nc, f"suite_2_{tag}_neg_zero_exact", where, lo=0, hi=tpl
            ) != sum(trial_bits[ctx_key]["neg_ctrl_zero_kv"]):
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{where}.suite_2_{tag}_neg_zero_exact mismatch",
                )
        nc_zero = _req_bool(nc, "suite_2_neg_zero_all_zero", where)
        actual_zero = (
            sum(trial_bits["4096"]["neg_ctrl_zero_kv"]) == 0
            and sum(trial_bits["8192"]["neg_ctrl_zero_kv"]) == 0
        )
        if nc_zero != actual_zero:
            _fail("ARITHMETIC_MISMATCH", f"{where}.suite_2_neg_zero_all_zero disagrees")
        if not nc_zero:
            holds.append(f"{prefix}_{spec.tag}_NC_S2_NOT_ZERO")


# ---------------------------------------------------------------- E48 validator
def _validate_e48_constants(const: Mapping[str, Any], where: str) -> None:
    _req_exact_keys(const, _E48_CONST_FIELDS, where)
    for key, expected in (
        ("rho_sq_theory_1bit", RHO_SQ_THEORY_1BIT),
        ("inv_rho_sq_1bit_pi_over_2", INV_RHO_SQ_1BIT),
        ("sqrt_pi_over_2", SQRT_PI_OVER_2),
        ("clip_ratio_1bit", CLIP_RATIO_1BIT),
        ("alpha75_mult", ALPHA_75_MULT),
        ("alpha50_mult", ALPHA_50_MULT),
        ("alpha25_mult", ALPHA_25_MULT),
        ("k2v2_uip_det_mult_prereg", CONST_SCALE_2BIT_DET),
        ("k2v2_uip_det_uniform_theory", CONST_SCALE_2BIT_UNIFORM),
    ):
        _check_close(
            f"{where}.{key}",
            _req_float(const, key, where, lo=0.0, hi=10.0),
            expected,
            abs_tol=1e-4,
        )
    if _req_str(const, "rad_mask_64_seed", where) != RAD_MASK_64_SEED:
        _fail("RADEMACHER_MASK_MISMATCH", f"{where}.rad_mask_64_seed mismatch")
    _check_rad_mask(
        const.get("rad_mask_64_hex"), EXPECTED_RAD_MASK_64_HEX, f"{where}.rad_mask_64"
    )
    _check_rad_mask(
        const.get("rad_mask_128_hex"),
        EXPECTED_RAD_MASK_128_HEX,
        f"{where}.rad_mask_128",
    )


def _validate_e48_bit_exact(bev: Mapping[str, Any], holds: list[str]) -> None:
    where = "$e48.bit_exact_verification"
    _req_exact_keys(bev, frozenset({"D64", "D128"}), where)
    for dkey, exp_hd in (("D64", 64), ("D128", 128)):
        sub = _req_dict(bev, dkey, where)
        sw = f"{where}.{dkey}"
        _req_exact_keys(sub, _E48_BEV_DIM_FIELDS, sw)
        if _req_int(sub, "head_dim", sw, lo=1) != exp_hd:
            _fail("BAD_RANGE", f"{sw}.head_dim != {exp_hd}")
        if _req_float(sub, "fwht_orthogonality_max_err", sw, lo=0.0, hi=1.0) > 1e-5:
            holds.append(f"E48_BEV_{dkey}_FWHT_ORTHO_ERR_HIGH")

        pack = _req_dict(sub, "pack_unpack_checks", sw)
        _req_exact_keys(pack, frozenset({"u1", "u2"}), f"{sw}.pack_unpack_checks")
        for fmt, exp_bpr in (("u1", exp_hd // 8), ("u2", exp_hd // 4)):
            entry = _req_dict(pack, fmt, f"{sw}.pack_unpack_checks")
            ew = f"{sw}.pack_unpack_checks.{fmt}"
            _req_exact_keys(
                entry, frozenset({"packed_bytes_per_row", "max_int_err"}), ew
            )
            if _req_int(entry, "packed_bytes_per_row", ew, lo=1) != exp_bpr:
                _fail("ARITHMETIC_MISMATCH", f"{ew}.packed_bytes_per_row != {exp_bpr}")
            if _req_int(entry, "max_int_err", ew, lo=0) != 0:
                holds.append(f"E48_BEV_{dkey}_PACK_ERROR_{fmt.upper()}")

        gec = _req_dict(sub, "gaussian_estimator_checks", sw)
        _req_exact_keys(gec, _E48_ALL_GAUSS_FORMATS, f"{sw}.gaussian_estimator_checks")
        for fmt in _E48_I1_FORMATS + _E48_I2_FORMATS:
            ev = _req_dict(gec, fmt, f"{sw}.gaussian_estimator_checks")
            ew = f"{sw}.gaussian_estimator_checks.{fmt}"
            _req_exact_keys(ev, _E48_GAUSS_EST_FIELDS, ew)
            ip_m = _req_float(ev, "ip_over_xx_mean", ew, lo=0.1, hi=2.0)
            _req_float(ev, "ip_over_xx_std", ew, lo=0.0, hi=1.0)
            nr_m = _req_float(ev, "norm_ratio_mean", ew, lo=0.1, hi=3.0)
            nr_s = _req_float(ev, "norm_ratio_std", ew, lo=0.0, hi=2.0)
            nr_max = _req_float(ev, "norm_ratio_max", ew, lo=0.1, hi=5.0)
            if nr_max + 1e-5 < nr_m:
                _fail("BAD_RANGE", f"{ew}: norm_ratio_max={nr_max} < mean={nr_m}")
            if fmt in ("i1_uip_raw", "i2_uip_raw") and abs(ip_m - 1.0) > 0.005:
                holds.append(f"E48_BEV_{dkey}_GAUSSIAN_ESTIMATOR_FAILED")
            if (
                fmt in ("i1_uip_det", "i1_uip_eb50", "i1_uip_norm", "i2_uip_det")
                and abs(ip_m - 1.0) > 0.02
            ):
                holds.append(f"E48_BEV_{dkey}_GAUSSIAN_ESTIMATOR_FAILED")
            if fmt == "i1_uip_eb50" and (
                nr_max > SQRT_PI_OVER_2 + 0.02 or nr_s >= 0.005
            ):
                holds.append(f"E48_BEV_{dkey}_AM_GM_BOUND_FAILED")
            if fmt == "i1_uip_norm" and nr_s >= 0.005:
                holds.append(f"E48_BEV_{dkey}_GAUSSIAN_ESTIMATOR_FAILED")

        if not _req_bool(sub, "am_gm_bound_eb50_verified", sw):
            holds.append(f"E48_BEV_{dkey}_AM_GM_BOUND_FAILED")
        if _req_int(sub, "num_methods_verified", sw, lo=0) != len(_E48_METHOD_META):
            holds.append(f"E48_BEV_{dkey}_METHODS_COUNT_MISMATCH")


def _validate_e48_suite0(
    s0: Mapping[str, Any], spec: _ModelRunSpec, mkey: str, holds: list[str]
) -> dict[str, Any]:
    where = f"$e48.models.{mkey}.suite_0_tail_and_softmax_audit"
    _req_exact_keys(s0, _E48_S0_FIELDS, where)
    if (
        _req_int(s0, "seq_len_audited", where, lo=1) != SUITE0_SEQ_LEN
        or _req_int(s0, "tail_queries_audited", where, lo=1) != SUITE0_TAIL_Q
        or _req_int(s0, "head_dim", where, lo=1) != spec.head_dim
        or _req_int(s0, "num_layers", where, lo=1) != spec.num_hidden_layers
        or _req_int(s0, "q_heads", where, lo=1) != spec.num_attention_heads
        or _req_int(s0, "kv_heads", where, lo=1) != spec.num_key_value_heads
    ):
        _fail("BAD_RANGE", f"{where}: architecture/audit geometry mismatch")

    q_rms = _req_float(s0, "q_rms_mean_across_layers", where, lo=1e-4, hi=1e4)
    k_rms = _req_float(s0, "k_mc_rms_mean_across_layers", where, lo=1e-4, hi=1e4)
    pred_noise = _req_float(
        s0, "pred_uip_orthogonal_logit_noise_std_mean", where, lo=1e-4, hi=1e4
    )
    approx_pred = math.sqrt(INV_RHO_SQ_1BIT - 1.0) * q_rms * k_rms
    if abs(pred_noise / approx_pred - 1.0) > 0.025:
        holds.append(f"E48_{spec.tag}_S0_ORTHO_NOISE_LAW_FAILED")
    _req_float(s0, "elapsed_s", where, lo=0.0, hi=1e5)

    exp_ratio_n = (
        spec.num_hidden_layers * spec.num_key_value_heads * SUITE0_INTERIOR_TOKS
    )
    moment_hold = f"E48_{spec.tag}_S0_QUANTILE_MOMENT_INFEASIBLE"
    r1 = _req_dict(s0, "s_uip_over_s_l2_bit1", where)
    r1w = f"{where}.s_uip_over_s_l2_bit1"
    _req_exact_keys(r1, _E48_S0_R1_FIELDS, r1w)
    r1_stats, _ = _validate_quantile_block(
        r1,
        r1w,
        expected_n=exp_ratio_n,
        lo=0.5,
        hi=10.0,
        holds=holds,
        moment_hold_code=moment_hold,
    )
    if r1_stats is None:
        _fail("BAD_TYPE", f"{r1w}: null stats")
    _check_close(
        f"{r1w}.theory_ratio",
        _req_float(r1, "theory_ratio", r1w, lo=0.5, hi=3.0),
        INV_RHO_SQ_1BIT,
        abs_tol=1e-4,
    )
    f180 = _req_float(r1, "frac_gt_1p80", r1w, lo=0.0, hi=1.0)
    f200 = _req_float(r1, "frac_gt_2p00", r1w, lo=0.0, hi=1.0)
    f220 = _req_float(r1, "frac_gt_2p20", r1w, lo=0.0, hi=1.0)
    if not (f220 <= f200 + 1e-9 and f200 <= f180 + 1e-9):
        _fail("BAD_RANGE", f"{r1w}: tail fractions not monotone")
    if abs(r1_stats["mean"] - INV_RHO_SQ_1BIT) > 0.03:
        holds.append(f"E48_{spec.tag}_S0_RATIO_MISMATCH")

    r2 = _req_dict(s0, "s_uip_over_s_l2_bit2", where)
    r2w = f"{where}.s_uip_over_s_l2_bit2"
    _req_exact_keys(r2, _E48_S0_R2_FIELDS, r2w)
    r2_stats, _ = _validate_quantile_block(
        r2,
        r2w,
        expected_n=exp_ratio_n,
        lo=0.5,
        hi=10.0,
        holds=holds,
        moment_hold_code=moment_hold,
    )
    if r2_stats is None:
        _fail("BAD_TYPE", f"{r2w}: null stats")
    _check_close(
        f"{r2w}.theory_ratio_prereg_lloydmax",
        _req_float(r2, "theory_ratio_prereg_lloydmax", r2w, lo=0.5, hi=3.0),
        CONST_SCALE_2BIT_DET,
        abs_tol=1e-4,
    )
    _check_close(
        f"{r2w}.theory_ratio_uniform_midriser",
        _req_float(r2, "theory_ratio_uniform_midriser", r2w, lo=0.5, hi=3.0),
        CONST_SCALE_2BIT_UNIFORM,
        abs_tol=1e-4,
    )
    if abs(r2_stats["mean"] - CONST_SCALE_2BIT_DET) > 0.02:
        holds.append(f"E48_{spec.tag}_S0_RATIO_MISMATCH")

    sa = _req_dict(s0, "softmax_tail_audit_1bit", where)
    saw = f"{where}.softmax_tail_audit_1bit"
    _req_exact_keys(sa, frozenset(_E48_I1_FORMATS), saw)

    exp_nr_n = spec.num_hidden_layers * spec.num_key_value_heads * SUITE0_SUBSAMPLE_TOKS
    exp_q_n = spec.num_hidden_layers * spec.num_attention_heads * SUITE0_TAIL_Q
    norm_stats: dict[str, dict[str, float]] = {}
    logit_stds: dict[str, float] = {}
    all_kl_null = True
    any_kl_null = False
    for fmt in _E48_I1_FORMATS:
        fobj = _req_dict(sa, fmt, saw)
        fw = f"{saw}.{fmt}"
        _req_exact_keys(fobj, _E48_S0_SOFTMAX_FMT_FIELDS, fw)

        nr_blk = _req_dict(fobj, "key_norm_ratio_hat_over_true", fw)
        _req_exact_keys(nr_blk, _QUANTILE_FIELDS, f"{fw}.key_norm_ratio_hat_over_true")
        nr_s, _ = _validate_quantile_block(
            nr_blk,
            f"{fw}.key_norm_ratio_hat_over_true",
            expected_n=exp_nr_n,
            lo=0.1,
            hi=10.0,
            holds=holds,
            moment_hold_code=moment_hold,
        )
        if nr_s is None:
            _fail("BAD_TYPE", f"{fw}.key_norm_ratio_hat_over_true: null")
        norm_stats[fmt] = nr_s

        sp_blk = _req_dict(fobj, "max_logit_spike_quant_region", fw)
        _req_exact_keys(sp_blk, _QUANTILE_FIELDS, f"{fw}.max_logit_spike_quant_region")
        _validate_quantile_block(
            sp_blk,
            f"{fw}.max_logit_spike_quant_region",
            expected_n=exp_q_n,
            lo=-1e4,
            hi=1e4,
            holds=holds,
            moment_hold_code=moment_hold,
        )

        kl_blk = _req_dict(fobj, "attn_kl_div", fw)
        _req_exact_keys(kl_blk, _QUANTILE_FIELDS, f"{fw}.attn_kl_div")
        _, kl_is_null = _validate_quantile_block(
            kl_blk,
            f"{fw}.attn_kl_div",
            expected_n=exp_q_n,
            allow_all_null=True,
            lo=0.0,
            hi=1e4,
            holds=holds,
            moment_hold_code=moment_hold,
        )
        all_kl_null = all_kl_null and kl_is_null
        any_kl_null = any_kl_null or kl_is_null

        l_std = _req_float(fobj, "logit_err_std_mean_across_layers", fw, lo=0.0, hi=1e4)
        l_p999 = _req_float(
            fobj, "logit_err_p999_abs_mean_across_layers", fw, lo=0.0, hi=1e4
        )
        l_max = _req_float(fobj, "logit_err_max_abs_across_layers", fw, lo=0.0, hi=1e5)
        if l_p999 > l_max + 1e-4:
            _fail("BAD_RANGE", f"{fw}: logit_err_p999={l_p999} > max={l_max}")
        _req_float(fobj, "attn_argmax_flip_rate_mean", fw, lo=0.0, hi=1.0)
        logit_stds[fmt] = l_std

    if any_kl_null and not all_kl_null:
        _fail("BAD_TYPE", f"{saw}: inconsistent attn_kl_div nullness across formats")

    raw_nr_std = norm_stats["i1_uip_raw"]["std"]
    eb50_nr_std = norm_stats["i1_uip_eb50"]["std"]
    eb50_nr_max = norm_stats["i1_uip_eb50"]["max"]
    collapse_x = raw_nr_std / eb50_nr_std if eb50_nr_std > 0.0 else 0.0
    if eb50_nr_max > SQRT_PI_OVER_2 + 0.02 or collapse_x < 25.0:
        holds.append(f"E48_{spec.tag}_S0_EB50_NORM_COLLAPSE_FAILED")

    obs_raw_std = logit_stds["i1_uip_raw"]
    rel_err = abs(obs_raw_std / pred_noise - 1.0)
    match_pct = (1.0 - rel_err) * 100.0
    if rel_err > 0.05:
        holds.append(f"E48_{spec.tag}_S0_ORTHO_NOISE_LAW_FAILED")

    return {
        "q_rms": q_rms,
        "k_mc_rms": k_rms,
        "pred_ortho_std": pred_noise,
        "obs_uip_raw_logit_std": obs_raw_std,
        "ortho_match_pct": round(match_pct, 4),
        "raw_norm_std": raw_nr_std,
        "eb50_norm_std": eb50_nr_std,
        "eb50_norm_max": eb50_nr_max,
        "eb50_norm_std_collapse_x": round(collapse_x, 4),
        "attn_kl_div_all_null": all_kl_null,
    }


def _validate_e48_hypotheses(
    hv: Mapping[str, Any],
    parsed_models: Mapping[str, dict[str, Any]],
    holds: list[str],
) -> dict[str, Any]:
    where = "$e48.hypothesis_verdicts"
    _req_exact_keys(hv, _E48_HV_TOP_FIELDS, where)
    m1 = parsed_models["llama32_1b_d64"]
    m2 = parsed_models["qwen25_1p5b_hkv2"]
    m3 = parsed_models["llama32_3b_d128_hkv8"]

    # H1
    h1 = _req_dict(hv, "H1_d64_llama32_1b_rescue", where)
    h1w = f"{where}.H1_d64_llama32_1b_rescue"
    _req_exact_keys(h1, _E48_H1_FIELDS, h1w)
    h1_verdict = _req_str(h1, "verdict", h1w)
    m1_s1m, m1_s1c = m1["s1_methods"], m1["s1_contrasts"]
    m1_s2c, m1_s2m = m1["s2_comb"], m1["s2_mcn"]
    if m1["s2_skipped"]:
        _fail("ARITHMETIC_MISMATCH", f"{h1w}: Model 1 Suite 2 skipped unexpectedly")

    raw_ppl = float(m1_s1m["k1v1_uip_raw"]["ppl"])
    l2_ppl = float(m1_s1m["k1v1_l2"]["ppl"])
    raw_niah = _exact_rate(m1_s2c["k1v1_uip_raw"])
    l2_niah = _exact_rate(m1_s2c["k1v1_l2"])
    _check_close(
        f"{h1w}.baseline_uip_raw_ppl",
        _req_float(h1, "baseline_uip_raw_ppl", h1w, lo=1.0),
        raw_ppl,
        abs_tol=1e-2,
        rel_tol=1e-4,
    )
    _check_close(
        f"{h1w}.baseline_l2_ppl",
        _req_float(h1, "baseline_l2_ppl", h1w, lo=1.0),
        l2_ppl,
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        f"{h1w}.baseline_uip_raw_niah",
        _req_float(h1, "baseline_uip_raw_niah", h1w, lo=0.0, hi=1.0),
        raw_niah,
        abs_tol=2e-6,
    )
    _check_close(
        f"{h1w}.baseline_l2_niah",
        _req_float(h1, "baseline_l2_niah", h1w, lo=0.0, hi=1.0),
        l2_niah,
        abs_tol=2e-6,
    )

    pe = _req_dict(h1, "per_estimator", h1w)
    _req_exact_keys(
        pe, frozenset(e for e, _ in _E48_H1_EST_SPEC), f"{h1w}.per_estimator"
    )
    recomp_pe: dict[str, dict[str, bool]] = {}
    for est, ckey in _E48_H1_EST_SPEC:
        eo = _req_dict(pe, est, f"{h1w}.per_estimator")
        ew = f"{h1w}.per_estimator.{est}"
        _req_exact_keys(eo, _E48_H1_EST_FIELDS, ew)
        exp_ppl = float(m1_s1m[est]["ppl"])
        exp_nr = _exact_rate(m1_s2c[est])
        exp_ex = f"{int(m1_s2c[est]['exact_matches'])}/{int(m1_s2c[est]['total'])}"
        _check_close(
            f"{ew}.ppl",
            _req_float(eo, "ppl", ew, lo=1.0),
            exp_ppl,
            abs_tol=1e-2,
            rel_tol=1e-4,
        )
        _check_close(
            f"{ew}.niah_rate",
            _req_float(eo, "niah_rate", ew, lo=0.0, hi=1.0),
            exp_nr,
            abs_tol=2e-6,
        )
        if _req_str(eo, "niah_exact", ew) != exp_ex:
            _fail("ARITHMETIC_MISMATCH", f"{ew}.niah_exact != {exp_ex!r}")
        exp_ppl_r = (exp_ppl < 25.0) and (
            m1_s1c[ckey]["window_ci95_verdict"] == "A_BETTER"
        )
        exp_niah_r = (
            100 * int(m1_s2c[est]["exact_matches"])
            >= 100 * int(m1_s2c["k1v1_uip_raw"]["exact_matches"])
            + 15 * int(m1_s2c[est]["total"])
        ) and (_exact_mcnemar_from_bucket(m1_s2m[ckey]["combined"]) < 0.05)
        exp_both_r = exp_ppl_r and exp_niah_r
        if (
            _req_bool(eo, "ppl_rescued_lt25_and_sig", ew) != exp_ppl_r
            or _req_bool(eo, "niah_rescued_ge15pp_and_sig", ew) != exp_niah_r
            or _req_bool(eo, "both_rescued", ew) != exp_both_r
        ):
            _fail("ARITHMETIC_MISMATCH", f"{ew}: rescue flags disagree with suites")
        recomp_pe[est] = {"ppl_r": exp_ppl_r, "both_r": exp_both_r}

    primary_three = ("k1v1_uip_det", "k1v1_uip_eb50", "k1v1_uip_clip180")
    alpha_three = ("k1v1_uip_alpha75", "k1v1_uip_alpha50", "k1v1_uip_alpha25")
    if any(recomp_pe[e]["both_r"] for e in primary_three):
        exp_h1_v = "PASS"
    elif any(recomp_pe[e]["both_r"] for e in alpha_three):
        exp_h1_v = "PARTIAL_DAMPED_GAIN_RESCUES_NOT_FULL_UIP"
    elif any(recomp_pe[e]["ppl_r"] for e in primary_three + alpha_three):
        exp_h1_v = "PARTIAL_PPL_RESCUED_ONLY_NIAH_UNRESCUED"
    else:
        exp_h1_v = "FAIL"
    if h1_verdict != exp_h1_v:
        _fail("ARITHMETIC_MISMATCH", f"{h1w}.verdict={h1_verdict!r} != {exp_h1_v!r}")

    # H3
    h3 = _req_dict(hv, "H3_d64_k2v2_uip_det_vs_raw", where)
    h3w = f"{where}.H3_d64_k2v2_uip_det_vs_raw"
    _req_exact_keys(h3, _E48_H3_FIELDS, h3w)
    h3_verdict = _req_str(h3, "verdict", h3w)
    k2_raw = float(m1_s1m["k2v2_uip_raw"]["ppl"])
    k2_det = float(m1_s1m["k2v2_uip_det"]["ppl"])
    k2_c = m1_s1c["k2v2_uip_det_vs_raw"]
    _check_close(
        f"{h3w}.k2v2_uip_raw_ppl",
        _req_float(h3, "k2v2_uip_raw_ppl", h3w, lo=1.0),
        k2_raw,
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        f"{h3w}.k2v2_uip_det_ppl",
        _req_float(h3, "k2v2_uip_det_ppl", h3w, lo=1.0),
        k2_det,
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        f"{h3w}.delta_nll",
        _req_float(h3, "delta_nll", h3w, lo=-50.0, hi=50.0),
        float(k2_c["delta_nll_a_minus_b"]),
        abs_tol=1e-5,
    )
    h3_lo, h3_hi = _check_ci_pair(h3.get("window_ci95"), f"{h3w}.window_ci95")
    c_lo, c_hi = _check_ci_pair(k2_c["window_boot_ci95"], f"{h3w}.src_ci")
    _check_close(f"{h3w}.ci_lo", h3_lo, c_lo, abs_tol=1e-6)
    _check_close(f"{h3w}.ci_hi", h3_hi, c_hi, abs_tol=1e-6)
    if (
        _req_str(h3, "window_ci95_verdict", h3w) != k2_c["window_ci95_verdict"]
        or _req_str(h3, "token_ci95_verdict", h3w) != k2_c["token_ci95_verdict"]
    ):
        _fail("ARITHMETIC_MISMATCH", f"{h3w}: CI verdict disagrees with Suite 1")
    exp_h3_v = (
        "PASS"
        if k2_c["window_ci95_verdict"] == "A_BETTER"
        else ("DIRECTIONAL_CI_CROSSES_ZERO" if k2_det < k2_raw else "FAIL")
    )
    if h3_verdict != exp_h3_v:
        _fail("ARITHMETIC_MISMATCH", f"{h3w}.verdict={h3_verdict!r} != {exp_h3_v!r}")

    # H2
    h2 = _req_dict(hv, "H2_qwen_hkv2_and_llama3b_preservation", where)
    h2w = f"{where}.H2_qwen_hkv2_and_llama3b_preservation"
    _req_exact_keys(h2, frozenset({"qwen25_1p5b", "llama32_3b"}), h2w)

    hq = _req_dict(h2, "qwen25_1p5b", h2w)
    hqw = f"{h2w}.qwen25_1p5b"
    _req_exact_keys(hq, _E48_H2_QWEN_FIELDS, hqw)
    if m2["s2_skipped"]:
        _fail("ARITHMETIC_MISMATCH", f"{hqw}: Model 2 Suite 2 skipped unexpectedly")
    m2_s1m, m2_s2c, m2_s2m = m2["s1_methods"], m2["s2_comb"], m2["s2_mcn"]
    for hkey, mname in (
        ("l2_ppl", "k1v1_l2"),
        ("uip_raw_ppl", "k1v1_uip_raw"),
        ("uip_det_ppl", "k1v1_uip_det"),
        ("uip_eb50_ppl", "k1v1_uip_eb50"),
        ("uip_alpha75_ppl", "k1v1_uip_alpha75"),
        ("uip_alpha50_ppl", "k1v1_uip_alpha50"),
    ):
        _check_close(
            f"{hqw}.{hkey}",
            _req_float(hq, hkey, hqw, lo=1.0),
            float(m2_s1m[mname]["ppl"]),
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
    for hkey, mname in (
        ("uip_raw_niah", "k1v1_uip_raw"),
        ("uip_det_niah", "k1v1_uip_det"),
        ("uip_eb50_niah", "k1v1_uip_eb50"),
        ("uip_alpha75_niah", "k1v1_uip_alpha75"),
        ("uip_alpha50_niah", "k1v1_uip_alpha50"),
    ):
        _check_close(
            f"{hqw}.{hkey}",
            _req_float(hq, hkey, hqw, lo=0.0, hi=1.0),
            _exact_rate(m2_s2c[mname]),
            abs_tol=2e-6,
        )
    _check_mcnemar_prob_match(
        f"{hqw}.det_vs_raw_mcnemar_p",
        _req_float(hq, "det_vs_raw_mcnemar_p", hqw, lo=0.0, hi=1.0),
        _exact_mcnemar_from_bucket(m2_s2m["uip_det_vs_uip_raw"]["combined"]),
        holds=holds,
        hold_code="E48_M2_S2_MCNEMAR_PRECISION_MISMATCH",
    )
    _check_mcnemar_prob_match(
        f"{hqw}.eb50_vs_raw_mcnemar_p",
        _req_float(hq, "eb50_vs_raw_mcnemar_p", hqw, lo=0.0, hi=1.0),
        _exact_mcnemar_from_bucket(m2_s2m["uip_eb50_vs_uip_raw"]["combined"]),
        holds=holds,
        hold_code="E48_M2_S2_MCNEMAR_PRECISION_MISMATCH",
    )

    hl = _req_dict(h2, "llama32_3b", h2w)
    hlw = f"{h2w}.llama32_3b"
    m3_s1m = m3["s1_methods"]
    m3_s2_skipped = bool(m3["s2_skipped"])
    _req_exact_keys(
        hl,
        _E48_H2_LLAMA3B_SKIPPED_FIELDS
        if m3_s2_skipped
        else _E48_H2_LLAMA3B_FULL_FIELDS,
        hlw,
    )
    if _req_bool(hl, "suite2_skipped", hlw) != m3_s2_skipped:
        _fail("ARITHMETIC_MISMATCH", f"{hlw}.suite2_skipped disagrees with Model 3")
    for hkey, mname in (
        ("l2_ppl", "k1v1_l2"),
        ("uip_raw_ppl", "k1v1_uip_raw"),
        ("uip_det_ppl", "k1v1_uip_det"),
        ("uip_eb50_ppl", "k1v1_uip_eb50"),
        ("uip_alpha75_ppl", "k1v1_uip_alpha75"),
    ):
        _check_close(
            f"{hlw}.{hkey}",
            _req_float(hl, hkey, hlw, lo=1.0),
            float(m3_s1m[mname]["ppl"]),
            abs_tol=1e-3,
            rel_tol=1e-4,
        )

    m3_det_pres = False
    m3_eb50_pres = False
    if not m3_s2_skipped:
        m3_s2c, m3_s2m = m3["s2_comb"], m3["s2_mcn"]
        if _req_int(hl, "trials_per_arm", hlw, lo=1) != 2 * int(m3["tpl"]):
            _fail("ARITHMETIC_MISMATCH", f"{hlw}.trials_per_arm disagrees")
        for hkey, mname in (
            ("uip_raw_niah", "k1v1_uip_raw"),
            ("uip_det_niah", "k1v1_uip_det"),
            ("uip_eb50_niah", "k1v1_uip_eb50"),
        ):
            _check_close(
                f"{hlw}.{hkey}",
                _req_float(hl, hkey, hlw, lo=0.0, hi=1.0),
                _exact_rate(m3_s2c[mname]),
                abs_tol=2e-6,
            )
        _check_mcnemar_prob_match(
            f"{hlw}.det_vs_raw_mcnemar_p",
            _req_float(hl, "det_vs_raw_mcnemar_p", hlw, lo=0.0, hi=1.0),
            _exact_mcnemar_from_bucket(m3_s2m["uip_det_vs_uip_raw"]["combined"]),
            holds=holds,
            hold_code="E48_M3_S2_MCNEMAR_PRECISION_MISMATCH",
        )
        _check_mcnemar_prob_match(
            f"{hlw}.eb50_vs_raw_mcnemar_p",
            _req_float(hl, "eb50_vs_raw_mcnemar_p", hlw, lo=0.0, hi=1.0),
            _exact_mcnemar_from_bucket(m3_s2m["uip_eb50_vs_uip_raw"]["combined"]),
            holds=holds,
            hold_code="E48_M3_S2_MCNEMAR_PRECISION_MISMATCH",
        )
        m3_raw_h = int(m3_s2c["k1v1_uip_raw"]["exact_matches"])
        m3_det_h = int(m3_s2c["k1v1_uip_det"]["exact_matches"])
        m3_eb50_h = int(m3_s2c["k1v1_uip_eb50"]["exact_matches"])
        m3_tot_n = int(m3_s2c["k1v1_uip_raw"]["total"])
        m3_det_pres = 20 * m3_det_h >= 20 * m3_raw_h - m3_tot_n
        m3_eb50_pres = 20 * m3_eb50_h >= 20 * m3_raw_h - m3_tot_n
        if (
            _req_bool(hl, "det_preserves_llama3b_niah", hlw) != m3_det_pres
            or _req_bool(hl, "eb50_preserves_llama3b_niah", hlw) != m3_eb50_pres
        ):
            _fail("ARITHMETIC_MISMATCH", f"{hlw}: preservation flags disagree")

    # E48 scientific HOLD gates
    if not (
        h1_verdict == "PARTIAL_PPL_RESCUED_ONLY_NIAH_UNRESCUED"
        and float(m1_s1m["k1v1_uip_det"]["ppl"]) > raw_ppl
        and int(m1_s2c["k1v1_uip_det"]["exact_matches"]) == 0
        and float(m1_s1m["k1v1_uip_alpha50"]["ppl"]) < l2_ppl
        and m1_s1c["uip_alpha50_vs_l2"]["window_ci95_verdict"] == "A_BETTER"
    ):
        holds.append("E48_H1_DET_FALSIFICATION_NOT_CONFIRMED")

    if not (
        h3_verdict == "DIRECTIONAL_CI_CROSSES_ZERO"
        and k2_det < k2_raw
        and k2_c["window_ci95_verdict"] == "CI_CROSSES_ZERO"
        and k2_c["token_ci95_verdict"] == "A_BETTER"
    ):
        holds.append("E48_H3_DIRECTIONAL_VERDICT_MISMATCH")

    m2_s1c = m2["s1_contrasts"]
    m3_s1c = m3["s1_contrasts"]
    if not (
        float(m1_s1m["k1v1_uip_eb50"]["ppl"]) < float(m1_s1m["k1v1_uip_raw"]["ppl"])
        and float(m1_s1m["k1v1_uip_eb50"]["ppl"]) < float(m1_s1m["k1v1_uip_det"]["ppl"])
        and m1_s1c["uip_eb50_vs_uip_raw"]["window_ci95_verdict"] == "A_BETTER"
        and m1_s1c["uip_eb50_vs_uip_det"]["window_ci95_verdict"] == "A_BETTER"
        and float(m2_s1m["k1v1_uip_eb50"]["ppl"]) < float(m2_s1m["k1v1_uip_raw"]["ppl"])
        and float(m2_s1m["k1v1_uip_eb50"]["ppl"]) < float(m2_s1m["k1v1_uip_det"]["ppl"])
        and m2_s1c["uip_eb50_vs_uip_raw"]["window_ci95_verdict"] == "A_BETTER"
        and m2_s1c["uip_eb50_vs_uip_det"]["window_ci95_verdict"] == "A_BETTER"
        and float(m3_s1m["k1v1_uip_eb50"]["ppl"]) < float(m3_s1m["k1v1_uip_raw"]["ppl"])
        and float(m3_s1m["k1v1_uip_eb50"]["ppl"]) < float(m3_s1m["k1v1_uip_det"]["ppl"])
        and m3_s1c["uip_eb50_vs_uip_raw"]["token_ci95_verdict"] == "A_BETTER"
        and m3_s1c["uip_eb50_vs_uip_det"]["window_ci95_verdict"] == "A_BETTER"
    ):
        holds.append("E48_EB50_UNIVERSAL_PPL_WIN_FAILED")

    m2_raw_n = int(m2_s2c["k1v1_uip_raw"]["exact_matches"])
    m2_a75_n = int(m2_s2c["k1v1_uip_alpha75"]["exact_matches"])
    m2_a75_p_raw = float(
        m2_s2m["uip_alpha75_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"]
    )
    m2_a75_p_l2 = float(
        m2_s2m["uip_alpha75_vs_l2"]["combined"]["p_mcnemar_exact_two_sided"]
    )
    if not (
        float(m2_s1m["k1v1_uip_alpha75"]["ppl"]) < float(m2_s1m["k1v1_l2"]["ppl"])
        and m2_s1c["uip_alpha75_vs_uip_raw"]["window_ci95_verdict"] == "A_BETTER"
        and m2_s1c["uip_alpha75_vs_l2"]["window_ci95_verdict"] == "A_BETTER"
        and m2_raw_n > 0
        and (m2_a75_n / float(m2_raw_n)) >= 2.0
        and m2_a75_p_raw < 0.05
        and m2_a75_p_l2 < 0.001
    ):
        holds.append("E48_QWEN_ALPHA75_BREAKTHROUGH_FAILED")

    if (
        m3_s2_skipped
        or not m3_det_pres
        or not m3_eb50_pres
        or 10 * int(m3["s2_comb"]["k1v1_uip_eb50"]["exact_matches"])
        < 9 * int(m3["s2_comb"]["k1v1_uip_eb50"]["total"])
        or 10 * int(m3["s2_comb"]["k1v1_uip_det"]["exact_matches"])
        < 9 * int(m3["s2_comb"]["k1v1_uip_det"]["total"])
        or float(m3_s1m["k1v1_uip_alpha75"]["ppl"])
        >= float(m3_s1m["k1v1_uip_raw"]["ppl"])
        or m3_s1c["uip_alpha75_vs_uip_raw"]["window_ci95_verdict"] != "A_BETTER"
    ):
        holds.append("E48_LLAMA3B_PRESERVATION_FAILED")

    return {
        "h1_verdict": h1_verdict,
        "h3_verdict": h3_verdict,
        "m2_alpha75_vs_raw_mcnemar_p": m2_a75_p_raw,
        "m2_alpha75_niah_gain_x": round(m2_a75_n / float(max(1, m2_raw_n)), 4),
    }


def _validate_e48_core(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None,
    expected_receipt_file_sha256: str | None,
    expected_receipt_sha256: str | None,
    expected_script_sha256: str | None,
    holds: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "E48 receipt must be a mapping")
    _scan_doc(doc, "$e48")
    _req_exact_keys(doc, _TOP_FIELDS, "$e48")

    if _req_str(doc, "experiment", "$e48") != E48_EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"unexpected E48 experiment {doc['experiment']!r}")
    ts = _req_utc(doc, "timestamp_utc", "$e48")
    script_sha = _req_sha256(doc, "script_sha256", "$e48")
    _req_str(doc, "script_sha256_source", "$e48")
    seal = _req_sha256(doc, "receipt_sha256", "$e48")
    computed_seal = canonical_sha256(doc, "receipt_sha256")
    if not hmac.compare_digest(computed_seal, seal):
        _fail("RECEIPT_SEAL_MISMATCH", f"E48 expected seal {computed_seal}, got {seal}")

    if receipt_file_sha256 is not None:
        if _SHA_RE.fullmatch(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", "invalid E48 receipt_file_sha256")
        _check_pin(
            "e48.receipt_file_sha256",
            receipt_file_sha256,
            expected_receipt_file_sha256,
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("MISSING_FILE_SHA256", "e48 receipt_file_sha256 required for pin check")
    _check_pin("e48.receipt_sha256", seal, expected_receipt_sha256)
    _check_pin("e48.script_sha256", script_sha, expected_script_sha256)

    status = _req_str(doc, "status", "$e48")
    if status != "OK":
        holds.append("E48_STATUS_NOT_OK")
    wall_s = _req_float(doc, "total_wall_s", "$e48", lo=0.01, hi=1e6)

    hw_start = _validate_hw_block(
        _req_dict(doc, "hardware_start", "$e48"),
        "$e48.hardware_start",
        holds,
        "E48_HW_START",
    )
    hw_end = _validate_hw_block(
        _req_dict(doc, "hardware_end", "$e48"),
        "$e48.hardware_end",
        holds,
        "E48_HW_END",
    )
    if (
        hw_start["gpu_name"] != hw_end["gpu_name"]
        or hw_start["driver_version"] != hw_end["driver_version"]
        or hw_start["vram_total_mib"] != hw_end["vram_total_mib"]
    ):
        holds.append("E48_HW_START_END_MISMATCH")

    sw = _validate_sw_block(
        _req_dict(doc, "software", "$e48"), "$e48.software", holds, "E48"
    )
    _validate_e48_constants(_req_dict(doc, "constants", "$e48"), "$e48.constants")
    _validate_e48_bit_exact(_req_dict(doc, "bit_exact_verification", "$e48"), holds)
    dataset = _validate_dataset_block(
        _req_dict(doc, "dataset", "$e48"), "$e48.dataset", holds, "E48"
    )

    models_obj = _req_dict(doc, "models", "$e48")
    _req_exact_keys(models_obj, frozenset(E48_MODEL_KEYS), "$e48.models")

    parsed_models: dict[str, dict[str, Any]] = {}
    models_summary: dict[str, dict[str, Any]] = {}
    prev_global_s = 0.0
    for mkey in E48_MODEL_KEYS:
        spec = _E48_MODEL_SPECS[mkey]
        m_entry = _req_dict(models_obj, mkey, "$e48.models")
        mw = f"$e48.models.{mkey}"
        _req_exact_keys(m_entry, _E48_MODEL_ENTRY_FIELDS, mw)
        meta_sum = _validate_model_meta(
            _req_dict(m_entry, "model", mw),
            spec,
            f"{mw}.model",
            holds,
            "E48",
            has_prefetch_fields=False,
        )
        s0_sum = _validate_e48_suite0(
            _req_dict(m_entry, "suite_0_tail_and_softmax_audit", mw),
            spec,
            mkey,
            holds,
        )
        s1_methods, s1_contrasts, s1_win_pfxs = _validate_suite1_common(
            _req_dict(m_entry, "suite_1_multiwindow_ppl_ci", mw),
            spec,
            _E48_METHOD_META,
            _E48_CONTRAST_CANDIDATES,
            f"{mw}.suite_1_multiwindow_ppl_ci",
            holds,
            "E48",
            has_batch_size=False,
        )
        s2_skipped, tpl, s2_comb, s2_mcn, trial_bits, _s2_prompt_pfxs = (
            _validate_suite2_common(
                _req_dict(m_entry, "suite_2_passkey_niah", mw),
                spec,
                _E48_METHOD_META,
                _E48_CONTRAST_CANDIDATES,
                f"{mw}.suite_2_passkey_niah",
                holds,
                "E48",
            )
        )
        _validate_nc_common(
            _req_dict(m_entry, "negative_controls_summary", mw),
            spec,
            s1_methods,
            s2_skipped,
            tpl,
            trial_bits,
            f"{mw}.negative_controls_summary",
            holds,
            "E48",
        )
        m_wall = _req_float(m_entry, "model_wall_s", mw, lo=0.01, hi=1e6)
        g_el = _req_float(m_entry, "global_elapsed_after_model_s", mw, lo=0.01, hi=1e6)
        if g_el + 1e-4 < prev_global_s or g_el > wall_s + 1.0:
            _fail("BAD_ORDER", f"{mw}.global_elapsed_after_model_s={g_el} invalid")
        prev_global_s = g_el

        models_summary[mkey] = {**meta_sum, "model_wall_s": m_wall}
        parsed_models[mkey] = {
            "meta": meta_sum,
            "s0": s0_sum,
            "s1_methods": s1_methods,
            "s1_contrasts": s1_contrasts,
            "s1_win_pfxs": s1_win_pfxs,
            "s2_skipped": s2_skipped,
            "tpl": tpl,
            "s2_comb": s2_comb,
            "s2_mcn": s2_mcn,
        }

    hv_sum = _validate_e48_hypotheses(
        _req_dict(doc, "hypothesis_verdicts", "$e48"), parsed_models, holds
    )
    m1 = parsed_models["llama32_1b_d64"]
    m2 = parsed_models["qwen25_1p5b_hkv2"]
    m3 = parsed_models["llama32_3b_d128_hkv8"]
    m3_tot = 0 if m3["s2_skipped"] else 2 * int(m3["tpl"])

    e48_metrics: dict[str, Any] = {
        **hv_sum,
        "suite0_attn_kl_div_all_null": all(
            bool(parsed_models[k]["s0"]["attn_kl_div_all_null"]) for k in E48_MODEL_KEYS
        ),
        "m1_pred_ortho_std": m1["s0"]["pred_ortho_std"],
        "m1_obs_uip_raw_logit_std": m1["s0"]["obs_uip_raw_logit_std"],
        "m1_ortho_match_pct": m1["s0"]["ortho_match_pct"],
        "m1_eb50_norm_std_collapse_x": m1["s0"]["eb50_norm_std_collapse_x"],
        "m1_eb50_norm_max": m1["s0"]["eb50_norm_max"],
        "m1_l2_ppl": float(m1["s1_methods"]["k1v1_l2"]["ppl"]),
        "m1_uip_raw_ppl": float(m1["s1_methods"]["k1v1_uip_raw"]["ppl"]),
        "m1_uip_det_ppl": float(m1["s1_methods"]["k1v1_uip_det"]["ppl"]),
        "m1_uip_eb50_ppl": float(m1["s1_methods"]["k1v1_uip_eb50"]["ppl"]),
        "m1_alpha75_ppl": float(m1["s1_methods"]["k1v1_uip_alpha75"]["ppl"]),
        "m1_alpha50_ppl": float(m1["s1_methods"]["k1v1_uip_alpha50"]["ppl"]),
        "m1_k2v2_raw_ppl": float(m1["s1_methods"]["k2v2_uip_raw"]["ppl"]),
        "m1_k2v2_det_ppl": float(m1["s1_methods"]["k2v2_uip_det"]["ppl"]),
        "m1_uip_raw_niah": int(m1["s2_comb"]["k1v1_uip_raw"]["exact_matches"]),
        "m1_uip_det_niah": int(m1["s2_comb"]["k1v1_uip_det"]["exact_matches"]),
        "m1_eb50_niah": int(m1["s2_comb"]["k1v1_uip_eb50"]["exact_matches"]),
        "m2_pred_ortho_std": m2["s0"]["pred_ortho_std"],
        "m2_obs_uip_raw_logit_std": m2["s0"]["obs_uip_raw_logit_std"],
        "m2_ortho_match_pct": m2["s0"]["ortho_match_pct"],
        "m2_eb50_norm_std_collapse_x": m2["s0"]["eb50_norm_std_collapse_x"],
        "m2_eb50_norm_max": m2["s0"]["eb50_norm_max"],
        "m2_l2_ppl": float(m2["s1_methods"]["k1v1_l2"]["ppl"]),
        "m2_uip_raw_ppl": float(m2["s1_methods"]["k1v1_uip_raw"]["ppl"]),
        "m2_uip_det_ppl": float(m2["s1_methods"]["k1v1_uip_det"]["ppl"]),
        "m2_uip_eb50_ppl": float(m2["s1_methods"]["k1v1_uip_eb50"]["ppl"]),
        "m2_alpha75_ppl": float(m2["s1_methods"]["k1v1_uip_alpha75"]["ppl"]),
        "m2_alpha50_ppl": float(m2["s1_methods"]["k1v1_uip_alpha50"]["ppl"]),
        "m2_uip_raw_niah": int(m2["s2_comb"]["k1v1_uip_raw"]["exact_matches"]),
        "m2_uip_det_niah": int(m2["s2_comb"]["k1v1_uip_det"]["exact_matches"]),
        "m2_eb50_niah": int(m2["s2_comb"]["k1v1_uip_eb50"]["exact_matches"]),
        "m2_alpha75_niah": int(m2["s2_comb"]["k1v1_uip_alpha75"]["exact_matches"]),
        "m2_alpha50_niah": int(m2["s2_comb"]["k1v1_uip_alpha50"]["exact_matches"]),
        "m3_pred_ortho_std": m3["s0"]["pred_ortho_std"],
        "m3_obs_uip_raw_logit_std": m3["s0"]["obs_uip_raw_logit_std"],
        "m3_ortho_match_pct": m3["s0"]["ortho_match_pct"],
        "m3_eb50_norm_std_collapse_x": m3["s0"]["eb50_norm_std_collapse_x"],
        "m3_eb50_norm_max": m3["s0"]["eb50_norm_max"],
        "m3_l2_ppl": float(m3["s1_methods"]["k1v1_l2"]["ppl"]),
        "m3_uip_raw_ppl": float(m3["s1_methods"]["k1v1_uip_raw"]["ppl"]),
        "m3_uip_det_ppl": float(m3["s1_methods"]["k1v1_uip_det"]["ppl"]),
        "m3_uip_eb50_ppl": float(m3["s1_methods"]["k1v1_uip_eb50"]["ppl"]),
        "m3_alpha75_ppl": float(m3["s1_methods"]["k1v1_uip_alpha75"]["ppl"]),
        "m3_s2_total": m3_tot,
        "m3_uip_raw_niah": (
            0
            if m3["s2_skipped"]
            else int(m3["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
        ),
        "m3_uip_det_niah": (
            0
            if m3["s2_skipped"]
            else int(m3["s2_comb"]["k1v1_uip_det"]["exact_matches"])
        ),
        "m3_eb50_niah": (
            0
            if m3["s2_skipped"]
            else int(m3["s2_comb"]["k1v1_uip_eb50"]["exact_matches"])
        ),
    }

    summary: dict[str, Any] = {
        "experiment": E48_EXPERIMENT_ID,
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
        "models": models_summary,
    }
    return summary, parsed_models, e48_metrics


# ---------------------------------------------------------------- E49 + E49b validators
def _validate_e49_constants(const: Mapping[str, Any], where: str) -> None:
    _req_exact_keys(const, _E49_CONST_FIELDS, where)
    for key, expected in (
        ("rho_sq_theory_1bit", RHO_SQ_THEORY_1BIT),
        ("inv_rho_sq_1bit_pi_over_2", INV_RHO_SQ_1BIT),
        ("sqrt_pi_over_2", SQRT_PI_OVER_2),
        ("alpha75_mult", ALPHA_75_MULT),
        ("gamma_90_exact_match_alpha75", GAMMA_90),
    ):
        _check_close(
            f"{where}.{key}",
            _req_float(const, key, where, lo=0.0, hi=10.0),
            expected,
            abs_tol=1e-4,
        )
    gg = _req_list(const, "gamma_grid", where)
    if len(gg) != len(EXPECTED_GAMMA_GRID) or any(
        isinstance(x, bool) or not isinstance(x, (int, float)) for x in gg
    ):
        _fail(
            "BAD_TYPE",
            f"{where}.gamma_grid: expected {len(EXPECTED_GAMMA_GRID)} nums",
        )
    for idx, (act, exp) in enumerate(zip(gg, EXPECTED_GAMMA_GRID, strict=True)):
        _check_close(f"{where}.gamma_grid[{idx}]", float(act), exp, abs_tol=1e-4)
    _check_rad_mask(
        const.get("rad_mask_128_hex"),
        EXPECTED_RAD_MASK_128_HEX,
        f"{where}.rad_mask_128",
    )


def _validate_e49_bit_exact(
    bev: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> None:
    _req_exact_keys(bev, _E49_BEV_FIELDS, where)
    if _req_int(bev, "head_dim", where, lo=1) != HEAD_DIM_128:
        _fail("BAD_RANGE", f"{where}.head_dim != {HEAD_DIM_128}")
    if _req_float(bev, "fwht_orthogonality_max_err", where, lo=0.0, hi=1.0) > 1e-5:
        holds.append(f"{prefix}_BEV_FWHT_ORTHO_ERR_HIGH")
    if _req_int(bev, "u1_pack_unpack_bytes_per_row", where, lo=1) != HEAD_DIM_128 // 8:
        _fail("ARITHMETIC_MISMATCH", f"{where}.u1_pack_unpack_bytes_per_row mismatch")
    if _req_int(bev, "u1_pack_unpack_max_int_err", where, lo=0) != 0:
        holds.append(f"{prefix}_BEV_PACK_ERROR_U1")
    if not _req_bool(bev, "i1_precomp_bit_exact_verified", where):
        holds.append(f"{prefix}_BEV_PRECOMP_UNVERIFIED")
    if not _req_bool(bev, "causal_kl_finite_regression_guard_verified", where):
        holds.append(f"{prefix}_BEV_CAUSAL_KL_GUARD_UNVERIFIED")
    if not _req_bool(bev, "am_gm_and_cn_bounds_verified", where):
        holds.append(f"{prefix}_BEV_AM_GM_CN_BOUND_FAILED")

    gec = _req_dict(bev, "gaussian_estimator_checks", where)
    _req_exact_keys(
        gec, frozenset(_E49_I1_FORMATS), f"{where}.gaussian_estimator_checks"
    )
    parsed_gec: dict[str, float] = {}
    for fmt in _E49_I1_FORMATS:
        fspec = _E49_I1_SPEC_MAP[fmt]
        ev = _req_dict(gec, fmt, f"{where}.gaussian_estimator_checks")
        ew = f"{where}.gaussian_estimator_checks.{fmt}"
        _req_exact_keys(ev, _E49_GAUSS_EST_FIELDS, ew)
        if _req_str(ev, "family", ew) != fspec.family:
            _fail("BAD_FORMAT", f"{ew}.family != {fspec.family!r}")
        _check_close(
            f"{ew}.gamma",
            _req_float(ev, "gamma", ew, lo=0.0, hi=2.0),
            fspec.gamma,
            abs_tol=1e-4,
        )
        ip_m = _req_float(ev, "ip_over_xx_mean", ew, lo=0.1, hi=2.0)
        _req_float(ev, "ip_over_xx_std", ew, lo=0.0, hi=1.0)
        nr_m = _req_float(ev, "norm_ratio_mean", ew, lo=0.1, hi=3.0)
        nr_s = _req_float(ev, "norm_ratio_std", ew, lo=0.0, hi=2.0)
        nr_max = _req_float(ev, "norm_ratio_max", ew, lo=0.1, hi=5.0)
        if nr_max + 1e-5 < nr_m:
            _fail("BAD_RANGE", f"{ew}: norm_ratio_max={nr_max} < mean={nr_m}")
        if fmt == "i1_uip_raw" and abs(ip_m - 1.0) > 0.005:
            holds.append(f"{prefix}_BEV_GAUSSIAN_ESTIMATOR_FAILED")
        if abs(ip_m - fspec.gamma) > 0.015:
            holds.append(f"{prefix}_BEV_GAUSSIAN_ESTIMATOR_FAILED")
        if fspec.family == "eb50" and (
            nr_max > fspec.gamma * SQRT_PI_OVER_2 + 0.015 or nr_s >= 0.002
        ):
            holds.append(f"{prefix}_BEV_AM_GM_CN_BOUND_FAILED")
        if fspec.family == "cn" and (
            abs(nr_m - fspec.gamma * SQRT_PI_OVER_2) > 0.005 or nr_s >= 0.001
        ):
            holds.append(f"{prefix}_BEV_AM_GM_CN_BOUND_FAILED")
        parsed_gec[fmt] = nr_s

    a75_s = parsed_gec["i1_alpha75"]
    eb90_s = parsed_gec["i1_eb50_g90"]
    cn90_s = parsed_gec["i1_cn_g90"]
    red_eb = _req_float(
        bev, "alpha75_to_eb50_g90_norm_std_reduction_x", where, lo=0.0, hi=1e6
    )
    red_cn = _req_float(
        bev, "alpha75_to_cn_g90_norm_std_reduction_x", where, lo=0.0, hi=1e6
    )
    _check_close(
        f"{where}.alpha75_to_eb50_g90_norm_std_reduction_x",
        red_eb,
        a75_s / max(1e-9, eb90_s),
        abs_tol=0.05,
        rel_tol=1e-3,
    )
    _check_close(
        f"{where}.alpha75_to_cn_g90_norm_std_reduction_x",
        red_cn,
        a75_s / max(1e-9, cn90_s),
        abs_tol=0.05,
        rel_tol=1e-3,
    )
    if red_eb <= 20.0 or red_cn <= 40.0:
        holds.append(f"{prefix}_BEV_NORM_STD_REDUCTION_FAILED")
    if _req_int(bev, "num_methods_verified", where, lo=0) != len(_E49_METHOD_META):
        holds.append(f"{prefix}_BEV_METHODS_COUNT_MISMATCH")


def _validate_e49_suite0(
    s0: Mapping[str, Any],
    spec: _ModelRunSpec,
    where: str,
    holds: list[str],
    prefix: str,
) -> dict[str, Any]:
    _req_exact_keys(s0, _E49_S0_FIELDS, where)
    if (
        _req_int(s0, "seq_len_audited", where, lo=1) != SUITE0_SEQ_LEN
        or _req_int(s0, "tail_queries_audited", where, lo=1) != SUITE0_TAIL_Q
        or _req_int(s0, "head_dim", where, lo=1) != spec.head_dim
        or _req_int(s0, "num_layers", where, lo=1) != spec.num_hidden_layers
        or _req_int(s0, "q_heads", where, lo=1) != spec.num_attention_heads
        or _req_int(s0, "kv_heads", where, lo=1) != spec.num_key_value_heads
    ):
        _fail("BAD_RANGE", f"{where}: architecture/audit geometry mismatch")

    q_rms = _req_float(s0, "q_rms_mean_across_layers", where, lo=1e-4, hi=1e4)
    k_rms = _req_float(s0, "k_mc_rms_mean_across_layers", where, lo=1e-4, hi=1e4)
    pred_noise = _req_float(
        s0, "pred_uip_orthogonal_logit_noise_std_mean", where, lo=1e-4, hi=1e4
    )
    approx_pred = math.sqrt(INV_RHO_SQ_1BIT - 1.0) * q_rms * k_rms
    if abs(pred_noise / approx_pred - 1.0) > 0.025:
        holds.append(f"{prefix}_{spec.tag}_S0_ORTHO_NOISE_LAW_FAILED")
    if not _req_bool(s0, "attn_kl_all_finite_verified", where):
        holds.append(f"{prefix}_{spec.tag}_S0_ATTN_KL_UNVERIFIED")
    _req_float(s0, "elapsed_s", where, lo=0.0, hi=1e5)

    exp_ratio_n = (
        spec.num_hidden_layers * spec.num_key_value_heads * SUITE0_INTERIOR_TOKS
    )
    moment_hold = f"{prefix}_{spec.tag}_S0_QUANTILE_MOMENT_INFEASIBLE"
    r1 = _req_dict(s0, "s_uip_over_s_l2_bit1", where)
    r1w = f"{where}.s_uip_over_s_l2_bit1"
    _req_exact_keys(r1, _E49_S0_R1_FIELDS, r1w)
    r1_stats, _ = _validate_quantile_block(
        r1,
        r1w,
        expected_n=exp_ratio_n,
        lo=0.5,
        hi=10.0,
        holds=holds,
        moment_hold_code=moment_hold,
    )
    if r1_stats is None:
        _fail("BAD_TYPE", f"{r1w}: null stats")
    _check_close(
        f"{r1w}.theory_ratio",
        _req_float(r1, "theory_ratio", r1w, lo=0.5, hi=3.0),
        INV_RHO_SQ_1BIT,
        abs_tol=1e-4,
    )
    f180 = _req_float(r1, "frac_gt_1p80", r1w, lo=0.0, hi=1.0)
    f200 = _req_float(r1, "frac_gt_2p00", r1w, lo=0.0, hi=1.0)
    if f200 > f180 + 1e-9:
        _fail("BAD_RANGE", f"{r1w}: tail fractions not monotone")
    if abs(r1_stats["mean"] - INV_RHO_SQ_1BIT) > 0.03:
        holds.append(f"{prefix}_{spec.tag}_S0_RATIO_MISMATCH")

    sa = _req_dict(s0, "softmax_tail_audit_1bit", where)
    saw = f"{where}.softmax_tail_audit_1bit"
    _req_exact_keys(sa, frozenset(_E49_I1_FORMATS), saw)

    exp_nr_n = spec.num_hidden_layers * spec.num_key_value_heads * SUITE0_SUBSAMPLE_TOKS
    exp_q_n = spec.num_hidden_layers * spec.num_attention_heads * SUITE0_TAIL_Q
    norm_stats: dict[str, dict[str, float]] = {}
    kl_means: dict[str, float] = {}
    logit_stds: dict[str, float] = {}
    for fmt in _E49_I1_FORMATS:
        fspec = _E49_I1_SPEC_MAP[fmt]
        fobj = _req_dict(sa, fmt, saw)
        fw = f"{saw}.{fmt}"
        _req_exact_keys(fobj, _E49_S0_SOFTMAX_FMT_FIELDS, fw)
        if _req_str(fobj, "family", fw) != fspec.family:
            _fail("BAD_FORMAT", f"{fw}.family != {fspec.family!r}")
        _check_close(
            f"{fw}.gamma",
            _req_float(fobj, "gamma", fw, lo=0.0, hi=2.0),
            fspec.gamma,
            abs_tol=1e-4,
        )

        nr_blk = _req_dict(fobj, "key_norm_ratio_hat_over_true", fw)
        _req_exact_keys(nr_blk, _QUANTILE_FIELDS, f"{fw}.key_norm_ratio_hat_over_true")
        nr_s, _ = _validate_quantile_block(
            nr_blk,
            f"{fw}.key_norm_ratio_hat_over_true",
            expected_n=exp_nr_n,
            lo=0.1,
            hi=10.0,
            holds=holds,
            moment_hold_code=moment_hold,
        )
        if nr_s is None:
            _fail("BAD_TYPE", f"{fw}.key_norm_ratio_hat_over_true: null")
        norm_stats[fmt] = nr_s

        sp_blk = _req_dict(fobj, "max_logit_spike_quant_region", fw)
        _req_exact_keys(sp_blk, _QUANTILE_FIELDS, f"{fw}.max_logit_spike_quant_region")
        _validate_quantile_block(
            sp_blk,
            f"{fw}.max_logit_spike_quant_region",
            expected_n=exp_q_n,
            lo=-1e4,
            hi=1e4,
            holds=holds,
            moment_hold_code=moment_hold,
        )

        kl_blk = _req_dict(fobj, "attn_kl_div", fw)
        _req_exact_keys(kl_blk, _QUANTILE_FIELDS, f"{fw}.attn_kl_div")
        kl_s, _ = _validate_quantile_block(
            kl_blk,
            f"{fw}.attn_kl_div",
            expected_n=exp_q_n,
            allow_all_null=False,
            null_error_code="NULL_ATTN_KL",
            lo=0.0,
            hi=1e4,
            holds=holds,
            moment_hold_code=moment_hold,
        )
        if kl_s is None:
            _fail("NULL_ATTN_KL", f"{fw}.attn_kl_div: null")
        kl_means[fmt] = kl_s["mean"]

        l_std = _req_float(fobj, "logit_err_std_mean_across_layers", fw, lo=0.0, hi=1e4)
        l_p999 = _req_float(
            fobj, "logit_err_p999_abs_mean_across_layers", fw, lo=0.0, hi=1e4
        )
        l_max = _req_float(fobj, "logit_err_max_abs_across_layers", fw, lo=0.0, hi=1e5)
        if l_p999 > l_max + 1e-4:
            _fail("BAD_RANGE", f"{fw}: logit_err_p999={l_p999} > max={l_max}")
        _req_float(fobj, "attn_argmax_flip_rate_mean", fw, lo=0.0, hi=1.0)
        logit_stds[fmt] = l_std

        if fspec.family == "eb50" and (
            nr_s["max"] > fspec.gamma * SQRT_PI_OVER_2 + 0.02 or nr_s["std"] >= 0.002
        ):
            holds.append(f"{prefix}_{spec.tag}_S0_EB50_CN_NORM_COLLAPSE_FAILED")
        if fspec.family == "cn" and (
            abs(nr_s["mean"] - fspec.gamma * SQRT_PI_OVER_2) > 0.005
            or nr_s["std"] >= 0.001
        ):
            holds.append(f"{prefix}_{spec.tag}_S0_EB50_CN_NORM_COLLAPSE_FAILED")

    gp = _req_dict(s0, "gamma_predictions", where)
    gpw = f"{where}.gamma_predictions"
    _req_exact_keys(gp, _E49_S0_GAMMA_PRED_FIELDS, gpw)
    gp_sigma = _req_float(gp, "sigma_perp_at_gamma1_mean", gpw, lo=1e-4, hi=1e4)
    _check_close(f"{gpw}.sigma_perp", gp_sigma, pred_noise, abs_tol=1e-4)
    v_sig = _req_float(gp, "fisher_v_sig_mean", gpw, lo=1e-6, hi=1e6)
    v_noise = _req_float(gp, "fisher_v_noise_mean", gpw, lo=0.0, hi=1e6)
    rem_de = _req_float(gp, "rem_delta_eff_mean", gpw, lo=0.0, hi=1e6)
    _req_float(gp, "mean_quant_region_attn_mass", gpw, lo=0.0, hi=1.0)
    g_fk = _req_float(gp, "gamma_pred_fisher_kl", gpw, lo=0.0, hi=1.0)
    g_rem = _req_float(gp, "gamma_pred_rem_margin", gpw, lo=0.0, hi=1.0)
    _check_close(
        f"{gpw}.gamma_pred_fisher_kl",
        g_fk,
        v_sig / max(1e-9, v_sig + v_noise),
        abs_tol=1e-4,
    )
    _check_close(
        f"{gpw}.gamma_pred_rem_margin",
        g_rem,
        min(1.0, max(RHO_SQ_THEORY_1BIT, rem_de / max(1e-9, gp_sigma * gp_sigma))),
        abs_tol=1e-4,
    )
    exp_best_cn = min(_CN_KL_GRID_FMTS, key=lambda f: kl_means[f])
    exp_best_eb = min(_EB50_KL_GRID_FMTS, key=lambda f: kl_means[f])
    if _req_str(gp, "gamma_pred_s0_kl_argmin_cn_fmt", gpw) != exp_best_cn:
        _fail("ARITHMETIC_MISMATCH", f"{gpw}.gamma_pred_s0_kl_argmin_cn_fmt mismatch")
    if _req_str(gp, "gamma_pred_s0_kl_argmin_eb50_fmt", gpw) != exp_best_eb:
        _fail("ARITHMETIC_MISMATCH", f"{gpw}.gamma_pred_s0_kl_argmin_eb50_fmt mismatch")
    _check_close(
        f"{gpw}.gamma_pred_s0_kl_argmin_cn_gamma",
        _req_float(gp, "gamma_pred_s0_kl_argmin_cn_gamma", gpw, lo=0.0, hi=1.5),
        _E49_I1_SPEC_MAP[exp_best_cn].gamma,
        abs_tol=1e-4,
    )
    _check_close(
        f"{gpw}.gamma_pred_s0_kl_argmin_eb50_gamma",
        _req_float(gp, "gamma_pred_s0_kl_argmin_eb50_gamma", gpw, lo=0.0, hi=1.5),
        _E49_I1_SPEC_MAP[exp_best_eb].gamma,
        abs_tol=1e-4,
    )

    a75_std = norm_stats["i1_alpha75"]["std"]
    eb90_std = norm_stats["i1_eb50_g90"]["std"]
    cn90_std = norm_stats["i1_cn_g90"]["std"]
    eb90_collapse_x = a75_std / eb90_std if eb90_std > 0.0 else 0.0
    cn90_collapse_x = a75_std / cn90_std if cn90_std > 0.0 else 0.0
    if eb90_collapse_x < 25.0 or cn90_collapse_x < 50.0:
        holds.append(f"{prefix}_{spec.tag}_S0_EB50_CN_NORM_COLLAPSE_FAILED")

    obs_raw_std = logit_stds["i1_uip_raw"]
    rel_err = abs(obs_raw_std / pred_noise - 1.0)
    match_pct = (1.0 - rel_err) * 100.0
    if rel_err > 0.05:
        holds.append(f"{prefix}_{spec.tag}_S0_ORTHO_NOISE_LAW_FAILED")

    if not (
        kl_means["i1_eb50_g90"] < kl_means["i1_alpha75"]
        and kl_means["i1_cn_g90"] < kl_means["i1_alpha75"]
    ):
        holds.append(f"{prefix}_{spec.tag}_S0_ALPHA75_KL_NOT_BEATEN")

    return {
        "q_rms": q_rms,
        "k_mc_rms": k_rms,
        "sigma_perp": pred_noise,
        "obs_uip_raw_logit_std": obs_raw_std,
        "ortho_match_pct": round(match_pct, 4),
        "gamma_pred_fisher_kl": g_fk,
        "a75_to_eb90_collapse_x": round(eb90_collapse_x, 4),
        "a75_to_cn90_collapse_x": round(cn90_collapse_x, 4),
        "kl_alpha75": kl_means["i1_alpha75"],
        "kl_eb50_g90": kl_means["i1_eb50_g90"],
        "kl_cn_g90": kl_means["i1_cn_g90"],
    }


def _validate_e49_shell(
    doc: Mapping[str, Any],
    *,
    root_name: str,
    expected_experiment: str,
    prefix: str,
    model_keys: tuple[str, ...],
    run_specs: Mapping[str, _ModelRunSpec],
    receipt_file_sha256: str | None,
    expected_receipt_file_sha256: str | None,
    expected_receipt_sha256: str | None,
    expected_script_sha256: str | None,
    holds: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", f"{root_name} receipt must be a mapping")
    _scan_doc(doc, root_name)
    _req_exact_keys(doc, _TOP_FIELDS, root_name)

    if _req_str(doc, "experiment", root_name) != expected_experiment:
        _fail(
            "BAD_EXPERIMENT",
            f"{root_name}: unexpected experiment {doc['experiment']!r}",
        )
    ts = _req_utc(doc, "timestamp_utc", root_name)
    script_sha = _req_sha256(doc, "script_sha256", root_name)
    _req_str(doc, "script_sha256_source", root_name)
    seal = _req_sha256(doc, "receipt_sha256", root_name)
    computed_seal = canonical_sha256(doc, "receipt_sha256")
    if not hmac.compare_digest(computed_seal, seal):
        _fail(
            "RECEIPT_SEAL_MISMATCH",
            f"{root_name}: expected seal {computed_seal}, got {seal}",
        )

    if receipt_file_sha256 is not None:
        if _SHA_RE.fullmatch(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", f"{root_name}: invalid receipt_file_sha256")
        _check_pin(
            f"{root_name}.receipt_file_sha256",
            receipt_file_sha256,
            expected_receipt_file_sha256,
        )
    elif expected_receipt_file_sha256 is not None:
        _fail(
            "MISSING_FILE_SHA256",
            f"{root_name}: receipt_file_sha256 required for pin check",
        )
    _check_pin(f"{root_name}.receipt_sha256", seal, expected_receipt_sha256)
    _check_pin(f"{root_name}.script_sha256", script_sha, expected_script_sha256)

    status = _req_str(doc, "status", root_name)
    if status != "OK":
        holds.append(f"{prefix}_STATUS_NOT_OK")
    wall_s = _req_float(doc, "total_wall_s", root_name, lo=0.01, hi=1e6)

    hw_start = _validate_hw_block(
        _req_dict(doc, "hardware_start", root_name),
        f"{root_name}.hardware_start",
        holds,
        f"{prefix}_HW_START",
    )
    hw_end = _validate_hw_block(
        _req_dict(doc, "hardware_end", root_name),
        f"{root_name}.hardware_end",
        holds,
        f"{prefix}_HW_END",
    )
    if (
        hw_start["gpu_name"] != hw_end["gpu_name"]
        or hw_start["driver_version"] != hw_end["driver_version"]
        or hw_start["vram_total_mib"] != hw_end["vram_total_mib"]
    ):
        holds.append(f"{prefix}_HW_START_END_MISMATCH")

    sw = _validate_sw_block(
        _req_dict(doc, "software", root_name), f"{root_name}.software", holds, prefix
    )
    _validate_e49_constants(
        _req_dict(doc, "constants", root_name), f"{root_name}.constants"
    )
    _validate_e49_bit_exact(
        _req_dict(doc, "bit_exact_verification", root_name),
        f"{root_name}.bit_exact_verification",
        holds,
        prefix,
    )
    dataset = _validate_dataset_block(
        _req_dict(doc, "dataset", root_name), f"{root_name}.dataset", holds, prefix
    )

    models_obj = _req_dict(doc, "models", root_name)
    _req_exact_keys(models_obj, frozenset(model_keys), f"{root_name}.models")

    parsed_models: dict[str, dict[str, Any]] = {}
    models_summary: dict[str, dict[str, Any]] = {}
    prev_global_s = 0.0
    for mkey in model_keys:
        spec = run_specs[mkey]
        m_entry = _req_dict(models_obj, mkey, f"{root_name}.models")
        mw = f"{root_name}.models.{mkey}"
        _req_exact_keys(m_entry, _E49_MODEL_ENTRY_FIELDS, mw)
        meta_sum = _validate_model_meta(
            _req_dict(m_entry, "model", mw),
            spec,
            f"{mw}.model",
            holds,
            prefix,
            has_prefetch_fields=True,
        )
        s0_sum = _validate_e49_suite0(
            _req_dict(m_entry, "suite_0_geometry_kl_and_gamma_pred", mw),
            spec,
            f"{mw}.suite_0_geometry_kl_and_gamma_pred",
            holds,
            prefix,
        )
        s1_methods, s1_contrasts, s1_win_pfxs = _validate_suite1_common(
            _req_dict(m_entry, "suite_1_multiwindow_ppl_ci", mw),
            spec,
            _E49_METHOD_META,
            _E49_CONTRAST_CANDIDATES,
            f"{mw}.suite_1_multiwindow_ppl_ci",
            holds,
            prefix,
            has_batch_size=True,
        )
        s2_skipped, tpl, s2_comb, s2_mcn, trial_bits, s2_prompt_pfxs = (
            _validate_suite2_common(
                _req_dict(m_entry, "suite_2_passkey_niah", mw),
                spec,
                _E49_METHOD_META,
                _E49_CONTRAST_CANDIDATES,
                f"{mw}.suite_2_passkey_niah",
                holds,
                prefix,
            )
        )
        _validate_nc_common(
            _req_dict(m_entry, "negative_controls_summary", mw),
            spec,
            s1_methods,
            s2_skipped,
            tpl,
            trial_bits,
            f"{mw}.negative_controls_summary",
            holds,
            prefix,
        )
        m_wall = _req_float(m_entry, "model_wall_s", mw, lo=0.01, hi=1e6)
        g_el = _req_float(m_entry, "global_elapsed_after_model_s", mw, lo=0.01, hi=1e6)
        if g_el + 1e-4 < prev_global_s or g_el > wall_s + 1.0:
            _fail("BAD_ORDER", f"{mw}.global_elapsed_after_model_s={g_el} invalid")
        prev_global_s = g_el

        models_summary[mkey] = {**meta_sum, "model_wall_s": m_wall}
        parsed_models[mkey] = {
            "meta": meta_sum,
            "s0": s0_sum,
            "s1_methods": s1_methods,
            "s1_contrasts": s1_contrasts,
            "s1_win_pfxs": s1_win_pfxs,
            "s2_skipped": s2_skipped,
            "tpl": tpl,
            "s2_comb": s2_comb,
            "s2_mcn": s2_mcn,
            "s2_prompt_pfxs": s2_prompt_pfxs,
        }

    summary = {
        "experiment": expected_experiment,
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
        "models": models_summary,
    }
    return summary, parsed_models


def _validate_e49_main_hypotheses(
    hv: Mapping[str, Any],
    parsed_models: Mapping[str, dict[str, Any]],
    holds: list[str],
) -> dict[str, Any]:
    where = "$e49.hypothesis_verdicts"
    _req_exact_keys(hv, _E49_MAIN_HV_TOP_FIELDS, where)

    # H1
    h1 = _req_dict(hv, "H1_pareto_vs_uip_raw_all_3_models", where)
    h1w = f"{where}.H1_pareto_vs_uip_raw_all_3_models"
    _req_exact_keys(h1, _E49_H1_TOP_FIELDS, h1w)
    h1_verdict = _req_str(h1, "verdict", h1w)
    h1_pm = _req_dict(h1, "per_model", h1w)
    _req_exact_keys(h1_pm, frozenset(E49_MODEL_KEYS), f"{h1w}.per_model")

    recomp_pareto: dict[str, dict[str, bool]] = {}
    for mk in E49_MODEL_KEYS:
        m = parsed_models[mk]
        s1m, s1c = m["s1_methods"], m["s1_contrasts"]
        s2_ok = not bool(m["s2_skipped"])
        s2c, s2mc = m["s2_comb"], m["s2_mcn"]
        mobj = _req_dict(h1_pm, mk, f"{h1w}.per_model")
        mw = f"{h1w}.per_model.{mk}"
        _req_exact_keys(mobj, frozenset(_E49_H1_PARETO_ARMS), mw)
        recomp_pareto[mk] = {}
        for arm in _E49_H1_PARETO_ARMS:
            aobj = _req_dict(mobj, arm, mw)
            aw = f"{mw}.{arm}"
            _req_exact_keys(aobj, _E49_H1_ARM_FIELDS, aw)
            ckey = f"{arm.replace('k1v1_', '')}_vs_uip_raw"
            exp_ppl = float(s1m[arm]["ppl"])
            exp_raw_ppl = float(s1m["k1v1_uip_raw"]["ppl"])
            exp_ppl_sig = s1c[ckey]["window_ci95_verdict"] == "A_BETTER"
            _check_close(
                f"{aw}.ppl",
                _req_float(aobj, "ppl", aw, lo=1.0),
                exp_ppl,
                abs_tol=1e-3,
                rel_tol=1e-4,
            )
            _check_close(
                f"{aw}.uip_raw_ppl",
                _req_float(aobj, "uip_raw_ppl", aw, lo=1.0),
                exp_raw_ppl,
                abs_tol=1e-3,
                rel_tol=1e-4,
            )
            if _req_bool(aobj, "ppl_sig_better_vs_raw", aw) != exp_ppl_sig:
                _fail("ARITHMETIC_MISMATCH", f"{aw}.ppl_sig_better_vs_raw disagrees")
            if s2_ok:
                exp_nr = _exact_rate(s2c[arm])
                exp_raw_nr = _exact_rate(s2c["k1v1_uip_raw"])
                exp_mc_p = _exact_mcnemar_from_bucket(s2mc[ckey]["combined"])
                exp_noninf = 1000 * int(s2c[arm]["exact_matches"]) >= 1000 * int(
                    s2c["k1v1_uip_raw"]["exact_matches"]
                ) - 35 * int(s2c[arm]["total"])
                exp_sig = (exp_nr > exp_raw_nr) and (exp_mc_p < 0.05)
                _check_close(
                    f"{aw}.niah_rate",
                    _req_float(aobj, "niah_rate", aw, lo=0.0, hi=1.0),
                    exp_nr,
                    abs_tol=2e-6,
                )
                _check_close(
                    f"{aw}.uip_raw_niah_rate",
                    _req_float(aobj, "uip_raw_niah_rate", aw, lo=0.0, hi=1.0),
                    exp_raw_nr,
                    abs_tol=2e-6,
                )
                _check_mcnemar_prob_match(
                    f"{aw}.niah_mcnemar_p_vs_raw",
                    _req_float(aobj, "niah_mcnemar_p_vs_raw", aw, lo=0.0, hi=1.0),
                    exp_mc_p,
                    holds=holds,
                    hold_code=f"E49_{_E49_MAIN_MODEL_SPECS[mk].tag}_S2_MCNEMAR_PRECISION_MISMATCH",
                )
            else:
                if (
                    aobj.get("niah_rate") is not None
                    or aobj.get("uip_raw_niah_rate") is not None
                    or aobj.get("niah_mcnemar_p_vs_raw") is not None
                ):
                    _fail(
                        "ARITHMETIC_MISMATCH",
                        f"{aw}: expected null NIAH fields when Suite 2 skipped",
                    )
                exp_noninf = False
                exp_sig = False
            exp_dom = exp_ppl_sig and exp_noninf
            if (
                _req_bool(aobj, "niah_noninferior_vs_raw", aw) != exp_noninf
                or _req_bool(aobj, "niah_sig_better_vs_raw", aw) != exp_sig
                or _req_bool(aobj, "pareto_dominates_raw", aw) != exp_dom
            ):
                _fail("ARITHMETIC_MISMATCH", f"{aw}: Pareto flags disagree")
            recomp_pareto[mk][arm] = exp_dom

    exp_eb90_all3 = all(recomp_pareto[mk]["k1v1_eb50_g90"] for mk in E49_MODEL_KEYS)
    exp_cn90_all3 = all(recomp_pareto[mk]["k1v1_cn_g90"] for mk in E49_MODEL_KEYS)
    exp_any_all3 = any(
        all(recomp_pareto[mk][arm] for mk in E49_MODEL_KEYS)
        for arm in _E49_H1_PARETO_ARMS
    )
    if (
        _req_bool(h1, "eb50_g90_dominates_all_3", h1w) != exp_eb90_all3
        or _req_bool(h1, "cn_g90_dominates_all_3", h1w) != exp_cn90_all3
    ):
        _fail("ARITHMETIC_MISMATCH", f"{h1w}: all-3 dominance booleans disagree")
    exp_h1_v = (
        "PASS"
        if (exp_eb90_all3 or exp_cn90_all3)
        else ("PARTIAL_OTHER_GAMMA" if exp_any_all3 else "FAIL")
    )
    if h1_verdict != exp_h1_v:
        _fail("ARITHMETIC_MISMATCH", f"{h1w}.verdict={h1_verdict!r} != {exp_h1_v!r}")

    # H2
    h2 = _req_dict(hv, "H2_zero_variance_dominance_over_alpha75", where)
    h2w = f"{where}.H2_zero_variance_dominance_over_alpha75"
    _req_exact_keys(h2, _E49_H2_TOP_FIELDS, h2w)
    h2_verdict = _req_str(h2, "verdict", h2w)
    h2_pm = _req_dict(h2, "per_model", h2w)
    _req_exact_keys(h2_pm, frozenset(E49_MODEL_KEYS), f"{h2w}.per_model")

    h2_eb_beats: dict[str, bool] = {}
    h2_cn_beats: dict[str, bool] = {}
    h2_eb_ppl_better: dict[str, bool] = {}
    for mk in E49_MODEL_KEYS:
        m = parsed_models[mk]
        s1m, s1c = m["s1_methods"], m["s1_contrasts"]
        s2_ok = not bool(m["s2_skipped"])
        rec = _req_dict(h2_pm, mk, f"{h2w}.per_model")
        rw = f"{h2w}.per_model.{mk}"
        _req_exact_keys(
            rec,
            _E49_H2_MODEL_FULL_FIELDS if s2_ok else _E49_H2_MODEL_SKIPPED_FIELDS,
            rw,
        )
        for hkey, mname in (
            ("alpha75_ppl", "k1v1_alpha75"),
            ("eb50_g90_ppl", "k1v1_eb50_g90"),
            ("cn_g90_ppl", "k1v1_cn_g90"),
        ):
            _check_close(
                f"{rw}.{hkey}",
                _req_float(rec, hkey, rw, lo=1.0),
                float(s1m[mname]["ppl"]),
                abs_tol=1e-3,
                rel_tol=1e-4,
            )
        for pfx, ckey in (
            ("eb50_g90_vs_alpha75", "eb50_g90_vs_alpha75"),
            ("cn_g90_vs_alpha75", "cn_g90_vs_alpha75"),
        ):
            _check_close(
                f"{rw}.{pfx}_dNLL",
                _req_float(rec, f"{pfx}_dNLL", rw, lo=-50.0, hi=50.0),
                float(s1c[ckey]["delta_nll_a_minus_b"]),
                abs_tol=1e-5,
            )
            if (
                _req_str(rec, f"{pfx}_ppl_verdict", rw)
                != s1c[ckey]["window_ci95_verdict"]
            ):
                _fail("ARITHMETIC_MISMATCH", f"{rw}.{pfx}_ppl_verdict disagrees")
        h2_eb_ppl_better[mk] = (
            s1c["eb50_g90_vs_alpha75"]["window_ci95_verdict"] == "A_BETTER"
        )
        if s2_ok:
            s2c, s2mc = m["s2_comb"], m["s2_mcn"]
            for hkey, mname in (
                ("alpha75_niah", "k1v1_alpha75"),
                ("eb50_g90_niah", "k1v1_eb50_g90"),
                ("cn_g90_niah", "k1v1_cn_g90"),
            ):
                exp_s = f"{int(s2c[mname]['exact_matches'])}/{int(s2c[mname]['total'])}"
                if _req_str(rec, hkey, rw) != exp_s:
                    _fail("ARITHMETIC_MISMATCH", f"{rw}.{hkey} != {exp_s!r}")
            for hkey, ckey in (
                ("eb50_g90_vs_alpha75_mcnemar_p", "eb50_g90_vs_alpha75"),
                ("cn_g90_vs_alpha75_mcnemar_p", "cn_g90_vs_alpha75"),
            ):
                _check_mcnemar_prob_match(
                    f"{rw}.{hkey}",
                    _req_float(rec, hkey, rw, lo=0.0, hi=1.0),
                    _exact_mcnemar_from_bucket(s2mc[ckey]["combined"]),
                    holds=holds,
                    hold_code=f"E49_{_E49_MAIN_MODEL_SPECS[mk].tag}_S2_MCNEMAR_PRECISION_MISMATCH",
                )
            eb_b = s1c["eb50_g90_vs_alpha75"][
                "window_ci95_verdict"
            ] == "A_BETTER" and int(s2c["k1v1_eb50_g90"]["exact_matches"]) >= int(
                s2c["k1v1_alpha75"]["exact_matches"]
            )
            cn_b = s1c["cn_g90_vs_alpha75"][
                "window_ci95_verdict"
            ] == "A_BETTER" and int(s2c["k1v1_cn_g90"]["exact_matches"]) >= int(
                s2c["k1v1_alpha75"]["exact_matches"]
            )
            if (
                _req_bool(rec, "eb50_g90_beats_alpha75_ppl_and_ge_niah", rw) != eb_b
                or _req_bool(rec, "cn_g90_beats_alpha75_ppl_and_ge_niah", rw) != cn_b
            ):
                _fail("ARITHMETIC_MISMATCH", f"{rw}: H2 beat flags disagree")
            h2_eb_beats[mk] = eb_b
            h2_cn_beats[mk] = cn_b
        else:
            h2_eb_beats[mk] = False
            h2_cn_beats[mk] = False

    h2_all_eb = all(h2_eb_beats[mk] for mk in E49_MODEL_KEYS)
    h2_all_cn = all(h2_cn_beats[mk] for mk in E49_MODEL_KEYS)
    h2_ppl_all = all(h2_eb_ppl_better[mk] for mk in E49_MODEL_KEYS)
    exp_h2_v = (
        "PASS"
        if (h2_all_eb or h2_all_cn)
        else ("PARTIAL_PPL_ALL3" if h2_ppl_all else "PARTIAL_OR_FAIL")
    )
    if h2_verdict != exp_h2_v:
        _fail("ARITHMETIC_MISMATCH", f"{h2w}.verdict={h2_verdict!r} != {exp_h2_v!r}")

    # H3
    h3 = _req_dict(hv, "H3_qwen25_1p5b_and_3b_niah_rescue", where)
    h3w = f"{where}.H3_qwen25_1p5b_and_3b_niah_rescue"
    q15 = parsed_models["qwen25_1p5b_hkv2"]
    q3 = parsed_models["qwen25_3b_hkv2"]
    exp_h3_keys = {"verdict"}
    if not q15["s2_skipped"]:
        exp_h3_keys.add("qwen25_1p5b")
    if not q3["s2_skipped"]:
        exp_h3_keys.add("qwen25_3b")
    _req_exact_keys(h3, frozenset(exp_h3_keys), h3w)
    h3_verdict = _req_str(h3, "verdict", h3w)

    q15_pass = False
    if not q15["s2_skipped"]:
        hq15 = _req_dict(h3, "qwen25_1p5b", h3w)
        qw = f"{h3w}.qwen25_1p5b"
        _req_exact_keys(hq15, _E49_H3_Q15_FIELDS, qw)
        s1m, s2c = q15["s1_methods"], q15["s2_comb"]
        exp_best15 = max(_E49_H3_DAMPED_SEARCH_ARMS, key=lambda a: _exact_rate(s2c[a]))
        if _req_str(hq15, "best_damped_arm", qw) != exp_best15:
            _fail("ARITHMETIC_MISMATCH", f"{qw}.best_damped_arm != {exp_best15!r}")
        for hkey, arm in (
            ("best_niah_exact", exp_best15),
            ("uip_raw_niah_exact", "k1v1_uip_raw"),
            ("alpha75_niah_exact", "k1v1_alpha75"),
        ):
            exp_s = f"{int(s2c[arm]['exact_matches'])}/{int(s2c[arm]['total'])}"
            if _req_str(hq15, hkey, qw) != exp_s:
                _fail("ARITHMETIC_MISMATCH", f"{qw}.{hkey} != {exp_s!r}")
        _check_close(
            f"{qw}.best_niah_rate",
            _req_float(hq15, "best_niah_rate", qw, lo=0.0, hi=1.0),
            _exact_rate(s2c[exp_best15]),
            abs_tol=2e-6,
        )
        _check_close(
            f"{qw}.best_ppl",
            _req_float(hq15, "best_ppl", qw, lo=1.0),
            float(s1m[exp_best15]["ppl"]),
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        q15_pass = (
            100 * int(s2c[exp_best15]["exact_matches"])
            > 35 * int(s2c[exp_best15]["total"])
            and float(s1m[exp_best15]["ppl"]) < 10.56
        )
        if _req_bool(hq15, "beats_e48_35pct_niah_and_10p56_ppl", qw) != q15_pass:
            _fail("ARITHMETIC_MISMATCH", f"{qw}: beats_e48 flag disagrees")

    q3_pass = False
    if not q3["s2_skipped"]:
        hq3 = _req_dict(h3, "qwen25_3b", h3w)
        qw = f"{h3w}.qwen25_3b"
        _req_exact_keys(hq3, _E49_H3_Q3_FIELDS, qw)
        s1m, s2c, s2mc = q3["s1_methods"], q3["s2_comb"], q3["s2_mcn"]
        exp_best3 = max(_E49_H3_DAMPED_SEARCH_ARMS, key=lambda a: _exact_rate(s2c[a]))
        if _req_str(hq3, "best_damped_arm", qw) != exp_best3:
            _fail("ARITHMETIC_MISMATCH", f"{qw}.best_damped_arm != {exp_best3!r}")
        for hkey, arm in (
            ("best_niah_exact", exp_best3),
            ("uip_raw_niah_exact", "k1v1_uip_raw"),
            ("alpha75_niah_exact", "k1v1_alpha75"),
        ):
            exp_s = f"{int(s2c[arm]['exact_matches'])}/{int(s2c[arm]['total'])}"
            if _req_str(hq3, hkey, qw) != exp_s:
                _fail("ARITHMETIC_MISMATCH", f"{qw}.{hkey} != {exp_s!r}")
        _check_close(
            f"{qw}.best_niah_rate",
            _req_float(hq3, "best_niah_rate", qw, lo=0.0, hi=1.0),
            _exact_rate(s2c[exp_best3]),
            abs_tol=2e-6,
        )
        _check_close(
            f"{qw}.best_ppl",
            _req_float(hq3, "best_ppl", qw, lo=1.0),
            float(s1m[exp_best3]["ppl"]),
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        _check_close(
            f"{qw}.uip_raw_ppl",
            _req_float(hq3, "uip_raw_ppl", qw, lo=1.0),
            float(s1m["k1v1_uip_raw"]["ppl"]),
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        ckey3 = f"{exp_best3.replace('k1v1_', '')}_vs_uip_raw"
        mc_p3 = _exact_mcnemar_from_bucket(s2mc[ckey3]["combined"])
        _check_mcnemar_prob_match(
            f"{qw}.best_vs_raw_mcnemar_p",
            _req_float(hq3, "best_vs_raw_mcnemar_p", qw, lo=0.0, hi=1.0),
            mc_p3,
            holds=holds,
            hold_code="E49_M2_S2_MCNEMAR_PRECISION_MISMATCH",
        )
        q3_pass = (
            int(s2c[exp_best3]["exact_matches"])
            > int(s2c["k1v1_uip_raw"]["exact_matches"])
            and mc_p3 < 0.05
        )
        if _req_bool(hq3, "sig_rescues_qwen3b_niah", qw) != q3_pass:
            _fail("ARITHMETIC_MISMATCH", f"{qw}: sig_rescues_qwen3b_niah disagrees")

    exp_h3_v = (
        "PASS"
        if (q15_pass and q3_pass)
        else ("PARTIAL" if (q15_pass or q3_pass) else "FAIL")
    )
    if h3_verdict != exp_h3_v:
        _fail("ARITHMETIC_MISMATCH", f"{h3w}.verdict={h3_verdict!r} != {exp_h3_v!r}")

    # H4 (Main N=20)
    h4 = _req_dict(hv, "H4_llama32_3b_simultaneous_90pct_niah_and_10ppl", where)
    h4w = f"{where}.H4_llama32_3b_simultaneous_90pct_niah_and_10ppl"
    _req_exact_keys(h4, _E49_H4_MAIN_TOP_FIELDS, h4w)
    h4_verdict = _req_str(h4, "verdict", h4w)
    l3 = parsed_models["llama32_3b_d128_hkv8"]
    l3_s1m, l3_s1c = l3["s1_methods"], l3["s1_contrasts"]
    l3_s2_ok = not bool(l3["s2_skipped"])
    exp_l3_tot = 2 * int(l3["tpl"]) if l3_s2_ok else 0
    if _req_int(h4, "trials_per_arm", h4w, lo=0) != exp_l3_tot:
        _fail("ARITHMETIC_MISMATCH", f"{h4w}.trials_per_arm != {exp_l3_tot}")
    _check_close(
        f"{h4w}.uip_raw_ppl",
        _req_float(h4, "uip_raw_ppl", h4w, lo=1.0),
        float(l3_s1m["k1v1_uip_raw"]["ppl"]),
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    if l3_s2_ok:
        raw_c = l3["s2_comb"]["k1v1_uip_raw"]
        exp_raw_s = f"{int(raw_c['exact_matches'])}/{int(raw_c['total'])}"
        if _req_str(h4, "uip_raw_niah", h4w) != exp_raw_s:
            _fail("ARITHMETIC_MISMATCH", f"{h4w}.uip_raw_niah != {exp_raw_s!r}")
    elif h4.get("uip_raw_niah") is not None:
        _fail("ARITHMETIC_MISMATCH", f"{h4w}.uip_raw_niah expected null when skipped")

    h4_pa = _req_dict(h4, "per_arm", h4w)
    _req_exact_keys(h4_pa, frozenset(_E49_H4_MAIN_ARMS), f"{h4w}.per_arm")
    any_h4_pass = False
    for arm in _E49_H4_MAIN_ARMS:
        aobj = _req_dict(h4_pa, arm, f"{h4w}.per_arm")
        aw = f"{h4w}.per_arm.{arm}"
        _req_exact_keys(aobj, _E49_H4_MAIN_ARM_FIELDS, aw)
        ckey = f"{arm.replace('k1v1_', '')}_vs_uip_raw"
        exp_ppl = float(l3_s1m[arm]["ppl"])
        exp_sig = l3_s1c[ckey]["window_ci95_verdict"] == "A_BETTER"
        _check_close(
            f"{aw}.ppl",
            _req_float(aobj, "ppl", aw, lo=1.0),
            exp_ppl,
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        if _req_bool(aobj, "ppl_sig_vs_raw", aw) != exp_sig:
            _fail("ARITHMETIC_MISMATCH", f"{aw}.ppl_sig_vs_raw disagrees")
        if l3_s2_ok:
            ac = l3["s2_comb"][arm]
            ac_hits = int(ac["exact_matches"])
            ac_tot = int(ac["total"])
            exp_ex = f"{ac_hits}/{ac_tot}"
            exp_r = ac_hits / float(ac_tot)
            if _req_str(aobj, "niah_exact", aw) != exp_ex:
                _fail("ARITHMETIC_MISMATCH", f"{aw}.niah_exact != {exp_ex!r}")
            _check_close(
                f"{aw}.niah_rate",
                _req_float(aobj, "niah_rate", aw, lo=0.0, hi=1.0),
                exp_r,
                abs_tol=2e-6,
            )
            passes = (10 * ac_hits >= 9 * ac_tot) and exp_sig and exp_ppl < 10.3
        else:
            if aobj.get("niah_exact") is not None or aobj.get("niah_rate") is not None:
                _fail("ARITHMETIC_MISMATCH", f"{aw}: expected null NIAH when skipped")
            passes = False
        if _req_bool(aobj, "simultaneous_ge90pct_and_ppl_lt10p3", aw) != passes:
            _fail("ARITHMETIC_MISMATCH", f"{aw}: simultaneous flag disagrees")
        if passes:
            any_h4_pass = True

    exp_h4_v = "PASS" if any_h4_pass else "FAIL"
    if h4_verdict != exp_h4_v:
        _fail("ARITHMETIC_MISMATCH", f"{h4w}.verdict={h4_verdict!r} != {exp_h4_v!r}")

    # H5
    h5 = _req_dict(hv, "H5_cn_matches_eb50_simpler_encode", where)
    h5w = f"{where}.H5_cn_matches_eb50_simpler_encode"
    _req_exact_keys(h5, _E49_H5_TOP_FIELDS, h5w)
    h5_verdict = _req_str(h5, "verdict", h5w)
    h5_pm = _req_dict(h5, "per_model", h5w)
    _req_exact_keys(h5_pm, frozenset(E49_MODEL_KEYS), f"{h5w}.per_model")
    h5_all = True
    for mk in E49_MODEL_KEYS:
        m = parsed_models[mk]
        rec = _req_dict(h5_pm, mk, f"{h5w}.per_model")
        rw = f"{h5w}.per_model.{mk}"
        _req_exact_keys(rec, _E49_H5_MODEL_FIELDS, rw)
        exp_dnll = float(m["s1_contrasts"]["cn_g90_vs_eb50_g90"]["delta_nll_a_minus_b"])
        _check_close(
            f"{rw}.cn_g90_minus_eb50_g90_dNLL",
            _req_float(rec, "cn_g90_minus_eb50_g90_dNLL", rw, lo=-50.0, hi=50.0),
            exp_dnll,
            abs_tol=1e-5,
        )
        if not m["s2_skipped"]:
            s2c = m["s2_comb"]
            exp_dh = abs(
                int(s2c["k1v1_cn_g90"]["exact_matches"])
                - int(s2c["k1v1_eb50_g90"]["exact_matches"])
            )
            exp_tot = int(s2c["k1v1_cn_g90"]["total"])
            if (
                _req_int(rec, "abs_niah_diff_hits", rw, lo=0) != exp_dh
                or _req_int(rec, "total_trials", rw, lo=1) != exp_tot
            ):
                _fail("ARITHMETIC_MISMATCH", f"{rw}: NIAH diff/total disagrees")
            exp_ok = (abs(exp_dnll) < 0.005) and (
                exp_dh <= max(2, round(0.035 * exp_tot))
            )
        else:
            if rec.get("abs_niah_diff_hits") is not None:
                _fail("ARITHMETIC_MISMATCH", f"{rw}: expected null abs_niah_diff_hits")
            if _req_int(rec, "total_trials", rw, lo=0) != 0:
                _fail("ARITHMETIC_MISMATCH", f"{rw}: expected 0 total_trials")
            exp_ok = False
        if _req_bool(rec, "matches_within_tolerance", rw) != exp_ok:
            _fail("ARITHMETIC_MISMATCH", f"{rw}.matches_within_tolerance disagrees")
        if not exp_ok:
            h5_all = False

    exp_h5_v = "PASS" if h5_all else "PARTIAL_OR_FAIL"
    if h5_verdict != exp_h5_v:
        _fail("ARITHMETIC_MISMATCH", f"{h5w}.verdict={h5_verdict!r} != {exp_h5_v!r}")

    return {
        "h1_verdict": h1_verdict,
        "h2_verdict": h2_verdict,
        "h3_verdict": h3_verdict,
        "h4_main_verdict": h4_verdict,
        "h5_verdict": h5_verdict,
        "h1_recomp_pareto": recomp_pareto,
        "h2_eb_beats": h2_eb_beats,
        "h2_cn_beats": h2_cn_beats,
    }


def _check_mcn_bucket_match(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    where: str,
    holds: list[str],
    hold_code: str,
) -> None:
    _req_exact_keys(actual, _S2_MCN_BUCKET_FIELDS, where)
    for k in (
        "a_only_wins",
        "b_only_wins",
        "both_pass",
        "both_fail",
        "discordant_total",
    ):
        if _req_int(actual, k, where, lo=0) != int(expected[k]):
            _fail("ARITHMETIC_MISMATCH", f"{where}.{k} disagrees with Suite 2 McNemar")
    _check_mcnemar_prob_match(
        f"{where}.p_mcnemar_exact_two_sided",
        _req_float(actual, "p_mcnemar_exact_two_sided", where, lo=0.0, hi=1.0),
        _exact_mcnemar_from_bucket(expected),
        holds=holds,
        hold_code=hold_code,
    )


def _validate_e49b_hypotheses(
    hv: Mapping[str, Any],
    parsed_models: Mapping[str, dict[str, Any]],
    holds: list[str],
) -> dict[str, Any]:
    where = "$e49b.hypothesis_verdicts"
    _req_exact_keys(hv, _E49B_HV_TOP_FIELDS, where)

    h4 = _req_dict(hv, "H4_llama32_3b_full_n60_confirmation", where)
    h4w = f"{where}.H4_llama32_3b_full_n60_confirmation"
    _req_exact_keys(h4, _E49B_H4_FIELDS, h4w)
    h4_verdict = _req_str(h4, "verdict", h4w)

    l3 = parsed_models["llama32_3b_d128_hkv8"]
    if l3["s2_skipped"]:
        _fail("ARITHMETIC_MISMATCH", f"{h4w}: Supplement Suite 2 skipped unexpectedly")
    s1m, s1c = l3["s1_methods"], l3["s1_contrasts"]
    s2c, s2mc = l3["s2_comb"], l3["s2_mcn"]

    exp_tot = 2 * int(l3["tpl"])
    if _req_int(h4, "trials_per_arm", h4w, lo=1) != exp_tot:
        _fail("ARITHMETIC_MISMATCH", f"{h4w}.trials_per_arm != {exp_tot}")
    _check_close(
        f"{h4w}.uip_raw_ppl",
        _req_float(h4, "uip_raw_ppl", h4w, lo=1.0),
        float(s1m["k1v1_uip_raw"]["ppl"]),
        abs_tol=1e-5,
        rel_tol=1e-6,
    )
    raw_c = s2c["k1v1_uip_raw"]
    raw_hits = int(raw_c["exact_matches"])
    raw_tot = int(raw_c["total"])
    exp_raw_ex = f"{raw_hits}/{raw_tot}"
    if _req_str(h4, "uip_raw_niah", h4w) != exp_raw_ex:
        _fail("ARITHMETIC_MISMATCH", f"{h4w}.uip_raw_niah != {exp_raw_ex!r}")
    raw_r = raw_hits / float(raw_tot)
    _check_close(
        f"{h4w}.uip_raw_niah_rate",
        _req_float(h4, "uip_raw_niah_rate", h4w, lo=0.0, hi=1.0),
        raw_r,
        abs_tol=2e-6,
    )
    _check_close(
        f"{h4w}.cn_g95_vs_eb50_g95_dNLL",
        _req_float(h4, "cn_g95_vs_eb50_g95_dNLL", h4w, lo=-50.0, hi=50.0),
        float(s1c["cn_g95_vs_eb50_g95"]["delta_nll_a_minus_b"]),
        abs_tol=1e-5,
    )
    for hkey, ckey in (
        ("cn_g95_vs_eb50_g95_mcnemar", "cn_g95_vs_eb50_g95"),
        ("eb50_g95_vs_eb50_g90_mcnemar", "eb50_g95_vs_eb50_g90"),
        ("cn_g95_vs_cn_g90_mcnemar", "cn_g95_vs_cn_g90"),
    ):
        _check_mcn_bucket_match(
            _req_dict(h4, hkey, h4w),
            s2mc[ckey]["combined"],
            f"{h4w}.{hkey}",
            holds,
            "E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH",
        )

    pa = _req_dict(h4, "per_arm", h4w)
    _req_exact_keys(pa, frozenset(_E49B_H4_ARMS), f"{h4w}.per_arm")
    recomp_sim: dict[str, bool] = {}
    recomp_pareto: dict[str, bool] = {}
    for arm in _E49B_H4_ARMS:
        aobj = _req_dict(pa, arm, f"{h4w}.per_arm")
        aw = f"{h4w}.per_arm.{arm}"
        _req_exact_keys(aobj, _E49B_H4_ARM_FIELDS, aw)
        ckey = f"{arm.replace('k1v1_', '')}_vs_uip_raw"
        exp_ppl = float(s1m[arm]["ppl"])
        exp_dnll = float(s1c[ckey]["delta_nll_a_minus_b"])
        exp_sig = s1c[ckey]["window_ci95_verdict"] == "A_BETTER"
        ac = s2c[arm]
        ac_hits = int(ac["exact_matches"])
        ac_tot = int(ac["total"])
        exp_ex = f"{ac_hits}/{ac_tot}"
        exp_r = ac_hits / float(ac_tot)
        exp_wlo, exp_whi = wilson_ci95(ac_hits, ac_tot)
        exp_p = _exact_mcnemar_from_bucket(s2mc[ckey]["combined"])

        _check_close(
            f"{aw}.ppl",
            _req_float(aobj, "ppl", aw, lo=1.0),
            exp_ppl,
            abs_tol=1e-5,
            rel_tol=1e-6,
        )
        _check_close(
            f"{aw}.delta_nll_vs_raw",
            _req_float(aobj, "delta_nll_vs_raw", aw, lo=-50.0, hi=50.0),
            exp_dnll,
            abs_tol=1e-5,
        )
        if _req_bool(aobj, "ppl_sig_better_vs_raw", aw) != exp_sig:
            _fail("ARITHMETIC_MISMATCH", f"{aw}.ppl_sig_better_vs_raw disagrees")
        if _req_str(aobj, "niah_exact", aw) != exp_ex:
            _fail("ARITHMETIC_MISMATCH", f"{aw}.niah_exact != {exp_ex!r}")
        _check_close(
            f"{aw}.niah_rate",
            _req_float(aobj, "niah_rate", aw, lo=0.0, hi=1.0),
            exp_r,
            abs_tol=2e-6,
        )
        wlo, whi = _check_ci_pair(
            aobj.get("niah_wilson_ci95"), f"{aw}.niah_wilson_ci95"
        )
        if wlo < 0.0 or whi > 1.0:
            _fail("BAD_CI", f"{aw}.niah_wilson_ci95=[{wlo}, {whi}] outside [0, 1]")
        _check_close(f"{aw}.wlo", wlo, exp_wlo, abs_tol=1e-5)
        _check_close(f"{aw}.whi", whi, exp_whi, abs_tol=1e-5)
        _check_mcnemar_prob_match(
            f"{aw}.niah_mcnemar_p_vs_raw",
            _req_float(aobj, "niah_mcnemar_p_vs_raw", aw, lo=0.0, hi=1.0),
            exp_p,
            holds=holds,
            hold_code="E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH",
        )
        exp_sim = bool((10 * ac_hits >= 9 * ac_tot) and exp_sig and exp_ppl < 10.3)
        exp_dom = bool(exp_sig and (1000 * ac_hits >= 1000 * raw_hits - 35 * ac_tot))
        if (
            _req_bool(aobj, "simultaneous_ge90pct_and_ppl_lt10p3", aw) != exp_sim
            or _req_bool(aobj, "pareto_dominates_raw", aw) != exp_dom
        ):
            _fail("ARITHMETIC_MISMATCH", f"{aw}: H4 supplement flags disagree")
        recomp_sim[arm] = exp_sim
        recomp_pareto[arm] = exp_dom

    exp_v = (
        "PASS"
        if (recomp_sim["k1v1_eb50_g95"] or recomp_sim["k1v1_cn_g95"])
        else "PARTIAL_OR_FAIL"
    )
    if h4_verdict != exp_v:
        _fail("ARITHMETIC_MISMATCH", f"{h4w}.verdict={h4_verdict!r} != {exp_v!r}")

    return {"h4_supp_verdict": h4_verdict, "supp_pareto": recomp_pareto}


def _evaluate_e49_joint_gates(
    main_summary: Mapping[str, Any],
    supp_summary: Mapping[str, Any],
    main_models: Mapping[str, dict[str, Any]],
    supp_models: Mapping[str, dict[str, Any]],
    main_hv: Mapping[str, Any],
    supp_hv: Mapping[str, Any],
    holds: list[str],
) -> dict[str, Any]:
    m1 = main_models["qwen25_1p5b_hkv2"]
    m2 = main_models["qwen25_3b_hkv2"]
    m3_main = main_models["llama32_3b_d128_hkv8"]
    m3_supp = supp_models["llama32_3b_d128_hkv8"]

    # Cross-receipt Model 3 consistency check
    if (
        m3_main["meta"]["model_id"] != m3_supp["meta"]["model_id"]
        or m3_main["meta"]["revision_sha"] != m3_supp["meta"]["revision_sha"]
        or m3_main["s1_win_pfxs"] != m3_supp["s1_win_pfxs"]
        or abs(float(m3_main["s0"]["sigma_perp"]) - float(m3_supp["s0"]["sigma_perp"]))
        > 1e-3
        or abs(
            float(m3_main["s1_methods"]["fp16_ref"]["ppl"])
            - float(m3_supp["s1_methods"]["fp16_ref"]["ppl"])
        )
        > 1e-2
        or main_summary["dataset"] != supp_summary["dataset"]
    ):
        holds.append("E49_CROSS_RECEIPT_M3_INCONSISTENT")

    # 1. Monotonic sigma_perp & gamma*(sigma_perp) law across all 3 models
    eb_s1_grid = (
        ("k1v1_eb50_g75", GAMMA_75),
        ("k1v1_eb50_g85", GAMMA_85),
        ("k1v1_eb50_g90", GAMMA_90),
        ("k1v1_eb50_g95", GAMMA_95),
        ("k1v1_eb50_g100", GAMMA_100),
    )
    eb_s2_grid = (
        ("k1v1_eb50_g85", GAMMA_85),
        ("k1v1_eb50_g90", GAMMA_90),
        ("k1v1_eb50_g95", GAMMA_95),
    )
    best_ppl_g: dict[str, float] = {}
    best_niah_g: dict[str, float] = {}
    for mk in E49_MODEL_KEYS:
        mm = main_models[mk]
        best_ppl_g[mk] = min(
            eb_s1_grid, key=lambda x: float(mm["s1_methods"][x[0]]["ppl"])
        )[1]
        if mm["s2_skipped"]:
            best_niah_g[mk] = 0.0
        else:
            best_niah_g[mk] = max(
                eb_s2_grid,
                key=lambda x: (_exact_rate(mm["s2_comb"][x[0]]), x[1]),
            )[1]

    sig1 = float(m1["s0"]["sigma_perp"])
    sig2 = float(m2["s0"]["sigma_perp"])
    sig3 = float(m3_main["s0"]["sigma_perp"])
    fk1 = float(m1["s0"]["gamma_pred_fisher_kl"])
    fk2 = float(m2["s0"]["gamma_pred_fisher_kl"])
    fk3 = float(m3_main["s0"]["gamma_pred_fisher_kl"])
    if not (
        sig1 > sig2 > sig3
        and fk1 < fk2 < fk3
        and best_ppl_g["qwen25_1p5b_hkv2"]
        <= best_ppl_g["qwen25_3b_hkv2"]
        <= best_ppl_g["llama32_3b_d128_hkv8"]
        and best_niah_g["qwen25_1p5b_hkv2"]
        <= best_niah_g["qwen25_3b_hkv2"]
        <= best_niah_g["llama32_3b_d128_hkv8"]
        and best_niah_g["qwen25_1p5b_hkv2"] > 0.0
    ):
        holds.append("E49_MONOTONIC_SIGMA_GAMMA_LAW_FAILED")

    # 2. H1: PARTIAL_OTHER_GAMMA at gamma=0.9092; margin-based (-3.5 pp) rule at gamma=0.95
    h1_p = main_hv["h1_recomp_pareto"]
    supp_p = supp_hv["supp_pareto"]
    g95_pareto_all = (
        all(h1_p[mk]["k1v1_eb50_g95"] for mk in E49_MODEL_KEYS)
        and supp_p["k1v1_eb50_g95"]
        and supp_p["k1v1_cn_g95"]
    )
    main_eb50_g95_hold_or_beat_count = sum(
        1
        for mk in E49_MODEL_KEYS
        if not main_models[mk]["s2_skipped"]
        and int(main_models[mk]["s2_comb"]["k1v1_eb50_g95"]["exact_matches"])
        >= int(main_models[mk]["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
    )
    if not (main_hv["h1_verdict"] == "PARTIAL_OTHER_GAMMA" and g95_pareto_all):
        holds.append("E49_H1_GAMMA95_UNIVERSAL_PARETO_FAILED")

    # 3. H2: PARTIAL_OR_FAIL with high-noise Qwen2.5-1.5B win + 3/3 lower S0 KL
    s0_kl_lower_count = sum(
        1
        for mk in E49_MODEL_KEYS
        if float(main_models[mk]["s0"]["kl_eb50_g90"])
        < float(main_models[mk]["s0"]["kl_alpha75"])
        and float(main_models[mk]["s0"]["kl_cn_g90"])
        < float(main_models[mk]["s0"]["kl_alpha75"])
    )
    if not (
        main_hv["h2_verdict"] == "PARTIAL_OR_FAIL"
        and main_hv["h2_eb_beats"]["qwen25_1p5b_hkv2"]
        and main_hv["h2_cn_beats"]["qwen25_1p5b_hkv2"]
        and s0_kl_lower_count == len(E49_MODEL_KEYS)
    ):
        holds.append("E49_H2_ZERO_VAR_PARTIAL_NOT_CONFIRMED")

    # 4. H3: PARTIAL with significant NIAH rescue on BOTH Qwen2.5-3B and Qwen2.5-1.5B
    m1_tot = 0 if m1["s2_skipped"] else 2 * int(m1["tpl"])
    m2_tot = 0 if m2["s2_skipped"] else 2 * int(m2["tpl"])
    m3_main_tot = 0 if m3_main["s2_skipped"] else 2 * int(m3_main["tpl"])
    m3_supp_tot = 0 if m3_supp["s2_skipped"] else 2 * int(m3_supp["tpl"])

    m1_raw_n = (
        0 if m1["s2_skipped"] else int(m1["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
    )
    m1_eb90_n = (
        0 if m1["s2_skipped"] else int(m1["s2_comb"]["k1v1_eb50_g90"]["exact_matches"])
    )
    m1_eb90_p = (
        1.0
        if m1["s2_skipped"]
        else float(
            m1["s2_mcn"]["eb50_g90_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"]
        )
    )
    m2_raw_n = (
        0 if m2["s2_skipped"] else int(m2["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
    )
    m2_eb95_n = (
        0 if m2["s2_skipped"] else int(m2["s2_comb"]["k1v1_eb50_g95"]["exact_matches"])
    )
    m2_eb95_p = (
        1.0
        if m2["s2_skipped"]
        else float(
            m2["s2_mcn"]["eb50_g95_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"]
        )
    )
    m2_gain_x = m2_eb95_n / float(max(1, m2_raw_n))
    if not (
        main_hv["h3_verdict"] == "PARTIAL"
        and not m1["s2_skipped"]
        and not m2["s2_skipped"]
        and m2_raw_n > 0
        and m2_gain_x >= 1.5
        and m2_eb95_p < 0.05
        and m1_eb90_n > m1_raw_n
        and m1_eb90_p < 0.05
    ):
        holds.append("E49_H3_QWEN_NIAH_RESCUE_FAILED")

    # 5. H4: Main N=20 PASS honestly refined by Supplement full-N=60 PARTIAL_OR_FAIL
    m3s_raw_n = int(m3_supp["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
    m3s_eb95_n = int(m3_supp["s2_comb"]["k1v1_eb50_g95"]["exact_matches"])
    m3s_cn95_n = int(m3_supp["s2_comb"]["k1v1_cn_g95"]["exact_matches"])
    m3s_eb90_n = int(m3_supp["s2_comb"]["k1v1_eb50_g90"]["exact_matches"])
    m3s_eb95_p = float(
        m3_supp["s2_mcn"]["eb50_g95_vs_uip_raw"]["combined"][
            "p_mcnemar_exact_two_sided"
        ]
    )
    if not (
        main_hv["h4_main_verdict"] == "PASS"
        and supp_hv["h4_supp_verdict"] == "PARTIAL_OR_FAIL"
        and m3_supp_tot == 60
        and supp_p["k1v1_eb50_g95"]
        and supp_p["k1v1_cn_g95"]
        and m3s_eb95_p >= 0.05
        and m3s_eb95_n == m3s_cn95_n
        and m3s_eb95_n > m3s_eb90_n
        and float(m3_supp["s1_methods"]["k1v1_eb50_g95"]["ppl"]) < 10.3
        and float(m3_supp["s1_methods"]["k1v1_cn_g95"]["ppl"]) < 10.3
    ):
        holds.append("E49_H4_FULL_N60_HONEST_REFINEMENT_FAILED")

    # 6. H5: 0/252 discordant NIAH trials & |dNLL| < 0.005 between s_cn and s_eb50
    cn_eb_pairs: list[tuple[int, int]] = []
    for mk in E49_MODEL_KEYS:
        mm = main_models[mk]
        if not mm["s2_skipped"]:
            cb = mm["s2_mcn"]["cn_g90_vs_eb50_g90"]["combined"]
            cn_eb_pairs.append((int(cb["discordant_total"]), 2 * int(mm["tpl"])))
    for ckey in ("cn_g90_vs_eb50_g90", "cn_g95_vs_eb50_g95"):
        cb = m3_supp["s2_mcn"][ckey]["combined"]
        cn_eb_pairs.append((int(cb["discordant_total"]), m3_supp_tot))

    cn_eb_disc_total = sum(d for d, _ in cn_eb_pairs)
    cn_eb_trials_total = sum(t for _, t in cn_eb_pairs)

    cn_eb_contrasts: list[Mapping[str, Any]] = [
        main_models[mk]["s1_contrasts"][ck]
        for mk in E49_MODEL_KEYS
        for ck in ("cn_g90_vs_eb50_g90", "cn_g85_vs_eb50_g85")
    ]
    cn_eb_contrasts.extend(
        m3_supp["s1_contrasts"][ck]
        for ck in ("cn_g90_vs_eb50_g90", "cn_g95_vs_eb50_g95")
    )
    cn_eb_abs_dnlls: list[float] = [
        abs(float(cv["delta_nll_a_minus_b"])) for cv in cn_eb_contrasts
    ]
    cn_eb_ci_excl_zero_count = sum(
        1
        for cv in cn_eb_contrasts
        if not (
            float(cv["window_boot_ci95"][0]) <= 0.0 <= float(cv["window_boot_ci95"][1])
        )
    )
    cn_eb_max_abs_dnll = max(cn_eb_abs_dnlls)
    if not (
        main_hv["h5_verdict"] == "PASS"
        and cn_eb_trials_total == 252
        and cn_eb_disc_total == 0
        and cn_eb_max_abs_dnll < 0.005
    ):
        holds.append("E49_H5_CN_EB50_EQUIVALENCE_FAILED")

    all_e49_prompt_pfxs: list[str] = []
    for mk in E49_MODEL_KEYS:
        all_e49_prompt_pfxs.extend(main_models[mk]["s2_prompt_pfxs"])
    all_e49_prompt_pfxs.extend(m3_supp["s2_prompt_pfxs"])
    e49_prompt_instances_total = len(all_e49_prompt_pfxs)
    e49_distinct_prompt_hashes = len(set(all_e49_prompt_pfxs))
    m3_supp_eb95_delta_pp = (
        100.0 * (m3s_eb95_n - m3s_raw_n) / float(m3_supp_tot)
        if m3_supp_tot > 0
        else 0.0
    )

    return {
        "h1_verdict": main_hv["h1_verdict"],
        "h1_g95_pareto_all": g95_pareto_all,
        "main_eb50_g95_hold_or_beat_count": main_eb50_g95_hold_or_beat_count,
        "h2_verdict": main_hv["h2_verdict"],
        "s0_kl_lower_models_count": s0_kl_lower_count,
        "h3_verdict": main_hv["h3_verdict"],
        "h4_main_verdict": main_hv["h4_main_verdict"],
        "h4_supp_verdict": supp_hv["h4_supp_verdict"],
        "h5_verdict": main_hv["h5_verdict"],
        "attn_kl_null_count": 0,
        "cn_eb50_discordant_total": cn_eb_disc_total,
        "cn_eb50_trials_total": cn_eb_trials_total,
        "cn_eb50_max_abs_dnll": cn_eb_max_abs_dnll,
        "cn_eb50_ci_excl_zero_count": cn_eb_ci_excl_zero_count,
        "e49_prompt_instances_total": e49_prompt_instances_total,
        "e49_distinct_prompt_hashes": e49_distinct_prompt_hashes,
        "m3_supp_eb95_delta_pp": round(m3_supp_eb95_delta_pp, 4),
        "m1_sigma_perp": sig1,
        "m2_sigma_perp": sig2,
        "m3_sigma_perp": sig3,
        "m1_ortho_match_pct": m1["s0"]["ortho_match_pct"],
        "m2_ortho_match_pct": m2["s0"]["ortho_match_pct"],
        "m3_ortho_match_pct": m3_main["s0"]["ortho_match_pct"],
        "m1_gamma_pred_fisher_kl": fk1,
        "m2_gamma_pred_fisher_kl": fk2,
        "m3_gamma_pred_fisher_kl": fk3,
        "m1_best_ppl_gamma": best_ppl_g["qwen25_1p5b_hkv2"],
        "m2_best_ppl_gamma": best_ppl_g["qwen25_3b_hkv2"],
        "m3_best_ppl_gamma": best_ppl_g["llama32_3b_d128_hkv8"],
        "m1_best_niah_gamma": best_niah_g["qwen25_1p5b_hkv2"],
        "m2_best_niah_gamma": best_niah_g["qwen25_3b_hkv2"],
        "m3_best_niah_gamma": best_niah_g["llama32_3b_d128_hkv8"],
        "m1_a75_to_eb90_collapse_x": m1["s0"]["a75_to_eb90_collapse_x"],
        "m1_a75_to_cn90_collapse_x": m1["s0"]["a75_to_cn90_collapse_x"],
        "m2_a75_to_eb90_collapse_x": m2["s0"]["a75_to_eb90_collapse_x"],
        "m2_a75_to_cn90_collapse_x": m2["s0"]["a75_to_cn90_collapse_x"],
        "m3_a75_to_eb90_collapse_x": m3_main["s0"]["a75_to_eb90_collapse_x"],
        "m3_a75_to_cn90_collapse_x": m3_main["s0"]["a75_to_cn90_collapse_x"],
        "m1_uip_raw_ppl": float(m1["s1_methods"]["k1v1_uip_raw"]["ppl"]),
        "m1_alpha75_ppl": float(m1["s1_methods"]["k1v1_alpha75"]["ppl"]),
        "m1_eb50_g90_ppl": float(m1["s1_methods"]["k1v1_eb50_g90"]["ppl"]),
        "m1_cn_g90_ppl": float(m1["s1_methods"]["k1v1_cn_g90"]["ppl"]),
        "m1_eb50_g85_ppl": float(m1["s1_methods"]["k1v1_eb50_g85"]["ppl"]),
        "m1_s2_total": m1_tot,
        "m1_uip_raw_niah": m1_raw_n,
        "m1_eb50_g95_niah": (
            0
            if m1["s2_skipped"]
            else int(m1["s2_comb"]["k1v1_eb50_g95"]["exact_matches"])
        ),
        "m1_eb50_g90_niah": m1_eb90_n,
        "m1_eb50_g90_vs_raw_p": m1_eb90_p,
        "m2_uip_raw_ppl": float(m2["s1_methods"]["k1v1_uip_raw"]["ppl"]),
        "m2_eb50_g95_ppl": float(m2["s1_methods"]["k1v1_eb50_g95"]["ppl"]),
        "m2_eb50_g90_ppl": float(m2["s1_methods"]["k1v1_eb50_g90"]["ppl"]),
        "m2_cn_g90_ppl": float(m2["s1_methods"]["k1v1_cn_g90"]["ppl"]),
        "m2_s2_total": m2_tot,
        "m2_uip_raw_niah": m2_raw_n,
        "m2_eb50_g95_niah": m2_eb95_n,
        "m2_eb50_g95_vs_raw_p": m2_eb95_p,
        "m2_best_niah_gain_x": round(m2_gain_x, 4),
        "m3_main_uip_raw_ppl": float(m3_main["s1_methods"]["k1v1_uip_raw"]["ppl"]),
        "m3_main_eb50_g95_ppl": float(m3_main["s1_methods"]["k1v1_eb50_g95"]["ppl"]),
        "m3_main_s2_total": m3_main_tot,
        "m3_main_uip_raw_niah": (
            0
            if m3_main["s2_skipped"]
            else int(m3_main["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
        ),
        "m3_main_eb50_g95_niah": (
            0
            if m3_main["s2_skipped"]
            else int(m3_main["s2_comb"]["k1v1_eb50_g95"]["exact_matches"])
        ),
        "m3_supp_uip_raw_ppl": float(m3_supp["s1_methods"]["k1v1_uip_raw"]["ppl"]),
        "m3_supp_eb50_g95_ppl": float(m3_supp["s1_methods"]["k1v1_eb50_g95"]["ppl"]),
        "m3_supp_cn_g95_ppl": float(m3_supp["s1_methods"]["k1v1_cn_g95"]["ppl"]),
        "m3_supp_s2_total": m3_supp_tot,
        "m3_supp_uip_raw_niah": m3s_raw_n,
        "m3_supp_eb50_g95_niah": m3s_eb95_n,
        "m3_supp_cn_g95_niah": m3s_cn95_n,
        "m3_supp_eb50_g90_niah": m3s_eb90_n,
        "m3_supp_eb50_g95_vs_raw_p": m3s_eb95_p,
    }


# ---------------------------------------------------------------- dynamic caveats
def _collect_hw_anomalies(
    hw_blocks: Sequence[tuple[str, Mapping[str, Any]]],
    hold_set: set[str],
) -> list[str]:
    notes: list[str] = []
    for tag, hw in hw_blocks:
        if any(
            h in hold_set for h in (f"{tag}_POWER_LIMIT_NOT_70W", f"{tag}_NOT_TESLA_T4")
        ):
            gpu = _ascii_safe(str(hw["gpu_name"]))
            cap_w = float(hw["enforced_power_cap_w"])
            notes.append(
                f"Telemetry anomaly ({tag}): observed GPU={gpu}, board power limit "
                f"{cap_w:.1f} W vs pinned Tesla T4 {T4_POWER_LIMIT_W:.1f} W +- "
                f"{T4_POWER_LIMIT_TOL_W:.1f} W."
            )
    return notes


def _build_bundle_caveats(
    verdict: str,
    report: Mapping[str, Any],
    holds: Sequence[str],
) -> list[str]:
    """Build dynamic, strictly hold-conditioned pure-ASCII scientific caveats."""
    hold_set = set(holds)
    e48_hw = report["e48"]["hardware_start"]
    e49_hw = report["e49"]["hardware_start"]
    e49b_hw = report["e49b"]["hardware_start"]
    m48 = report["e48_metrics"]
    m49 = report["e49_metrics"]

    gpu_safe = _ascii_safe(str(e48_hw["gpu_name"]))
    cap_w = float(e48_hw["enforced_power_cap_w"])

    cross_holds = sorted(h for h in hold_set if h in _CROSS_DOMAIN_HOLD_CODES)
    bev_holds = sorted((hold_set & _BEV_HOLD_CODES) | set(cross_holds))
    e48_holds = sorted((hold_set & _E48_DOMAIN_HOLD_CODES) | set(bev_holds))
    e49_law_holds = sorted((hold_set & _E49_LAW_H2_HOLD_CODES) | set(bev_holds))
    e49_h13_holds = sorted((hold_set & _E49_H1_H3_HOLD_CODES) | set(bev_holds))
    e49_h45_holds = sorted((hold_set & _E49_H4_H5_HOLD_CODES) | set(bev_holds))

    if verdict == "PASS":
        match_vals = (
            float(m48["m1_ortho_match_pct"]),
            float(m48["m2_ortho_match_pct"]),
            float(m48["m3_ortho_match_pct"]),
            float(m49["m2_ortho_match_pct"]),
        )
        main_hb_cnt = int(m49["main_eb50_g95_hold_or_beat_count"])
        supp_dpp = float(m49["m3_supp_eb95_delta_pp"])
        prompt_inst = int(m49["e49_prompt_instances_total"])
        prompt_dist = int(m49["e49_distinct_prompt_hashes"])
        supp_tot_n = int(m49["m3_supp_s2_total"])
        supp_eb_n = int(m49["m3_supp_eb50_g95_niah"])
        supp_cn_n = int(m49["m3_supp_cn_g95_niah"])
        supp_below_90 = (
            10 * supp_eb_n < 9 * supp_tot_n and 10 * supp_cn_n < 9 * supp_tot_n
        )
        if supp_dpp < 0.0:
            supp_opening_clause = (
                f"honest full-N={supp_tot_n} H4 Llama-3.2-3B "
                f"trade-off ({supp_eb_n}/{supp_tot_n} vs "
                f"{int(m49['m3_supp_uip_raw_niah'])}/{supp_tot_n}, "
                f"{supp_dpp:+.2f} pp, p={float(m49['m3_supp_eb50_g95_vs_raw_p']):.4g}; "
                "within receipt -3.5 pp tolerance rule, not strict point-NIAH dominance)"
            )
        else:
            target_tail = (
                "while remaining below the 90% H4 target"
                if supp_below_90
                else "meeting the 90% NIAH bar"
            )
            supp_opening_clause = (
                f"honest full-N={supp_tot_n} H4 Llama-3.2-3B "
                f"refinement ({supp_eb_n}/{supp_tot_n} vs "
                f"{int(m49['m3_supp_uip_raw_niah'])}/{supp_tot_n}, "
                f"{supp_dpp:+.2f} pp, p={float(m49['m3_supp_eb50_g95_vs_raw_p']):.4g}; "
                f"holds/beats point NIAH {target_tail})"
            )
        opening = (
            f"PASS certifies offline receipt integrity across all 3 live {gpu_safe} "
            f"({cap_w:.1f} W cap) receipts (E48 + E49 Main + E49b N="
            f"{int(m49['m3_supp_s2_total'])} Supplement), D=64/D=128 SignFWHT bit-exact "
            "packing, E48 H1 naive uip_det falsification "
            f"(Llama-3.2-1B PPL {float(m48['m1_uip_raw_ppl']):.3f}->"
            f"{float(m48['m1_uip_det_ppl']):.3f}), orthogonal logit-noise law "
            f"sigma_perp across 4 architectures combined across E48+E49 "
            f"({min(match_vals):.2f}%-{max(match_vals):.2f}% match), E49 finite "
            f"Suite 0 attention KL ({int(m49['attn_kl_null_count'])} nulls), "
            "monotonic gamma*(sigma_perp) law, post-hoc gamma=0.95 eb50_g95 "
            f"holding/beating point NIAH on {main_hb_cnt}/3 E49 Main models "
            "(all 3/3 within receipt -3.5 pp tolerance rule), "
            f"{supp_opening_clause}, "
            f"and {int(m49['cn_eb50_discordant_total'])}/"
            f"{int(m49['cn_eb50_trials_total'])} discordant paired estimator comparisons "
            f"(across {prompt_inst} model-run prompt instances / {prompt_dist} distinct "
            "prompt hashes) between s_cn and s_eb50. It is not a production deployment "
            "approval and grants 0.0 W fleet watt credit."
        )
    else:
        hold_list = ", ".join(holds) if holds else "unknown"
        opening = (
            f"HOLD: validation failed -- {len(holds)} gate(s) not met ({hold_list}). "
            f"Observed E48 GPU={gpu_safe} ({cap_w:.1f} W cap). "
            "Offline receipt schemas and self-seals parsed cleanly, but this bundle is "
            "NOT certified; it is not a production deployment approval and grants "
            "0.0 W fleet watt credit."
        )

    if bev_holds:
        pack_caveat = (
            "PyTorch bit-exact uint8 packing, provenance, or cross-receipt checks NOT "
            f"certified (HOLD: {', '.join(bev_holds)}); E48/E49/E49b evaluate PyTorch "
            "FP16-simulated KV quantization after FP16 prefill for numerical accuracy, "
            "not fused CUDA kernel latency (see Bundles 12-14 & 17 for sm_75 CUDA "
            "kernels)."
        )
    else:
        pack_caveat = (
            "E48, E49, and E49b execute PyTorch FP16-simulated KV quantization via "
            "bit-exact uint8 pack/unpack (0 integer error across D=64 & D=128) after "
            "FP16 prefill to measure real-LLM numerical accuracy, not custom fused "
            "CUDA kernel latency (see Bundles 12-14 & 17 for live sm_75 CUDA kernels)."
        )

    if e48_holds:
        e48_caveat = (
            "E48 H1 falsification, H3 directional CI, AM-GM uip_eb50 norm collapse, "
            "sigma_perp law, or zero-bit Qwen2.5-1.5B uip_alpha75 breakthrough NOT "
            f"certified (HOLD: {', '.join(e48_holds)})."
        )
    else:
        e48_caveat = (
            "E48 cleanly falsifies naive uip_det=(pi/2)*s_l2 across all 3 E48 models "
            f"(worsening point PPL on all 3, window CIs crossing zero; Llama-3.2-1B "
            f"{float(m48['m1_uip_raw_ppl']):.3f}->"
            f"{float(m48['m1_uip_det_ppl']):.3f}, NIAH {int(m48['m1_uip_det_niah'])}/60; "
            f"H1={m48['h1_verdict']}; H3={m48['h3_verdict']} k2v2_uip_det "
            f"{float(m48['m1_k2v2_det_ppl']):.4f} vs raw "
            f"{float(m48['m1_k2v2_raw_ppl']):.4f}), verifies AM-GM uip_eb50 norm-std "
            f"collapse ({float(m48['m1_eb50_norm_std_collapse_x']):.1f}x/"
            f"{float(m48['m2_eb50_norm_std_collapse_x']):.1f}x/"
            f"{float(m48['m3_eb50_norm_std_collapse_x']):.1f}x; beats uip_raw and "
            "uip_det on point PPL on 3/3 models while worse than l2 on 2/3), "
            f"matches sigma_perp at {float(m48['m1_ortho_match_pct']):.2f}%/"
            f"{float(m48['m2_ortho_match_pct']):.2f}%/"
            f"{float(m48['m3_ortho_match_pct']):.2f}% across the 3 E48 models, and "
            f"rescues Qwen2.5-1.5B via uip_alpha75 (PPL {float(m48['m2_uip_raw_ppl']):.4f}->"
            f"{float(m48['m2_alpha75_ppl']):.4f}, NIAH "
            f"{int(m48['m2_uip_raw_niah'])}/60->{int(m48['m2_alpha75_niah'])}/60, "
            f"p={float(m48['m2_alpha75_vs_raw_mcnemar_p']):.5g}); 1-bit Llama-3.2-1B "
            "NIAH remains unrescued (<=3/60) and E48 Model 3 Suite 2 ran "
            f"N={int(m48['m3_s2_total'])}/arm omitting alpha75."
        )

    if e49_law_holds:
        e49_law_caveat = (
            "E49 finite Suite 0 attention KL, monotonic gamma*(sigma_perp) law, or H2 "
            f"zero-variance dominance NOT certified (HOLD: {', '.join(e49_law_holds)})."
        )
    else:
        eb_col = (
            float(m49["m1_a75_to_eb90_collapse_x"]),
            float(m49["m2_a75_to_eb90_collapse_x"]),
            float(m49["m3_a75_to_eb90_collapse_x"]),
        )
        cn_col = (
            float(m49["m1_a75_to_cn90_collapse_x"]),
            float(m49["m2_a75_to_cn90_collapse_x"]),
            float(m49["m3_a75_to_cn90_collapse_x"]),
        )
        e49_law_caveat = (
            f"E49 fixes the E48 causal-mask NaN bug ({int(m49['attn_kl_null_count'])} "
            "null Suite 0 attn_kl_div blocks), matches sigma_perp strictly decreasing "
            f"({float(m49['m1_sigma_perp']):.3f}>{float(m49['m2_sigma_perp']):.3f}>"
            f"{float(m49['m3_sigma_perp']):.3f} at "
            f"{float(m49['m1_ortho_match_pct']):.2f}%/"
            f"{float(m49['m2_ortho_match_pct']):.2f}%/"
            f"{float(m49['m3_ortho_match_pct']):.2f}%), confirms strictly rising "
            f"gamma_pred_fisher_kl ({float(m49['m1_gamma_pred_fisher_kl']):.3f}<"
            f"{float(m49['m2_gamma_pred_fisher_kl']):.3f}<"
            f"{float(m49['m3_gamma_pred_fisher_kl']):.3f}) and monotonic empirical "
            f"gamma*, and confirms H2 ({m49['h2_verdict']}): "
            f"{min(eb_col):.1f}x-{max(eb_col):.1f}x (eb50) / "
            f"{min(cn_col):.1f}x-{max(cn_col):.1f}x (cn) norm-std collapse, "
            f"{int(m49['s0_kl_lower_models_count'])}/3 lower Suite 0 KL vs alpha75, "
            "and significant PPL win on high-noise Qwen2.5-1.5B."
        )

    if e49_h13_holds:
        e49_h13_caveat = (
            "E49/E49b gamma=0.95 PPL/NIAH trade-off claims or H3 Qwen NIAH rescue "
            f"NOT certified (HOLD: {', '.join(e49_h13_holds)})."
        )
    else:
        main_hb_cnt = int(m49["main_eb50_g95_hold_or_beat_count"])
        main_scope_note = (
            f"holds/beats point NIAH on {main_hb_cnt}/3 E49 Main models"
            if main_hb_cnt == len(E49_MODEL_KEYS)
            else (
                f"holds/beats point NIAH on {main_hb_cnt}/3 E49 Main models "
                "(all 3/3 within receipt -3.5 pp tolerance rule)"
            )
        )
        e49_h13_caveat = (
            f"E49 H1 ({m49['h1_verdict']} at pre-registered gamma=0.9092; post-hoc "
            f"gamma=0.95 eb50_g95 beats uip_raw on PPL and {main_scope_note}, while "
            "cn_g95 ran in Suite 1+2 only on Llama-3.2-3B in E49b) and H3 "
            f"({m49['h3_verdict']}) confirm statistically significant 1-bit NIAH "
            f"rescue on both Qwen2.5-3B ({int(m49['m2_uip_raw_niah'])}/"
            f"{int(m49['m2_s2_total'])}->{int(m49['m2_eb50_g95_niah'])}/"
            f"{int(m49['m2_s2_total'])}, {float(m49['m2_best_niah_gain_x']):.2f}x, "
            f"p={float(m49['m2_eb50_g95_vs_raw_p']):.5g}) and Qwen2.5-1.5B "
            f"({int(m49['m1_uip_raw_niah'])}/{int(m49['m1_s2_total'])}->"
            f"{int(m49['m1_eb50_g90_niah'])}/{int(m49['m1_s2_total'])}, "
            f"p={float(m49['m1_eb50_g90_vs_raw_p']):.5g})."
        )

    if e49_h45_holds:
        e49_h45_caveat = (
            "E49b honest full-N=60 H4 Llama-3.2-3B refinement or H5 single-L2-norm "
            f"s_cn parity NOT certified (HOLD: {', '.join(e49_h45_holds)})."
        )
    else:
        supp_dpp = float(m49["m3_supp_eb95_delta_pp"])
        prompt_inst = int(m49["e49_prompt_instances_total"])
        prompt_dist = int(m49["e49_distinct_prompt_hashes"])
        supp_tot_n = int(m49["m3_supp_s2_total"])
        supp_eb_n = int(m49["m3_supp_eb50_g95_niah"])
        supp_cn_n = int(m49["m3_supp_cn_g95_niah"])
        supp_both_lower_ppl = float(m49["m3_supp_eb50_g95_ppl"]) < float(
            m49["m3_supp_uip_raw_ppl"]
        ) and float(m49["m3_supp_cn_g95_ppl"]) < float(m49["m3_supp_uip_raw_ppl"])
        supp_below_90 = (
            10 * supp_eb_n < 9 * supp_tot_n and 10 * supp_cn_n < 9 * supp_tot_n
        )
        if supp_dpp < 0.0:
            supp_h45_note = (
                "satisfying receipt -3.5 pp pareto_dominates_raw tolerance without "
                "proving non-inferiority"
            )
        else:
            ppl_phrase = (
                "with lower PPL"
                if supp_both_lower_ppl
                else "with matched/higher reported PPL"
            )
            target_phrase = (
                "while remaining below the 90% H4 target"
                if supp_below_90
                else "meeting the 90% NIAH bar"
            )
            supp_h45_note = f"holds/beats point NIAH {ppl_phrase} {target_phrase}"
        ci_excl = int(m49.get("cn_eb50_ci_excl_zero_count", 0))
        if ci_excl == 0:
            ci_excl_note = "(all 8 paired PPL CIs cross zero)"
        elif ci_excl == 1:
            ci_excl_note = "(small-magnitude PPL CI excludes zero on 1 contrast)"
        else:
            ci_excl_note = (
                f"(small-magnitude PPL CIs exclude zero on {ci_excl} contrasts)"
            )
        e49_h45_caveat = (
            f"E49 H4 Main N={int(m49['m3_main_s2_total'])} ({m49['h4_main_verdict']}: "
            f"{int(m49['m3_main_eb50_g95_niah'])}/{int(m49['m3_main_s2_total'])}) is "
            f"honestly refined by E49b full-N={supp_tot_n} "
            f"({m49['h4_supp_verdict']}: eb50_g95/cn_g95 "
            f"{supp_eb_n}/{supp_tot_n} vs "
            f"uip_raw {int(m49['m3_supp_uip_raw_niah'])}/{supp_tot_n}, "
            f"{supp_dpp:+.2f} pp, p={float(m49['m3_supp_eb50_g95_vs_raw_p']):.4g}, PPL "
            f"{float(m49['m3_supp_eb50_g95_ppl']):.4f}/"
            f"{float(m49['m3_supp_cn_g95_ppl']):.4f} vs "
            f"{float(m49['m3_supp_uip_raw_ppl']):.4f}, {supp_h45_note}); "
            f"H5 ({m49['h5_verdict']}) observes "
            f"{int(m49['cn_eb50_discordant_total'])}/{int(m49['cn_eb50_trials_total'])} "
            f"discordant paired estimator comparisons ({prompt_inst} model-run prompt "
            f"instances, {prompt_dist} distinct prompt hashes) and max abs(dNLL)="
            f"{float(m49['cn_eb50_max_abs_dnll']):.6f} {ci_excl_note}."
        )

    e48_kl_note = (
        "E48 Suite 0 attn_kl_div fields are null across all 3 models due to IEEE-754 "
        "0.0*((-inf)-(-inf))=NaN on causally masked future positions (fixed to 0 nulls "
        "in E49/E49b)."
        if bool(m48["suite0_attn_kl_div_all_null"])
        else "E48 Suite 0 attn_kl_div fields are finite across all 3 models."
    )
    scope_caveat = (
        f"{e48_kl_note} Receipt floats serialize at %.6g; internal receipt_sha256 "
        "self-seals prove canonical consistency, not cryptographic GPU hardware "
        "attestation."
    )

    caveats = [
        opening,
        pack_caveat,
        e48_caveat,
        e49_law_caveat,
        e49_h13_caveat,
        e49_h45_caveat,
        scope_caveat,
    ]
    caveats.extend(
        _collect_hw_anomalies(
            (
                ("E48_HW_START", e48_hw),
                ("E48_HW_END", report["e48"]["hardware_end"]),
                ("E49_HW_START", e49_hw),
                ("E49_HW_END", report["e49"]["hardware_end"]),
                ("E49B_HW_START", e49b_hw),
                ("E49B_HW_END", report["e49b"]["hardware_end"]),
            ),
            hold_set,
        )
    )
    return [_ascii_safe(c) for c in caveats]


def _build_single_caveats(
    verdict: str,
    experiment: str,
    hw_start: Mapping[str, Any],
    hw_end: Mapping[str, Any],
    holds: Sequence[str],
    prefix: str,
) -> list[str]:
    hold_set = set(holds)
    gpu_safe = _ascii_safe(str(hw_start["gpu_name"]))
    cap_w = float(hw_start["enforced_power_cap_w"])
    if verdict == "PASS":
        opening = (
            f"PASS certifies standalone offline integrity for {experiment} on "
            f"{gpu_safe} ({cap_w:.1f} W cap). Use --archived or --bundle-dir to "
            "cross-check all three Bundle 18 receipts, BUNDLE_MANIFEST.json, and "
            "SHA256SUMS.txt together. It is not a production deployment approval and "
            "grants 0.0 W fleet watt credit."
        )
    else:
        hold_list = ", ".join(holds) if holds else "unknown"
        opening = (
            f"HOLD: standalone validation failed for {experiment} -- {len(holds)} "
            f"gate(s) not met ({hold_list}). Observed GPU={gpu_safe} ({cap_w:.1f} W "
            "cap). This receipt is NOT certified and grants 0.0 W fleet watt credit."
        )
    scope = (
        "PyTorch FP16-simulated KV quantization with bit-exact uint8 pack/unpack "
        "(numerical accuracy validation, not fused CUDA kernel latency). Receipt "
        "floats serialize at %.6g; receipt_sha256 proves internal canonical "
        "consistency, not cryptographic GPU hardware attestation."
    )
    caveats = [opening, scope]
    caveats.extend(
        _collect_hw_anomalies(
            ((f"{prefix}_HW_START", hw_start), (f"{prefix}_HW_END", hw_end)),
            hold_set,
        )
    )
    return [_ascii_safe(c) for c in caveats]


# ---------------------------------------------------------------- manifest check
def _validate_bundle_manifest_impl(
    manifest: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    e48_file_bytes: int | None = None,
    e49_file_bytes: int | None = None,
    e49b_file_bytes: int | None = None,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
    require_sealed: bool = True,
) -> None:
    """Cross-check ``BUNDLE_MANIFEST.json`` against validated Bundle 18 report & disk files."""
    where = "BUNDLE_MANIFEST"
    _verify_report_seal(report, require_present=require_sealed)
    if report.get("schema_version") != REPORT_SCHEMA:
        _fail(
            "REPORT_SEAL_MISMATCH",
            f"bundle manifest requires {REPORT_SCHEMA!r}, "
            f"got {report.get('schema_version')!r}",
        )
    if not isinstance(manifest, Mapping):
        _fail("BAD_MANIFEST", f"{where}: expected JSON object")
    _scan_doc(manifest, where)
    if _req_str(manifest, "schema", where) != MANIFEST_SCHEMA:
        _fail("BAD_MANIFEST", f"{where}.schema mismatch")
    if _req_str(manifest, "bundle_id", where) != EXPECTED_BUNDLE_ID:
        _fail("BAD_MANIFEST", f"{where}.bundle_id mismatch")
    title = _req_str(manifest, "title", where)
    if _MANIFEST_TITLE_FORBIDDEN_RE.search(title) is not None:
        _fail("MANIFEST_MISMATCH", f"{where}.title contains disallowed overclaim")
    if not _has_bounded_token(title, "PPL/NIAH Trade-Off Study"):
        _fail("MANIFEST_MISMATCH", f"{where}.title missing PPL/NIAH Trade-Off Study")
    if not _has_bounded_token(title, "Across Four Pretrained LLMs"):
        _fail("MANIFEST_MISMATCH", f"{where}.title missing Across Four Pretrained LLMs")
    _req_utc(manifest, "generated_utc", where)
    policy = _req_dict(manifest, "policy", where)
    if (
        _req_str(policy, "classification", f"{where}.policy")
        != "PUBLIC_REPRODUCIBILITY_BUNDLE"
    ):
        _fail("BAD_MANIFEST", f"{where}.policy.classification mismatch")
    if _req_str(policy, "license", f"{where}.policy") != "Apache-2.0":
        _fail("BAD_MANIFEST", f"{where}.policy.license mismatch")
    sel_policy = _req_str(policy, "selection_policy", f"{where}.policy")
    xref = _req_dict(manifest, "cross_references", where)
    disclosure = _req_str(
        xref,
        "honest_negative_results_and_tradeoffs_disclosure",
        f"{where}.cross_references",
    )

    bdocs = _req_list(manifest, "bundle_documents", where)
    if (
        len(bdocs) != 2
        or any(not isinstance(x, str) for x in bdocs)
        or set(bdocs) != {BUNDLED_MANIFEST_NAME, BUNDLED_README_NAME}
    ):
        _fail("MANIFEST_MISMATCH", f"{where}.bundle_documents mismatch: {bdocs!r}")

    # Hardware & software cross-checks
    hws = _req_dict(manifest, "hardware_and_software", where)
    hwsw = f"{where}.hardware_and_software"
    e48_r, e49_r, e49b_r = report["e48"], report["e49"], report["e49b"]
    if _req_str(hws, "driver", hwsw) != e48_r["hardware_start"]["driver_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.driver")
    if _req_str(hws, "cuda", hwsw) != e48_r["software"]["cuda_version_torch"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.cuda")
    if _req_str(hws, "torch", hwsw) != e48_r["software"]["torch_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.torch")
    if _req_str(hws, "transformers", hwsw) != e48_r["software"]["transformers_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.transformers")
    if _req_str(hws, "python", hwsw) != e48_r["software"]["python_version"]:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.python")
    if _req_str(hws, "provenance", hwsw) != "MEASURED_CLOUD_COLAB_HARDWARE":
        _fail("MANIFEST_MISMATCH", f"{hwsw}.provenance")
    _check_rad_mask(
        hws.get("rademacher_mask_64_hex"),
        EXPECTED_RAD_MASK_64_HEX,
        f"{hwsw}.rademacher_mask_64_hex",
    )
    _check_rad_mask(
        hws.get("rademacher_mask_128_hex"),
        EXPECTED_RAD_MASK_128_HEX,
        f"{hwsw}.rademacher_mask_128_hex",
    )
    if _req_str(hws, "real_llm_dataset_id", hwsw) != DATASET_ID:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.real_llm_dataset_id")
    if _req_str(hws, "real_llm_dataset_file", hwsw) != DATASET_FILE:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.real_llm_dataset_file")
    if _req_str(hws, "real_llm_dataset_sha", hwsw) != DATASET_SHA:
        _fail("MANIFEST_MISMATCH", f"{hwsw}.real_llm_dataset_sha")
    if not hmac.compare_digest(
        _req_sha256(hws, "real_llm_dataset_text_sha256", hwsw), DATASET_TEXT_SHA256
    ):
        _fail("MANIFEST_MISMATCH", f"{hwsw}.real_llm_dataset_text_sha256")

    # 4 unique models across E48 + E49
    m_models = _req_list(hws, "models", hwsw)
    if len(m_models) != 4 or any(not isinstance(x, dict) for x in m_models):
        _fail("MANIFEST_MISMATCH", f"{hwsw}.models must list exactly 4 models")
    expected_4_models: Mapping[str, _ModelRunSpec] = MappingProxyType(
        {
            _E48_MODEL_SPECS["llama32_1b_d64"].model_id: _E48_MODEL_SPECS[
                "llama32_1b_d64"
            ],
            _E49_MAIN_MODEL_SPECS["qwen25_1p5b_hkv2"].model_id: _E49_MAIN_MODEL_SPECS[
                "qwen25_1p5b_hkv2"
            ],
            _E49_MAIN_MODEL_SPECS["qwen25_3b_hkv2"].model_id: _E49_MAIN_MODEL_SPECS[
                "qwen25_3b_hkv2"
            ],
            _E49_MAIN_MODEL_SPECS[
                "llama32_3b_d128_hkv8"
            ].model_id: _E49_MAIN_MODEL_SPECS["llama32_3b_d128_hkv8"],
        }
    )
    seen_model_ids: set[str] = set()
    for idx, mobj in enumerate(m_models):
        mw = f"{hwsw}.models[{idx}]"
        _req_exact_keys(mobj, _MANIFEST_MODEL_FIELDS, mw)
        mid = _req_str(mobj, "model_id", mw)
        if mid not in expected_4_models or mid in seen_model_ids:
            _fail("MANIFEST_MISMATCH", f"{mw}.model_id={mid!r}")
        seen_model_ids.add(mid)
        sp = expected_4_models[mid]
        if (
            _req_str(mobj, "revision_sha", mw) != sp.revision_sha
            or _req_str(mobj, "license", mw) != sp.license_id
            or _req_int(mobj, "num_parameters", mw, lo=1) != sp.num_parameters
            or _req_int(mobj, "num_hidden_layers", mw, lo=1) != sp.num_hidden_layers
            or _req_int(mobj, "num_attention_heads", mw, lo=1) != sp.num_attention_heads
            or _req_int(mobj, "num_key_value_heads", mw, lo=1) != sp.num_key_value_heads
            or _req_int(mobj, "head_dim", mw, lo=1) != sp.head_dim
        ):
            _fail("MANIFEST_MISMATCH", f"{mw}: model metadata mismatch")

    # Raw receipts (3 verbatim receipts)
    raw_receipts = _req_list(manifest, "raw_receipts", where)
    if len(raw_receipts) != 3 or any(not isinstance(x, dict) for x in raw_receipts):
        _fail("BAD_MANIFEST", f"{where}.raw_receipts must contain exactly 3 objects")
    receipt_specs = (
        (BUNDLED_E48_RECEIPT_NAME, e48_r, e48_file_bytes),
        (BUNDLED_E49_RECEIPT_NAME, e49_r, e49_file_bytes),
        (BUNDLED_E49B_RECEIPT_NAME, e49b_r, e49b_file_bytes),
    )
    for idx, (exp_name, rrep, fbytes) in enumerate(receipt_specs):
        entry = raw_receipts[idx]
        ew = f"{where}.raw_receipts[{idx}]"
        if _req_str(entry, "filename", ew) != exp_name:
            _fail("MANIFEST_MISMATCH", f"{ew}.filename != {exp_name!r}")
        if _req_str(entry, "bundled_path", ew) != f"receipts/{exp_name}":
            _fail("MANIFEST_MISMATCH", f"{ew}.bundled_path")
        rec_bytes = _req_int(entry, "bytes", ew, lo=1)
        orig_bytes = _req_int(entry, "original_verbatim_bytes", ew, lo=1)
        if orig_bytes != rec_bytes:
            _fail("MANIFEST_MISMATCH", f"{ew}.original_verbatim_bytes != bytes")
        if fbytes is not None and rec_bytes != fbytes:
            _fail("MANIFEST_MISMATCH", f"{ew}.bytes={rec_bytes} != {fbytes}")
        m_sha = _req_sha256(entry, "sha256", ew)
        m_orig = _req_sha256(entry, "original_verbatim_file_sha256", ew)
        m_priv = _req_sha256(entry, "original_private_archive_sha256", ew)
        if not (
            hmac.compare_digest(m_orig, m_sha) and hmac.compare_digest(m_priv, m_sha)
        ):
            _fail("MANIFEST_MISMATCH", f"{ew}: verbatim archive sha256 mismatch")
        if rrep["receipt_file_sha256"] is not None and not hmac.compare_digest(
            m_sha, str(rrep["receipt_file_sha256"])
        ):
            _fail("MANIFEST_MISMATCH", f"{ew}.sha256")
        if not hmac.compare_digest(
            _req_sha256(entry, "embedded_receipt_sha256", ew),
            str(rrep["receipt_sha256"]),
        ):
            _fail("MANIFEST_MISMATCH", f"{ew}.embedded_receipt_sha256")
        if not hmac.compare_digest(
            _req_sha256(entry, "recorded_script_sha256", ew),
            str(rrep["script_sha256"]),
        ):
            _fail("MANIFEST_MISMATCH", f"{ew}.recorded_script_sha256")
        redacted_fields = _req_list(entry, "redacted_fields", ew)
        if redacted_fields != []:
            _fail(
                "MANIFEST_MISMATCH",
                f"{ew}.redacted_fields must be empty, got {redacted_fields!r}",
            )
        if _req_utc(entry, "timestamp_utc", ew) != rrep["timestamp_utc"]:
            _fail("MANIFEST_MISMATCH", f"{ew}.timestamp_utc")
        _check_close(
            f"{ew}.total_wall_s",
            _req_float(entry, "total_wall_s", ew, lo=0.0),
            float(rrep["total_wall_s"]),
            abs_tol=0.02,
        )

    # README document check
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

    # Companion analyzer + test suite check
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

    # Headline verified metrics cross-check
    hm = _req_dict(manifest, "headline_verified_metrics", where)
    m48 = report["e48_metrics"]
    m49 = report["e49_metrics"]

    exact_str_checks: tuple[tuple[str, str], ...] = (
        ("status", "OK"),
        ("e48_h1_verdict", str(m48["h1_verdict"])),
        ("e48_h3_verdict", str(m48["h3_verdict"])),
        ("e49_h1_verdict", str(m49["h1_verdict"])),
        ("e49_h2_verdict", str(m49["h2_verdict"])),
        ("e49_h3_verdict", str(m49["h3_verdict"])),
        ("e49_h4_main_verdict", str(m49["h4_main_verdict"])),
        ("e49b_h4_supp_verdict", str(m49["h4_supp_verdict"])),
        ("e49_h5_verdict", str(m49["h5_verdict"])),
    )
    exact_bool_checks: tuple[tuple[str, bool], ...] = (
        ("e48_suite0_attn_kl_all_null", bool(m48["suite0_attn_kl_div_all_null"])),
        ("e49_h1_g95_pareto_all", bool(m49["h1_g95_pareto_all"])),
    )
    exact_int_checks: tuple[tuple[str, int], ...] = (
        ("e48_m1_uip_raw_niah", int(m48["m1_uip_raw_niah"])),
        ("e48_m1_uip_det_niah", int(m48["m1_uip_det_niah"])),
        ("e48_m1_eb50_niah", int(m48["m1_eb50_niah"])),
        ("e48_m2_uip_raw_niah", int(m48["m2_uip_raw_niah"])),
        ("e48_m2_uip_det_niah", int(m48["m2_uip_det_niah"])),
        ("e48_m2_eb50_niah", int(m48["m2_eb50_niah"])),
        ("e48_m2_alpha75_niah", int(m48["m2_alpha75_niah"])),
        ("e48_m2_alpha50_niah", int(m48["m2_alpha50_niah"])),
        ("e48_m3_s2_total", int(m48["m3_s2_total"])),
        ("e48_m3_uip_raw_niah", int(m48["m3_uip_raw_niah"])),
        ("e48_m3_uip_det_niah", int(m48["m3_uip_det_niah"])),
        ("e48_m3_eb50_niah", int(m48["m3_eb50_niah"])),
        ("e49_attn_kl_null_count", int(m49["attn_kl_null_count"])),
        ("e49_s0_kl_lower_models_count", int(m49["s0_kl_lower_models_count"])),
        ("e49_m1_s2_total", int(m49["m1_s2_total"])),
        ("e49_m1_uip_raw_niah", int(m49["m1_uip_raw_niah"])),
        ("e49_m1_eb50_g90_niah", int(m49["m1_eb50_g90_niah"])),
        ("e49_m2_s2_total", int(m49["m2_s2_total"])),
        ("e49_m2_uip_raw_niah", int(m49["m2_uip_raw_niah"])),
        ("e49_m2_eb50_g95_niah", int(m49["m2_eb50_g95_niah"])),
        ("e49_m3_main_s2_total", int(m49["m3_main_s2_total"])),
        ("e49_m3_main_eb50_g95_niah", int(m49["m3_main_eb50_g95_niah"])),
        ("e49b_m3_supp_s2_total", int(m49["m3_supp_s2_total"])),
        ("e49b_m3_supp_uip_raw_niah", int(m49["m3_supp_uip_raw_niah"])),
        ("e49b_m3_supp_eb50_g95_niah", int(m49["m3_supp_eb50_g95_niah"])),
        ("e49b_m3_supp_cn_g95_niah", int(m49["m3_supp_cn_g95_niah"])),
        ("e49b_m3_supp_eb50_g90_niah", int(m49["m3_supp_eb50_g90_niah"])),
        ("e49_cn_eb50_discordant_total", int(m49["cn_eb50_discordant_total"])),
        ("e49_cn_eb50_trials_total", int(m49["cn_eb50_trials_total"])),
    )
    float_checks: tuple[tuple[str, float, float], ...] = (
        ("e48_m1_pred_ortho_std", float(m48["m1_pred_ortho_std"]), 1e-4),
        ("e48_m1_obs_uip_raw_logit_std", float(m48["m1_obs_uip_raw_logit_std"]), 1e-4),
        ("e48_m1_ortho_match_pct", float(m48["m1_ortho_match_pct"]), 1e-2),
        (
            "e48_m1_eb50_norm_std_collapse_x",
            float(m48["m1_eb50_norm_std_collapse_x"]),
            1e-2,
        ),
        ("e48_m1_uip_raw_ppl", float(m48["m1_uip_raw_ppl"]), 1e-2),
        ("e48_m1_uip_det_ppl", float(m48["m1_uip_det_ppl"]), 1e-2),
        ("e48_m1_uip_eb50_ppl", float(m48["m1_uip_eb50_ppl"]), 1e-2),
        ("e48_m1_alpha50_ppl", float(m48["m1_alpha50_ppl"]), 1e-3),
        ("e48_m1_l2_ppl", float(m48["m1_l2_ppl"]), 1e-3),
        ("e48_m1_k2v2_raw_ppl", float(m48["m1_k2v2_raw_ppl"]), 1e-3),
        ("e48_m1_k2v2_det_ppl", float(m48["m1_k2v2_det_ppl"]), 1e-3),
        ("e48_m2_pred_ortho_std", float(m48["m2_pred_ortho_std"]), 1e-4),
        ("e48_m2_obs_uip_raw_logit_std", float(m48["m2_obs_uip_raw_logit_std"]), 1e-4),
        ("e48_m2_ortho_match_pct", float(m48["m2_ortho_match_pct"]), 1e-2),
        (
            "e48_m2_eb50_norm_std_collapse_x",
            float(m48["m2_eb50_norm_std_collapse_x"]),
            1e-2,
        ),
        ("e48_m2_uip_raw_ppl", float(m48["m2_uip_raw_ppl"]), 1e-3),
        ("e48_m2_uip_det_ppl", float(m48["m2_uip_det_ppl"]), 1e-3),
        ("e48_m2_uip_eb50_ppl", float(m48["m2_uip_eb50_ppl"]), 1e-3),
        ("e48_m2_alpha75_ppl", float(m48["m2_alpha75_ppl"]), 1e-3),
        ("e48_m2_alpha50_ppl", float(m48["m2_alpha50_ppl"]), 1e-3),
        (
            "e48_m2_alpha75_vs_raw_mcnemar_p",
            float(m48["m2_alpha75_vs_raw_mcnemar_p"]),
            1e-5,
        ),
        ("e48_m3_pred_ortho_std", float(m48["m3_pred_ortho_std"]), 1e-4),
        ("e48_m3_obs_uip_raw_logit_std", float(m48["m3_obs_uip_raw_logit_std"]), 1e-4),
        ("e48_m3_ortho_match_pct", float(m48["m3_ortho_match_pct"]), 1e-2),
        (
            "e48_m3_eb50_norm_std_collapse_x",
            float(m48["m3_eb50_norm_std_collapse_x"]),
            1e-2,
        ),
        ("e48_m3_uip_raw_ppl", float(m48["m3_uip_raw_ppl"]), 1e-3),
        ("e48_m3_uip_eb50_ppl", float(m48["m3_uip_eb50_ppl"]), 1e-3),
        ("e48_m3_alpha75_ppl", float(m48["m3_alpha75_ppl"]), 1e-3),
        ("e49_m1_sigma_perp", float(m49["m1_sigma_perp"]), 1e-4),
        ("e49_m2_sigma_perp", float(m49["m2_sigma_perp"]), 1e-4),
        ("e49_m3_sigma_perp", float(m49["m3_sigma_perp"]), 1e-4),
        ("e49_m2_ortho_match_pct", float(m49["m2_ortho_match_pct"]), 1e-2),
        ("e49_m1_gamma_pred_fisher_kl", float(m49["m1_gamma_pred_fisher_kl"]), 1e-4),
        ("e49_m2_gamma_pred_fisher_kl", float(m49["m2_gamma_pred_fisher_kl"]), 1e-4),
        ("e49_m3_gamma_pred_fisher_kl", float(m49["m3_gamma_pred_fisher_kl"]), 1e-4),
        (
            "e49_m1_a75_to_eb90_collapse_x",
            float(m49["m1_a75_to_eb90_collapse_x"]),
            0.05,
        ),
        (
            "e49_m1_a75_to_cn90_collapse_x",
            float(m49["m1_a75_to_cn90_collapse_x"]),
            0.05,
        ),
        (
            "e49_m2_a75_to_eb90_collapse_x",
            float(m49["m2_a75_to_eb90_collapse_x"]),
            0.05,
        ),
        (
            "e49_m2_a75_to_cn90_collapse_x",
            float(m49["m2_a75_to_cn90_collapse_x"]),
            0.05,
        ),
        (
            "e49_m3_a75_to_eb90_collapse_x",
            float(m49["m3_a75_to_eb90_collapse_x"]),
            0.05,
        ),
        (
            "e49_m3_a75_to_cn90_collapse_x",
            float(m49["m3_a75_to_cn90_collapse_x"]),
            0.05,
        ),
        ("e49_m1_uip_raw_ppl", float(m49["m1_uip_raw_ppl"]), 1e-3),
        ("e49_m1_alpha75_ppl", float(m49["m1_alpha75_ppl"]), 1e-3),
        ("e49_m1_eb50_g90_ppl", float(m49["m1_eb50_g90_ppl"]), 1e-3),
        ("e49_m1_cn_g90_ppl", float(m49["m1_cn_g90_ppl"]), 1e-3),
        ("e49_m1_eb50_g85_ppl", float(m49["m1_eb50_g85_ppl"]), 1e-3),
        ("e49_m1_eb50_g90_vs_raw_p", float(m49["m1_eb50_g90_vs_raw_p"]), 1e-5),
        ("e49_m2_uip_raw_ppl", float(m49["m2_uip_raw_ppl"]), 1e-3),
        ("e49_m2_eb50_g95_ppl", float(m49["m2_eb50_g95_ppl"]), 1e-3),
        ("e49_m2_eb50_g90_ppl", float(m49["m2_eb50_g90_ppl"]), 1e-3),
        ("e49_m2_cn_g90_ppl", float(m49["m2_cn_g90_ppl"]), 1e-3),
        ("e49_m2_eb50_g95_vs_raw_p", float(m49["m2_eb50_g95_vs_raw_p"]), 1e-5),
        ("e49_m3_main_uip_raw_ppl", float(m49["m3_main_uip_raw_ppl"]), 1e-3),
        ("e49_m3_main_eb50_g95_ppl", float(m49["m3_main_eb50_g95_ppl"]), 1e-3),
        ("e49b_m3_supp_uip_raw_ppl", float(m49["m3_supp_uip_raw_ppl"]), 1e-3),
        ("e49b_m3_supp_eb50_g95_ppl", float(m49["m3_supp_eb50_g95_ppl"]), 1e-3),
        ("e49b_m3_supp_cn_g95_ppl", float(m49["m3_supp_cn_g95_ppl"]), 1e-3),
        (
            "e49b_m3_supp_eb50_g95_vs_raw_p",
            float(m49["m3_supp_eb50_g95_vs_raw_p"]),
            1e-4,
        ),
        ("e49_cn_eb50_max_abs_dnll", float(m49["cn_eb50_max_abs_dnll"]), 1e-5),
    )

    expected_hm_keys = frozenset(
        {
            "fleet_watt_credit_w",
            "speculative_watt_credit_w",
            *(k for k, _ in exact_str_checks),
            *(k for k, _ in exact_bool_checks),
            *(k for k, _ in exact_int_checks),
            *(k for k, _, _ in float_checks),
        }
    )
    _req_exact_keys(hm, expected_hm_keys, f"{where}.headline_verified_metrics")

    if _req_float(hm, "fleet_watt_credit_w", f"{where}.hm") != 0.0:
        _fail("WATT_CREDIT_NONZERO", f"{where}.hm.fleet_watt_credit_w")
    if _req_float(hm, "speculative_watt_credit_w", f"{where}.hm") != 0.0:
        _fail("WATT_CREDIT_NONZERO", f"{where}.hm.speculative_watt_credit_w")
    if e48_r["status"] != "OK" or e49_r["status"] != "OK" or e49b_r["status"] != "OK":
        _fail("MANIFEST_MISMATCH", f"{where}.hm.status != OK on validated receipts")
    for key, exp_s in exact_str_checks:
        if _req_str(hm, key, f"{where}.hm") != exp_s:
            _fail("MANIFEST_MISMATCH", f"{where}.hm.{key} != {exp_s!r}")
    for key, exp_b in exact_bool_checks:
        if _req_bool(hm, key, f"{where}.hm") != exp_b:
            _fail("MANIFEST_MISMATCH", f"{where}.hm.{key} != {exp_b!r}")
    for key, exp_i in exact_int_checks:
        if _req_int(hm, key, f"{where}.hm", lo=0) != exp_i:
            _fail("MANIFEST_MISMATCH", f"{where}.hm.{key} != {exp_i}")
    for key, exp_f, tol in float_checks:
        _check_close(
            f"{where}.hm.{key}", _req_float(hm, key, f"{where}.hm"), exp_f, abs_tol=tol
        )

    # Dynamic report metrics, caveats & manifest prose factual cross-checks
    m49w = "report.e49_metrics"
    m1_eb95 = _req_int(m49, "m1_eb50_g95_niah", m49w, lo=0)
    m1_raw = _req_int(m49, "m1_uip_raw_niah", m49w, lo=0)
    m2_eb95 = _req_int(m49, "m2_eb50_g95_niah", m49w, lo=0)
    m2_raw = _req_int(m49, "m2_uip_raw_niah", m49w, lo=0)
    m3_main_eb95 = _req_int(m49, "m3_main_eb50_g95_niah", m49w, lo=0)
    m3_main_raw = _req_int(m49, "m3_main_uip_raw_niah", m49w, lo=0)
    m3_supp_eb95 = _req_int(m49, "m3_supp_eb50_g95_niah", m49w, lo=0)
    m3_supp_raw = _req_int(m49, "m3_supp_uip_raw_niah", m49w, lo=0)
    m3_supp_tot = _req_int(m49, "m3_supp_s2_total", m49w, lo=1)
    main_hb_cnt = _req_int(m49, "main_eb50_g95_hold_or_beat_count", m49w, lo=0)
    supp_dpp = _req_float(m49, "m3_supp_eb95_delta_pp", m49w, lo=-100.0, hi=100.0)
    prompt_dist = _req_int(m49, "e49_distinct_prompt_hashes", m49w, lo=0)
    prompt_inst = _req_int(m49, "e49_prompt_instances_total", m49w, lo=0)
    exp_hb_cnt = sum(
        1
        for a, b in (
            (m1_eb95, m1_raw),
            (m2_eb95, m2_raw),
            (m3_main_eb95, m3_main_raw),
        )
        if a >= b
    )
    if main_hb_cnt != exp_hb_cnt:
        _fail(
            "MANIFEST_MISMATCH",
            f"{where}: main_eb50_g95_hold_or_beat_count disagrees with NIAH counts",
        )
    exp_dpp_val = 100.0 * (m3_supp_eb95 - m3_supp_raw) / float(m3_supp_tot)
    _check_close(
        f"{where}.m3_supp_eb95_delta_pp",
        supp_dpp,
        exp_dpp_val,
        abs_tol=1e-3,
    )
    exp_dpp_num = f"{supp_dpp:+.2f}"
    exp_dpp_str = f"{exp_dpp_num} pp"
    exp_supp_p_num = f"{float(m49['m3_supp_eb50_g95_vs_raw_p']):.4g}"
    exp_supp_p_str = f"p={exp_supp_p_num}"
    required_sel_tokens = (
        exp_dpp_str,
        f"{m3_supp_eb95}/{m3_supp_tot} vs {m3_supp_raw}/{m3_supp_tot} uip_raw",
        exp_supp_p_str,
    )
    for tok in required_sel_tokens:
        if not _has_bounded_token(sel_policy, tok):
            _fail(
                "MANIFEST_MISMATCH",
                f"{where}.policy.selection_policy missing {tok!r}",
            )
    m1_tot_m = _req_int(m49, "m1_s2_total", m49w, lo=1)
    m2_tot_m = _req_int(m49, "m2_s2_total", m49w, lo=1)
    m3_main_tot_m = _req_int(m49, "m3_main_s2_total", m49w, lo=1)
    ci_excl_m = _req_int(m49, "cn_eb50_ci_excl_zero_count", m49w, lo=0, hi=8)
    disc_tot_m = int(m49["cn_eb50_discordant_total"])
    trials_tot_m = int(m49["cn_eb50_trials_total"])
    supp_eb_pct_num = f"{100.0 * m3_supp_eb95 / float(m3_supp_tot):.1f}"
    supp_raw_pct_num = f"{100.0 * m3_supp_raw / float(m3_supp_tot):.1f}"
    supp_eb_pct = f"{supp_eb_pct_num}%"
    supp_raw_pct = f"{supp_raw_pct_num}%"
    required_disclosure_tokens = (
        f"{prompt_dist} distinct prompt hashes",
        f"{prompt_inst} model-run prompt instances",
        exp_dpp_str,
        (
            f"{m1_eb95}/{m1_tot_m} vs {m1_raw}/{m1_tot_m}, "
            f"{m2_eb95}/{m2_tot_m} vs {m2_raw}/{m2_tot_m}, "
            f"{m3_main_eb95}/{m3_main_tot_m} vs {m3_main_raw}/{m3_main_tot_m}"
        ),
        (
            f"{m3_supp_eb95}/{m3_supp_tot}={supp_eb_pct} Supp for both eb50_g95 and "
            f"cn_g95 vs {m3_supp_raw}/{m3_supp_tot}={supp_raw_pct} uip_raw"
        ),
        exp_supp_p_str,
        f"{disc_tot_m}/{trials_tot_m} discordant paired estimator",
        f"{ci_excl_m} small-magnitude PPL CIs excluding zero",
    )
    for tok in required_disclosure_tokens:
        if not _has_bounded_token(disclosure, tok):
            _fail(
                "MANIFEST_MISMATCH",
                f"{where}.cross_references disclosure missing {tok!r}",
            )
    supp_mid_phrase = "Supp for both eb50_g95 and cn_g95 vs"
    for field_name, prose in (
        ("policy.selection_policy", sel_policy),
        ("cross_references disclosure", disclosure),
    ):
        for tok_end, _ph_end, floor in _iter_phrase_anchors(
            prose, "distinct prompt hashes"
        ):
            tok_res = _extract_num_token_before(prose, tok_end, floor=floor)
            if tok_res is None:
                continue
            tok_val, _, _ = tok_res
            if not _is_exact_ascii_uint(tok_val, prompt_dist):
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}.{field_name} contradictory distinct prompt hashes: "
                    f"{tok_val!r} != {prompt_dist}",
                )
        for tok_end, _ph_end, floor in _iter_phrase_anchors(
            prose, "model-run prompt instances"
        ):
            tok_res = _extract_num_token_before(prose, tok_end, floor=floor)
            if tok_res is None:
                continue
            tok_val, _, _ = tok_res
            if not _is_exact_ascii_uint(tok_val, prompt_inst):
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}.{field_name} contradictory prompt instances: "
                    f"{tok_val!r} != {prompt_inst}",
                )
        for tok_end, _ph_end, floor in _iter_phrase_anchors(
            prose, "discordant paired estimator"
        ):
            pair_res = _extract_pair_before(prose, tok_end, floor=floor)
            if pair_res is None:
                continue
            num1, num2, _ = pair_res
            if not (
                _is_exact_ascii_uint(num1, disc_tot_m)
                and _is_exact_ascii_uint(num2, trials_tot_m)
            ):
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}.{field_name} contradictory discordant pair: "
                    f"{num1!r}/{num2!r} != {disc_tot_m}/{trials_tot_m}",
                )
        for tok_end, _ph_end, floor in _iter_phrase_anchors(
            prose, "small-magnitude PPL CIs excluding zero"
        ):
            tok_res = _extract_num_token_before(prose, tok_end, floor=floor)
            if tok_res is None:
                continue
            tok_val, _, _ = tok_res
            if not _is_exact_ascii_uint(tok_val, ci_excl_m):
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}.{field_name} contradictory CI-excluding-zero count: "
                    f"{tok_val!r} != {ci_excl_m}",
                )
        for tok_end, _ph_end, floor in _iter_phrase_anchors(prose, "uip_raw"):
            rhs_pct = _extract_pct_pair_before(prose, tok_end, floor=floor)
            if rhs_pct is not None:
                num3, num4, pct2, unit2, ws2, start3 = rhs_pct
                mid_end = _skip_ws_back(prose, start3, floor)
                mid_start = mid_end - len(supp_mid_phrase)
                if (
                    mid_start >= floor
                    and mid_end < start3
                    and prose[mid_start:mid_end] == supp_mid_phrase
                    and (mid_start == floor or prose[mid_start - 1].isspace())
                ):
                    lhs_end = _skip_ws_back(prose, mid_start, floor)
                    lhs_pct = _extract_pct_pair_before(prose, lhs_end, floor=floor)
                    if lhs_pct is None or not (
                        _is_exact_ascii_uint(lhs_pct[0], m3_supp_eb95)
                        and _is_exact_ascii_uint(lhs_pct[1], m3_supp_tot)
                        and lhs_pct[2] == supp_eb_pct_num
                        and lhs_pct[3] == "%"
                        and not lhs_pct[4]
                        and _is_exact_ascii_uint(num3, m3_supp_raw)
                        and _is_exact_ascii_uint(num4, m3_supp_tot)
                        and pct2 == supp_raw_pct_num
                        and unit2 == "%"
                        and not ws2
                    ):
                        _fail(
                            "MANIFEST_MISMATCH",
                            f"{where}.{field_name} contradictory Supp arm comparison",
                        )
            elif field_name == "policy.selection_policy":
                rhs_pair = _extract_pair_before(prose, tok_end, floor=floor)
                if rhs_pair is None:
                    continue
                num3, num4, start3 = rhs_pair
                vs_end = _skip_ws_back(prose, start3, floor)
                vs_start = vs_end - 2
                if (
                    vs_start >= floor
                    and vs_end < start3
                    and prose[vs_start:vs_end] == "vs"
                    and (vs_start == floor or prose[vs_start - 1].isspace())
                ):
                    lhs_end = _skip_ws_back(prose, vs_start, floor)
                    lhs_pair = _extract_pair_before(prose, lhs_end, floor=floor)
                    if lhs_pair is None or not (
                        _is_exact_ascii_uint(lhs_pair[0], m3_supp_eb95)
                        and _is_exact_ascii_uint(lhs_pair[1], m3_supp_tot)
                        and _is_exact_ascii_uint(num3, m3_supp_raw)
                        and _is_exact_ascii_uint(num4, m3_supp_tot)
                    ):
                        _fail(
                            "MANIFEST_MISMATCH",
                            f"{where}.policy.selection_policy contradictory Supp arm pair",
                        )
        for tok_end, ph_end, floor in _iter_phrase_anchors(prose, "pp"):
            if (
                ph_end < len(prose)
                and prose[ph_end].isascii()
                and (prose[ph_end].isalnum() or prose[ph_end] == "_")
            ):
                continue
            tok_res = _extract_num_token_before(prose, tok_end, floor=floor)
            if tok_res is None:
                continue
            val_s, start_s, digit_before_sign = tok_res
            if digit_before_sign:
                _fail(
                    "MANIFEST_MISMATCH",
                    f"{where}.{field_name} contradictory pp claim: glued sign before {val_s!r} pp",
                )
            if val_s in (exp_dpp_num, "-3.5"):
                continue
            if (
                field_name == "cross_references disclosure"
                and val_s == "-10"
                and prose[:start_s].endswith("loses ")
            ):
                continue
            _fail(
                "MANIFEST_MISMATCH",
                f"{where}.{field_name} contradictory pp claim: {val_s!r} pp",
            )
    for m_obj in _MANIFEST_SEL_P_RE.finditer(sel_policy):
        val_p = m_obj.group(1).rstrip(".")
        if val_p != exp_supp_p_num or (
            val_p[-1:].isdigit()
            and _TOK_UNIT_POST_RE.search(sel_policy[m_obj.end() :]) is not None
        ):
            _fail(
                "MANIFEST_MISMATCH",
                f"{where}.policy.selection_policy contradictory p-value: "
                f"{m_obj.group(1)!r} != {exp_supp_p_num!r}",
            )
    for m_obj in _MANIFEST_MCNEMAR_P_RE.finditer(disclosure):
        val_p = m_obj.group(1).rstrip(".")
        if val_p != exp_supp_p_num or (
            val_p[-1:].isdigit()
            and _TOK_UNIT_POST_RE.search(disclosure[m_obj.end() :]) is not None
        ):
            _fail(
                "MANIFEST_MISMATCH",
                f"{where}.cross_references disclosure contradictory McNemar p-value: "
                f"{m_obj.group(1)!r} != {exp_supp_p_num!r}",
            )


def validate_bundle_manifest(
    manifest: Mapping[str, Any],
    report: Mapping[str, Any],
    *,
    e48_file_bytes: int | None = None,
    e49_file_bytes: int | None = None,
    e49b_file_bytes: int | None = None,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
) -> None:
    """Cross-check ``BUNDLE_MANIFEST.json`` against a sealed Bundle 18 report & disk files."""
    _validate_bundle_manifest_impl(
        manifest,
        report,
        e48_file_bytes=e48_file_bytes,
        e49_file_bytes=e49_file_bytes,
        e49b_file_bytes=e49b_file_bytes,
        readme_path=readme_path,
        analyzer_path=analyzer_path,
        test_suite_path=test_suite_path,
        require_sealed=True,
    )


# ---------------------------------------------------------------- public API
def validate_e48_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a standalone E48 receipt independently and fail closed."""
    holds: list[str] = []
    summary, _, metrics = _validate_e48_core(
        doc,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_script_sha256=expected_script_sha256,
        holds=holds,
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
        **summary,
        "metrics": metrics,
    }
    body["caveats"] = _build_single_caveats(
        verdict,
        E48_EXPERIMENT_ID,
        summary["hardware_start"],
        summary["hardware_end"],
        unique_holds,
        "E48",
    )
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    return body


def validate_e49_main_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a standalone E49 Main receipt independently and fail closed."""
    holds: list[str] = []
    summary, models = _validate_e49_shell(
        doc,
        root_name="$e49",
        expected_experiment=E49_EXPERIMENT_ID,
        prefix="E49",
        model_keys=E49_MODEL_KEYS,
        run_specs=_E49_MAIN_MODEL_SPECS,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_script_sha256=expected_script_sha256,
        holds=holds,
    )
    hv = _validate_e49_main_hypotheses(
        _req_dict(doc, "hypothesis_verdicts", "$e49"), models, holds
    )
    m1 = models["qwen25_1p5b_hkv2"]
    m2 = models["qwen25_3b_hkv2"]
    m3 = models["llama32_3b_d128_hkv8"]
    eb_s1_grid = (
        ("k1v1_eb50_g75", GAMMA_75),
        ("k1v1_eb50_g85", GAMMA_85),
        ("k1v1_eb50_g90", GAMMA_90),
        ("k1v1_eb50_g95", GAMMA_95),
        ("k1v1_eb50_g100", GAMMA_100),
    )
    eb_s2_grid = (
        ("k1v1_eb50_g85", GAMMA_85),
        ("k1v1_eb50_g90", GAMMA_90),
        ("k1v1_eb50_g95", GAMMA_95),
    )
    best_ppl_g: dict[str, float] = {}
    best_niah_g: dict[str, float] = {}
    for mk in E49_MODEL_KEYS:
        mm = models[mk]
        best_ppl_g[mk] = min(
            eb_s1_grid, key=lambda x: float(mm["s1_methods"][x[0]]["ppl"])
        )[1]
        if mm["s2_skipped"]:
            best_niah_g[mk] = 0.0
        else:
            best_niah_g[mk] = max(
                eb_s2_grid,
                key=lambda x: (_exact_rate(mm["s2_comb"][x[0]]), x[1]),
            )[1]
    if not (
        float(m1["s0"]["sigma_perp"])
        > float(m2["s0"]["sigma_perp"])
        > float(m3["s0"]["sigma_perp"])
        and float(m1["s0"]["gamma_pred_fisher_kl"])
        < float(m2["s0"]["gamma_pred_fisher_kl"])
        < float(m3["s0"]["gamma_pred_fisher_kl"])
        and best_ppl_g["qwen25_1p5b_hkv2"]
        <= best_ppl_g["qwen25_3b_hkv2"]
        <= best_ppl_g["llama32_3b_d128_hkv8"]
        and best_niah_g["qwen25_1p5b_hkv2"]
        <= best_niah_g["qwen25_3b_hkv2"]
        <= best_niah_g["llama32_3b_d128_hkv8"]
        and best_niah_g["qwen25_1p5b_hkv2"] > 0.0
    ):
        holds.append("E49_MONOTONIC_SIGMA_GAMMA_LAW_FAILED")
    if not (
        hv["h1_verdict"] == "PARTIAL_OTHER_GAMMA"
        and all(hv["h1_recomp_pareto"][mk]["k1v1_eb50_g95"] for mk in E49_MODEL_KEYS)
    ):
        holds.append("E49_H1_GAMMA95_UNIVERSAL_PARETO_FAILED")
    s0_kl_lower_count = sum(
        1
        for mk in E49_MODEL_KEYS
        if float(models[mk]["s0"]["kl_eb50_g90"])
        < float(models[mk]["s0"]["kl_alpha75"])
        and float(models[mk]["s0"]["kl_cn_g90"]) < float(models[mk]["s0"]["kl_alpha75"])
    )
    if not (
        hv["h2_verdict"] == "PARTIAL_OR_FAIL"
        and hv["h2_eb_beats"]["qwen25_1p5b_hkv2"]
        and hv["h2_cn_beats"]["qwen25_1p5b_hkv2"]
        and s0_kl_lower_count == len(E49_MODEL_KEYS)
    ):
        holds.append("E49_H2_ZERO_VAR_PARTIAL_NOT_CONFIRMED")
    m1_raw_n = (
        0 if m1["s2_skipped"] else int(m1["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
    )
    m1_eb90_n = (
        0 if m1["s2_skipped"] else int(m1["s2_comb"]["k1v1_eb50_g90"]["exact_matches"])
    )
    m1_eb90_p = (
        1.0
        if m1["s2_skipped"]
        else float(
            m1["s2_mcn"]["eb50_g90_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"]
        )
    )
    m2_raw_n = (
        0 if m2["s2_skipped"] else int(m2["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
    )
    m2_eb95_n = (
        0 if m2["s2_skipped"] else int(m2["s2_comb"]["k1v1_eb50_g95"]["exact_matches"])
    )
    m2_eb95_p = (
        1.0
        if m2["s2_skipped"]
        else float(
            m2["s2_mcn"]["eb50_g95_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"]
        )
    )
    m2_gain_x = m2_eb95_n / float(max(1, m2_raw_n))
    if not (
        hv["h3_verdict"] == "PARTIAL"
        and not m1["s2_skipped"]
        and not m2["s2_skipped"]
        and m2_raw_n > 0
        and m2_gain_x >= 1.5
        and m2_eb95_p < 0.05
        and m1_eb90_n > m1_raw_n
        and m1_eb90_p < 0.05
    ):
        holds.append("E49_H3_QWEN_NIAH_RESCUE_FAILED")
    if hv["h4_main_verdict"] != "PASS":
        holds.append("E49_H4_FULL_N60_HONEST_REFINEMENT_FAILED")
    cn_eb_disc_main = sum(
        int(models[mk]["s2_mcn"]["cn_g90_vs_eb50_g90"]["combined"]["discordant_total"])
        for mk in E49_MODEL_KEYS
        if not models[mk]["s2_skipped"]
    )
    cn_eb_trials_main = sum(
        2 * int(models[mk]["tpl"])
        for mk in E49_MODEL_KEYS
        if not models[mk]["s2_skipped"]
    )
    cn_eb_max_abs_dnll_main = max(
        abs(float(models[mk]["s1_contrasts"][ck]["delta_nll_a_minus_b"]))
        for mk in E49_MODEL_KEYS
        for ck in ("cn_g90_vs_eb50_g90", "cn_g85_vs_eb50_g85")
    )
    if not (
        hv["h5_verdict"] == "PASS"
        and cn_eb_trials_main == 132
        and cn_eb_disc_main == 0
        and cn_eb_max_abs_dnll_main < 0.005
    ):
        holds.append("E49_H5_CN_EB50_EQUIVALENCE_FAILED")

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
        **summary,
        "metrics": {
            "h1_verdict": hv["h1_verdict"],
            "h2_verdict": hv["h2_verdict"],
            "h3_verdict": hv["h3_verdict"],
            "h4_main_verdict": hv["h4_main_verdict"],
            "h5_verdict": hv["h5_verdict"],
            "attn_kl_null_count": 0,
            "m1_sigma_perp": float(m1["s0"]["sigma_perp"]),
            "m2_sigma_perp": float(m2["s0"]["sigma_perp"]),
            "m3_sigma_perp": float(m3["s0"]["sigma_perp"]),
            "m1_gamma_pred_fisher_kl": float(m1["s0"]["gamma_pred_fisher_kl"]),
            "m2_gamma_pred_fisher_kl": float(m2["s0"]["gamma_pred_fisher_kl"]),
            "m3_gamma_pred_fisher_kl": float(m3["s0"]["gamma_pred_fisher_kl"]),
        },
    }
    body["caveats"] = _build_single_caveats(
        verdict,
        E49_EXPERIMENT_ID,
        summary["hardware_start"],
        summary["hardware_end"],
        unique_holds,
        "E49",
    )
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    return body


def validate_e49b_supplement_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a standalone E49b Supplement receipt independently and fail closed."""
    holds: list[str] = []
    summary, models = _validate_e49_shell(
        doc,
        root_name="$e49b",
        expected_experiment=E49B_EXPERIMENT_ID,
        prefix="E49B",
        model_keys=E49B_MODEL_KEYS,
        run_specs=_E49B_SUPP_MODEL_SPECS,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_script_sha256=expected_script_sha256,
        holds=holds,
    )
    hv = _validate_e49b_hypotheses(
        _req_dict(doc, "hypothesis_verdicts", "$e49b"), models, holds
    )
    l3 = models["llama32_3b_d128_hkv8"]
    m3_tot = 2 * int(l3["tpl"])
    m3_raw_n = int(l3["s2_comb"]["k1v1_uip_raw"]["exact_matches"])
    m3_eb95_n = int(l3["s2_comb"]["k1v1_eb50_g95"]["exact_matches"])
    m3_cn95_n = int(l3["s2_comb"]["k1v1_cn_g95"]["exact_matches"])
    m3_eb90_n = int(l3["s2_comb"]["k1v1_eb50_g90"]["exact_matches"])
    m3_p = float(
        l3["s2_mcn"]["eb50_g95_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"]
    )
    if not (
        hv["h4_supp_verdict"] == "PARTIAL_OR_FAIL"
        and m3_tot == 60
        and hv["supp_pareto"]["k1v1_eb50_g95"]
        and hv["supp_pareto"]["k1v1_cn_g95"]
        and m3_p >= 0.05
        and m3_eb95_n == m3_cn95_n
        and m3_eb95_n > m3_eb90_n
        and float(l3["s1_methods"]["k1v1_eb50_g95"]["ppl"]) < 10.3
        and float(l3["s1_methods"]["k1v1_cn_g95"]["ppl"]) < 10.3
    ):
        holds.append("E49_H4_FULL_N60_HONEST_REFINEMENT_FAILED")
    cn_eb_disc_supp = sum(
        int(l3["s2_mcn"][ck]["combined"]["discordant_total"])
        for ck in ("cn_g90_vs_eb50_g90", "cn_g95_vs_eb50_g95")
    )
    cn_eb_max_abs_dnll_supp = max(
        abs(float(l3["s1_contrasts"][ck]["delta_nll_a_minus_b"]))
        for ck in ("cn_g90_vs_eb50_g90", "cn_g95_vs_eb50_g95")
    )
    if not (m3_tot == 60 and cn_eb_disc_supp == 0 and cn_eb_max_abs_dnll_supp < 0.005):
        holds.append("E49_H5_CN_EB50_EQUIVALENCE_FAILED")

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
        **summary,
        "metrics": {
            "h4_supp_verdict": hv["h4_supp_verdict"],
            "attn_kl_null_count": 0,
            "m3_supp_s2_total": m3_tot,
            "m3_supp_uip_raw_niah": m3_raw_n,
            "m3_supp_eb50_g95_niah": m3_eb95_n,
            "m3_supp_cn_g95_niah": m3_cn95_n,
            "m3_supp_eb50_g95_vs_raw_p": m3_p,
            "m3_supp_uip_raw_ppl": float(l3["s1_methods"]["k1v1_uip_raw"]["ppl"]),
            "m3_supp_eb50_g95_ppl": float(l3["s1_methods"]["k1v1_eb50_g95"]["ppl"]),
            "m3_supp_cn_g95_ppl": float(l3["s1_methods"]["k1v1_cn_g95"]["ppl"]),
        },
    }
    body["caveats"] = _build_single_caveats(
        verdict,
        E49B_EXPERIMENT_ID,
        summary["hardware_start"],
        summary["hardware_end"],
        unique_holds,
        "E49B",
    )
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    return body


def validate_single_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    """Dispatch standalone single-receipt validation by ``experiment`` identifier."""
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "receipt must be a mapping")
    exp = doc.get("experiment")
    if exp == E48_EXPERIMENT_ID:
        return validate_e48_receipt(
            doc,
            receipt_file_sha256=receipt_file_sha256,
            expected_receipt_file_sha256=expected_receipt_file_sha256,
            expected_receipt_sha256=expected_receipt_sha256,
            expected_script_sha256=expected_script_sha256,
        )
    if exp == E49_EXPERIMENT_ID:
        return validate_e49_main_receipt(
            doc,
            receipt_file_sha256=receipt_file_sha256,
            expected_receipt_file_sha256=expected_receipt_file_sha256,
            expected_receipt_sha256=expected_receipt_sha256,
            expected_script_sha256=expected_script_sha256,
        )
    if exp == E49B_EXPERIMENT_ID:
        return validate_e49b_supplement_receipt(
            doc,
            receipt_file_sha256=receipt_file_sha256,
            expected_receipt_file_sha256=expected_receipt_file_sha256,
            expected_receipt_sha256=expected_receipt_sha256,
            expected_script_sha256=expected_script_sha256,
        )
    _fail("BAD_EXPERIMENT", f"unrecognized Bundle 18 experiment {exp!r}")


def validate_bundle18(
    e48_doc: Mapping[str, Any],
    e49_doc: Mapping[str, Any],
    e49b_doc: Mapping[str, Any],
    *,
    e48_receipt_file_sha256: str | None = None,
    e49_receipt_file_sha256: str | None = None,
    e49b_receipt_file_sha256: str | None = None,
    e48_file_bytes: int | None = None,
    e49_file_bytes: int | None = None,
    e49b_file_bytes: int | None = None,
    expected_e48_receipt_file_sha256: str | None = None,
    expected_e48_receipt_sha256: str | None = None,
    expected_e48_script_sha256: str | None = None,
    expected_e49_receipt_file_sha256: str | None = None,
    expected_e49_receipt_sha256: str | None = None,
    expected_e49_script_sha256: str | None = None,
    expected_e49b_receipt_file_sha256: str | None = None,
    expected_e49b_receipt_sha256: str | None = None,
    expected_e49b_script_sha256: str | None = None,
    manifest_doc: Mapping[str, Any] | None = None,
    root_sha256sums_verified: bool = False,
    readme_path: str | os.PathLike[str] | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
    test_suite_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate all three Bundle 18 receipts (E48 + E49 Main + E49b Supplement) end-to-end."""
    holds: list[str] = []

    e48_summary, e48_models, e48_metrics = _validate_e48_core(
        e48_doc,
        receipt_file_sha256=e48_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e48_receipt_file_sha256,
        expected_receipt_sha256=expected_e48_receipt_sha256,
        expected_script_sha256=expected_e48_script_sha256,
        holds=holds,
    )
    e49_summary, e49_models = _validate_e49_shell(
        e49_doc,
        root_name="$e49",
        expected_experiment=E49_EXPERIMENT_ID,
        prefix="E49",
        model_keys=E49_MODEL_KEYS,
        run_specs=_E49_MAIN_MODEL_SPECS,
        receipt_file_sha256=e49_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e49_receipt_file_sha256,
        expected_receipt_sha256=expected_e49_receipt_sha256,
        expected_script_sha256=expected_e49_script_sha256,
        holds=holds,
    )
    e49b_summary, e49b_models = _validate_e49_shell(
        e49b_doc,
        root_name="$e49b",
        expected_experiment=E49B_EXPERIMENT_ID,
        prefix="E49B",
        model_keys=E49B_MODEL_KEYS,
        run_specs=_E49B_SUPP_MODEL_SPECS,
        receipt_file_sha256=e49b_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e49b_receipt_file_sha256,
        expected_receipt_sha256=expected_e49b_receipt_sha256,
        expected_script_sha256=expected_e49b_script_sha256,
        holds=holds,
    )

    main_hv = _validate_e49_main_hypotheses(
        _req_dict(e49_doc, "hypothesis_verdicts", "$e49"), e49_models, holds
    )
    supp_hv = _validate_e49b_hypotheses(
        _req_dict(e49b_doc, "hypothesis_verdicts", "$e49b"), e49b_models, holds
    )
    e49_metrics = _evaluate_e49_joint_gates(
        e49_summary, e49b_summary, e49_models, e49b_models, main_hv, supp_hv, holds
    )

    # Cross-receipt E48 <-> E49 <-> E49b environment & shared-model consistency
    if (
        e48_summary["dataset"] != e49_summary["dataset"]
        or e48_summary["dataset"] != e49b_summary["dataset"]
        or e48_summary["software"] != e49_summary["software"]
        or e48_summary["software"] != e49b_summary["software"]
        or e48_summary["hardware_start"]["gpu_name"]
        != e49_summary["hardware_start"]["gpu_name"]
        or e48_summary["hardware_start"]["driver_version"]
        != e49_summary["hardware_start"]["driver_version"]
        or e48_summary["hardware_start"]["gpu_name"]
        != e49b_summary["hardware_start"]["gpu_name"]
        or e48_summary["hardware_start"]["driver_version"]
        != e49b_summary["hardware_start"]["driver_version"]
    ):
        holds.append("BUNDLE18_CROSS_RECEIPT_ENV_INCONSISTENT")

    for shared_mk in ("qwen25_1p5b_hkv2", "llama32_3b_d128_hkv8"):
        m48 = e48_models[shared_mk]
        m49 = e49_models[shared_mk]
        if (
            m48["meta"]["model_id"] != m49["meta"]["model_id"]
            or m48["meta"]["revision_sha"] != m49["meta"]["revision_sha"]
            or m48["s1_win_pfxs"] != m49["s1_win_pfxs"]
            or abs(float(m48["s0"]["pred_ortho_std"]) - float(m49["s0"]["sigma_perp"]))
            > 1e-3
            or abs(
                float(m48["s1_methods"]["fp16_ref"]["ppl"])
                - float(m49["s1_methods"]["fp16_ref"]["ppl"])
            )
            > 1e-2
        ):
            holds.append("BUNDLE18_CROSS_RECEIPT_SHARED_MODEL_INCONSISTENT")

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
        "e48": e48_summary,
        "e49": e49_summary,
        "e49b": e49b_summary,
        "e48_metrics": e48_metrics,
        "e49_metrics": e49_metrics,
    }
    if manifest_doc is not None:
        _validate_bundle_manifest_impl(
            manifest_doc,
            body,
            e48_file_bytes=e48_file_bytes,
            e49_file_bytes=e49_file_bytes,
            e49b_file_bytes=e49b_file_bytes,
            readme_path=readme_path,
            analyzer_path=analyzer_path,
            test_suite_path=test_suite_path,
            require_sealed=False,
        )
        body["manifest_verified"] = True
    body["caveats"] = _build_bundle_caveats(verdict, body, unique_holds)
    body["report_sha256"] = canonical_sha256(body, "report_sha256")
    return body


def validate_bundle_dir(
    bundle_dir: str | os.PathLike[str],
    *,
    expected_e48_receipt_file_sha256: str | None = None,
    expected_e48_receipt_sha256: str | None = None,
    expected_e48_script_sha256: str | None = None,
    expected_e49_receipt_file_sha256: str | None = None,
    expected_e49_receipt_sha256: str | None = None,
    expected_e49_script_sha256: str | None = None,
    expected_e49b_receipt_file_sha256: str | None = None,
    expected_e49b_receipt_sha256: str | None = None,
    expected_e49b_script_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a standalone Bundle 18 directory without requiring repo root."""
    bdir = check_regular_directory(bundle_dir)
    rdir = check_regular_directory(bdir / "receipts")
    e48_doc, e48_fsha, e48_bytes, _ = load_receipt(rdir / BUNDLED_E48_RECEIPT_NAME)
    e49_doc, e49_fsha, e49_bytes, _ = load_receipt(rdir / BUNDLED_E49_RECEIPT_NAME)
    e49b_doc, e49b_fsha, e49b_bytes, _ = load_receipt(rdir / BUNDLED_E49B_RECEIPT_NAME)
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
    return validate_bundle18(
        e48_doc,
        e49_doc,
        e49b_doc,
        e48_receipt_file_sha256=e48_fsha,
        e49_receipt_file_sha256=e49_fsha,
        e49b_receipt_file_sha256=e49b_fsha,
        e48_file_bytes=e48_bytes,
        e49_file_bytes=e49_bytes,
        e49b_file_bytes=e49b_bytes,
        expected_e48_receipt_file_sha256=expected_e48_receipt_file_sha256,
        expected_e48_receipt_sha256=expected_e48_receipt_sha256,
        expected_e48_script_sha256=expected_e48_script_sha256,
        expected_e49_receipt_file_sha256=expected_e49_receipt_file_sha256,
        expected_e49_receipt_sha256=expected_e49_receipt_sha256,
        expected_e49_script_sha256=expected_e49_script_sha256,
        expected_e49b_receipt_file_sha256=expected_e49b_receipt_file_sha256,
        expected_e49b_receipt_sha256=expected_e49b_receipt_sha256,
        expected_e49b_script_sha256=expected_e49b_script_sha256,
        manifest_doc=manifest_doc,
        readme_path=readme_path,
    )


def validate_archived_bundle18(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate bundled Bundle 18 receipts, manifest, and root SHA256SUMS with locked pins."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    bdir = check_regular_directory(root / BUNDLED_DIR_REL)
    rdir = check_regular_directory(bdir / "receipts")
    e48_doc, e48_fsha, e48_bytes, _ = load_receipt(rdir / BUNDLED_E48_RECEIPT_NAME)
    e49_doc, e49_fsha, e49_bytes, _ = load_receipt(rdir / BUNDLED_E49_RECEIPT_NAME)
    e49b_doc, e49b_fsha, e49b_bytes, _ = load_receipt(rdir / BUNDLED_E49B_RECEIPT_NAME)
    manifest_doc, manifest_fsha, _, _ = load_receipt(bdir / BUNDLED_MANIFEST_NAME)
    root_ok, readme_path, analyzer_path, test_path, _, _ = (
        _verify_archived_bundle18_root(
            root,
            e48_fsha=e48_fsha,
            e49_fsha=e49_fsha,
            e49b_fsha=e49b_fsha,
            manifest_fsha=manifest_fsha,
        )
    )
    return validate_bundle18(
        e48_doc,
        e49_doc,
        e49b_doc,
        e48_receipt_file_sha256=e48_fsha,
        e49_receipt_file_sha256=e49_fsha,
        e49b_receipt_file_sha256=e49b_fsha,
        e48_file_bytes=e48_bytes,
        e49_file_bytes=e49_bytes,
        e49b_file_bytes=e49b_bytes,
        expected_e48_receipt_file_sha256=EXPECTED_E48_RECEIPT_FILE_SHA256,
        expected_e48_receipt_sha256=EXPECTED_E48_RECEIPT_SHA256,
        expected_e48_script_sha256=EXPECTED_E48_SCRIPT_SHA256,
        expected_e49_receipt_file_sha256=EXPECTED_E49_RECEIPT_FILE_SHA256,
        expected_e49_receipt_sha256=EXPECTED_E49_RECEIPT_SHA256,
        expected_e49_script_sha256=EXPECTED_E49_SCRIPT_SHA256,
        expected_e49b_receipt_file_sha256=EXPECTED_E49B_RECEIPT_FILE_SHA256,
        expected_e49b_receipt_sha256=EXPECTED_E49B_RECEIPT_SHA256,
        expected_e49b_script_sha256=EXPECTED_E49B_SCRIPT_SHA256,
        manifest_doc=manifest_doc,
        root_sha256sums_verified=root_ok,
        readme_path=readme_path,
        analyzer_path=analyzer_path,
        test_suite_path=test_path,
    )


# ---------------------------------------------------------------- rendering
def render_summary(report: Mapping[str, Any]) -> str:
    """Compact human-readable pure-ASCII summary of a Bundle 18 or single-receipt report."""
    _verify_report_seal(report, require_present=True)
    if report.get("schema_version") == SINGLE_REPORT_SCHEMA:
        hw = report["hardware_start"]
        lines = [
            f"SILICON {report['experiment']} {report['verdict']} [{report['mode']}]",
            (
                f"  holds={len(report['holds'])} wall={report['total_wall_s']}s "
                f"GPU={_ascii_safe(str(hw['gpu_name']))} "
                f"({float(hw['enforced_power_cap_w']):.1f} W)"
            ),
            f"  seal={report['receipt_sha256']} script={report['script_sha256']}",
            f"  holds_list={', '.join(report['holds']) or 'none'}",
            (
                f"  watt_credit: fleet={report['fleet_watt_credit_w']} W "
                f"speculative={report['speculative_watt_credit_w']} W"
            ),
        ]
        lines.extend(f"Caveat: {_ascii_safe(str(c))}" for c in report["caveats"])
        lines.append(f"Report SHA-256: {report['report_sha256']}")
        return "\n".join(_ascii_safe(line) for line in lines)

    m48 = report["e48_metrics"]
    m49 = report["e49_metrics"]
    hw = report["e48"]["hardware_start"]
    sm_tag = _format_sm_tag(report["e48"]["software"])
    a50_l2_op = _cmp_op(float(m48["m1_alpha50_ppl"]), float(m48["m1_l2_ppl"]))
    s12_op = _cmp_op(float(m49["m1_sigma_perp"]), float(m49["m2_sigma_perp"]))
    s23_op = _cmp_op(float(m49["m2_sigma_perp"]), float(m49["m3_sigma_perp"]))
    fk12_op = _cmp_op(
        float(m49["m1_gamma_pred_fisher_kl"]), float(m49["m2_gamma_pred_fisher_kl"])
    )
    fk23_op = _cmp_op(
        float(m49["m2_gamma_pred_fisher_kl"]), float(m49["m3_gamma_pred_fisher_kl"])
    )
    g95_tag = "PASS@g95" if bool(m49["h1_g95_pareto_all"]) else "HOLD@g95"
    lines = [
        f"SILICON E48 + E49 + E49B 1-BIT PARETO {report['verdict']} [{report['mode']}]",
        (
            f"  holds={len(report['holds'])} "
            f"manifest_verified={report['manifest_verified']} "
            f"root_sha256sums_verified={report['root_sha256sums_verified']}"
        ),
        (
            f"GPU: {_ascii_safe(str(hw['gpu_name']))} {sm_tag} "
            f"({float(hw['enforced_power_cap_w']):.1f} W, "
            f"{float(hw['vram_total_mib']):.1f} MiB, driver "
            f"{_ascii_safe(str(hw['driver_version']))}) | "
            f"wall={report['e48']['total_wall_s']}s (E48) + "
            f"{report['e49']['total_wall_s']}s (E49) + "
            f"{report['e49b']['total_wall_s']}s (E49b)"
        ),
        (
            f"E48 (3 models): sigma_perp match "
            f"{float(m48['m1_ortho_match_pct']):.2f}%/"
            f"{float(m48['m2_ortho_match_pct']):.2f}%/"
            f"{float(m48['m3_ortho_match_pct']):.2f}% | "
            f"eb50 norm-std collapse {float(m48['m1_eb50_norm_std_collapse_x']):.1f}x/"
            f"{float(m48['m2_eb50_norm_std_collapse_x']):.1f}x/"
            f"{float(m48['m3_eb50_norm_std_collapse_x']):.1f}x | "
            f"H1={m48['h1_verdict']} (uip_det {float(m48['m1_uip_det_ppl']):.3f} vs "
            f"raw {float(m48['m1_uip_raw_ppl']):.3f}, alpha50="
            f"{float(m48['m1_alpha50_ppl']):.4f} {a50_l2_op} "
            f"l2={float(m48['m1_l2_ppl']):.4f}) | "
            f"H3={m48['h3_verdict']} | Qwen1.5B alpha75 NIAH "
            f"{int(m48['m2_uip_raw_niah'])}/60->{int(m48['m2_alpha75_niah'])}/60 "
            f"(p={float(m48['m2_alpha75_vs_raw_mcnemar_p']):.5g})"
        ),
        (
            f"E49+E49b (D=128 Pareto, {int(m49['attn_kl_null_count'])} KL nulls): "
            f"sigma_perp {float(m49['m1_sigma_perp']):.3f}{s12_op}"
            f"{float(m49['m2_sigma_perp']):.3f}{s23_op}"
            f"{float(m49['m3_sigma_perp']):.3f} | "
            f"gamma_pred_fisher_kl {float(m49['m1_gamma_pred_fisher_kl']):.3f}{fk12_op}"
            f"{float(m49['m2_gamma_pred_fisher_kl']):.3f}{fk23_op}"
            f"{float(m49['m3_gamma_pred_fisher_kl']):.3f} | "
            f"H1={m49['h1_verdict']} ({g95_tag}) H2={m49['h2_verdict']} "
            f"H3={m49['h3_verdict']} H4={m49['h4_main_verdict']}->"
            f"{m49['h4_supp_verdict']} (N={int(m49['m3_supp_s2_total'])}: "
            f"{int(m49['m3_supp_eb50_g95_niah'])}/{int(m49['m3_supp_s2_total'])} vs "
            f"{int(m49['m3_supp_uip_raw_niah'])}/{int(m49['m3_supp_s2_total'])}, "
            f"p={float(m49['m3_supp_eb50_g95_vs_raw_p']):.4g}) "
            f"H5={m49['h5_verdict']} ({int(m49['cn_eb50_discordant_total'])}/"
            f"{int(m49['cn_eb50_trials_total'])} disc, max abs(dNLL)="
            f"{float(m49['cn_eb50_max_abs_dnll']):.6f})"
        ),
        (
            f"Digests: e48={report['e48']['receipt_sha256']} "
            f"e49={report['e49']['receipt_sha256']} "
            f"e49b={report['e49b']['receipt_sha256']}"
        ),
        f"Holds: {', '.join(report['holds']) or 'none'}",
        (
            f"Watt credit: fleet {report['fleet_watt_credit_w']} W, "
            f"speculative {report['speculative_watt_credit_w']} W; "
            "live GPU activation: none"
        ),
    ]
    lines.extend(f"Caveat: {_ascii_safe(str(c))}" for c in report["caveats"])
    lines.append(f"Report SHA-256: {report['report_sha256']}")
    return "\n".join(_ascii_safe(line) for line in lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Pure-ASCII Markdown summary of a Bundle 18 or single-receipt validation report."""
    _verify_report_seal(report, require_present=True)
    if report.get("schema_version") == SINGLE_REPORT_SCHEMA:
        hw = report["hardware_start"]
        lines = [
            f"# SILICON {report['experiment']} Validation ({report['verdict']})",
            "",
            f"- **Mode:** `{report['mode']}`",
            (
                f"- **Hardware:** `{_ascii_safe(str(hw['gpu_name']))}` "
                f"(`{float(hw['enforced_power_cap_w']):.1f} W` cap)"
            ),
            f"- **Holds:** `{', '.join(report['holds']) or 'none'}`",
            (
                f"- **Watt Credit:** `fleet_watt_credit_w = {report['fleet_watt_credit_w']}`, "
                f"`speculative_watt_credit_w = {report['speculative_watt_credit_w']}`"
            ),
            "",
            "## Caveats",
            "",
        ]
        lines.extend(f"- {_ascii_safe(str(c))}" for c in report["caveats"])
        lines.append("")
        lines.append(f"Report SHA-256: `{report['report_sha256']}`")
        return "\n".join(_ascii_safe(line) for line in lines)

    m48 = report["e48_metrics"]
    m49 = report["e49_metrics"]
    hw = report["e48"]["hardware_start"]
    sm_tag = _format_sm_tag(report["e48"]["software"])
    a50_l2_op = _cmp_op(float(m48["m1_alpha50_ppl"]), float(m48["m1_l2_ppl"]))
    s12_op = _cmp_op(float(m49["m1_sigma_perp"]), float(m49["m2_sigma_perp"]))
    s23_op = _cmp_op(float(m49["m2_sigma_perp"]), float(m49["m3_sigma_perp"]))
    fk12_op = _cmp_op(
        float(m49["m1_gamma_pred_fisher_kl"]), float(m49["m2_gamma_pred_fisher_kl"])
    )
    fk23_op = _cmp_op(
        float(m49["m2_gamma_pred_fisher_kl"]), float(m49["m3_gamma_pred_fisher_kl"])
    )
    g95_tag = "PASS" if bool(m49["h1_g95_pareto_all"]) else "HOLD"
    m3_main_n = int(m49["m3_main_s2_total"])
    m3_supp_n = int(m49["m3_supp_s2_total"])
    lines = [
        f"# SILICON E48 + E49 + E49b 1-Bit Pareto Validation ({report['verdict']})",
        "",
        f"- **Mode:** `{report['mode']}`",
        (
            f"- **Hardware:** `{_ascii_safe(str(hw['gpu_name']))}` "
            f"(`{sm_tag}`, `{float(hw['enforced_power_cap_w']):.1f} W` cap, "
            f"`{float(hw['vram_total_mib']):.1f} MiB` VRAM)"
        ),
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
        "| Run | Finding | Verified Result |",
        "|---|---|---|",
        (
            f"| E48 | H1 naive `uip_det` falsification (`Llama-3.2-1B` `D=64`) | "
            f"`{m48['h1_verdict']}`: PPL `{float(m48['m1_uip_raw_ppl']):.3f}` -> "
            f"`{float(m48['m1_uip_det_ppl']):.3f}`, NIAH `{int(m48['m1_uip_det_niah'])}/60`; "
            f"`alpha50` `{float(m48['m1_alpha50_ppl']):.4f}` {a50_l2_op} "
            f"`l2` `{float(m48['m1_l2_ppl']):.4f}` |"
        ),
        (
            f"| E48 | Orthogonal logit-noise law `sigma_perp` & AM-GM `uip_eb50` | "
            f"`{float(m48['m1_ortho_match_pct']):.2f}%` / "
            f"`{float(m48['m2_ortho_match_pct']):.2f}%` / "
            f"`{float(m48['m3_ortho_match_pct']):.2f}%` match; "
            f"`{float(m48['m1_eb50_norm_std_collapse_x']):.1f}x` / "
            f"`{float(m48['m2_eb50_norm_std_collapse_x']):.1f}x` / "
            f"`{float(m48['m3_eb50_norm_std_collapse_x']):.1f}x` norm-std collapse |"
        ),
        (
            f"| E48 | Zero-bit `uip_alpha75` on `Qwen2.5-1.5B` | "
            f"PPL `{float(m48['m2_uip_raw_ppl']):.4f}` -> `{float(m48['m2_alpha75_ppl']):.4f}`, "
            f"NIAH `{int(m48['m2_uip_raw_niah'])}/60` -> `{int(m48['m2_alpha75_niah'])}/60` "
            f"(McNemar `p={float(m48['m2_alpha75_vs_raw_mcnemar_p']):.5g}`) |"
        ),
        (
            f"| E49 | Monotonic `gamma*(sigma_perp)` law & finite S0 KL | "
            f"`sigma_perp`: `{float(m49['m1_sigma_perp']):.3f}` {s12_op} "
            f"`{float(m49['m2_sigma_perp']):.3f}` {s23_op} `{float(m49['m3_sigma_perp']):.3f}`; "
            f"`gamma_pred_fisher_kl`: `{float(m49['m1_gamma_pred_fisher_kl']):.3f}` {fk12_op} "
            f"`{float(m49['m2_gamma_pred_fisher_kl']):.3f}` {fk23_op} "
            f"`{float(m49['m3_gamma_pred_fisher_kl']):.3f}`; `{int(m49['attn_kl_null_count'])}` nulls |"
        ),
        (
            f"| E49 | H1 (`gamma=0.95` Pareto) & H3 (Qwen NIAH rescue) | "
            f"H1 `{m49['h1_verdict']}` (`{g95_tag}` at `gamma=0.95`); "
            f"`Qwen2.5-3B` `{int(m49['m2_uip_raw_niah'])}/{int(m49['m2_s2_total'])}` -> "
            f"`{int(m49['m2_eb50_g95_niah'])}/{int(m49['m2_s2_total'])}` "
            f"(`p={float(m49['m2_eb50_g95_vs_raw_p']):.5g}`), "
            f"`Qwen2.5-1.5B` `{int(m49['m1_uip_raw_niah'])}/{int(m49['m1_s2_total'])}` -> "
            f"`{int(m49['m1_eb50_g90_niah'])}/{int(m49['m1_s2_total'])}` "
            f"(`p={float(m49['m1_eb50_g90_vs_raw_p']):.5g}`) |"
        ),
        (
            f"| E49b | Full-`N={m3_supp_n}` H4 refinement & H5 `s_cn` vs `s_eb50` | "
            f"H4 `{m49['h4_main_verdict']}` (`N={m3_main_n}`) -> "
            f"`{m49['h4_supp_verdict']}` (`N={m3_supp_n}`: "
            f"`{int(m49['m3_supp_eb50_g95_niah'])}/{m3_supp_n}` vs "
            f"`{int(m49['m3_supp_uip_raw_niah'])}/{m3_supp_n}`, "
            f"`p={float(m49['m3_supp_eb50_g95_vs_raw_p']):.4g}`); "
            f"H5 `{m49['h5_verdict']}` (`{int(m49['cn_eb50_discordant_total'])}/"
            f"{int(m49['cn_eb50_trials_total'])}` disc, max `abs(dNLL)={float(m49['cn_eb50_max_abs_dnll']):.6f}`) |"
        ),
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {_ascii_safe(str(c))}" for c in report["caveats"])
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
    """Atomically replace ``path``; refuse symlinks, non-files, and any input/self file."""
    _verify_report_seal(report, require_present=True)
    if os.path.basename(os.fspath(path)) in ("", ".", ".."):
        _fail("BAD_OUTPUT", f"not a file path: {path}")
    target = Path(path)
    temp = f".silicon-e48-e49-{secrets.token_hex(12)}.tmp"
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
            "Validate SILICON E48 + E49 + E49b orthogonal logit-noise law & damped "
            "1-bit Pareto frontier receipts offline."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help=(
            "validate bundled Bundle 18 E48/E49/E49b receipts, BUNDLE_MANIFEST.json, "
            "and root SHA256SUMS.txt with all canonical SHA-256 digests immutably locked"
        ),
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="path to a Bundle 18 directory containing receipts/ and optional BUNDLE_MANIFEST.json",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to a single standalone E48, E49 Main, or E49b Supplement JSON receipt",
    )
    parser.add_argument("--e48-receipt", type=Path, default=None)
    parser.add_argument("--e49-receipt", type=Path, default=None)
    parser.add_argument("--e49b-receipt", type=Path, default=None)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="optional BUNDLE_MANIFEST.json path (for --e48/--e49/--e49b-receipt mode)",
    )
    parser.add_argument("--expected-receipt-file-sha256", default=None)
    parser.add_argument("--expected-receipt-sha256", default=None)
    parser.add_argument("--expected-script-sha256", default=None)
    parser.add_argument("--expected-e48-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e48-receipt-sha256", default=None)
    parser.add_argument("--expected-e48-script-sha256", default=None)
    parser.add_argument("--expected-e49-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e49-receipt-sha256", default=None)
    parser.add_argument("--expected-e49-script-sha256", default=None)
    parser.add_argument("--expected-e49b-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e49b-receipt-sha256", default=None)
    parser.add_argument("--expected-e49b-script-sha256", default=None)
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

    triple_flags = (args.e48_receipt, args.e49_receipt, args.e49b_receipt)
    triple_mode = any(f is not None for f in triple_flags)
    if triple_mode and any(f is None for f in triple_flags):
        parser.error(
            "--e48-receipt, --e49-receipt, and --e49b-receipt must be provided together"
        )
    single_mode = args.receipt is not None
    modes_selected = (
        int(bool(args.archived))
        + int(args.bundle_dir is not None)
        + int(triple_mode)
        + int(single_mode)
    )
    if modes_selected == 0:
        parser.error(
            "give one of --archived/--pinned, --bundle-dir DIR, --receipt PATH, "
            "or --e48-receipt PATH --e49-receipt PATH --e49b-receipt PATH"
        )
    if modes_selected > 1:
        parser.error(
            "--archived/--pinned, --bundle-dir, --receipt, and "
            "--e48/--e49/--e49b-receipt are mutually exclusive"
        )
    if not triple_mode and args.manifest is not None:
        parser.error("--manifest can only be used with --e48/--e49/--e49b-receipt")

    single_expected_flags = (
        args.expected_receipt_file_sha256,
        args.expected_receipt_sha256,
        args.expected_script_sha256,
    )
    triple_expected_flags = (
        args.expected_e48_receipt_file_sha256,
        args.expected_e48_receipt_sha256,
        args.expected_e48_script_sha256,
        args.expected_e49_receipt_file_sha256,
        args.expected_e49_receipt_sha256,
        args.expected_e49_script_sha256,
        args.expected_e49b_receipt_file_sha256,
        args.expected_e49b_receipt_sha256,
        args.expected_e49b_script_sha256,
    )
    if args.archived and any(
        flag is not None for flag in single_expected_flags + triple_expected_flags
    ):
        parser.error(
            "--expected-* digest flags cannot be combined with --archived/--pinned "
            "(canonical archive digests are immutably locked)"
        )
    if single_mode and any(flag is not None for flag in triple_expected_flags):
        parser.error(
            "--expected-e48/e49/e49b-* flags cannot be used with single --receipt mode"
        )
    if not single_mode and any(flag is not None for flag in single_expected_flags):
        parser.error(
            "--expected-receipt-* / --expected-script-sha256 flags require --receipt"
        )

    as_json = fmt == "json"
    published: tuple[int, int] | None = None
    repo_root = Path(__file__).resolve().parents[2]

    try:
        input_paths: list[Path] = []
        input_ids: list[tuple[int, int]] = []

        # Always protect the executing validator module itself against --out clobber
        self_analyzer = Path(__file__).resolve()
        _, self_id = _read_regular_file(self_analyzer)
        input_paths.append(self_analyzer)
        input_ids.append(self_id)

        if single_mode:
            rec_path = Path(args.receipt)
            input_paths.append(rec_path)
            doc, fsha, _, rec_id = load_receipt(rec_path)
            input_ids.append(rec_id)
            report = validate_single_receipt(
                doc,
                receipt_file_sha256=fsha,
                expected_receipt_file_sha256=args.expected_receipt_file_sha256,
                expected_receipt_sha256=args.expected_receipt_sha256,
                expected_script_sha256=args.expected_script_sha256,
            )
        else:
            manifest_path: Path | None = None
            readme_path: Path | None = None
            analyzer_path: Path | None = None
            test_suite_path: Path | None = None
            check_root_manifest = False

            if args.archived:
                bdir = check_regular_directory(repo_root / BUNDLED_DIR_REL)
                rdir = check_regular_directory(bdir / "receipts")
                e48_path = rdir / BUNDLED_E48_RECEIPT_NAME
                e49_path = rdir / BUNDLED_E49_RECEIPT_NAME
                e49b_path = rdir / BUNDLED_E49B_RECEIPT_NAME
                manifest_path = bdir / BUNDLED_MANIFEST_NAME
                exp_e48_file: str | None = EXPECTED_E48_RECEIPT_FILE_SHA256
                exp_e48_seal: str | None = EXPECTED_E48_RECEIPT_SHA256
                exp_e48_script: str | None = EXPECTED_E48_SCRIPT_SHA256
                exp_e49_file: str | None = EXPECTED_E49_RECEIPT_FILE_SHA256
                exp_e49_seal: str | None = EXPECTED_E49_RECEIPT_SHA256
                exp_e49_script: str | None = EXPECTED_E49_SCRIPT_SHA256
                exp_e49b_file: str | None = EXPECTED_E49B_RECEIPT_FILE_SHA256
                exp_e49b_seal: str | None = EXPECTED_E49B_RECEIPT_SHA256
                exp_e49b_script: str | None = EXPECTED_E49B_SCRIPT_SHA256
                check_root_manifest = True
            elif args.bundle_dir is not None:
                bdir = check_regular_directory(args.bundle_dir)
                rdir = check_regular_directory(bdir / "receipts")
                e48_path = rdir / BUNDLED_E48_RECEIPT_NAME
                e49_path = rdir / BUNDLED_E49_RECEIPT_NAME
                e49b_path = rdir / BUNDLED_E49B_RECEIPT_NAME
                cand = bdir / BUNDLED_MANIFEST_NAME
                try:
                    os.lstat(cand)
                except FileNotFoundError:
                    manifest_path = None
                except OSError as exc:
                    raise ValidationError(
                        "UNREADABLE", f"{cand}: {exc.strerror}"
                    ) from exc
                else:
                    manifest_path = cand
                exp_e48_file = args.expected_e48_receipt_file_sha256
                exp_e48_seal = args.expected_e48_receipt_sha256
                exp_e48_script = args.expected_e48_script_sha256
                exp_e49_file = args.expected_e49_receipt_file_sha256
                exp_e49_seal = args.expected_e49_receipt_sha256
                exp_e49_script = args.expected_e49_script_sha256
                exp_e49b_file = args.expected_e49b_receipt_file_sha256
                exp_e49b_seal = args.expected_e49b_receipt_sha256
                exp_e49b_script = args.expected_e49b_script_sha256
            else:
                e48_path = Path(args.e48_receipt)
                e49_path = Path(args.e49_receipt)
                e49b_path = Path(args.e49b_receipt)
                manifest_path = (
                    Path(args.manifest) if args.manifest is not None else None
                )
                exp_e48_file = args.expected_e48_receipt_file_sha256
                exp_e48_seal = args.expected_e48_receipt_sha256
                exp_e48_script = args.expected_e48_script_sha256
                exp_e49_file = args.expected_e49_receipt_file_sha256
                exp_e49_seal = args.expected_e49_receipt_sha256
                exp_e49_script = args.expected_e49_script_sha256
                exp_e49b_file = args.expected_e49b_receipt_file_sha256
                exp_e49b_seal = args.expected_e49b_receipt_sha256
                exp_e49b_script = args.expected_e49b_script_sha256

            input_paths.extend((e48_path, e49_path, e49b_path))
            e48_doc, e48_fsha, e48_bytes, e48_id = load_receipt(e48_path)
            e49_doc, e49_fsha, e49_bytes, e49_id = load_receipt(e49_path)
            e49b_doc, e49b_fsha, e49b_bytes, e49b_id = load_receipt(e49b_path)
            input_ids.extend((e48_id, e49_id, e49b_id))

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

            root_sums_ok = False
            if check_root_manifest:
                if manifest_fsha is None:
                    _fail(
                        "MANIFEST_MISMATCH",
                        "archived mode requires BUNDLE_MANIFEST.json",
                    )
                (
                    root_sums_ok,
                    readme_path,
                    analyzer_path,
                    test_suite_path,
                    extra_paths,
                    extra_ids,
                ) = _verify_archived_bundle18_root(
                    repo_root,
                    e48_fsha=e48_fsha,
                    e49_fsha=e49_fsha,
                    e49b_fsha=e49b_fsha,
                    manifest_fsha=manifest_fsha,
                )
                input_paths.extend(extra_paths)
                input_ids.extend(extra_ids)
            elif manifest_path is not None and readme_path is not None:
                _, rd_id = _read_regular_file(readme_path)
                input_paths.append(readme_path)
                input_ids.append(rd_id)

            report = validate_bundle18(
                e48_doc,
                e49_doc,
                e49b_doc,
                e48_receipt_file_sha256=e48_fsha,
                e49_receipt_file_sha256=e49_fsha,
                e49b_receipt_file_sha256=e49b_fsha,
                e48_file_bytes=e48_bytes,
                e49_file_bytes=e49_bytes,
                e49b_file_bytes=e49b_bytes,
                expected_e48_receipt_file_sha256=exp_e48_file,
                expected_e48_receipt_sha256=exp_e48_seal,
                expected_e48_script_sha256=exp_e48_script,
                expected_e49_receipt_file_sha256=exp_e49_file,
                expected_e49_receipt_sha256=exp_e49_seal,
                expected_e49_script_sha256=exp_e49_script,
                expected_e49b_receipt_file_sha256=exp_e49b_file,
                expected_e49b_receipt_sha256=exp_e49b_seal,
                expected_e49b_script_sha256=exp_e49b_script,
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
