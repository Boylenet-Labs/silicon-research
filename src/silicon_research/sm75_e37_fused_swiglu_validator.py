"""SILICON E37: Tesla T4 (SM75) 32K receipt validator & 90/90-win re-deriver.

Offline, pure-standard-library, zero-``assert`` (``python3 -O``-safe) validator for
the Bundle 09 SILICON E37 Fused W4A16 QKV / SwiGLU / Proj+Res + CUDA FWHT128 +
E36-INT8 32K head-to-head Tesla T4 receipt.

What this module independently verifies without trusting ``summary`` or stored pass flags:
  * Exact SHA-256 of the raw receipt file, internal canonical ``receipt_sha256`` self-seal,
    and (when supplied or in bundled/pinned mode) exact SHA-256 of the benchmark script
    and its AST-extracted ``CUDA_SRC`` string (never executing the script). Cryptographic
    integrity of the bundled script is anchored by ``EXPECTED_SCRIPT_SHA256`` and
    ``receipt.script_sha256``; static AST rebinding guards provide defense-in-depth
    against static and dynamic rebinding patterns (``MatchStar``, ``MatchMapping``,
    PEP 695 type bindings, ``ast.arg``, ``Nonlocal``, star imports, ``.CUDA_SRC``
    attribute writes/deletes, ``__main__``/``operator``/``builtins``/``importlib``/
    ``inspect`` imports, ``from sys import _getframe``/``_current_frames``/``modules``,
    ``globals()``/``locals()``/``vars()`` mutation, ``getattr`` dynamic expressions,
    ``popitem``, ``__ior__``, ``setattr``/``__setattr__``, ``delattr``/``__delattr__``,
    ``exec``/``eval``, etc.).
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict exact-int (never ``bool`` or ``float``) and finite float parsing (rejecting
    ``NaN``/``Infinity``), unpaired-surrogate rejection, and zero watt credit
    (``fleet_watt_credit_w == 0.0``, no other ``*credit*`` keys).
  * Zero default-0 register-spill verification: strict schema enforcement pinning all
    26 exact compiled PTXAS kernel entry names and requiring explicit exact-int
    ``stack_bytes``, ``spill_store_bytes``, ``spill_load_bytes``, ``registers``, and
    ``smem_bytes`` on every PTXAS entry plus explicit exact-int ``local_bytes == 0`` on
    all 18 queried runtime kernels (5 E36 attention + 13 E37 linear/SwiGLU/FWHT
    kernels), closing the frozen script's ``build_so()`` default-0 aggregation gap.
  * Per-block ``energy_method`` and ``raw_counter_mj_per_iteration`` cross-check against
    ``energy.is_fallback`` and ``energy.source``.
  * Complete coverage & control verification: all 3 seeds (``42``, ``137``, ``2026``),
    all 5 ``M`` values (``1, 2, 4, 8, 16``), both regimes (``mlp_proj``, ``layer_32k``),
    all 4 arms, all 240 randomized forward-then-reverse blocks (deterministic
    ``block_order`` reconstruction), all positive controls (``128/128`` W4 LOP3 unpack,
    ``1024/1024`` INT8 unpack, CUDA FWHT128), 120 pre-timing arm checks + 30 direct
    E37-vs-E36 checks + 75 component W4A16/FWHT equivalence checks, 60/60 negative
    controls re-evaluated against raw metrics, and 120 timed arm correctness &
    ``<= 2%`` wall-vs-event gap checks.
  * Bottom-up arithmetic recomputation of every trial from its 2 raw blocks, every
    summary statistic from its 3 raw trials, and all 90 paired comparisons
    (``{mlp_proj, layer_32k} x {1,2,4,8,16} x {e36_int8, fp16_gqa_shared, fp16_baseline}
    x {wall_ms, event_ms, mj_per_tok_32L}``) including deterministic 10,000-resample
    bootstrap LCB95/CI95 and Student-t CI95 directly from raw ``trials``, plus
    sensitivity diagnostics (6-block vs 3-seed gap, exact 27-resample 3-seed bootstrap,
    Student-t lower bound, and 30/30 raw NVML counter energy wins).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import errno
import hashlib
import hmac
import itertools
import json
import math
import os
import random
import re
import secrets
import stat
import statistics
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

__all__ = [
    "ARMS",
    "BUNDLED_DIR_REL",
    "BUNDLED_RECEIPT_REL",
    "BUNDLED_SCRIPT_REL",
    "CAVEATS",
    "EXPECTED_CELLS",
    "EXPECTED_CUDA_SOURCE_SHA256",
    "EXPECTED_E36_KERNELS",
    "EXPECTED_E37_KERNELS",
    "EXPECTED_PTXAS_COUNT",
    "EXPECTED_PTXAS_KERNELS",
    "EXPECTED_RECEIPT_FILE_SHA256",
    "EXPECTED_RECEIPT_SHA256",
    "EXPECTED_SCRIPT_SHA256",
    "EXPERIMENT_ID",
    "GATES",
    "MODE",
    "M_SWEEP",
    "PRIMARY_METRICS",
    "RECEIPT_SCHEMA",
    "REGIMES",
    "REPORT_SCHEMA",
    "RIVALS",
    "SECONDARY_METRIC",
    "SEEDS",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "default_bundle_dir",
    "default_receipt_path",
    "default_script_path",
    "load_receipt",
    "load_script_digests",
    "logical_bytes",
    "main",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_bundled_e37",
    "validate_receipt",
    "write_report",
]

REPORT_SCHEMA = "boylenet.silicon.e37.fused_swiglu_t4_validator_report.v1"
RECEIPT_SCHEMA = "boylenet.silicon.e37.fused_swiglu_qkv_vs_e36_32k.v1"
EXPERIMENT_ID = "SILICON-E37-FUSED-SWIGLU-QKV-VS-E36-32K-M1-TO-M16"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

EXPECTED_SCRIPT_SHA256 = (
    "90324c85561122aea5ecc0c8cb4d1d991f8a299c88871a0c190f58ee659c15c9"
)
EXPECTED_RECEIPT_FILE_SHA256 = (
    "e6c6e96873f1589a8a1184579d81fbd346e0877ea6606970610a02505bfcbe58"
)
EXPECTED_RECEIPT_SHA256 = (
    "ea5d48e21ad84dbc15c16468c49bc2981bb927416897be4456546d4fddf2ac1f"
)
EXPECTED_CUDA_SOURCE_SHA256 = (
    "0248c5fdc2561573ceeb86b5098730f51a19b106a38d637adf467f63af0c86e7"
)

BUNDLED_DIR_REL = Path("09_colab_t4_fused_swiglu_qkv_e37_32k")
BUNDLED_RECEIPT_REL = (
    BUNDLED_DIR_REL / "receipts" / "e37_fused_swiglu_qkv_vs_e36_32k_receipt.json"
)
BUNDLED_SCRIPT_REL = BUNDLED_DIR_REL / "scripts" / "e37_fused_swiglu_qkv_vs_e36_32k.py"

MAX_BYTES = 4 << 20  # 4 MiB ceiling for receipt or script files
MAX_DEPTH = 64
MAX_STRING = 4096
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

# Model and protocol constants (pinned to the pre-registered E37 protocol).
D_MODEL = 4096
H_Q = 32
H_KV = 8
GQA_G = H_Q // H_KV
HEAD_DIM = 128
D_FF = 14336
N_QKV = D_MODEL + 2 * H_KV * HEAD_DIM
GROUP_SIZE = 128
SEQ_LEN = 32768
N_LAYERS = 32
REF_CLOCK_MHZ = 1335.0
T4_PEAK_GB_S = 320.0
T95_DF2 = 4.303
BOOTSTRAP_SAMPLES = 10000
MIN_NOISE_MARGIN = 0.01
MAX_WALL_VS_EVENT_GAP_PCT = 2.0
MIN_TIMED_ITERS_PER_BLOCK = 40
BLOCKS_PER_ARM_PER_SEED = 2
BLOCKS_PER_SEED = 80
TOTAL_BLOCKS_EXPECTED = 240
EXPECTED_E36_SMEM_BYTES = 16640
EXPECTED_INT8_UNPACK_CASES = 1024
EXPECTED_W4_LOP3_CASES = 128

EXPECTED_PTXAS_KERNELS: frozenset[str] = frozenset(
    {
        "_Z20w4a16_simt_m1_kernelPK6__halfPK5uint4S1_PS_ii",
        "_Z21fused_add_fp16_kernelPK6__halfS1_PS_i",
        "_Z22reduce_sk2_fp16_kernelPKfP6__halfi",
        "_Z23e36_unpack_probe_kernelP6__half",
        "_Z24fused_swiglu_fp16_kernelPK6__halfPS_ii",
        "_Z24w4a16_wmma_splitk_kernelPK6__halfPK5uint4S1_Pfiiii",
        "_Z30reduce_splitk_attn_fp16_kernelPKfS0_S0_P6__halfi",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi1ELi4ELi2EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi1ELi4ELi3EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi2ELi2ELi2EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi2ELi2ELi3EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi4ELi1ELi2EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3719fwht128_q_kv_kernelEPK6__halfPS0_PaS3_i",
        "_ZN3e3721reduce_sk2_res_kernelILb1EEEvPKfPK6__halfPS3_i",
        "_ZN3e3722mma_linear_pipe_kernelILi2ELb0ELb0EEEvPK6__halfPK5uint4S3_S3_Pviiii",
        "_ZN3e3722mma_linear_pipe_kernelILi2ELb0ELb1EEEvPK6__halfPK5uint4S3_S3_Pviiii",
        "_ZN3e3722mma_swiglu_pipe_kernelILi1EEEvPK6__halfPK5uint4S3_S6_S3_PS1_iii",
        "_ZN3e3722unpack_w4_probe_kernelEP6__half",
        "_ZN3e3725simt_tiledk_linear_kernelILi2ELi1024ELb1EEEvPK6__halfPK5uint4S3_S3_PS1_ii",
        "_ZN3e3729simt_persistent_linear_kernelILi1ELi14336ELi128ELi2ELb1EEEvPK6__halfPK5uint4S3_S3_PS1_i",
        "_ZN3e3729simt_persistent_linear_kernelILi1ELi4096ELi128ELi4ELb0EEEvPK6__halfPK5uint4S3_S3_PS1_i",
        "_ZN3e3729simt_persistent_linear_kernelILi1ELi4096ELi128ELi4ELb1EEEvPK6__halfPK5uint4S3_S3_PS1_i",
        "_ZN3e3729simt_persistent_linear_kernelILi2ELi4096ELi128ELi3ELb0EEEvPK6__halfPK5uint4S3_S3_PS1_i",
        "_ZN3e3729simt_persistent_linear_kernelILi2ELi4096ELi128ELi3ELb1EEEvPK6__halfPK5uint4S3_S3_PS1_i",
        "_ZN3e3729simt_persistent_swiglu_kernelILi1ELi4096ELi128ELi4EEEvPK6__halfPK5uint4S3_S6_S3_PS1_i",
        "_ZN3e3729simt_persistent_swiglu_kernelILi2ELi4096ELi128ELi3EEEvPK6__halfPK5uint4S3_S6_S3_PS1_i",
    }
)
EXPECTED_PTXAS_COUNT = len(EXPECTED_PTXAS_KERNELS)  # 26

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY = [7, 5]

REGIMES: tuple[str, ...] = ("mlp_proj", "layer_32k")
M_SWEEP: tuple[int, ...] = (1, 2, 4, 8, 16)
SEEDS: tuple[int, ...] = (42, 137, 2026)
ARMS: tuple[str, ...] = (
    "fp16_baseline",
    "fp16_gqa_shared",
    "e36_int8",
    "e37_fused",
)
RIVALS: tuple[str, ...] = ("e36_int8", "fp16_gqa_shared", "fp16_baseline")
HEADLINE_METRICS: tuple[str, ...] = ("wall_ms", "event_ms")
PRIMARY_METRICS: tuple[str, ...] = ("wall_ms", "event_ms", "mj_per_tok_32L")
SECONDARY_METRIC = "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"
EXPECTED_CELLS = len(REGIMES) * len(M_SWEEP) * len(RIVALS) * len(PRIMARY_METRICS)  # 90

EXPECTED_E36_KERNELS: frozenset[str] = frozenset(
    {
        "e36<1,4> 3/SM",
        "e36<1,4> 2/SM",
        "e36<2,2> 3/SM",
        "e36<2,2> 2/SM",
        "e36<4,1> 2/SM",
    }
)
EXPECTED_E37_KERNELS: frozenset[str] = frozenset(
    {
        "e37_simt_lin_m1_k4096_nores",
        "e37_simt_lin_m1_k4096_res",
        "e37_simt_lin_m2_k4096_nores",
        "e37_simt_lin_m2_k4096_res",
        "e37_simt_lin_m1_k14336_res",
        "e37_simt_swiglu_m1",
        "e37_simt_swiglu_m2",
        "e37_simt_tiledk_m2_k14336_res",
        "e37_mma_lin_n4k1_s2_sk1",
        "e37_mma_lin_n4k1_s2_sk2",
        "e37_mma_swiglu_s1",
        "e37_reduce_sk2_res",
        "e37_fwht128_q_kv",
    }
)

MAX_HADAMARD_SQ_ERR = 1e-5
MIN_POS_KV_COSINE = 0.9999
MIN_POS_FWHT_Q_COSINE = 0.99999

GATES: dict[str, dict[str, float]] = {
    "mlp_proj/fp16": {
        "cosine": 0.9999,
        "cosine_without_residual": 0.9999,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.01,
    },
    "mlp_proj/quant": {
        "cosine": 0.995,
        "cosine_without_residual": 0.985,
        "max_abs_err": 0.1,
        "rel_l2_err": 0.1,
    },
    "layer_32k/fp16": {
        "cosine": 0.9999,
        "cosine_without_residual": 0.9999,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.01,
    },
    "layer_32k/quant": {
        "cosine": 0.995,
        "cosine_without_residual": 0.985,
        "max_abs_err": 0.1,
        "rel_l2_err": 0.1,
    },
    "component_w4_equivalence": {
        "cosine": 0.999,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.01,
    },
    "e37_vs_e36_direct": {
        "cosine": 0.999,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.01,
    },
    "fwht128": {
        "cosine": 0.9999,
        "max_abs_err": 0.002,
        "rel_l2_err": 0.002,
    },
}

COMPONENT_CHECKS: dict[str, str] = {
    "qkv_vs_w4_dequant": "component_w4_equivalence",
    "o_proj_res_vs_w4_dequant": "component_w4_equivalence",
    "fused_swiglu_vs_w4_dequant": "component_w4_equivalence",
    "down_proj_res_vs_w4_dequant": "component_w4_equivalence",
    "fwht128_q_rot_vs_hadamard": "fwht128",
}

NEGATIVE_CONTROL_SPECS: dict[str, tuple[str, bool]] = {
    "layer with W_o not folded by (I x H)": ("layer_32k/quant", True),
    "mlp output missing residual x": ("component_w4_equivalence", False),
    "mlp output doubled (cosine still 1)": ("mlp_proj/quant", True),
    "swiglu without silu (raw gate*up)": ("component_w4_equivalence", False),
}

EXPECTED_MODEL_CONFIG: dict[str, Any] = {
    "arch": "Llama-3-8B-shaped decode layer, synthetic weights and 32K KV cache",
    "d_model": D_MODEL,
    "h_q": H_Q,
    "h_kv": H_KV,
    "head_dim": HEAD_DIM,
    "d_ff": D_FF,
    "seq_len": SEQ_LEN,
    "M": list(M_SWEEP),
}

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "started_utc",
        "finished_utc",
        "simulation_only",
        "fleet_watt_credit_w",
        "status",
        "verdict",
        "verdict_rule",
        "verdict_reasons",
        "gates",
        "headline_metrics",
        "secondary_metric",
        "script_sha256",
        "script_sha256_source",
        "cuda_source_sha256",
        "model_config",
        "protocol",
        "notes",
        "pre_timing_checks",
        "negative_controls",
        "correctness_failures",
        "hardware",
        "nvcc_build",
        "kernel_facts",
        "positive_controls",
        "block_order",
        "burn_in",
        "energy",
        "summary",
        "trials",
        "receipt_sha256",
    }
)

_HARDWARE_KEYS = frozenset(
    {
        "gpu_name",
        "driver_version",
        "gpu_uuid_sha8",
        "memory_total_mib",
        "power_limit_w",
        "temp_c_at_start",
        "compute_capability",
        "cuda_version_torch",
        "torch_version",
        "triton_version",
        "nvcc_version",
        "python_version",
        "sdpa_backend",
    }
)

_PROTOCOL_KEYS = frozenset(
    {
        "seeds",
        "blocks_per_seed",
        "total_blocks",
        "blocks_per_arm_per_seed",
        "min_timed_iters_per_block",
        "block_window_s",
        "warmup_s_per_block",
        "bootstrap_samples",
        "reference_clock_mhz",
        "arms",
        "ordering",
    }
)

_BLOCK_KEYS = frozenset(
    {
        "iters",
        "wall_ms",
        "event_ms",
        "wall_vs_event_gap_pct",
        "mj_per_iteration",
        "raw_counter_mj_per_iteration",
        "avg_power_w",
        "energy_method",
        "sm_clock_mhz",
        "sm_clock_mhz_min",
        "sm_clock_mhz_max",
        "temp_c_start",
        "temp_c_end",
        "throttle_bits",
        "throttle_reasons",
        "power_cap_sample_fraction",
        "thermal_sample_fraction",
        "discarded_attempts",
    }
)

_TRIAL_ARM_KEYS = frozenset(
    {
        "seed",
        "wall_ms",
        "event_ms",
        "mj_per_tok_32L",
        SECONDARY_METRIC,
        "timed_iters",
        "wall_vs_event_gap_pct",
        "wall_vs_event_within_2pct",
        "per_iteration_event_ms",
        "tok_s_32L",
        "mj_per_tok_32L_raw_counter_delta",
        "avg_power_w",
        "sm_clock_mhz",
        "effective_memory_gb_s",
        "temp_c_start",
        "temp_c_end",
        "temp_c_max",
        "throttle_bits",
        "throttle_reasons",
        "power_capped",
        "thermally_throttled",
        "energy_methods",
        "correctness",
        "blocks",
    }
)

_SPREAD_KEYS = frozenset({"mean", "median", "std", "cv_pct", "min", "max"})

_SUMMARY_ARM_KEYS = frozenset(
    {
        "n_seeds",
        "wall_ms",
        "event_ms",
        "max_wall_vs_event_gap_pct",
        "wall_vs_event_within_2pct",
        "mj_per_tok_32L",
        SECONDARY_METRIC,
        "tok_s_32L",
        "avg_power_w",
        "sm_clock_mhz_per_seed",
        "effective_memory_gb_s",
        "pct_of_t4_peak_bandwidth",
        "temp_c_max",
        "seeds_power_capped",
        "seeds_thermally_throttled",
        "worst",
    }
)

_COUNTER_ENERGY_METHODS = frozenset({"counter_edge_aligned", "counter_start_end_delta"})
_FALLBACK_ENERGY_METHOD = "power_trapezoid"

_BANNED_DYNAMIC_NAMES = frozenset(
    {
        "exec",
        "eval",
        "setattr",
        "delattr",
        "__setattr__",
        "__delattr__",
        "__import__",
        "__builtins__",
        "builtins",
        "compile",
    }
)
_BANNED_DYNAMIC_ATTRS = frozenset(
    {
        "__dict__",
        "__globals__",
        "__builtins__",
        "__setattr__",
        "__delattr__",
        "_getframe",
        "_current_frames",
        "f_globals",
        "f_locals",
        "modules",
        "exec",
        "eval",
        "setattr",
        "delattr",
        "popitem",
        "__ior__",
        "__setitem__",
        "__delitem__",
    }
)
_BANNED_DYNAMIC_MODULES = frozenset(
    {"__main__", "builtins", "importlib", "inspect", "operator"}
)
_READONLY_VARS_ATTRS = frozenset({"values", "keys", "items", "get"})

_SHA_RE = re.compile(r"[0-9a-f]{64}")
_UTC_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_HEX_BITS_RE = re.compile(r"0x[0-9a-fA-F]+")

Row = dict[str, Any]
Bounds = tuple[float, float]

_POS_MS: Bounds = (1e-6, 1e7)
_POS_MJ: Bounds = (1e-6, 1e15)
_POS_W: Bounds = (0.1, 2000.0)
_POS_MHZ: Bounds = (1.0, 5000.0)
_POS_RATIO: Bounds = (1e-9, 1e12)
_COSINE_BOUNDS: Bounds = (-1.000001, 1.000001)
_NONNEG_ERR: Bounds = (0.0, 1e9)
_TEMP_BOUNDS: Bounds = (-20.0, 150.0)
_FRAC_BOUNDS: Bounds = (0.0, 1.0)

CAVEATS: tuple[str, ...] = (
    (
        "PASS certifies offline receipt integrity and 90/90 paired benchmark win "
        "re-derivation only; fleet_watt_credit_w is strictly 0.0 W (no fleet-level "
        "watt savings claim)."
    ),
    (
        "The internal receipt_sha256 self-seal verifies internal canonical consistency, "
        "not cryptographic GPU execution attestation."
    ),
    (
        "6-block bootstrap resamples share 3 independent seeds, inputs, and device "
        "state, and unweighted 6-block geomeans differ from iteration-weighted 3-seed "
        "geomeans by up to 3.67% (8.392x vs 8.700x at M=1 mlp_proj vs fp16_baseline); "
        "sensitivity checks retain >= 1.286119x (exact 27-resample 3-seed bootstrap), "
        ">= 1.245065x (paired 3-seed Student-t CI95 lower bound), and 30/30 raw NVML "
        "counter energy wins."
    ),
    (
        "Receipt floats are rounded to 6 significant digits (%.6g): cosine 1.000000 "
        "means above gate threshold rather than bit-exact (direct E37-vs-E36 max abs "
        "diff up to 0.000488281)."
    ),
    (
        "Burn-in warmed 43 C -> 60 C without reaching steady temperature "
        "(reached_steady_temperature: false) and measurement spanned 60 C -> 78 C "
        "under the 70 W software power cap (240/240 sw_power_cap, 0/240 thermal "
        "throttle)."
    ),
    (
        "Frozen script build_so() uses default-0 PTXAS lookup; this standalone "
        "validator closes that gap by strictly requiring explicit zero spill/stack "
        "fields on all 26/26 PTXAS entries and local_bytes == 0 on all 18/18 queried "
        "runtime kernels. Benchmark scope is synthetic single-layer x 32 extrapolation "
        "omitting RMSNorm, RoPE, and KV-cache append."
    ),
)


class ValidationError(ValueError):
    """A receipt, script, or output path that must be refused (CLI exit 2)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _fail(code: str, detail: str) -> NoReturn:
    raise ValidationError(code, detail)


# ---------------------------------------------------------------- default paths
def default_bundle_dir() -> Path:
    """``<repo>/09_colab_t4_fused_swiglu_qkv_e37_32k`` next to ``src/``."""
    return Path(__file__).resolve().parents[2] / BUNDLED_DIR_REL


def default_receipt_path() -> Path:
    """Bundled E37 live Tesla T4 receipt path."""
    return Path(__file__).resolve().parents[2] / BUNDLED_RECEIPT_REL


def default_script_path() -> Path:
    """Bundled E37 benchmark script path."""
    return Path(__file__).resolve().parents[2] / BUNDLED_SCRIPT_REL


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


def _check_depth(text: str) -> None:
    """Bound JSON nesting iteratively before passing to json.loads."""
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
    """Parse E37 receipt bytes strictly without admitting NaN/Inf or duplicate keys."""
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
) -> tuple[dict[str, Any], str, tuple[int, int]]:
    """Read and strictly parse an E37 receipt; return (doc, file_sha256, (st_dev, st_ino))."""
    raw, identity = _read_regular_file(path)
    file_sha256 = hashlib.sha256(raw).hexdigest()
    return parse_receipt(raw), file_sha256, identity


def _build_parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def _is_safe_readonly_globals_get(
    node: ast.Name, parents: Mapping[ast.AST, ast.AST]
) -> bool:
    """Allow only ``globals().get('<literal>')``; refuse all other uses of ``globals``."""
    if not isinstance(node.ctx, ast.Load):
        return False
    call = parents.get(node)
    if (
        not isinstance(call, ast.Call)
        or call.func is not node
        or call.args
        or call.keywords
    ):
        return False
    attr = parents.get(call)
    if not isinstance(attr, ast.Attribute) or attr.value is not call:
        return False
    if attr.attr != "get":
        return False
    outer_call = parents.get(attr)
    if (
        not isinstance(outer_call, ast.Call)
        or outer_call.func is not attr
        or outer_call.keywords
        or not 1 <= len(outer_call.args) <= 2
    ):
        return False
    key_arg = outer_call.args[0]
    return isinstance(key_arg, ast.Constant) and key_arg.value == "__file__"


def _is_safe_readonly_vars_self(
    node: ast.Name, parents: Mapping[ast.AST, ast.AST]
) -> bool:
    """Allow only ``vars(self).<readonly>()``; refuse 0-arg ``vars()`` or module ``vars``."""
    if not isinstance(node.ctx, ast.Load):
        return False
    call = parents.get(node)
    if (
        not isinstance(call, ast.Call)
        or call.func is not node
        or call.keywords
        or len(call.args) != 1
    ):
        return False
    arg0 = call.args[0]
    if not (isinstance(arg0, ast.Name) and arg0.id == "self"):
        return False
    attr = parents.get(call)
    if (
        not isinstance(attr, ast.Attribute)
        or attr.value is not call
        or attr.attr not in _READONLY_VARS_ATTRS
    ):
        return False
    outer_call = parents.get(attr)
    return isinstance(outer_call, ast.Call) and outer_call.func is attr


def _enclosing_function_name(
    node: ast.AST, parents: Mapping[ast.AST, ast.AST]
) -> str | None:
    cur: ast.AST | None = node
    while cur is not None:
        cur = parents.get(cur)
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return cur.name
    return None


def _is_safe_sys_access(node: ast.Name, parents: Mapping[ast.AST, ast.AST]) -> bool:
    """Allow ``sys`` only as ``sys.<non-banned-attr>``; refuse aliasing or passing ``sys``."""
    if not isinstance(node.ctx, ast.Load):
        return False
    parent = parents.get(node)
    return (
        isinstance(parent, ast.Attribute)
        and parent.value is node
        and not parent.attr.startswith("_")
        and parent.attr not in _BANNED_DYNAMIC_ATTRS
        and parent.attr not in _BANNED_DYNAMIC_NAMES
    )


def _is_safe_getattr_call(node: ast.Name, parents: Mapping[ast.AST, ast.AST]) -> bool:
    """Allow only safe read-only ``getattr`` patterns used by the frozen E37 harness.

    Permits constant non-private, non-banned string attribute lookups on non-``sys``
    targets (e.g., ``pynvml``/``torch`` probes) plus the two exact non-subscripted
    dispatch patterns in the frozen harness (``getattr(lib, name)`` inside
    ``build_so`` over ``signatures.items()`` and ``getattr(arm, regime)`` inside
    ``pre_timing_gate`` / ``timed_block``). Rejects dynamic expressions such as
    concatenated attribute names, subscripted results, and aliased ``getattr``.
    """
    if not isinstance(node.ctx, ast.Load):
        return False
    call = parents.get(node)
    if (
        not isinstance(call, ast.Call)
        or call.func is not node
        or call.keywords
        or not 2 <= len(call.args) <= 3
        or any(isinstance(arg, ast.Starred) for arg in call.args)
    ):
        return False
    if isinstance(parents.get(call), ast.Subscript):
        return False
    target, attr_arg = call.args[0], call.args[1]
    if isinstance(target, ast.Name) and target.id == "sys":
        return False
    if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
        name = attr_arg.value
        return (
            bool(name)
            and not name.startswith("_")
            and name not in _BANNED_DYNAMIC_ATTRS
            and name not in _BANNED_DYNAMIC_NAMES
            and name not in {"globals", "locals", "vars", "CUDA_SRC"}
        )
    if (
        len(call.args) == 2
        and isinstance(target, ast.Name)
        and isinstance(attr_arg, ast.Name)
    ):
        fn_name = _enclosing_function_name(call, parents)
        if (target.id, attr_arg.id) == ("lib", "name") and fn_name == "build_so":
            assign = parents.get(call)
            loop = parents.get(assign) if isinstance(assign, ast.Assign) else None
            return (
                isinstance(loop, ast.For)
                and isinstance(loop.iter, ast.Call)
                and isinstance(loop.iter.func, ast.Attribute)
                and isinstance(loop.iter.func.value, ast.Name)
                and loop.iter.func.value.id == "signatures"
                and loop.iter.func.attr == "items"
            )
        if (target.id, attr_arg.id) == ("arm", "regime") and fn_name in {
            "pre_timing_gate",
            "timed_block",
        }:
            return isinstance(parents.get(call), (ast.Call, ast.Tuple))
    return False


def load_script_digests(
    path: str | os.PathLike[str],
) -> tuple[str, str, tuple[int, int]]:
    """Read an E37 benchmark script safely and return (file_sha256, cuda_src_sha256, id).

    Uses static ``ast.parse`` to locate the single module-level string literal
    ``CUDA_SRC`` without executing code. Static AST rebinding guards provide
    defense-in-depth against static and dynamic rebinding patterns; cryptographic
    integrity of the bundled harness is anchored by pinning ``EXPECTED_SCRIPT_SHA256``
    (and ``receipt.script_sha256`` / ``EXPECTED_CUDA_SOURCE_SHA256``).
    """
    raw, identity = _read_regular_file(path)
    file_sha256 = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_SCRIPT_UTF8", f"{path} is not valid UTF-8")
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        _fail("BAD_SCRIPT_SYNTAX", f"{path}: {exc}")

    bindings: list[ast.AST] = []
    single_target_node: ast.Name | None = None
    cuda_src: str | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "CUDA_SRC":
                    bindings.append(node)
                    if (
                        isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str)
                        and single_target_node is None
                    ):
                        single_target_node = target
                        cuda_src = node.value.value
                    else:
                        _fail(
                            "CUDA_SRC_REBOUND",
                            f"{path} has non-literal or repeated top-level CUDA_SRC assignment",
                        )
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name) and node.target.id == "CUDA_SRC":
                bindings.append(node)
                if (
                    isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                    and single_target_node is None
                ):
                    single_target_node = node.target
                    cuda_src = node.value.value
                else:
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} has non-literal or repeated top-level CUDA_SRC annotation assignment",
                    )
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "CUDA_SRC"
        ):
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} mutates CUDA_SRC via augmented assignment",
            )
    if len(bindings) > 1:
        _fail(
            "CUDA_SRC_REBOUND",
            f"{path} assigns CUDA_SRC {len(bindings)} times at module level",
        )
    if cuda_src is None or single_target_node is None or not cuda_src.strip():
        _fail("CUDA_SRC_MISSING", f"{path} has no top-level string literal CUDA_SRC")

    def _ast_types(*names: str) -> tuple[type[ast.AST], ...]:
        found: list[type[ast.AST]] = []
        for name in names:
            cls = getattr(ast, name, None)
            if isinstance(cls, type) and issubclass(cls, ast.AST):
                found.append(cls)
        return tuple(found)

    match_name_nodes = _ast_types("MatchAs", "MatchStar")
    match_mapping_nodes = _ast_types("MatchMapping")
    type_param_nodes = _ast_types("TypeVar", "ParamSpec", "TypeVarTuple")
    type_alias_nodes = _ast_types("TypeAlias")
    parents = _build_parent_map(tree)

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and node.id == "CUDA_SRC"
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and node is not single_target_node
        ):
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} rebinds or deletes CUDA_SRC outside its single top-level literal assignment",
            )
        if (
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.ExceptHandler,
                ),
            )
            and node.name == "CUDA_SRC"
        ):
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} redefines CUDA_SRC at line {node.lineno}",
            )
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "CUDA_SRC"
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ):
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} mutates or deletes attribute CUDA_SRC",
            )
        if isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} uses wildcard star import (from ... import *)",
                )
            mod_root = (node.module or "").split(".")[0]
            if mod_root in _BANNED_DYNAMIC_MODULES:
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} imports dynamic namespace module {mod_root!r}",
                )
            for alias in node.names:
                if (
                    alias.name in _BANNED_DYNAMIC_ATTRS
                    or alias.name in _BANNED_DYNAMIC_NAMES
                    or (mod_root == "sys" and alias.name.startswith("_"))
                ):
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} imports banned dynamic symbol {alias.name!r}",
                    )
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_root = alias.name.split(".")[0]
                if mod_root in _BANNED_DYNAMIC_MODULES:
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} imports dynamic namespace module {alias.name!r}",
                    )
                if mod_root == "sys" and alias.asname is not None:
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} aliases sys import as {alias.asname!r}",
                    )
        if isinstance(node, ast.alias) and (
            (node.asname or node.name.split(".")[0]) == "CUDA_SRC"
        ):
            _fail("CUDA_SRC_REBOUND", f"{path} imports CUDA_SRC")
        if isinstance(node, (ast.Global, ast.Nonlocal)) and "CUDA_SRC" in node.names:
            _fail("CUDA_SRC_REBOUND", f"{path} declares global/nonlocal CUDA_SRC")
        if isinstance(node, ast.arg) and node.arg == "CUDA_SRC":
            _fail("CUDA_SRC_REBOUND", f"{path} binds CUDA_SRC as a parameter")
        if (
            match_name_nodes
            and isinstance(node, match_name_nodes)
            and getattr(node, "name", None) == "CUDA_SRC"
        ):
            _fail("CUDA_SRC_REBOUND", f"{path} binds CUDA_SRC in match pattern")
        if (
            match_mapping_nodes
            and isinstance(node, match_mapping_nodes)
            and getattr(node, "rest", None) == "CUDA_SRC"
        ):
            _fail("CUDA_SRC_REBOUND", f"{path} binds CUDA_SRC in match mapping")
        if (
            type_param_nodes
            and isinstance(node, type_param_nodes)
            and getattr(node, "name", None) == "CUDA_SRC"
        ):
            _fail("CUDA_SRC_REBOUND", f"{path} binds CUDA_SRC as a type parameter")
        if type_alias_nodes and isinstance(node, type_alias_nodes):
            alias_name = getattr(node, "name", None)
            if alias_name == "CUDA_SRC" or (
                isinstance(alias_name, ast.Name) and alias_name.id == "CUDA_SRC"
            ):
                _fail("CUDA_SRC_REBOUND", f"{path} binds CUDA_SRC as a type alias")

        # Dynamic namespace mutation / code-execution guards
        if isinstance(node, ast.Name):
            if node.id in _BANNED_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} references dynamic execution/mutation name {node.id!r}",
                )
            if node.id == "locals":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} references locals() which can alias/mutate namespace",
                )
            if node.id == "globals" and not _is_safe_readonly_globals_get(
                node, parents
            ):
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} uses globals outside strict read-only globals().get('<str>')",
                )
            if node.id == "vars" and not _is_safe_readonly_vars_self(node, parents):
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} uses vars outside strict read-only vars(self).<readonly>()",
                )
            if node.id == "sys" and not _is_safe_sys_access(node, parents):
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} uses sys outside direct safe attribute access",
                )
            if node.id == "getattr" and not _is_safe_getattr_call(node, parents):
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} uses dynamic or disallowed getattr()",
                )
        if isinstance(node, ast.Attribute) and node.attr in _BANNED_DYNAMIC_ATTRS:
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} accesses dynamic/mutating attribute {node.attr!r}",
            )

    cuda_sha256 = hashlib.sha256(cuda_src.encode("utf-8")).hexdigest()
    return file_sha256, cuda_sha256, identity


def canonical_json(obj: Any) -> bytes:
    """Serialize canonically (sorted keys, compact separators, finite numbers only)."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def canonical_sha256(doc: Mapping[str, Any], digest_key: str = "receipt_sha256") -> str:
    """Compute canonical SHA-256 self-seal excluding ``digest_key``."""
    body = {key: value for key, value in doc.items() if key != digest_key}
    return hashlib.sha256(canonical_json(body)).hexdigest()


def _walk_strings(doc: Any) -> Iterator[tuple[str, bool]]:
    """Yield (text, is_key) for every key and string value iteratively."""
    stack: list[tuple[Any, int, bool]] = [(doc, 1, False)]
    while stack:
        node, depth, is_key = stack.pop()
        if isinstance(node, str):
            yield node, is_key
            continue
        if not isinstance(node, (dict, list, tuple)):
            continue
        if depth > MAX_DEPTH:
            _fail("TOO_DEEP", f"nesting exceeds {MAX_DEPTH}")
        if isinstance(node, dict):
            for key, value in node.items():
                stack.append((key, depth + 1, True))
                stack.append((value, depth + 1, False))
        else:
            stack.extend((value, depth + 1, False) for value in node)


# ---------------------------------------------------------------- typed helpers
def _obj(
    value: Any,
    keys: frozenset[str],
    where: str,
    optional: frozenset[str] = frozenset(),
) -> Row:
    if not isinstance(value, dict):
        _fail("SCHEMA", f"{where} must be an object")
    missing = keys - value.keys()
    unknown = value.keys() - keys - optional
    if missing or unknown:
        _fail(
            "SCHEMA",
            f"{where} missing={sorted(missing)} unknown={sorted(map(repr, unknown))}",
        )
    return value


def _num(value: Any, where: str, bounds: Bounds) -> float:
    if type(value) not in (int, float):
        _fail("SCHEMA", f"{where} must be a number")
    val = float(value)
    if not math.isfinite(val):
        _fail("NON_FINITE", f"{where}={value!r} is non-finite")
    if not bounds[0] <= val <= bounds[1]:
        _fail("OUT_OF_RANGE", f"{where}={val!r} outside [{bounds[0]}, {bounds[1]}]")
    return val


def _int(value: Any, where: str, low: int, high: int) -> int:
    if type(value) is not int:
        _fail("SCHEMA", f"{where} must be an integer")
    if not low <= value <= high:
        _fail("OUT_OF_RANGE", f"{where}={value} outside [{low}, {high}]")
    return value


def _exact_int_list(value: Any, expected: Sequence[int], where: str, code: str) -> None:
    if not isinstance(value, list) or any(type(item) is not int for item in value):
        _fail("SCHEMA", f"{where} must be a list of exact integers")
    if len(value) != len(set(value)):
        _fail(code, f"{where} contains duplicate entries: {value!r}")
    if value != list(expected):
        _fail(code, f"{where}={value!r}, expected {list(expected)!r}")


def _bool(value: Any, where: str) -> bool:
    if type(value) is not bool:
        _fail("SCHEMA", f"{where} must be a boolean")
    return value


def _str(value: Any, where: str) -> str:
    if type(value) is not str or not value:
        _fail("SCHEMA", f"{where} must be a non-empty string")
    return value


def _sha(value: Any, where: str, code: str = "DIGEST_MISSING") -> str:
    if type(value) is not str or not _SHA_RE.fullmatch(value):
        _fail(code, f"{where} must be 64 lowercase hex characters")
    return value


def _utc(value: Any, where: str) -> datetime:
    text = _str(value, where)
    if not _UTC_RE.fullmatch(text):
        _fail("SCHEMA", f"{where} must match YYYY-MM-DDTHH:MM:SSZ")
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        _fail("SCHEMA", f"{where} is not a valid UTC timestamp")


def _check_close(
    reported: float,
    computed: float,
    where: str,
    *,
    rel_tol: float = 5e-5,
    abs_tol: float = 1e-9,
    code: str = "DERIVED_MISMATCH",
) -> None:
    if not math.isfinite(reported) or not math.isfinite(computed):
        _fail("NON_FINITE", f"{where} involves a non-finite number")
    limit = max(abs_tol, rel_tol * max(abs(reported), abs(computed)))
    if abs(reported - computed) > limit:
        _fail(
            code,
            f"{where}={reported!r} contradicts recomputed {computed!r} "
            f"(diff={abs(reported - computed):.3e} > tol={limit:.3e})",
        )


# ---------------------------------------------------------------- domain math
def logical_bytes(regime: str, arm: str) -> int:
    """Minimum logical bytes moved per iteration (matching the E37 protocol formula)."""
    if regime not in REGIMES:
        _fail("SCHEMA", f"unknown regime {regime!r}")
    if arm not in ARMS:
        _fail("SCHEMA", f"unknown arm {arm!r}")
    int8_kv = 2 * H_KV * SEQ_LEN * (HEAD_DIM + 2)
    fp16_kv = 2 * H_KV * SEQ_LEN * HEAD_DIM * 2
    n_weights = (
        N_QKV * D_MODEL + D_MODEL * D_MODEL + (2 * D_FF) * D_MODEL + D_MODEL * D_FF
    )
    if arm.startswith("fp16"):
        w_bytes = n_weights * 2
        if regime == "mlp_proj":
            return w_bytes
        kv = fp16_kv if arm == "fp16_gqa_shared" else fp16_kv * (GQA_G + 1 + GQA_G)
        return kv + w_bytes
    w_bytes = n_weights // 2 + (n_weights // GROUP_SIZE) * 2
    return w_bytes if regime == "mlp_proj" else (int8_kv + w_bytes)


def _gate_key(regime: str, arm: str) -> str:
    kind = "fp16" if arm.startswith("fp16") else "quant"
    return f"{regime}/{kind}"


def _evaluate_gate(
    metrics: Mapping[str, Any],
    limits: Mapping[str, float],
    label: str,
) -> list[str]:
    """Fail-closed gate evaluator: any missing, None, non-finite, or out-of-limit metric fails."""
    failures: list[str] = []
    for key, limit in limits.items():
        val = metrics.get(key)
        if type(val) in (int, float):
            fval = float(val)
            ok = math.isfinite(fval) and (
                fval >= limit if key.startswith("cosine") else 0.0 <= fval <= limit
            )
        else:
            ok = False
        if not ok:
            op = ">=" if key.startswith("cosine") else "<="
            failures.append(f"{label}: {key}={val!r} (limit {op} {limit})")
    return failures


def _validate_metric_dict(
    raw: Any,
    where: str,
    *,
    expect_finite_flag: bool,
    expect_without_residual: bool,
) -> Row:
    keys = {"cosine", "max_abs_err", "rel_l2_err"}
    if expect_finite_flag:
        keys.add("finite")
    if expect_without_residual:
        keys.add("cosine_without_residual")
    obj = _obj(raw, frozenset(keys), where)
    out: Row = {}
    if expect_finite_flag:
        out["finite"] = _bool(obj["finite"], f"{where}.finite")
    for key in ("cosine", "cosine_without_residual", "max_abs_err", "rel_l2_err"):
        if key not in obj:
            continue
        val = obj[key]
        if val is None:
            out[key] = None
        else:
            bounds = _COSINE_BOUNDS if key.startswith("cosine") else _NONNEG_ERR
            out[key] = _num(val, f"{where}.{key}", bounds)
    return out


def _expected_block_schedule(seed: int) -> list[str]:
    """Deterministically reconstruct the exact forward+reverse block order for ``seed``."""
    rng = random.Random(f"e37-{seed}")
    groups = [(m, regime) for m in M_SWEEP for regime in REGIMES]
    rng.shuffle(groups)
    schedule: list[tuple[int, str, str]] = []
    for m, regime in groups:
        order = list(ARMS)
        rng.shuffle(order)
        schedule.extend((m, regime, arm) for arm in order)
    schedule.extend(schedule[::-1])
    return [f"M={m} {regime} {arm}" for m, regime, arm in schedule]


def _bootstrap_geomean_ci(
    ratios: Sequence[float],
    seed_key: str,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> tuple[float, list[float]]:
    """Deterministic paired bootstrap on geometric mean (exact E37 protocol algorithm)."""
    rng = random.Random(f"e37-boot-{seed_key}")
    n = len(ratios)
    logs = [math.log(r) for r in ratios]
    means = sorted(
        sum(logs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    lcb95 = math.exp(means[int(0.05 * n_boot)])
    lo95 = math.exp(means[int(0.025 * n_boot)])
    hi95 = math.exp(means[min(n_boot - 1, int(0.975 * n_boot))])
    return lcb95, [lo95, hi95]


def _exact_3seed_27_bootstrap_lcb95(ratios: Sequence[float]) -> float:
    """Exact 27-resample 3-seed bootstrap one-sided 95% LCB (index int(0.05 * 27) = 1)."""
    logs = [math.log(r) for r in ratios]
    means = sorted(
        sum(combo) / len(logs) for combo in itertools.product(logs, repeat=len(logs))
    )
    return math.exp(means[int(0.05 * len(means))])


def _classify_pair(
    lcb95: float,
    ci95_hi: float,
    geomean: float,
    min_ratio: float,
    max_ratio: float,
    margin: float,
) -> str:
    if lcb95 > 1.0 and geomean >= 1.0 + margin and min_ratio > 1.0:
        return "E37_WIN"
    if ci95_hi < 1.0 and geomean <= 1.0 / (1.0 + margin) and max_ratio < 1.0:
        return "E37_LOSS"
    return "TIE"


# ---------------------------------------------------------------- sections
def _admit_envelope(
    doc: Any,
    *,
    receipt_file_sha256: str | None,
    expected_receipt_file_sha256: str | None,
    expected_receipt_sha256: str | None,
    script_sha256_actual: str | None,
    expected_script_sha256: str | None,
    cuda_source_sha256_actual: str | None,
    expected_cuda_source_sha256: str | None,
) -> Row:
    if not isinstance(doc, dict):
        _fail("NOT_OBJECT", "receipt must be a JSON object")
    for text, is_key in _walk_strings(doc):
        if len(text) > MAX_STRING:
            _fail("STRING_TOO_LONG", f"string exceeds {MAX_STRING} characters")
        if _SURROGATE_RE.search(text):
            _fail("LONE_SURROGATE", "receipt contains an unpaired UTF-16 surrogate")
        if is_key and "credit" in text.casefold() and text != "fleet_watt_credit_w":
            _fail("WATT_CREDIT_CLAIMED", f"receipt carries a credit field: {text!r}")

    if expected_receipt_file_sha256 is not None:
        want_file = _sha(
            expected_receipt_file_sha256,
            "expected_receipt_file_sha256",
            "BAD_EXPECTED_DIGEST",
        )
        if receipt_file_sha256 is None:
            _fail(
                "RECEIPT_FILE_SHA256_MISSING",
                "expected_receipt_file_sha256 was requested without raw file hash",
            )
        if not hmac.compare_digest(receipt_file_sha256, want_file):
            _fail(
                "RECEIPT_FILE_SHA256_MISMATCH",
                f"receipt file sha256={receipt_file_sha256} != expected {want_file}",
            )

    stored_seal = _sha(doc.get("receipt_sha256"), "receipt_sha256", "DIGEST_MISSING")
    try:
        recomputed_seal = canonical_sha256(doc, "receipt_sha256")
    except (TypeError, ValueError) as exc:
        _fail("NOT_CANONICAL", f"cannot canonicalize receipt: {exc}")
    if not hmac.compare_digest(stored_seal, recomputed_seal):
        _fail(
            "DIGEST_MISMATCH",
            f"receipt_sha256={stored_seal} does not match canonical sha256={recomputed_seal}",
        )
    if expected_receipt_sha256 is not None:
        want_seal = _sha(
            expected_receipt_sha256,
            "expected_receipt_sha256",
            "BAD_EXPECTED_DIGEST",
        )
        if not hmac.compare_digest(stored_seal, want_seal):
            _fail(
                "EXPECTED_DIGEST_MISMATCH",
                f"receipt_sha256={stored_seal} != expected {want_seal}",
            )

    _obj(doc, _TOP_KEYS, "receipt")
    if doc["schema_version"] != RECEIPT_SCHEMA:
        _fail(
            "SCHEMA",
            f"schema_version={doc['schema_version']!r}, expected {RECEIPT_SCHEMA!r}",
        )
    if doc["experiment_id"] != EXPERIMENT_ID:
        _fail(
            "SCHEMA",
            f"experiment_id={doc['experiment_id']!r}, expected {EXPERIMENT_ID!r}",
        )

    started = _utc(doc["started_utc"], "started_utc")
    finished = _utc(doc["finished_utc"], "finished_utc")
    if finished < started:
        _fail("SCHEMA", "finished_utc precedes started_utc")

    _bool(doc["simulation_only"], "simulation_only")
    credit = _num(doc["fleet_watt_credit_w"], "fleet_watt_credit_w", (-1e9, 1e9))
    if credit != 0.0:
        _fail("WATT_CREDIT_CLAIMED", f"fleet_watt_credit_w={credit}, only 0.0 allowed")

    _str(doc["status"], "status")
    _str(doc["verdict"], "verdict")
    _str(doc["verdict_rule"], "verdict_rule")
    if not isinstance(doc["verdict_reasons"], list) or not all(
        type(item) is str and bool(item) for item in doc["verdict_reasons"]
    ):
        _fail("SCHEMA", "verdict_reasons must be a list of non-empty strings")
    if (
        not isinstance(doc["headline_metrics"], list)
        or any(type(item) is not str for item in doc["headline_metrics"])
        or doc["headline_metrics"] != list(HEADLINE_METRICS)
    ):
        _fail("SCHEMA", f"headline_metrics must be {list(HEADLINE_METRICS)!r}")
    if doc["secondary_metric"] != SECONDARY_METRIC:
        _fail("SCHEMA", f"secondary_metric must be {SECONDARY_METRIC!r}")
    if not isinstance(doc["notes"], list) or not all(
        type(item) is str and bool(item) for item in doc["notes"]
    ):
        _fail("SCHEMA", "notes must be a list of non-empty strings")

    receipt_script_sha = _sha(doc["script_sha256"], "script_sha256", "DIGEST_MISSING")
    _str(doc["script_sha256_source"], "script_sha256_source")
    receipt_cuda_sha = _sha(
        doc["cuda_source_sha256"], "cuda_source_sha256", "DIGEST_MISSING"
    )

    if expected_script_sha256 is not None:
        want_script = _sha(
            expected_script_sha256,
            "expected_script_sha256",
            "BAD_EXPECTED_DIGEST",
        )
        if not hmac.compare_digest(receipt_script_sha, want_script):
            _fail(
                "EXPECTED_SCRIPT_SHA256_MISMATCH",
                f"receipt script_sha256={receipt_script_sha} != expected {want_script}",
            )
    if script_sha256_actual is not None:
        actual_script = _sha(
            script_sha256_actual, "script_sha256_actual", "DIGEST_MISSING"
        )
        if not hmac.compare_digest(actual_script, receipt_script_sha):
            _fail(
                "SCRIPT_SHA256_MISMATCH",
                f"script file sha256={actual_script} != receipt script_sha256={receipt_script_sha}",
            )
    if expected_cuda_source_sha256 is not None:
        want_cuda = _sha(
            expected_cuda_source_sha256,
            "expected_cuda_source_sha256",
            "BAD_EXPECTED_DIGEST",
        )
        if not hmac.compare_digest(receipt_cuda_sha, want_cuda):
            _fail(
                "EXPECTED_CUDA_SOURCE_SHA256_MISMATCH",
                f"receipt cuda_source_sha256={receipt_cuda_sha} != expected {want_cuda}",
            )
    if cuda_source_sha256_actual is not None:
        actual_cuda = _sha(
            cuda_source_sha256_actual, "cuda_source_sha256_actual", "DIGEST_MISSING"
        )
        if not hmac.compare_digest(actual_cuda, receipt_cuda_sha):
            _fail(
                "CUDA_SOURCE_SHA256_MISMATCH",
                f"script CUDA_SRC sha256={actual_cuda} != receipt cuda_source_sha256={receipt_cuda_sha}",
            )

    model_cfg = _obj(
        doc["model_config"], frozenset(EXPECTED_MODEL_CONFIG), "model_config"
    )
    for key, expected in EXPECTED_MODEL_CONFIG.items():
        if key == "M":
            _exact_int_list(model_cfg["M"], M_SWEEP, "model_config.M", "SCHEMA")
        elif type(model_cfg[key]) is not type(expected) or model_cfg[key] != expected:
            _fail(
                "SCHEMA",
                f"model_config.{key}={model_cfg[key]!r}, expected {expected!r}",
            )

    proto = _obj(doc["protocol"], _PROTOCOL_KEYS, "protocol")
    _exact_int_list(proto["seeds"], SEEDS, "protocol.seeds", "SEED_MISMATCH")
    if (
        _int(proto["blocks_per_seed"], "protocol.blocks_per_seed", 1, 1000)
        != BLOCKS_PER_SEED
    ):
        _fail("SCHEMA", f"protocol.blocks_per_seed must be {BLOCKS_PER_SEED}")
    if (
        _int(proto["total_blocks"], "protocol.total_blocks", 1, 10000)
        != TOTAL_BLOCKS_EXPECTED
    ):
        _fail("SCHEMA", f"protocol.total_blocks must be {TOTAL_BLOCKS_EXPECTED}")
    if (
        _int(
            proto["blocks_per_arm_per_seed"], "protocol.blocks_per_arm_per_seed", 1, 100
        )
        != BLOCKS_PER_ARM_PER_SEED
    ):
        _fail(
            "SCHEMA",
            f"protocol.blocks_per_arm_per_seed must be {BLOCKS_PER_ARM_PER_SEED}",
        )
    if (
        _int(
            proto["min_timed_iters_per_block"],
            "protocol.min_timed_iters_per_block",
            1,
            10000,
        )
        != MIN_TIMED_ITERS_PER_BLOCK
    ):
        _fail(
            "SCHEMA",
            f"protocol.min_timed_iters_per_block must be {MIN_TIMED_ITERS_PER_BLOCK}",
        )
    if (
        _int(proto["bootstrap_samples"], "protocol.bootstrap_samples", 1, 1000000)
        != BOOTSTRAP_SAMPLES
    ):
        _fail("SCHEMA", f"protocol.bootstrap_samples must be {BOOTSTRAP_SAMPLES}")
    _num(proto["block_window_s"], "protocol.block_window_s", (0.01, 3600.0))
    _num(proto["warmup_s_per_block"], "protocol.warmup_s_per_block", (0.0, 3600.0))
    if (
        _num(proto["reference_clock_mhz"], "protocol.reference_clock_mhz", _POS_MHZ)
        != REF_CLOCK_MHZ
    ):
        _fail("SCHEMA", f"protocol.reference_clock_mhz must be {REF_CLOCK_MHZ}")
    arms_obj = _obj(proto["arms"], frozenset(ARMS), "protocol.arms")
    for arm in ARMS:
        _str(arms_obj[arm], f"protocol.arms.{arm}")
    _str(proto["ordering"], "protocol.ordering")

    gates_obj = _obj(
        doc["gates"],
        frozenset((*GATES, "max_wall_vs_event_gap_pct", "zero_register_spills")),
        "gates",
    )
    for gname, expected_limits in GATES.items():
        gentry = _obj(gates_obj[gname], frozenset(expected_limits), f"gates.{gname}")
        for metric, want_limit in expected_limits.items():
            got_limit = _num(gentry[metric], f"gates.{gname}.{metric}", (0.0, 10.0))
            if got_limit != want_limit:
                _fail(
                    "GATE_TAMPERED",
                    f"gates.{gname}.{metric}={got_limit}, expected pre-registered {want_limit}",
                )
    if (
        _num(
            gates_obj["max_wall_vs_event_gap_pct"],
            "gates.max_wall_vs_event_gap_pct",
            (0.0, 100.0),
        )
        != MAX_WALL_VS_EVENT_GAP_PCT
    ):
        _fail(
            "GATE_TAMPERED",
            f"gates.max_wall_vs_event_gap_pct must be {MAX_WALL_VS_EVENT_GAP_PCT}",
        )
    if (
        _bool(gates_obj["zero_register_spills"], "gates.zero_register_spills")
        is not True
    ):
        _fail("GATE_TAMPERED", "gates.zero_register_spills must be true")

    return doc


def _verify_hardware_and_build(
    doc: Row, holds: set[str], flags: set[str]
) -> tuple[Row, Row, int, bool]:
    hw = _obj(doc["hardware"], _HARDWARE_KEYS, "hardware")
    gpu_name = _str(hw["gpu_name"], "hardware.gpu_name")
    for key in (
        "driver_version",
        "gpu_uuid_sha8",
        "cuda_version_torch",
        "torch_version",
        "triton_version",
        "nvcc_version",
        "python_version",
        "sdpa_backend",
    ):
        _str(hw[key], f"hardware.{key}")
    _int(hw["memory_total_mib"], "hardware.memory_total_mib", 1, 1 << 24)
    _num(hw["power_limit_w"], "hardware.power_limit_w", _POS_W)
    _num(hw["temp_c_at_start"], "hardware.temp_c_at_start", _TEMP_BOUNDS)
    cc = hw["compute_capability"]
    if (
        not isinstance(cc, list)
        or len(cc) != 2
        or any(type(part) is not int for part in cc)
    ):
        _fail("SCHEMA", "hardware.compute_capability must be [major, minor]")
    if gpu_name != GPU_NAME or cc != COMPUTE_CAPABILITY:
        holds.add("NOT_SM75_TESLA_T4")

    # Strict zero-default-0 PTXAS spill verification across all 26 compiled kernels
    nvcc = _obj(
        doc["nvcc_build"],
        frozenset(
            {"flags", "seconds", "total_spill_bytes", "zero_register_spills", "ptxas"}
        ),
        "nvcc_build",
    )
    if not isinstance(nvcc["flags"], list) or not all(
        type(f) is str and bool(f) for f in nvcc["flags"]
    ):
        _fail("SCHEMA", "nvcc_build.flags must be a list of strings")
    _num(nvcc["seconds"], "nvcc_build.seconds", (0.0, 86400.0))
    rep_total_spills = _int(
        nvcc["total_spill_bytes"], "nvcc_build.total_spill_bytes", 0, 1 << 30
    )
    rep_zero_spills = _bool(
        nvcc["zero_register_spills"], "nvcc_build.zero_register_spills"
    )
    ptxas = _obj(nvcc["ptxas"], EXPECTED_PTXAS_KERNELS, "nvcc_build.ptxas")
    calc_spill_bytes = 0
    calc_stack_bytes = 0
    ptxas_zero_spill_count = 0
    e36_ptxas_count = 0
    e37_ptxas_count = 0
    for sym, raw_entry in ptxas.items():
        # Every PTXAS record must explicitly present all 5 exact-int fields (zero default-0).
        entry = _obj(
            raw_entry,
            frozenset(
                {
                    "stack_bytes",
                    "spill_store_bytes",
                    "spill_load_bytes",
                    "registers",
                    "smem_bytes",
                }
            ),
            f"nvcc_build.ptxas.{sym}",
        )
        stack_b = _int(entry["stack_bytes"], f"ptxas.{sym}.stack_bytes", 0, 1 << 20)
        store_b = _int(
            entry["spill_store_bytes"], f"ptxas.{sym}.spill_store_bytes", 0, 1 << 20
        )
        load_b = _int(
            entry["spill_load_bytes"], f"ptxas.{sym}.spill_load_bytes", 0, 1 << 20
        )
        _int(entry["registers"], f"ptxas.{sym}.registers", 1, 255)
        smem_b = _int(entry["smem_bytes"], f"ptxas.{sym}.smem_bytes", 0, 1 << 20)
        calc_stack_bytes += stack_b
        calc_spill_bytes += store_b + load_b
        if stack_b == 0 and store_b == 0 and load_b == 0:
            ptxas_zero_spill_count += 1
        else:
            holds.add("E37_KERNEL_SPILL_DETECTED")
        if "e36" in sym and "gqa_int8_mma_stage1_kernel" in sym:
            e36_ptxas_count += 1
            if smem_b != EXPECTED_E36_SMEM_BYTES:
                holds.add("E36_KERNEL_SMEM_MISMATCH")
        if "_ZN3e37" in sym:
            e37_ptxas_count += 1
    if e36_ptxas_count == 0 or e37_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E36 or E37 kernel symbols")
    if rep_total_spills != calc_spill_bytes:
        _fail(
            "DERIVED_MISMATCH",
            f"nvcc_build.total_spill_bytes={rep_total_spills} != sum(store+load)={calc_spill_bytes}",
        )
    if rep_zero_spills != (calc_spill_bytes == 0):
        _fail(
            "DERIVED_MISMATCH",
            f"nvcc_build.zero_register_spills={rep_zero_spills} contradicts total_spill_bytes={calc_spill_bytes}",
        )
    if calc_spill_bytes != 0 or calc_stack_bytes != 0:
        holds.add("E37_KERNEL_SPILL_DETECTED")

    # Strict zero-default-0 runtime kernel_facts verification across all 18 queried kernels
    kf = _obj(
        doc["kernel_facts"],
        frozenset(
            {
                "num_sm",
                "all_kernels_local_bytes_zero",
                "e36_attention_kernels",
                "e37_linear_swiglu_kernels",
                "plan",
            }
        ),
        "kernel_facts",
    )
    num_sm = _int(kf["num_sm"], "kernel_facts.num_sm", 1, 1024)
    rep_all_local_zero = _bool(
        kf["all_kernels_local_bytes_zero"], "kernel_facts.all_kernels_local_bytes_zero"
    )
    e36_raw = _obj(
        kf["e36_attention_kernels"],
        EXPECTED_E36_KERNELS,
        "kernel_facts.e36_attention_kernels",
    )
    e37_raw = _obj(
        kf["e37_linear_swiglu_kernels"],
        EXPECTED_E37_KERNELS,
        "kernel_facts.e37_linear_swiglu_kernels",
    )

    def _parse_kernel_map(
        raw_map: Row,
        prefix: str,
        *,
        require_e36_smem: bool,
    ) -> dict[str, Row]:
        parsed: dict[str, Row] = {}
        for kname, kraw in raw_map.items():
            kentry = _obj(
                kraw,
                frozenset(
                    {"registers", "shared_bytes", "local_bytes", "max_blocks_per_sm"}
                ),
                f"{prefix}.{kname}",
            )
            regs = _int(kentry["registers"], f"{prefix}.{kname}.registers", 1, 255)
            shared_b = _int(
                kentry["shared_bytes"], f"{prefix}.{kname}.shared_bytes", 0, 1 << 20
            )
            local_b = _int(
                kentry["local_bytes"], f"{prefix}.{kname}.local_bytes", 0, 1 << 20
            )
            max_blk = _int(
                kentry["max_blocks_per_sm"],
                f"{prefix}.{kname}.max_blocks_per_sm",
                1,
                64,
            )
            if local_b != 0:
                holds.add("E37_KERNEL_SPILL_DETECTED")
            if require_e36_smem and shared_b != EXPECTED_E36_SMEM_BYTES:
                holds.add("E36_KERNEL_SMEM_MISMATCH")
            parsed[kname] = {
                "registers": regs,
                "shared_bytes": shared_b,
                "local_bytes": local_b,
                "max_blocks_per_sm": max_blk,
            }
        return parsed

    parsed_e36 = _parse_kernel_map(
        e36_raw, "kernel_facts.e36_attention_kernels", require_e36_smem=True
    )
    parsed_e37 = _parse_kernel_map(
        e37_raw, "kernel_facts.e37_linear_swiglu_kernels", require_e36_smem=False
    )
    e36_zero_local_count = sum(
        1 for info in parsed_e36.values() if info["local_bytes"] == 0
    )
    e37_zero_local_count = sum(
        1 for info in parsed_e37.values() if info["local_bytes"] == 0
    )
    runtime_zero_local_count = e36_zero_local_count + e37_zero_local_count
    calc_all_local_zero = runtime_zero_local_count == (
        len(parsed_e36) + len(parsed_e37)
    )
    if rep_all_local_zero != calc_all_local_zero:
        _fail(
            "DERIVED_MISMATCH",
            f"kernel_facts.all_kernels_local_bytes_zero={rep_all_local_zero} "
            f"contradicts recomputed {calc_all_local_zero}",
        )
    if not calc_all_local_zero:
        holds.add("E37_KERNEL_SPILL_DETECTED")

    plan = _obj(kf["plan"], frozenset(str(m) for m in M_SWEEP), "kernel_facts.plan")
    plan_summary: dict[str, Row] = {}
    for m in M_SWEEP:
        pentry = _obj(
            plan[str(m)],
            frozenset(
                {
                    "attn_kernel",
                    "num_splits",
                    "ctas",
                    "waves",
                    "linear_regime",
                    "spill_free",
                }
            ),
            f"kernel_facts.plan.{m}",
        )
        kname = _str(pentry["attn_kernel"], f"kernel_facts.plan.{m}.attn_kernel")
        if kname not in parsed_e36 or not kname.startswith("e36"):
            _fail(
                "SCHEMA",
                f"kernel_facts.plan.{m}.attn_kernel must be a queried e36* kernel, got {kname!r}",
            )
        kinfo = parsed_e36[kname]
        splits = _int(pentry["num_splits"], f"plan.{m}.num_splits", 1, 1024)
        ctas = _int(pentry["ctas"], f"plan.{m}.ctas", 1, 65536)
        waves = _num(pentry["waves"], f"plan.{m}.waves", _POS_RATIO)
        lin_regime = _str(pentry["linear_regime"], f"plan.{m}.linear_regime")
        want_lin = "simt_persistent_smem_x" if m <= 2 else "mma_m16n8k8_ldmatrix_lop3"
        if lin_regime != want_lin:
            _fail(
                "SCHEMA",
                f"kernel_facts.plan.{m}.linear_regime={lin_regime!r}, expected {want_lin!r}",
            )
        spill_free = _bool(pentry["spill_free"], f"plan.{m}.spill_free")
        if spill_free != (kinfo["local_bytes"] == 0):
            _fail(
                "DERIVED_MISMATCH",
                f"kernel_facts.plan.{m}.spill_free={spill_free} contradicts local_bytes={kinfo['local_bytes']}",
            )
        if not spill_free:
            holds.add("E37_KERNEL_SPILL_DETECTED")
        if ctas != splits * H_KV:
            _fail(
                "DERIVED_MISMATCH",
                f"kernel_facts.plan.{m}.ctas={ctas}, expected {splits * H_KV}",
            )
        expected_waves = ctas / (num_sm * kinfo["max_blocks_per_sm"])
        _check_close(
            waves, expected_waves, f"kernel_facts.plan.{m}.waves", rel_tol=1e-4
        )
        plan_summary[str(m)] = {
            "attn_kernel": kname,
            "registers": kinfo["registers"],
            "shared_bytes": kinfo["shared_bytes"],
            "local_bytes": kinfo["local_bytes"],
            "max_blocks_per_sm": kinfo["max_blocks_per_sm"],
            "num_splits": splits,
            "ctas": ctas,
            "waves": waves,
            "linear_regime": lin_regime,
            "spill_free": spill_free,
        }

    burn = _obj(
        doc["burn_in"],
        frozenset(
            {"seconds", "temp_c_start", "temp_c_end", "reached_steady_temperature"}
        ),
        "burn_in",
    )
    _num(burn["seconds"], "burn_in.seconds", (0.0, 86400.0))
    burn_t0 = _num(burn["temp_c_start"], "burn_in.temp_c_start", _TEMP_BOUNDS)
    burn_t1 = _num(burn["temp_c_end"], "burn_in.temp_c_end", _TEMP_BOUNDS)
    if not _bool(
        burn["reached_steady_temperature"], "burn_in.reached_steady_temperature"
    ):
        flags.add("BURN_IN_DID_NOT_REACH_STEADY_TEMPERATURE")

    energy = _obj(
        doc["energy"],
        frozenset({"source", "counter_probe", "is_fallback"}),
        "energy",
    )
    energy_source = _str(energy["source"], "energy.source")
    _str(energy["counter_probe"], "energy.counter_probe")
    energy_is_fallback = _bool(energy["is_fallback"], "energy.is_fallback")
    if energy_is_fallback:
        if energy_source != "nvml_power_sampling_FALLBACK":
            _fail(
                "DERIVED_MISMATCH",
                f"energy.is_fallback=true contradicts energy.source={energy_source!r}",
            )
        holds.add("ENERGY_FALLBACK_USED")
    elif energy_source != "nvml_total_energy_counter":
        _fail(
            "DERIVED_MISMATCH",
            f"energy.is_fallback=false contradicts energy.source={energy_source!r}",
        )

    return (
        {
            "gpu_name": gpu_name,
            "compute_capability": cc,
            "driver_version": hw["driver_version"],
            "cuda_version_torch": hw["cuda_version_torch"],
            "torch_version": hw["torch_version"],
            "triton_version": hw["triton_version"],
            "nvcc_version": hw["nvcc_version"],
            "python_version": hw["python_version"],
            "sdpa_backend": hw["sdpa_backend"],
            "energy_source": energy_source,
            "energy_is_fallback": energy_is_fallback,
            "burn_in_steady": burn["reached_steady_temperature"],
            "burn_in_temp_c_start": burn_t0,
            "burn_in_temp_c_end": burn_t1,
        },
        {
            "num_sm": num_sm,
            "ptxas_kernels_checked": len(ptxas),
            "ptxas_zero_spill_kernels": ptxas_zero_spill_count,
            "ptxas_total_spill_bytes": calc_spill_bytes,
            "ptxas_total_stack_bytes": calc_stack_bytes,
            "runtime_kernels_checked": len(parsed_e36) + len(parsed_e37),
            "runtime_zero_local_kernels": runtime_zero_local_count,
            "e36_runtime_kernels_checked": len(parsed_e36),
            "e36_runtime_zero_local_kernels": e36_zero_local_count,
            "e37_runtime_kernels_checked": len(parsed_e37),
            "e37_runtime_zero_local_kernels": e37_zero_local_count,
            "all_kernels_local_bytes_zero": calc_all_local_zero,
            "e37_linear_swiglu_kernels": parsed_e37,
            "plan": plan_summary,
        },
        calc_spill_bytes,
        energy_is_fallback,
    )


def _verify_block_order(doc: Row) -> int:
    block_order = _obj(
        doc["block_order"], frozenset(str(seed) for seed in SEEDS), "block_order"
    )
    total_scheduled = 0
    for seed in SEEDS:
        seq = block_order[str(seed)]
        if not isinstance(seq, list) or not all(type(item) is str for item in seq):
            _fail("SCHEMA", f"block_order.{seed} must be a list of strings")
        expected = _expected_block_schedule(seed)
        if seq != expected:
            _fail(
                "BLOCK_ORDER_MISMATCH",
                f"block_order.{seed} does not match deterministic forward+reverse schedule",
            )
        half = len(seq) // 2
        if seq[:half] != seq[half:][::-1]:
            _fail(
                "BLOCK_ORDER_MISMATCH",
                f"block_order.{seed} is not exact reverse-paired",
            )
        total_scheduled += len(seq)
    return total_scheduled


def _verify_controls_and_prechecks(doc: Row, holds: set[str]) -> tuple[Row, list[str]]:
    derived_failures: list[str] = []

    # 1. Positive controls
    pc = _obj(
        doc["positive_controls"],
        frozenset(
            {
                "hadamard_squared_is_identity_max_abs_err",
                "int8_kv_roundtrip",
                "e36_int8_unpack_exact",
                "e36_int8_unpack_wrong_bias_exact",
                "e37_w4_lop3_unpack_exact",
                "e37_w4_lop3_unpack_wrong_bias_exact",
                "e37_w4_lop3_cases",
                "e37_cuda_fwht128_q_rot",
                "e37_cuda_fwht128_kv_int8",
                "pass",
            }
        ),
        "positive_controls",
    )
    had_err = _num(
        pc["hadamard_squared_is_identity_max_abs_err"],
        "positive_controls.hadamard_squared_is_identity_max_abs_err",
        _NONNEG_ERR,
    )
    rt = _validate_metric_dict(
        pc["int8_kv_roundtrip"],
        "positive_controls.int8_kv_roundtrip",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    i8_exact = _int(
        pc["e36_int8_unpack_exact"],
        "positive_controls.e36_int8_unpack_exact",
        0,
        EXPECTED_INT8_UNPACK_CASES,
    )
    i8_wrong = _int(
        pc["e36_int8_unpack_wrong_bias_exact"],
        "positive_controls.e36_int8_unpack_wrong_bias_exact",
        0,
        EXPECTED_INT8_UNPACK_CASES,
    )
    w4_cases = _int(
        pc["e37_w4_lop3_cases"],
        "positive_controls.e37_w4_lop3_cases",
        1,
        1 << 20,
    )
    w4_exact = _int(
        pc["e37_w4_lop3_unpack_exact"],
        "positive_controls.e37_w4_lop3_unpack_exact",
        0,
        w4_cases,
    )
    w4_wrong = _int(
        pc["e37_w4_lop3_unpack_wrong_bias_exact"],
        "positive_controls.e37_w4_lop3_unpack_wrong_bias_exact",
        0,
        w4_cases,
    )
    fwht_q = _validate_metric_dict(
        pc["e37_cuda_fwht128_q_rot"],
        "positive_controls.e37_cuda_fwht128_q_rot",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    fwht_kv = _validate_metric_dict(
        pc["e37_cuda_fwht128_kv_int8"],
        "positive_controls.e37_cuda_fwht128_kv_int8",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    stored_pc_pass = _bool(pc["pass"], "positive_controls.pass")
    rt_cos = rt["cosine"]
    fwht_q_cos = fwht_q["cosine"]
    fwht_kv_cos = fwht_kv["cosine"]
    recomputed_pc_pass = (
        had_err < MAX_HADAMARD_SQ_ERR
        and rt["finite"] is True
        and type(rt_cos) is float
        and rt_cos >= MIN_POS_KV_COSINE
        and i8_exact == EXPECTED_INT8_UNPACK_CASES
        and i8_wrong == 0
        and w4_cases == EXPECTED_W4_LOP3_CASES
        and w4_exact == EXPECTED_W4_LOP3_CASES
        and w4_wrong == 0
        and fwht_q["finite"] is True
        and type(fwht_q_cos) is float
        and fwht_q_cos >= MIN_POS_FWHT_Q_COSINE
        and fwht_kv["finite"] is True
        and type(fwht_kv_cos) is float
        and fwht_kv_cos >= MIN_POS_KV_COSINE
    )
    if stored_pc_pass != recomputed_pc_pass:
        _fail(
            "DERIVED_MISMATCH",
            f"positive_controls.pass={stored_pc_pass} contradicts recomputed {recomputed_pc_pass}",
        )
    if not recomputed_pc_pass:
        holds.add("POSITIVE_CONTROLS_FAILED")

    # 2. Pre-timing checks: 3 seeds x 5 M x (2 regimes x (4 arms + 1 direct) + 5 components)
    pre = _obj(
        doc["pre_timing_checks"],
        frozenset(str(seed) for seed in SEEDS),
        "pre_timing_checks",
    )
    pre_arm_count = 0
    pre_direct_count = 0
    pre_component_count = 0
    min_direct_cos = 1.0
    max_direct_abs = 0.0
    max_direct_rel = 0.0
    min_comp_w4_cos = 1.0
    max_comp_w4_abs = 0.0
    min_fwht_cos = 1.0

    for seed in SEEDS:
        by_m = _obj(
            pre[str(seed)],
            frozenset(str(m) for m in M_SWEEP),
            f"pre_timing_checks.{seed}",
        )
        for m in M_SWEEP:
            cell = _obj(
                by_m[str(m)],
                frozenset((*REGIMES, "component_w4_equivalence")),
                f"pre_timing_checks.{seed}.{m}",
            )
            for regime in REGIMES:
                reg_obj = _obj(
                    cell[regime],
                    frozenset((*ARMS, "e37_vs_e36_direct")),
                    f"pre_timing_checks.{seed}.{m}.{regime}",
                )
                for arm in ARMS:
                    where = f"pre_timing_checks.{seed}.{m}.{regime}.{arm}"
                    metrics = _validate_metric_dict(
                        reg_obj[arm],
                        where,
                        expect_finite_flag=True,
                        expect_without_residual=True,
                    )
                    pre_arm_count += 1
                    if metrics["finite"] is not True:
                        derived_failures.append(f"{where}: non-finite output")
                    derived_failures.extend(
                        _evaluate_gate(metrics, GATES[_gate_key(regime, arm)], where)
                    )
                direct_where = (
                    f"pre_timing_checks.{seed}.{m}.{regime}.e37_vs_e36_direct"
                )
                direct = _validate_metric_dict(
                    reg_obj["e37_vs_e36_direct"],
                    direct_where,
                    expect_finite_flag=True,
                    expect_without_residual=False,
                )
                pre_direct_count += 1
                if direct["finite"] is not True:
                    derived_failures.append(f"{direct_where}: non-finite output")
                derived_failures.extend(
                    _evaluate_gate(direct, GATES["e37_vs_e36_direct"], direct_where)
                )
                if type(direct["cosine"]) is float:
                    min_direct_cos = min(min_direct_cos, direct["cosine"])
                if type(direct["max_abs_err"]) is float:
                    max_direct_abs = max(max_direct_abs, direct["max_abs_err"])
                if type(direct["rel_l2_err"]) is float:
                    max_direct_rel = max(max_direct_rel, direct["rel_l2_err"])

            comp_obj = _obj(
                cell["component_w4_equivalence"],
                frozenset(COMPONENT_CHECKS),
                f"pre_timing_checks.{seed}.{m}.component_w4_equivalence",
            )
            for cname, gate_name in COMPONENT_CHECKS.items():
                cwhere = (
                    f"pre_timing_checks.{seed}.{m}.component_w4_equivalence.{cname}"
                )
                cmetrics = _validate_metric_dict(
                    comp_obj[cname],
                    cwhere,
                    expect_finite_flag=True,
                    expect_without_residual=False,
                )
                pre_component_count += 1
                if cmetrics["finite"] is not True:
                    derived_failures.append(f"{cwhere}: non-finite output")
                derived_failures.extend(
                    _evaluate_gate(cmetrics, GATES[gate_name], cwhere)
                )
                if gate_name == "fwht128":
                    if type(cmetrics["cosine"]) is float:
                        min_fwht_cos = min(min_fwht_cos, cmetrics["cosine"])
                else:
                    if type(cmetrics["cosine"]) is float:
                        min_comp_w4_cos = min(min_comp_w4_cos, cmetrics["cosine"])
                    if type(cmetrics["max_abs_err"]) is float:
                        max_comp_w4_abs = max(max_comp_w4_abs, cmetrics["max_abs_err"])

    # 3. Negative controls: 3 seeds x 5 M x 4 controls = 60
    neg_raw = doc["negative_controls"]
    if not isinstance(neg_raw, list):
        _fail("SCHEMA", "negative_controls must be a list")
    seen_neg: set[tuple[int, int, str]] = set()
    neg_rejected_count = 0
    for idx, item in enumerate(neg_raw):
        where = f"negative_controls[{idx}]"
        entry = _obj(
            item,
            frozenset({"seed", "M", "control", "metrics", "rejected"}),
            where,
        )
        seed = _int(entry["seed"], f"{where}.seed", 1, INT64_MAX)
        m = _int(entry["M"], f"{where}.M", 1, 64)
        ctrl = _str(entry["control"], f"{where}.control")
        if ctrl not in NEGATIVE_CONTROL_SPECS:
            _fail("SCHEMA", f"{where}.control unknown: {ctrl!r}")
        gate_name, has_no_res = NEGATIVE_CONTROL_SPECS[ctrl]
        key = (seed, m, ctrl)
        if key in seen_neg:
            _fail("SCHEMA", f"duplicate negative control {key!r}")
        seen_neg.add(key)
        metrics = _validate_metric_dict(
            entry["metrics"],
            f"{where}.metrics",
            expect_finite_flag=True,
            expect_without_residual=has_no_res,
        )
        stored_rejected = _bool(entry["rejected"], f"{where}.rejected")
        recomputed_rejected = (metrics["finite"] is not True) or bool(
            _evaluate_gate(metrics, GATES[gate_name], where)
        )
        if stored_rejected != recomputed_rejected:
            _fail(
                "DERIVED_MISMATCH",
                f"{where}.rejected={stored_rejected} contradicts recomputed {recomputed_rejected}",
            )
        if recomputed_rejected:
            neg_rejected_count += 1
        else:
            holds.add("NEGATIVE_CONTROL_NOT_REJECTED")
            derived_failures.append(
                f"negative control not rejected: seed {seed} M={m} {ctrl}"
            )

    expected_neg = {
        (seed, m, ctrl)
        for seed in SEEDS
        for m in M_SWEEP
        for ctrl in NEGATIVE_CONTROL_SPECS
    }
    if seen_neg != expected_neg:
        _fail(
            "SCHEMA",
            f"negative_controls incomplete: missing={len(expected_neg - seen_neg)} "
            f"unexpected={len(seen_neg - expected_neg)}",
        )

    return (
        {
            "positive_controls_pass": recomputed_pc_pass,
            "e36_int8_unpack_exact": i8_exact,
            "e36_int8_unpack_wrong_bias_exact": i8_wrong,
            "e37_w4_lop3_unpack_exact": w4_exact,
            "e37_w4_lop3_cases": w4_cases,
            "e37_w4_lop3_unpack_wrong_bias_exact": w4_wrong,
            "int8_kv_roundtrip_cosine": rt_cos,
            "e37_cuda_fwht128_q_rot_cosine": fwht_q_cos,
            "e37_cuda_fwht128_kv_int8_cosine": fwht_kv_cos,
            "pre_timing_arm_checks": pre_arm_count,
            "pre_timing_direct_checks": pre_direct_count,
            "pre_timing_component_checks": pre_component_count,
            "negative_controls_total": len(seen_neg),
            "negative_controls_rejected": neg_rejected_count,
            "min_e37_vs_e36_direct_cosine": min_direct_cos,
            "max_e37_vs_e36_direct_max_abs_err": max_direct_abs,
            "max_e37_vs_e36_direct_rel_l2_err": max_direct_rel,
            "min_component_w4_cosine": min_comp_w4_cos,
            "max_component_w4_abs_err": max_comp_w4_abs,
            "min_component_fwht_cosine": min_fwht_cos,
        },
        derived_failures,
    )


def _verify_spread(
    raw: Any,
    values: list[float],
    where: str,
) -> None:
    obj = _obj(raw, _SPREAD_KEYS, where)
    rep_mean = _num(obj["mean"], f"{where}.mean", _POS_RATIO)
    rep_median = _num(obj["median"], f"{where}.median", _POS_RATIO)
    rep_std = _num(obj["std"], f"{where}.std", _NONNEG_ERR)
    rep_cv = _num(obj["cv_pct"], f"{where}.cv_pct", _NONNEG_ERR)
    rep_min = _num(obj["min"], f"{where}.min", _POS_RATIO)
    rep_max = _num(obj["max"], f"{where}.max", _POS_RATIO)

    calc_mean = statistics.fmean(values)
    calc_median = statistics.median(values)
    calc_std = statistics.stdev(values) if len(values) > 1 else 0.0
    calc_cv = 100.0 * calc_std / calc_mean
    calc_min = min(values)
    calc_max = max(values)

    _check_close(rep_mean, calc_mean, f"{where}.mean", rel_tol=5e-5)
    _check_close(rep_median, calc_median, f"{where}.median", rel_tol=5e-5)
    _check_close(rep_min, calc_min, f"{where}.min", rel_tol=5e-5)
    _check_close(rep_max, calc_max, f"{where}.max", rel_tol=5e-5)
    std_abs_tol = max(1e-7, 2e-5 * abs(calc_mean))
    _check_close(rep_std, calc_std, f"{where}.std", rel_tol=1e-4, abs_tol=std_abs_tol)
    _check_close(rep_cv, calc_cv, f"{where}.cv_pct", rel_tol=1e-4, abs_tol=2e-3)


def _verify_trials_and_rederive(
    doc: Row,
    holds: set[str],
    flags: set[str],
    derived_failures: list[str],
    *,
    spill_bytes: int,
    energy_is_fallback: bool,
) -> Row:
    trials_root = _obj(doc["trials"], frozenset(REGIMES), "trials")
    summary_root = _obj(doc["summary"], frozenset(REGIMES), "summary")

    total_blocks = 0
    total_trials = 0
    total_timed_iters = 0
    power_capped_blocks = 0
    thermally_throttled_blocks = 0
    meas_temp_min_c = math.inf
    meas_temp_max_c = -math.inf
    max_wall_event_gap_pct = 0.0

    worst_e37: dict[str, dict[str, float]] = {
        rg: {
            "min_cosine": 1.0,
            "min_cosine_without_residual": 1.0,
            "max_abs_err": 0.0,
            "max_rel_l2": 0.0,
        }
        for rg in REGIMES
    }

    all_calls: list[Row] = []
    table_rows: list[Row] = []
    raw_counter_energy_wins = 0
    raw_counter_energy_total = 0
    raw_counter_non_wins: list[Row] = []
    min_bootstrap_lcb95 = math.inf
    min_3seed_27_lcb95 = math.inf
    min_student_t_ci95_lo = math.inf
    max_unweighted_6blk_gap_pct = 0.0
    max_unweighted_6blk_gap_cell: Row | None = None

    for regime in REGIMES:
        trials_by_m = _obj(
            trials_root[regime], frozenset(str(m) for m in M_SWEEP), f"trials.{regime}"
        )
        summary_by_m = _obj(
            summary_root[regime],
            frozenset(str(m) for m in M_SWEEP),
            f"summary.{regime}",
        )
        for m in M_SWEEP:
            raw_trials = trials_by_m[str(m)]
            if not isinstance(raw_trials, list):
                _fail("SCHEMA", f"trials.{regime}.{m} must be a list")
            if len(raw_trials) != len(SEEDS):
                _fail(
                    "MISSING_SEED",
                    f"trials.{regime}.{m} has {len(raw_trials)} trials, expected {len(SEEDS)}",
                )
            got_seeds: list[int] = []
            parsed_trials: list[Row] = []

            for t_idx, raw_t in enumerate(raw_trials):
                t_where = f"trials.{regime}.{m}[{t_idx}]"
                t_obj = _obj(raw_t, frozenset({"seed", "arms"}), t_where)
                seed = _int(t_obj["seed"], f"{t_where}.seed", 1, INT64_MAX)
                if seed in got_seeds:
                    _fail(
                        "DUPLICATE_SEED",
                        f"trials.{regime}.{m} has duplicate seed {seed}",
                    )
                got_seeds.append(seed)
                arms_obj = _obj(t_obj["arms"], frozenset(ARMS), f"{t_where}.arms")
                parsed_arms: dict[str, Row] = {}

                for arm in ARMS:
                    a_where = f"{t_where}.arms.{arm}"
                    a_obj = _obj(arms_obj[arm], _TRIAL_ARM_KEYS, a_where)
                    arm_seed = _int(a_obj["seed"], f"{a_where}.seed", 1, INT64_MAX)
                    if arm_seed != seed:
                        _fail(
                            "SEED_MISMATCH",
                            f"{a_where}.seed={arm_seed} != trial seed={seed}",
                        )

                    raw_blocks = a_obj["blocks"]
                    if (
                        not isinstance(raw_blocks, list)
                        or len(raw_blocks) != BLOCKS_PER_ARM_PER_SEED
                    ):
                        _fail(
                            "SCHEMA",
                            f"{a_where}.blocks must have exactly {BLOCKS_PER_ARM_PER_SEED} blocks",
                        )
                    parsed_blocks: list[Row] = []
                    for b_idx, raw_b in enumerate(raw_blocks):
                        b_where = f"{a_where}.blocks[{b_idx}]"
                        b_obj = _obj(raw_b, _BLOCK_KEYS, b_where)
                        b_iters = _int(
                            b_obj["iters"],
                            f"{b_where}.iters",
                            MIN_TIMED_ITERS_PER_BLOCK,
                            100000,
                        )
                        b_wall = _num(b_obj["wall_ms"], f"{b_where}.wall_ms", _POS_MS)
                        b_event = _num(
                            b_obj["event_ms"], f"{b_where}.event_ms", _POS_MS
                        )
                        b_gap = _num(
                            b_obj["wall_vs_event_gap_pct"],
                            f"{b_where}.wall_vs_event_gap_pct",
                            (0.0, 1000.0),
                        )
                        _check_close(
                            b_gap,
                            100.0 * abs(b_wall - b_event) / b_event,
                            f"{b_where}.wall_vs_event_gap_pct",
                            rel_tol=1e-4,
                            abs_tol=2e-3,
                        )
                        b_mj = _num(
                            b_obj["mj_per_iteration"],
                            f"{b_where}.mj_per_iteration",
                            _POS_MJ,
                        )
                        b_raw_mj = (
                            None
                            if b_obj["raw_counter_mj_per_iteration"] is None
                            else _num(
                                b_obj["raw_counter_mj_per_iteration"],
                                f"{b_where}.raw_counter_mj_per_iteration",
                                _POS_MJ,
                            )
                        )
                        b_w = _num(
                            b_obj["avg_power_w"], f"{b_where}.avg_power_w", _POS_W
                        )
                        b_em = _str(b_obj["energy_method"], f"{b_where}.energy_method")

                        # Per-block energy_method & raw_counter cross-check against energy.is_fallback
                        if energy_is_fallback:
                            if b_em != _FALLBACK_ENERGY_METHOD:
                                _fail(
                                    "DERIVED_MISMATCH",
                                    f"{b_where}.energy_method={b_em!r} contradicts energy.is_fallback=true",
                                )
                            if b_raw_mj is not None:
                                _fail(
                                    "DERIVED_MISMATCH",
                                    f"{b_where}.raw_counter_mj_per_iteration must be null when energy.is_fallback=true",
                                )
                        else:
                            if b_em not in _COUNTER_ENERGY_METHODS:
                                _fail(
                                    "DERIVED_MISMATCH",
                                    f"{b_where}.energy_method={b_em!r} contradicts energy.is_fallback=false",
                                )
                            if b_raw_mj is None:
                                _fail(
                                    "DERIVED_MISMATCH",
                                    f"{b_where}.raw_counter_mj_per_iteration must be non-null when energy.is_fallback=false",
                                )

                        b_clk = _num(
                            b_obj["sm_clock_mhz"], f"{b_where}.sm_clock_mhz", _POS_MHZ
                        )
                        b_clk_min = _num(
                            b_obj["sm_clock_mhz_min"],
                            f"{b_where}.sm_clock_mhz_min",
                            _POS_MHZ,
                        )
                        b_clk_max = _num(
                            b_obj["sm_clock_mhz_max"],
                            f"{b_where}.sm_clock_mhz_max",
                            _POS_MHZ,
                        )
                        if not (b_clk_min - 1e-3 <= b_clk <= b_clk_max + 1e-3):
                            _fail(
                                "DERIVED_MISMATCH",
                                f"{b_where}.sm_clock_mhz={b_clk} outside [{b_clk_min}, {b_clk_max}]",
                            )
                        b_t_start = _num(
                            b_obj["temp_c_start"],
                            f"{b_where}.temp_c_start",
                            _TEMP_BOUNDS,
                        )
                        b_t_end = _num(
                            b_obj["temp_c_end"], f"{b_where}.temp_c_end", _TEMP_BOUNDS
                        )
                        meas_temp_min_c = min(meas_temp_min_c, b_t_start, b_t_end)
                        meas_temp_max_c = max(meas_temp_max_c, b_t_start, b_t_end)
                        b_bits = b_obj["throttle_bits"]
                        if b_bits is not None and (
                            type(b_bits) is not str
                            or not _HEX_BITS_RE.fullmatch(b_bits)
                        ):
                            _fail(
                                "SCHEMA", f"{b_where}.throttle_bits invalid: {b_bits!r}"
                            )
                        if not isinstance(b_obj["throttle_reasons"], list) or not all(
                            type(r) is str for r in b_obj["throttle_reasons"]
                        ):
                            _fail(
                                "SCHEMA",
                                f"{b_where}.throttle_reasons must be list[str]",
                            )
                        if b_obj["power_cap_sample_fraction"] is not None:
                            _num(
                                b_obj["power_cap_sample_fraction"],
                                f"{b_where}.power_cap_sample_fraction",
                                _FRAC_BOUNDS,
                            )
                        if b_obj["thermal_sample_fraction"] is not None:
                            _num(
                                b_obj["thermal_sample_fraction"],
                                f"{b_where}.thermal_sample_fraction",
                                _FRAC_BOUNDS,
                            )
                        _int(
                            b_obj["discarded_attempts"],
                            f"{b_where}.discarded_attempts",
                            0,
                            100,
                        )
                        _check_close(
                            b_mj,
                            b_w * b_wall,
                            f"{b_where}.mj_per_iteration",
                            rel_tol=5e-5,
                        )
                        if b_bits is not None:
                            bits_int = int(b_bits, 16)
                            if bits_int & 0x4:
                                power_capped_blocks += 1
                            if bits_int & (0x20 | 0x40):
                                thermally_throttled_blocks += 1
                        total_blocks += 1
                        parsed_blocks.append(
                            {
                                "iters": b_iters,
                                "wall_ms": b_wall,
                                "event_ms": b_event,
                                "mj_per_iteration": b_mj,
                                "raw_counter_mj_per_iteration": b_raw_mj,
                                "avg_power_w": b_w,
                                "energy_method": b_em,
                                "sm_clock_mhz": b_clk,
                                "temp_c_start": b_t_start,
                                "temp_c_end": b_t_end,
                                "throttle_bits": b_bits,
                            }
                        )

                    # Recompute trial record from its 2 raw blocks
                    calc_iters = sum(b["iters"] for b in parsed_blocks)
                    total_timed_iters += calc_iters
                    total_trials += 1

                    rep_iters = _int(
                        a_obj["timed_iters"], f"{a_where}.timed_iters", 1, INT64_MAX
                    )
                    if rep_iters != calc_iters:
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{a_where}.timed_iters={rep_iters} != sum(blocks.iters)={calc_iters}",
                        )
                    calc_wall = (
                        sum(b["wall_ms"] * b["iters"] for b in parsed_blocks)
                        / calc_iters
                    )
                    calc_event = (
                        sum(b["event_ms"] * b["iters"] for b in parsed_blocks)
                        / calc_iters
                    )
                    calc_mj = (
                        sum(b["mj_per_iteration"] * b["iters"] for b in parsed_blocks)
                        / calc_iters
                    )
                    calc_clk = sum(
                        b["sm_clock_mhz"] * b["wall_ms"] * b["iters"]
                        for b in parsed_blocks
                    ) / (calc_wall * calc_iters)
                    calc_mj_32l = calc_mj * N_LAYERS / m
                    calc_sec_clk = calc_wall * calc_clk / REF_CLOCK_MHZ
                    calc_avg_w = calc_mj / calc_wall
                    calc_tok_s = m / (N_LAYERS * calc_wall / 1000.0)
                    calc_eff_bw = (
                        logical_bytes(regime, arm) / 1e9 / (calc_wall / 1000.0)
                    )
                    calc_gap = 100.0 * abs(calc_wall - calc_event) / calc_event

                    rep_wall = _num(a_obj["wall_ms"], f"{a_where}.wall_ms", _POS_MS)
                    rep_event = _num(a_obj["event_ms"], f"{a_where}.event_ms", _POS_MS)
                    rep_mj_32l = _num(
                        a_obj["mj_per_tok_32L"], f"{a_where}.mj_per_tok_32L", _POS_MJ
                    )
                    rep_sec_clk = _num(
                        a_obj[SECONDARY_METRIC],
                        f"{a_where}.{SECONDARY_METRIC}",
                        _POS_MS,
                    )
                    rep_avg_w = _num(
                        a_obj["avg_power_w"], f"{a_where}.avg_power_w", _POS_W
                    )
                    rep_clk = _num(
                        a_obj["sm_clock_mhz"], f"{a_where}.sm_clock_mhz", _POS_MHZ
                    )
                    rep_tok_s = _num(
                        a_obj["tok_s_32L"], f"{a_where}.tok_s_32L", _POS_RATIO
                    )
                    rep_eff_bw = _num(
                        a_obj["effective_memory_gb_s"],
                        f"{a_where}.effective_memory_gb_s",
                        _POS_RATIO,
                    )
                    rep_gap = _num(
                        a_obj["wall_vs_event_gap_pct"],
                        f"{a_where}.wall_vs_event_gap_pct",
                        (0.0, 1000.0),
                    )
                    rep_within_2 = _bool(
                        a_obj["wall_vs_event_within_2pct"],
                        f"{a_where}.wall_vs_event_within_2pct",
                    )
                    max_wall_event_gap_pct = max(max_wall_event_gap_pct, rep_gap)

                    _check_close(rep_wall, calc_wall, f"{a_where}.wall_ms")
                    _check_close(rep_event, calc_event, f"{a_where}.event_ms")
                    _check_close(rep_mj_32l, calc_mj_32l, f"{a_where}.mj_per_tok_32L")
                    _check_close(
                        rep_sec_clk, calc_sec_clk, f"{a_where}.{SECONDARY_METRIC}"
                    )
                    _check_close(rep_avg_w, calc_avg_w, f"{a_where}.avg_power_w")
                    _check_close(rep_clk, calc_clk, f"{a_where}.sm_clock_mhz")
                    _check_close(rep_tok_s, calc_tok_s, f"{a_where}.tok_s_32L")
                    _check_close(
                        rep_eff_bw, calc_eff_bw, f"{a_where}.effective_memory_gb_s"
                    )
                    _check_close(
                        rep_gap,
                        calc_gap,
                        f"{a_where}.wall_vs_event_gap_pct",
                        rel_tol=1e-4,
                        abs_tol=2e-3,
                    )
                    if rep_within_2 != (calc_gap <= MAX_WALL_VS_EVENT_GAP_PCT):
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{a_where}.wall_vs_event_within_2pct={rep_within_2} contradicts gap={calc_gap:.4f}%",
                        )
                    if calc_gap > MAX_WALL_VS_EVENT_GAP_PCT:
                        derived_failures.append(
                            f"{a_where}: wall_vs_event_gap_pct={calc_gap:.4f} > {MAX_WALL_VS_EVENT_GAP_PCT}%"
                        )

                    # Raw-counter delta energy check
                    raw_block_mjs = [
                        b["raw_counter_mj_per_iteration"] for b in parsed_blocks
                    ]
                    rep_raw_mj_32l = a_obj["mj_per_tok_32L_raw_counter_delta"]
                    if any(v is None for v in raw_block_mjs):
                        if rep_raw_mj_32l is not None:
                            _fail(
                                "DERIVED_MISMATCH",
                                f"{a_where}.mj_per_tok_32L_raw_counter_delta must be null",
                            )
                        parsed_raw_mj_32l: float | None = None
                    else:
                        parsed_raw_mj_32l = _num(
                            rep_raw_mj_32l,
                            f"{a_where}.mj_per_tok_32L_raw_counter_delta",
                            _POS_MJ,
                        )
                        calc_raw_mj = (
                            sum(
                                float(b["raw_counter_mj_per_iteration"]) * b["iters"]
                                for b in parsed_blocks
                            )
                            / calc_iters
                            * N_LAYERS
                            / m
                        )
                        _check_close(
                            parsed_raw_mj_32l,
                            calc_raw_mj,
                            f"{a_where}.mj_per_tok_32L_raw_counter_delta",
                        )

                    # per_iteration_event_ms sanity
                    per_iter = _obj(
                        a_obj["per_iteration_event_ms"],
                        _SPREAD_KEYS,
                        f"{a_where}.per_iteration_event_ms",
                    )
                    pi_mean = _num(
                        per_iter["mean"],
                        f"{a_where}.per_iteration_event_ms.mean",
                        _POS_MS,
                    )
                    _num(
                        per_iter["median"],
                        f"{a_where}.per_iteration_event_ms.median",
                        _POS_MS,
                    )
                    _num(
                        per_iter["std"],
                        f"{a_where}.per_iteration_event_ms.std",
                        _NONNEG_ERR,
                    )
                    _num(
                        per_iter["cv_pct"],
                        f"{a_where}.per_iteration_event_ms.cv_pct",
                        _NONNEG_ERR,
                    )
                    pi_min = _num(
                        per_iter["min"],
                        f"{a_where}.per_iteration_event_ms.min",
                        _POS_MS,
                    )
                    pi_max = _num(
                        per_iter["max"],
                        f"{a_where}.per_iteration_event_ms.max",
                        _POS_MS,
                    )
                    if not (pi_min <= pi_mean <= pi_max):
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{a_where}.per_iteration_event_ms mean outside [min, max]",
                        )
                    _check_close(
                        pi_mean,
                        calc_event,
                        f"{a_where}.per_iteration_event_ms.mean",
                        rel_tol=5e-5,
                    )

                    # Temperature / throttle / energy_methods consistency
                    rep_t_start = _num(
                        a_obj["temp_c_start"], f"{a_where}.temp_c_start", _TEMP_BOUNDS
                    )
                    rep_t_end = _num(
                        a_obj["temp_c_end"], f"{a_where}.temp_c_end", _TEMP_BOUNDS
                    )
                    rep_t_max = _num(
                        a_obj["temp_c_max"], f"{a_where}.temp_c_max", _TEMP_BOUNDS
                    )
                    calc_t_max = max(
                        max(b["temp_c_start"], b["temp_c_end"]) for b in parsed_blocks
                    )
                    if (
                        rep_t_start != parsed_blocks[0]["temp_c_start"]
                        or rep_t_end != parsed_blocks[-1]["temp_c_end"]
                        or rep_t_max != calc_t_max
                    ):
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{a_where} temperatures disagree with blocks",
                        )

                    rep_em = a_obj["energy_methods"]
                    calc_em = sorted({str(b["energy_method"]) for b in parsed_blocks})
                    if rep_em != calc_em:
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{a_where}.energy_methods={rep_em!r} != {calc_em!r}",
                        )

                    rep_pc_flag = _bool(
                        a_obj["power_capped"], f"{a_where}.power_capped"
                    )
                    rep_th_flag = _bool(
                        a_obj["thermally_throttled"], f"{a_where}.thermally_throttled"
                    )
                    block_bits = [b["throttle_bits"] for b in parsed_blocks]
                    if all(b is not None for b in block_bits):
                        merged_bits = int(str(block_bits[0]), 16) | int(
                            str(block_bits[1]), 16
                        )
                        if a_obj["throttle_bits"] != hex(merged_bits):
                            _fail(
                                "DERIVED_MISMATCH",
                                f"{a_where}.throttle_bits={a_obj['throttle_bits']!r} != {hex(merged_bits)!r}",
                            )
                        if rep_pc_flag != bool(merged_bits & 0x4):
                            _fail(
                                "DERIVED_MISMATCH",
                                f"{a_where}.power_capped contradicts bits",
                            )
                        if rep_th_flag != bool(merged_bits & (0x20 | 0x40)):
                            _fail(
                                "DERIVED_MISMATCH",
                                f"{a_where}.thermally_throttled contradicts bits",
                            )
                    if not isinstance(a_obj["throttle_reasons"], list) or not all(
                        type(r) is str for r in a_obj["throttle_reasons"]
                    ):
                        _fail("SCHEMA", f"{a_where}.throttle_reasons must be list[str]")

                    # Timed correctness check
                    corr = _validate_metric_dict(
                        a_obj["correctness"],
                        f"{a_where}.correctness",
                        expect_finite_flag=False,
                        expect_without_residual=True,
                    )
                    derived_failures.extend(
                        _evaluate_gate(corr, GATES[_gate_key(regime, arm)], a_where)
                    )
                    if arm == "e37_fused":
                        wr = worst_e37[regime]
                        if type(corr["cosine"]) is float:
                            wr["min_cosine"] = min(wr["min_cosine"], corr["cosine"])
                        if type(corr.get("cosine_without_residual")) is float:
                            wr["min_cosine_without_residual"] = min(
                                wr["min_cosine_without_residual"],
                                float(corr["cosine_without_residual"]),
                            )
                        if type(corr["max_abs_err"]) is float:
                            wr["max_abs_err"] = max(
                                wr["max_abs_err"], corr["max_abs_err"]
                            )
                        if type(corr["rel_l2_err"]) is float:
                            wr["max_rel_l2"] = max(wr["max_rel_l2"], corr["rel_l2_err"])

                    parsed_arms[arm] = {
                        "wall_ms": calc_wall,
                        "event_ms": calc_event,
                        "wall_vs_event_gap_pct": calc_gap,
                        "mj_per_tok_32L": calc_mj_32l,
                        SECONDARY_METRIC: calc_sec_clk,
                        "mj_per_tok_32L_raw_counter_delta": parsed_raw_mj_32l,
                        "tok_s_32L": calc_tok_s,
                        "avg_power_w": calc_avg_w,
                        "sm_clock_mhz": calc_clk,
                        "effective_memory_gb_s": calc_eff_bw,
                        "temp_c_max": rep_t_max,
                        "power_capped": rep_pc_flag,
                        "thermally_throttled": rep_th_flag,
                        "correctness": corr,
                        "blocks": parsed_blocks,
                    }

                parsed_trials.append({"seed": seed, "arms": parsed_arms})

            if got_seeds != list(SEEDS):
                _fail(
                    "SEED_MISMATCH",
                    f"trials.{regime}.{m} seeds={got_seeds!r}, expected {list(SEEDS)!r}",
                )

            # Verify summary[regime][M].arms against recomputed raw trials
            s_cell = _obj(
                summary_by_m[str(m)],
                frozenset({"arms", "e37_vs"}),
                f"summary.{regime}.{m}",
            )
            s_arms = _obj(s_cell["arms"], frozenset(ARMS), f"summary.{regime}.{m}.arms")
            arm_means: dict[str, Row] = {}
            for arm in ARMS:
                sa_where = f"summary.{regime}.{m}.arms.{arm}"
                sa = _obj(s_arms[arm], _SUMMARY_ARM_KEYS, sa_where)
                if _int(sa["n_seeds"], f"{sa_where}.n_seeds", 1, 100) != len(SEEDS):
                    _fail("DERIVED_MISMATCH", f"{sa_where}.n_seeds != {len(SEEDS)}")
                arm_trials = [t["arms"][arm] for t in parsed_trials]
                for field in (*PRIMARY_METRICS, SECONDARY_METRIC):
                    _verify_spread(
                        sa[field],
                        [float(t[field]) for t in arm_trials],
                        f"{sa_where}.{field}",
                    )
                calc_max_gap = max(
                    float(t["wall_vs_event_gap_pct"]) for t in arm_trials
                )
                rep_max_gap = _num(
                    sa["max_wall_vs_event_gap_pct"],
                    f"{sa_where}.max_wall_vs_event_gap_pct",
                    (0.0, 1000.0),
                )
                _check_close(
                    rep_max_gap,
                    calc_max_gap,
                    f"{sa_where}.max_wall_vs_event_gap_pct",
                    rel_tol=1e-4,
                    abs_tol=2e-3,
                )
                rep_sa_within = _bool(
                    sa["wall_vs_event_within_2pct"],
                    f"{sa_where}.wall_vs_event_within_2pct",
                )
                if rep_sa_within != (calc_max_gap <= MAX_WALL_VS_EVENT_GAP_PCT):
                    _fail(
                        "DERIVED_MISMATCH",
                        f"{sa_where}.wall_vs_event_within_2pct contradicts max_gap",
                    )
                calc_tok_mean = statistics.fmean(
                    float(t["tok_s_32L"]) for t in arm_trials
                )
                calc_w_mean = statistics.fmean(
                    float(t["avg_power_w"]) for t in arm_trials
                )
                calc_eff = statistics.fmean(
                    float(t["effective_memory_gb_s"]) for t in arm_trials
                )
                calc_clk_mean = statistics.fmean(
                    float(t["sm_clock_mhz"]) for t in arm_trials
                )
                _check_close(
                    _num(sa["tok_s_32L"], f"{sa_where}.tok_s_32L", _POS_RATIO),
                    calc_tok_mean,
                    f"{sa_where}.tok_s_32L",
                )
                _check_close(
                    _num(sa["avg_power_w"], f"{sa_where}.avg_power_w", _POS_W),
                    calc_w_mean,
                    f"{sa_where}.avg_power_w",
                )
                _check_close(
                    _num(
                        sa["effective_memory_gb_s"],
                        f"{sa_where}.effective_memory_gb_s",
                        _POS_RATIO,
                    ),
                    calc_eff,
                    f"{sa_where}.effective_memory_gb_s",
                )
                _check_close(
                    _num(
                        sa["pct_of_t4_peak_bandwidth"],
                        f"{sa_where}.pct_of_t4_peak_bandwidth",
                        _POS_RATIO,
                    ),
                    100.0 * calc_eff / T4_PEAK_GB_S,
                    f"{sa_where}.pct_of_t4_peak_bandwidth",
                )
                clks = sa["sm_clock_mhz_per_seed"]
                if not isinstance(clks, list) or len(clks) != len(SEEDS):
                    _fail(
                        "SCHEMA", f"{sa_where}.sm_clock_mhz_per_seed must have 3 floats"
                    )
                for idx_c, (rep_c, t_rec) in enumerate(
                    zip(clks, arm_trials, strict=True)
                ):
                    _check_close(
                        _num(
                            rep_c,
                            f"{sa_where}.sm_clock_mhz_per_seed[{idx_c}]",
                            _POS_MHZ,
                        ),
                        float(t_rec["sm_clock_mhz"]),
                        f"{sa_where}.sm_clock_mhz_per_seed[{idx_c}]",
                    )
                if _num(
                    sa["temp_c_max"], f"{sa_where}.temp_c_max", _TEMP_BOUNDS
                ) != max(float(t["temp_c_max"]) for t in arm_trials):
                    _fail(
                        "DERIVED_MISMATCH", f"{sa_where}.temp_c_max contradicts trials"
                    )
                if _int(
                    sa["seeds_power_capped"], f"{sa_where}.seeds_power_capped", 0, 3
                ) != sum(bool(t["power_capped"]) for t in arm_trials):
                    _fail(
                        "DERIVED_MISMATCH",
                        f"{sa_where}.seeds_power_capped contradicts trials",
                    )
                if _int(
                    sa["seeds_thermally_throttled"],
                    f"{sa_where}.seeds_thermally_throttled",
                    0,
                    3,
                ) != sum(bool(t["thermally_throttled"]) for t in arm_trials):
                    _fail(
                        "DERIVED_MISMATCH",
                        f"{sa_where}.seeds_thermally_throttled contradicts trials",
                    )

                sa_worst = _validate_metric_dict(
                    sa["worst"],
                    f"{sa_where}.worst",
                    expect_finite_flag=False,
                    expect_without_residual=True,
                )
                for ck, cv in sa_worst.items():
                    cvals = [t["correctness"][ck] for t in arm_trials]
                    want_worst = (
                        None
                        if any(v is None for v in cvals)
                        else (min if ck.startswith("cosine") else max)(
                            float(v) for v in cvals
                        )
                    )
                    if cv != want_worst:
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{sa_where}.worst.{ck}={cv!r} != recomputed {want_worst!r}",
                        )
                arm_means[arm] = {
                    "wall_ms": statistics.fmean(
                        float(t["wall_ms"]) for t in arm_trials
                    ),
                    "event_ms": statistics.fmean(
                        float(t["event_ms"]) for t in arm_trials
                    ),
                    "mj_per_tok_32L": statistics.fmean(
                        float(t["mj_per_tok_32L"]) for t in arm_trials
                    ),
                    "tok_s_32L": calc_tok_mean,
                    "avg_power_w": calc_w_mean,
                    "sm_clock_mhz": calc_clk_mean,
                    "effective_memory_gb_s": calc_eff,
                    "worst_cosine": sa_worst["cosine"],
                }

            # Independently recompute ALL 90 paired comparisons + 30 secondary comparisons from raw trials
            s_vs = _obj(
                s_cell["e37_vs"], frozenset(RIVALS), f"summary.{regime}.{m}.e37_vs"
            )
            row_geomeans: dict[str, dict[str, float]] = {}
            for rival in RIVALS:
                sr = _obj(
                    s_vs[rival],
                    frozenset((*PRIMARY_METRICS, SECONDARY_METRIC)),
                    f"summary.{regime}.{m}.e37_vs.{rival}",
                )
                row_geomeans[rival] = {}
                for metric in (*PRIMARY_METRICS, SECONDARY_METRIC):
                    m_where = f"summary.{regime}.{m}.e37_vs.{rival}.{metric}"
                    is_primary_metric = metric != SECONDARY_METRIC
                    want_keys = (
                        frozenset(
                            {
                                "per_seed",
                                "per_block",
                                "geomean",
                                "min",
                                "max",
                                "student_t_ci95",
                                "bootstrap_lcb95",
                                "bootstrap_ci95",
                                "noise_margin",
                                "call",
                            }
                        )
                        if is_primary_metric
                        else frozenset(
                            {
                                "per_seed",
                                "per_block",
                                "geomean",
                                "min",
                                "max",
                                "student_t_ci95",
                                "bootstrap_lcb95",
                                "bootstrap_ci95",
                            }
                        )
                    )
                    rep_p = _obj(sr[metric], want_keys, m_where)

                    ratios = [
                        float(t["arms"][rival][metric])
                        / float(t["arms"]["e37_fused"][metric])
                        for t in parsed_trials
                    ]
                    logs = [math.log(r) for r in ratios]
                    mean_log = statistics.fmean(logs)
                    calc_gm = math.exp(mean_log)
                    calc_min = min(ratios)
                    calc_max = max(ratios)
                    half = T95_DF2 * statistics.stdev(logs) / math.sqrt(len(logs))
                    calc_t_lo = math.exp(mean_log - half)
                    calc_t_hi = math.exp(mean_log + half)
                    row_geomeans[rival][metric] = calc_gm

                    blk_key = (
                        "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
                    )
                    if is_primary_metric:
                        calc_blk_ratios = [
                            float(a[blk_key]) / float(b[blk_key])
                            for t in parsed_trials
                            for a, b in zip(
                                t["arms"][rival]["blocks"],
                                t["arms"]["e37_fused"]["blocks"],
                                strict=True,
                            )
                        ]
                        rep_pb = rep_p["per_block"]
                        if (
                            not isinstance(rep_pb, list)
                            or len(rep_pb) != len(SEEDS) * BLOCKS_PER_ARM_PER_SEED
                        ):
                            _fail("SCHEMA", f"{m_where}.per_block must have 6 floats")
                        for idx_b, (rep_br, calc_br) in enumerate(
                            zip(rep_pb, calc_blk_ratios, strict=True)
                        ):
                            _check_close(
                                _num(
                                    rep_br, f"{m_where}.per_block[{idx_b}]", _POS_RATIO
                                ),
                                calc_br,
                                f"{m_where}.per_block[{idx_b}]",
                                code="FABRICATED_SUMMARY",
                            )
                        boot_src = calc_blk_ratios

                        # Track unweighted 6-block vs iteration-weighted 3-seed sensitivity gap
                        gm6 = math.exp(
                            statistics.fmean(math.log(r) for r in calc_blk_ratios)
                        )
                        gap_pct = 100.0 * abs(gm6 - calc_gm) / calc_gm
                        if gap_pct > max_unweighted_6blk_gap_pct:
                            max_unweighted_6blk_gap_pct = gap_pct
                            max_unweighted_6blk_gap_cell = {
                                "regime": regime,
                                "M": m,
                                "rival": rival,
                                "metric": metric,
                                "geomean_3seed_weighted": round(calc_gm, 6),
                                "geomean_6block_unweighted": round(gm6, 6),
                                "gap_pct": round(gap_pct, 4),
                            }
                    else:
                        if rep_p["per_block"] is not None:
                            _fail(
                                "SCHEMA",
                                f"{m_where}.per_block must be null for secondary metric",
                            )
                        boot_src = ratios

                    calc_lcb95, calc_bci95 = _bootstrap_geomean_ci(
                        boot_src, f"{regime}-M{m}-{rival}-{metric}"
                    )

                    rep_ps = rep_p["per_seed"]
                    if not isinstance(rep_ps, list) or len(rep_ps) != len(SEEDS):
                        _fail(
                            "SCHEMA",
                            f"{m_where}.per_seed must have {len(SEEDS)} floats",
                        )
                    for idx_r, (rep_r, calc_r) in enumerate(
                        zip(rep_ps, ratios, strict=True)
                    ):
                        _check_close(
                            _num(rep_r, f"{m_where}.per_seed[{idx_r}]", _POS_RATIO),
                            calc_r,
                            f"{m_where}.per_seed[{idx_r}]",
                            code="FABRICATED_SUMMARY",
                        )
                    _check_close(
                        _num(rep_p["geomean"], f"{m_where}.geomean", _POS_RATIO),
                        calc_gm,
                        f"{m_where}.geomean",
                        code="FABRICATED_SUMMARY",
                    )
                    _check_close(
                        _num(rep_p["min"], f"{m_where}.min", _POS_RATIO),
                        calc_min,
                        f"{m_where}.min",
                        code="FABRICATED_SUMMARY",
                    )
                    _check_close(
                        _num(rep_p["max"], f"{m_where}.max", _POS_RATIO),
                        calc_max,
                        f"{m_where}.max",
                        code="FABRICATED_SUMMARY",
                    )
                    rep_tci = rep_p["student_t_ci95"]
                    if not isinstance(rep_tci, list) or len(rep_tci) != 2:
                        _fail("SCHEMA", f"{m_where}.student_t_ci95 must be [lo, hi]")
                    _check_close(
                        _num(rep_tci[0], f"{m_where}.student_t_ci95[0]", _POS_RATIO),
                        calc_t_lo,
                        f"{m_where}.student_t_ci95[0]",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )
                    _check_close(
                        _num(rep_tci[1], f"{m_where}.student_t_ci95[1]", _POS_RATIO),
                        calc_t_hi,
                        f"{m_where}.student_t_ci95[1]",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )
                    _check_close(
                        _num(
                            rep_p["bootstrap_lcb95"],
                            f"{m_where}.bootstrap_lcb95",
                            _POS_RATIO,
                        ),
                        calc_lcb95,
                        f"{m_where}.bootstrap_lcb95",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )
                    rep_bci = rep_p["bootstrap_ci95"]
                    if not isinstance(rep_bci, list) or len(rep_bci) != 2:
                        _fail("SCHEMA", f"{m_where}.bootstrap_ci95 must be [lo, hi]")
                    _check_close(
                        _num(rep_bci[0], f"{m_where}.bootstrap_ci95[0]", _POS_RATIO),
                        calc_bci95[0],
                        f"{m_where}.bootstrap_ci95[0]",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )
                    _check_close(
                        _num(rep_bci[1], f"{m_where}.bootstrap_ci95[1]", _POS_RATIO),
                        calc_bci95[1],
                        f"{m_where}.bootstrap_ci95[1]",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )

                    if is_primary_metric:
                        calc_margin = MIN_NOISE_MARGIN
                        for t in parsed_trials:
                            for arm_name in (rival, "e37_fused"):
                                ba = float(t["arms"][arm_name]["blocks"][0][blk_key])
                                bb = float(t["arms"][arm_name]["blocks"][1][blk_key])
                                calc_margin = max(
                                    calc_margin, ba / bb - 1.0, bb / ba - 1.0
                                )
                        rep_margin = _num(
                            rep_p["noise_margin"], f"{m_where}.noise_margin", (0.0, 1e6)
                        )
                        margin_abs_tol = 2e-5 * (1.0 + max(calc_margin, rep_margin))
                        _check_close(
                            rep_margin,
                            calc_margin,
                            f"{m_where}.noise_margin",
                            rel_tol=2e-4,
                            abs_tol=margin_abs_tol,
                            code="FABRICATED_SUMMARY",
                        )
                        calc_call = _classify_pair(
                            calc_lcb95,
                            calc_bci95[1],
                            calc_gm,
                            calc_min,
                            calc_max,
                            calc_margin,
                        )
                        rep_call = _str(rep_p["call"], f"{m_where}.call")
                        if rep_call != calc_call:
                            _fail(
                                "FABRICATED_SUMMARY",
                                f"{m_where}.call={rep_call!r} contradicts recomputed "
                                f"{calc_call!r} (geomean={calc_gm:.6f}, lcb95={calc_lcb95:.6f}, "
                                f"min={calc_min:.6f}, margin={calc_margin:.6f})",
                            )
                        lcb27 = _exact_3seed_27_bootstrap_lcb95(ratios)
                        min_bootstrap_lcb95 = min(min_bootstrap_lcb95, calc_lcb95)
                        min_3seed_27_lcb95 = min(min_3seed_27_lcb95, lcb27)
                        min_student_t_ci95_lo = min(min_student_t_ci95_lo, calc_t_lo)
                        all_calls.append(
                            {
                                "regime": regime,
                                "M": m,
                                "rival": rival,
                                "metric": metric,
                                "geomean": round(calc_gm, 6),
                                "min_seed_ratio": round(calc_min, 6),
                                "max_seed_ratio": round(calc_max, 6),
                                "bootstrap_lcb95": round(calc_lcb95, 6),
                                "student_t_ci95_lo": round(calc_t_lo, 6),
                                "boot3_27_lcb95": round(lcb27, 6),
                                "noise_margin": round(calc_margin, 6),
                                "call": calc_call,
                            }
                        )

                # Diagnostic: raw NVML counter delta energy sensitivity across all 30 energy cells
                if all(
                    t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"] is not None
                    and t["arms"]["e37_fused"]["mj_per_tok_32L_raw_counter_delta"]
                    is not None
                    for t in parsed_trials
                ):
                    raw_counter_energy_total += 1
                    raw_ratios = [
                        float(t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"])
                        / float(
                            t["arms"]["e37_fused"]["mj_per_tok_32L_raw_counter_delta"]
                        )
                        for t in parsed_trials
                    ]
                    raw_blk_ratios = [
                        float(a["raw_counter_mj_per_iteration"])
                        / float(b["raw_counter_mj_per_iteration"])
                        for t in parsed_trials
                        for a, b in zip(
                            t["arms"][rival]["blocks"],
                            t["arms"]["e37_fused"]["blocks"],
                            strict=True,
                        )
                    ]
                    raw_gm = math.exp(statistics.fmean(math.log(r) for r in raw_ratios))
                    raw_lcb, raw_bci = _bootstrap_geomean_ci(
                        raw_blk_ratios, f"{regime}-M{m}-{rival}-raw_counter"
                    )
                    raw_margin = MIN_NOISE_MARGIN
                    for t in parsed_trials:
                        for arm_name in (rival, "e37_fused"):
                            ba = float(
                                t["arms"][arm_name]["blocks"][0][
                                    "raw_counter_mj_per_iteration"
                                ]
                            )
                            bb = float(
                                t["arms"][arm_name]["blocks"][1][
                                    "raw_counter_mj_per_iteration"
                                ]
                            )
                            raw_margin = max(raw_margin, ba / bb - 1.0, bb / ba - 1.0)
                    raw_call = _classify_pair(
                        raw_lcb,
                        raw_bci[1],
                        raw_gm,
                        min(raw_ratios),
                        max(raw_ratios),
                        raw_margin,
                    )
                    if raw_call == "E37_WIN":
                        raw_counter_energy_wins += 1
                    else:
                        raw_counter_non_wins.append(
                            {
                                "regime": regime,
                                "M": m,
                                "rival": rival,
                                "geomean": round(raw_gm, 6),
                                "min_seed_ratio": round(min(raw_ratios), 6),
                                "bootstrap_lcb95": round(raw_lcb, 6),
                                "noise_margin": round(raw_margin, 6),
                                "call": raw_call,
                            }
                        )

            table_rows.append(
                {
                    "regime": regime,
                    "M": m,
                    "e37_wall_ms": round(arm_means["e37_fused"]["wall_ms"], 4),
                    "e37_event_ms": round(arm_means["e37_fused"]["event_ms"], 4),
                    "e37_sm_clock_mhz": round(
                        arm_means["e37_fused"]["sm_clock_mhz"], 2
                    ),
                    "e36_wall_ms": round(arm_means["e36_int8"]["wall_ms"], 4),
                    "e36_sm_clock_mhz": round(arm_means["e36_int8"]["sm_clock_mhz"], 2),
                    "fp16_gqa_shared_wall_ms": round(
                        arm_means["fp16_gqa_shared"]["wall_ms"], 4
                    ),
                    "fp16_baseline_wall_ms": round(
                        arm_means["fp16_baseline"]["wall_ms"], 4
                    ),
                    "e37_tok_s_32L": round(arm_means["e37_fused"]["tok_s_32L"], 2),
                    "e37_mj_per_tok_32L": round(
                        arm_means["e37_fused"]["mj_per_tok_32L"], 2
                    ),
                    "e37_eff_bw_gb_s": round(
                        arm_means["e37_fused"]["effective_memory_gb_s"], 2
                    ),
                    "e37_worst_cosine": arm_means["e37_fused"]["worst_cosine"],
                    "wall_vs_e36_x": round(row_geomeans["e36_int8"]["wall_ms"], 3),
                    "wall_vs_fp16_gqa_x": round(
                        row_geomeans["fp16_gqa_shared"]["wall_ms"], 3
                    ),
                    "wall_vs_fp16_base_x": round(
                        row_geomeans["fp16_baseline"]["wall_ms"], 3
                    ),
                    "mj_vs_e36_x": round(row_geomeans["e36_int8"]["mj_per_tok_32L"], 3),
                    "mj_vs_fp16_gqa_x": round(
                        row_geomeans["fp16_gqa_shared"]["mj_per_tok_32L"], 3
                    ),
                    "mj_vs_fp16_base_x": round(
                        row_geomeans["fp16_baseline"]["mj_per_tok_32L"], 3
                    ),
                }
            )

    if power_capped_blocks > 0:
        flags.add(
            f"SW_POWER_CAP_OBSERVED_{power_capped_blocks}_OF_{total_blocks}_BLOCKS"
        )
    if thermally_throttled_blocks > 0:
        flags.add(f"THERMAL_THROTTLE_OBSERVED_{thermally_throttled_blocks}_BLOCKS")
    if raw_counter_non_wins:
        flags.add("RAW_COUNTER_ENERGY_SENSITIVITY_NON_WIN_CELLS")

    # Cross-check stored correctness_failures and receipt verdict against re-derived verdict
    if spill_bytes != 0:
        derived_failures.append(f"register spills detected: {spill_bytes} bytes")
    stored_cf = doc["correctness_failures"]
    if not isinstance(stored_cf, list) or not all(
        type(item) is str for item in stored_cf
    ):
        _fail("SCHEMA", "correctness_failures must be a list of strings")
    if bool(stored_cf) != bool(derived_failures):
        _fail(
            "DERIVED_MISMATCH",
            f"stored correctness_failures count={len(stored_cf)} contradicts "
            f"recomputed count={len(derived_failures)}",
        )

    wins = sum(1 for c in all_calls if c["call"] == "E37_WIN")
    ties = sum(1 for c in all_calls if c["call"] == "TIE")
    losses = sum(1 for c in all_calls if c["call"] == "E37_LOSS")
    e36_calls = [c for c in all_calls if c["rival"] == "e36_int8"]
    e36_wins = sum(1 for c in e36_calls if c["call"] == "E37_WIN")
    e36_losses = sum(1 for c in e36_calls if c["call"] == "E37_LOSS")

    if derived_failures or len(all_calls) != EXPECTED_CELLS:
        derived_verdict = "E37_REJECTED_FAIL_CLOSED"
    elif wins == EXPECTED_CELLS:
        derived_verdict = "E37_BEATS_E36_AND_FP16"
    elif e36_wins > 0 and e36_losses < len(e36_calls) / 2:
        derived_verdict = "E37_PARTIAL_WIN"
    else:
        derived_verdict = "E37_REGRESSION"

    stored_verdict = str(doc["verdict"])
    if stored_verdict != derived_verdict:
        _fail(
            "VERDICT_MISMATCH",
            f"receipt verdict={stored_verdict!r} contradicts recomputed {derived_verdict!r} "
            f"(wins={wins}/{EXPECTED_CELLS}, correctness_failures={len(derived_failures)})",
        )

    if derived_failures:
        holds.add("CORRECTNESS_GATES_FAILED")
    if wins != EXPECTED_CELLS or ties != 0 or losses != 0:
        holds.add("PERFORMANCE_NOT_90_OF_90_WINS")
    if derived_verdict != "E37_BEATS_E36_AND_FP16":
        holds.add("RECEIPT_VERDICT_NOT_E37_BEATS_E36_AND_FP16")

    return {
        "total_blocks": total_blocks,
        "total_arm_trials": total_trials,
        "total_timed_iterations": total_timed_iters,
        "power_capped_blocks": power_capped_blocks,
        "thermally_throttled_blocks": thermally_throttled_blocks,
        "measurement_temp_c_min": meas_temp_min_c,
        "measurement_temp_c_max": meas_temp_max_c,
        "max_wall_vs_event_gap_pct": round(max_wall_event_gap_pct, 6),
        "cells_total": len(all_calls),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "min_bootstrap_lcb95": round(min_bootstrap_lcb95, 6)
        if math.isfinite(min_bootstrap_lcb95)
        else None,
        "min_3seed_27_bootstrap_lcb95": round(min_3seed_27_lcb95, 6)
        if math.isfinite(min_3seed_27_lcb95)
        else None,
        "min_student_t_ci95_lo": round(min_student_t_ci95_lo, 6)
        if math.isfinite(min_student_t_ci95_lo)
        else None,
        "max_unweighted_6block_vs_3seed_gap_pct": round(max_unweighted_6blk_gap_pct, 4),
        "max_unweighted_6block_vs_3seed_gap_cell": max_unweighted_6blk_gap_cell,
        "raw_counter_energy_wins": raw_counter_energy_wins,
        "raw_counter_energy_total": raw_counter_energy_total,
        "raw_counter_energy_non_wins": raw_counter_non_wins,
        "derived_receipt_verdict": derived_verdict,
        "correctness_failures_count": len(derived_failures),
        "e37_worst_timed_errors": worst_e37,
        "table_rows": table_rows,
        "cells": all_calls,
    }


def validate_receipt(
    doc: Any,
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    script_sha256_actual: str | None = None,
    expected_script_sha256: str | None = None,
    cuda_source_sha256_actual: str | None = None,
    expected_cuda_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate an E37 receipt and independently re-derive all 90/90 paired wins.

    Raises ``ValidationError`` on malformed, tampered, credit-claiming, or internally
    contradictory inputs (CLI exit 2). Returns a report with ``verdict`` in
    ``{"PASS", "HOLD"}`` (CLI exit 0 or 1).
    """
    admitted = _admit_envelope(
        doc,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        script_sha256_actual=script_sha256_actual,
        expected_script_sha256=expected_script_sha256,
        cuda_source_sha256_actual=cuda_source_sha256_actual,
        expected_cuda_source_sha256=expected_cuda_source_sha256,
    )

    holds: set[str] = set()
    flags: set[str] = set()

    if admitted["simulation_only"] is not False:
        holds.add("E37_SIMULATED_RECEIPT_IS_NOT_EVIDENCE")
    if admitted["status"] != "COMPLETE":
        holds.add("RECEIPT_STATUS_NOT_COMPLETE")

    hardware_summary, kernel_summary, spill_bytes, energy_is_fallback = (
        _verify_hardware_and_build(admitted, holds, flags)
    )
    scheduled_blocks = _verify_block_order(admitted)
    controls_summary, derived_failures = _verify_controls_and_prechecks(admitted, holds)

    trials_summary = _verify_trials_and_rederive(
        admitted,
        holds,
        flags,
        derived_failures,
        spill_bytes=spill_bytes,
        energy_is_fallback=energy_is_fallback,
    )
    if scheduled_blocks != trials_summary["total_blocks"]:
        _fail(
            "DERIVED_MISMATCH",
            f"scheduled blocks={scheduled_blocks} != measured blocks={trials_summary['total_blocks']}",
        )

    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "verdict": "HOLD" if holds else "PASS",
        "holds": sorted(holds),
        "flags": sorted(flags),
        "digests": {
            "receipt_file_sha256": receipt_file_sha256,
            "receipt_sha256": admitted["receipt_sha256"],
            "script_sha256": admitted["script_sha256"],
            "script_verified_on_disk": script_sha256_actual is not None,
            "cuda_source_sha256": admitted["cuda_source_sha256"],
            "cuda_source_verified_from_script": cuda_source_sha256_actual is not None,
        },
        "envelope": {
            "receipt_schema_version": admitted["schema_version"],
            "experiment_id": admitted["experiment_id"],
            "started_utc": admitted["started_utc"],
            "finished_utc": admitted["finished_utc"],
            "simulation_only": admitted["simulation_only"],
            "fleet_watt_credit_w": admitted["fleet_watt_credit_w"],
            "status": admitted["status"],
            "receipt_verdict": admitted["verdict"],
            "derived_receipt_verdict": trials_summary["derived_receipt_verdict"],
        },
        "hardware": hardware_summary,
        "kernels": kernel_summary,
        "controls": controls_summary,
        "performance": trials_summary,
        "caveats": list(CAVEATS),
    }
    report["report_sha256"] = canonical_sha256(report, "report_sha256")
    return report


def validate_bundled_e37(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Load and verify the bundled E37 receipt + script with all digests pinned."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    receipt_path = root / BUNDLED_RECEIPT_REL
    script_path = root / BUNDLED_SCRIPT_REL
    doc, receipt_file_sha, _ = load_receipt(receipt_path)
    script_sha, cuda_sha, _ = load_script_digests(script_path)
    return validate_receipt(
        doc,
        receipt_file_sha256=receipt_file_sha,
        expected_receipt_file_sha256=EXPECTED_RECEIPT_FILE_SHA256,
        expected_receipt_sha256=EXPECTED_RECEIPT_SHA256,
        script_sha256_actual=script_sha,
        expected_script_sha256=EXPECTED_SCRIPT_SHA256,
        cuda_source_sha256_actual=cuda_sha,
        expected_cuda_source_sha256=EXPECTED_CUDA_SOURCE_SHA256,
    )


# ---------------------------------------------------------------- rendering
def render_summary(report: Mapping[str, Any]) -> str:
    """Compact human-readable summary of an E37 validation report."""
    perf = report["performance"]
    ctrl = report["controls"]
    kern = report["kernels"]
    dig = report["digests"]
    env = report["envelope"]
    worst_m = perf["e37_worst_timed_errors"]["mlp_proj"]
    worst_l = perf["e37_worst_timed_errors"]["layer_32k"]
    lines = [
        (
            f"SILICON E37-FUSED-SWIGLU-QKV {report['verdict']} [{report['mode']}] "
            f"receipt_verdict={env['derived_receipt_verdict']}"
        ),
        (
            f"Paired wins: {perf['wins']}/{perf['cells_total']} "
            f"(ties={perf['ties']}, losses={perf['losses']}); "
            f"raw NVML counter energy wins: "
            f"{perf['raw_counter_energy_wins']}/{perf['raw_counter_energy_total']}"
        ),
        (
            f"Trials: {perf['total_arm_trials']} arm trials, {perf['total_blocks']} blocks, "
            f"{perf['total_timed_iterations']} timed iters; "
            f"min 10k-boot LCB95={perf['min_bootstrap_lcb95']}x, "
            f"min 27-resample 3-seed LCB95={perf['min_3seed_27_bootstrap_lcb95']}x, "
            f"min Student-t CI95 lo={perf['min_student_t_ci95_lo']}x"
        ),
        (
            f"Spills: ptxas={kern['ptxas_zero_spill_kernels']}/{kern['ptxas_kernels_checked']} zero "
            f"(spill={kern['ptxas_total_spill_bytes']}B, stack={kern['ptxas_total_stack_bytes']}B), "
            f"runtime={kern['runtime_zero_local_kernels']}/{kern['runtime_kernels_checked']} "
            f"local_bytes==0 ({kern['all_kernels_local_bytes_zero']})"
        ),
        (
            f"Controls: positive_pass={ctrl['positive_controls_pass']} "
            f"(W4 LOP3={ctrl['e37_w4_lop3_unpack_exact']}/{ctrl['e37_w4_lop3_cases']}, "
            f"INT8={ctrl['e36_int8_unpack_exact']}/{EXPECTED_INT8_UNPACK_CASES}), "
            f"prechecks={ctrl['pre_timing_arm_checks']} arm + {ctrl['pre_timing_direct_checks']} direct + "
            f"{ctrl['pre_timing_component_checks']} component, "
            f"neg_rejected={ctrl['negative_controls_rejected']}/{ctrl['negative_controls_total']}"
        ),
        (
            f"Worst E37 timed errors: mlp_proj min_cos={worst_m['min_cosine']} "
            f"(no_res={worst_m['min_cosine_without_residual']}); "
            f"layer_32k min_cos={worst_l['min_cosine']} "
            f"(no_res={worst_l['min_cosine_without_residual']}); "
            f"direct max_abs={ctrl['max_e37_vs_e36_direct_max_abs_err']}"
        ),
        (
            f"Digests: receipt_sha256={dig['receipt_sha256']} "
            f"script_sha256={dig['script_sha256']} (on_disk={dig['script_verified_on_disk']})"
        ),
        f"Holds: {', '.join(report['holds']) or 'none'}",
        f"Flags: {', '.join(report['flags']) or 'none'}",
        (
            f"Watt credit: fleet {report['fleet_watt_credit_w']} W, "
            f"speculative {report['speculative_watt_credit_w']} W; "
            f"simulation_only={env['simulation_only']}; live GPU activation: none"
        ),
    ]
    lines.extend(f"Caveat: {text}" for text in report["caveats"])
    lines.append(f"Report SHA-256: {report['report_sha256']}")
    return "\n".join(lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render re-derived E37 Ablation A, Ablation B, and kernel plan tables."""
    perf = report["performance"]
    kern = report["kernels"]
    plan = kern["plan"]
    e37_k = kern["e37_linear_swiglu_kernels"]
    rows_by_regime: dict[str, list[Row]] = {"mlp_proj": [], "layer_32k": []}
    for row in perf["table_rows"]:
        rows_by_regime[row["regime"]].append(row)

    lines: list[str] = [
        "#### Ablation A — `mlp_proj` Isolation (`QKV + O_proj+Res + SwiGLU + Down+Res`, 3 Seeds × 2 Reverse-Ordered Blocks)",
        "",
        (
            "| `M` | `e37_fused` Wall (ms) | `e37` SM Clock (MHz) | `e36_int8` Wall (ms) | "
            "`fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | "
            "Wall vs E36 | Wall vs Shared FP16 | Wall vs FP16 Base | "
            "mJ/tok vs E36 | mJ/tok vs Shared FP16 | `e37` 32L tok/s | "
            "`e37` 32L mJ/tok | `e37` Eff GB/s | Worst E37 Cosine |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows_by_regime["mlp_proj"]:
        lines.append(
            f"| `{row['M']}` | `{row['e37_wall_ms']:.4f}` | "
            f"`{row['e37_sm_clock_mhz']:.2f}` | `{row['e36_wall_ms']:.4f}` | "
            f"`{row['fp16_gqa_shared_wall_ms']:.4f}` | `{row['fp16_baseline_wall_ms']:.4f}` | "
            f"`{row['wall_vs_e36_x']:.3f}×` | `{row['wall_vs_fp16_gqa_x']:.3f}×` | "
            f"`{row['wall_vs_fp16_base_x']:.3f}×` | `{row['mj_vs_e36_x']:.3f}×` | "
            f"`{row['mj_vs_fp16_gqa_x']:.3f}×` | `{row['e37_tok_s_32L']:.2f}` | "
            f"`{row['e37_mj_per_tok_32L']:.2f}` | `{row['e37_eff_bw_gb_s']:.2f}` | "
            f"`{row['e37_worst_cosine']:.6f}` |"
        )

    lines.extend(
        [
            "",
            "#### Ablation B — `layer_32k` Full 32K Decoder Layer (`S = 32768`, 3 Seeds × 2 Reverse-Ordered Blocks)",
            "",
            (
                "| `M` | `e37_fused` Wall (ms) | `e37` SM Clock (MHz) | `e36_int8` Wall (ms) | "
                "`fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | "
                "Wall vs E36 | Wall vs Shared FP16 | Wall vs FP16 Base | "
                "mJ/tok vs E36 | mJ/tok vs Shared FP16 | `e37` 32L tok/s | "
                "`e37` 32L mJ/tok | `e37` Eff GB/s | Worst E37 Cosine |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows_by_regime["layer_32k"]:
        lines.append(
            f"| `{row['M']}` | `{row['e37_wall_ms']:.4f}` | "
            f"`{row['e37_sm_clock_mhz']:.2f}` | `{row['e36_wall_ms']:.4f}` | "
            f"`{row['fp16_gqa_shared_wall_ms']:.4f}` | `{row['fp16_baseline_wall_ms']:.4f}` | "
            f"`{row['wall_vs_e36_x']:.3f}×` | `{row['wall_vs_fp16_gqa_x']:.3f}×` | "
            f"`{row['wall_vs_fp16_base_x']:.3f}×` | `{row['mj_vs_e36_x']:.3f}×` | "
            f"`{row['mj_vs_fp16_gqa_x']:.3f}×` | `{row['e37_tok_s_32L']:.2f}` | "
            f"`{row['e37_mj_per_tok_32L']:.2f}` | `{row['e37_eff_bw_gb_s']:.2f}` | "
            f"`{row['e37_worst_cosine']:.6f}` |"
        )

    lines.extend(
        [
            "",
            (
                "#### E37 Runtime Launch Plan & Spill-Free Kernel Occupancy ("
                f"`{kern['ptxas_zero_spill_kernels']}/{kern['ptxas_kernels_checked']}` PTXAS + "
                f"`{kern['runtime_zero_local_kernels']}/{kern['runtime_kernels_checked']}` "
                "Runtime Kernels Zero Spill)"
            ),
            "",
            "| `M` | Attention Kernel | Linear/SwiGLU Regime | Attn Regs | Attn SMEM | Local Bytes | Splits | CTAs | Waves | Spill-Free |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for m in M_SWEEP:
        entry = plan[str(m)]
        lines.append(
            f"| `{m}` | `{entry['attn_kernel']}` | `{entry['linear_regime']}` | "
            f"`{entry['registers']}` | `{entry['shared_bytes']}` | `{entry['local_bytes']}` | "
            f"`{entry['num_splits']}` | `{entry['ctas']}` | `{entry['waves']:.2f}` | "
            f"`{str(entry['spill_free']).lower()}` |"
        )

    lines.extend(
        [
            "",
            (
                "#### E37 Fused Linear, SwiGLU & FWHT128 Runtime Kernels ("
                f"`{kern['e37_runtime_zero_local_kernels']}/{kern['e37_runtime_kernels_checked']}` "
                "Zero `local_bytes`)"
            ),
            "",
            "| Kernel | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for kname in sorted(e37_k):
        kinfo = e37_k[kname]
        lines.append(
            f"| `{kname}` | `{kinfo['registers']}` | `{kinfo['shared_bytes']}` | "
            f"`{kinfo['local_bytes']}` | `{kinfo['max_blocks_per_sm']}` |"
        )
    lines.append("")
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
    temp = f".silicon-e37-report-{secrets.token_hex(12)}.tmp"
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


# ---------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a SILICON E37 Fused SwiGLU/QKV Tesla T4 (sm_75) 32K receipt and "
            "independently re-derive all 90/90 paired wins."
        )
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to E37 receipt JSON (default: bundled Bundle 09 receipt)",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="path to E37 benchmark script for script_sha256 & CUDA_SRC check (default: bundled script)",
    )
    parser.add_argument(
        "--no-script",
        action="store_true",
        help="skip on-disk benchmark script SHA-256 and CUDA_SRC AST verification",
    )
    parser.add_argument(
        "--pinned",
        action="store_true",
        help="pin receipt file, self-seal, script, and CUDA_SRC digests to Bundle 09 constants",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "summary"),
        default="json",
    )
    args = parser.parse_args(argv)
    receipt_path = args.receipt if args.receipt is not None else default_receipt_path()
    script_path = (
        None
        if args.no_script
        else (args.script if args.script is not None else default_script_path())
    )
    try:
        doc, receipt_file_sha, _ = load_receipt(receipt_path)
        script_sha: str | None = None
        cuda_sha: str | None = None
        if script_path is not None:
            script_sha, cuda_sha, _ = load_script_digests(script_path)
        report = validate_receipt(
            doc,
            receipt_file_sha256=receipt_file_sha,
            expected_receipt_file_sha256=(
                EXPECTED_RECEIPT_FILE_SHA256 if args.pinned else None
            ),
            expected_receipt_sha256=(EXPECTED_RECEIPT_SHA256 if args.pinned else None),
            script_sha256_actual=script_sha,
            expected_script_sha256=(EXPECTED_SCRIPT_SHA256 if args.pinned else None),
            cuda_source_sha256_actual=cuda_sha,
            expected_cuda_source_sha256=(
                EXPECTED_CUDA_SOURCE_SHA256 if args.pinned else None
            ),
        )
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.format == "markdown":
        print(render_markdown(report))
    elif args.format == "summary":
        print(render_summary(report))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
