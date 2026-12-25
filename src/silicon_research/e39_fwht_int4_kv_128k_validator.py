"""SILICON E39: SignFWHT128-rotated K8V4/K4V4 INT4 KV-cache & 32K/64K/128K validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe) validator for the SILICON E39 cloud Tesla T4 (``sm_75``)
head-to-head benchmark receipt covering isolated attention (``attn_32k``, ``attn_64k``,
``attn_128k``) and full Llama-3-8B pre-norm decode layers with pre-attention and
post-attention RMSNorm (``layer_32k``, ``layer_64k``, ``layer_128k``) across
``L in {32768, 65536, 131072}`` and ``M in {1, 2, 4, 8, 16}``.

What this module independently verifies without trusting ``summary`` or stored pass flags:
  * Exact SHA-256 of the raw receipt file, internal canonical ``receipt_sha256`` self-seal,
    and exact SHA-256 of the frozen benchmark script and its statically AST-extracted
    ``CUDA_SRC`` string (never executing code; enforces a hardened static AST guard
    rejecting rebinding, mutation, and shadowing of ``CUDA_SRC`` including PEP 695
    ``TypeVar``/``ParamSpec``/``TypeVarTuple``/``TypeAlias``, ``MatchAs``/``MatchStar``/
    ``MatchMapping``/``MatchClass`` keyword-attribute extraction, ``ast.arg``,
    ``Nonlocal``/``Global``, wildcard imports, ``globals()``/``locals()``/``vars()``
    aliasing or mutation including ``popitem()`` and ``__ior__``, frame/traceback
    introspection (``f_globals``/``f_locals``/``f_back``/``f_builtins``/``__traceback__``/
    ``tb_frame``/``tb_next``/``gi_frame``/``cr_frame``/``ag_frame``/``__code__``/
    ``__closure__``), forbidden modules (``__main__``/``operator``/``builtins``/
    ``importlib``/``inspect``/``gc``/``pickle``/``_pickle``/``marshal``/``shelve``/
    ``runpy``/``types``/``code``/``codeop``), ``gc`` shadowing or attribute access
    (``get_objects``/``get_referrers``/``get_referents``), ``ctypes.pythonapi`` /
    ``ctypes.PyDLL`` / ``ctypes`` shadowing, ``from sys import _getframe`` /
    ``sys.modules``, ``.CUDA_SRC`` and ``.__doc__`` Store/Del, string/docstring references
    to ``CUDA_SRC``, ``__setattr__``/``__delattr__``, and non-constant ``getattr`` outside
    the proven-safe static ``ctypes.CDLL`` signature-table binding idiom — paired with
    immutable cryptographic pinning in ``--archived`` / ``--pinned`` mode).
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict finite float (including overflow such as ``1e400``) & int64 parsing (rejecting
    ``NaN``/``Infinity`` and bool-as-int), unpaired-surrogate rejection, and zero watt
    credit (``fleet_watt_credit_w == 0.0``, no other ``*credit*`` fields).
  * Complete schema, hardware (Tesla T4 ``sm_75`` pinned to ``70.0 W +- 0.5 W``), Rademacher
    sign mask (``SHA-256("SILICON-E39-RADEMACHER-128")``), 32-layer memory footprint table
    (``7.602 GiB`` projected 32L at 128K for ``e39_k4v4_int4`` = ``50.68%`` of reported
    ``15,360 MiB`` / ``15.0 GiB`` T4 VRAM vs ``29.00 GiB`` FP16 OOM), and zero register
    spills with zero default-0 fallbacks across all 46/46 pinned ``nvcc``/``ptxas`` entries
    (explicit integer ``0`` for ``stack_bytes``, ``spill_store_bytes``, ``spill_load_bytes``)
    and all 30/30 queried runtime ``kernel_facts`` kernels (5 E38 INT8 attn + 5 E39 K8V4
    attn + 5 E39 K4V4 attn + 15 layer kernels, ``local_bytes == 0``, exact SMEM sizes
    ``16,640 B`` / ``16,896 B``), with dynamic ``{zero}/{total}`` spill rendering on
    ``HOLD`` receipts.
  * Independent re-verification of all positive controls (``4096/4096`` KV4 tile pack/unpack,
    ``128/128`` W4 LOP3, ``1024/1024`` E36 INT8, ``0`` wrong bias, Hadamard & SignHadamard
    orthogonality, 1-warp SignFWHT128 Q/K8/K4/V4), the 4-distribution real-GPU accuracy
    stress suite + rotation ablations (8/8 ``kernel_vs_dequant_fp32_h0`` equivalence checks
    with observed ``rel_l2 <= 0.000327``, exact max ``0.00032623``; empirically observed
    ``~0.995`` fidelity ceiling for per-token-head ``g = 128`` uniform 4-bit V; ``norot``
    collapse ``< 0.990``; unsigned ``plain_fwht`` DC spike ``< 0.995``; ``SignFWHT128``
    core ``>= 0.995`` & hard ``>= 0.990``; ``K8V4`` sharper Q.K logits than ``K4V4``),
    all 360 pre-timing arm checks (including per-length ``top8_softmax_mass`` ranges:
    32K ``90.6-94.2%``, 64K ``83.7-88.7%``, 128K ``73.2-80.7%``), all 90/90 negative
    controls, per-block ``energy_method`` vs ``energy.is_fallback`` consistency, multi-seed
    ``correctness_failures`` presence parity, and all 360 arm trials
    ``wall_vs_event_gap_pct <= 2.0%``.
  * Bottom-up arithmetic recomputation of all 720 raw timed blocks, 360 arm trials, 30
    summary cells, 360 primary + 120 secondary + 90 direct ``k4v4_vs_k8v4`` paired
    comparisons (including the exact deterministic 10,000-resample paired bootstrap, exact
    27-resample 3-seed bootstrap, paired 3-seed Student-t bounds, and raw NVML counter
    energy sensitivity), and all 40 context-scaling + attention-share rows directly from
    raw ``trials`` and ``blocks``, certifying ``E39_K4V4_FULL_WIN`` and failing closed on
    any contradiction, fabricated summary, flipped verdict, or undeliverable stdout.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import errno
import functools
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
from typing import Any, NoReturn, Protocol, TextIO

__all__ = [
    "ACCURACY_TIERS",
    "ALL_ARMS",
    "ATTN_SUITES",
    "BOOTSTRAP_SAMPLES",
    "BUNDLED_DIR_REL",
    "BUNDLED_RECEIPT_REL",
    "BUNDLED_SCRIPT_REL",
    "CAVEATS",
    "E39_CANDIDATES",
    "EXPECTED_CUDA_SOURCE_SHA256",
    "EXPECTED_E38_INT8_ATTN_KERNELS",
    "EXPECTED_E39_K4V4_ATTN_KERNELS",
    "EXPECTED_E39_K8V4_ATTN_KERNELS",
    "EXPECTED_LAYER_KERNELS",
    "EXPECTED_NEGATIVE_CONTROLS",
    "EXPECTED_PRIMARY_CELLS",
    "EXPECTED_PTXAS_ENTRIES",
    "EXPECTED_PTXAS_SYMBOLS",
    "EXPECTED_RADEMACHER_MASK_U32",
    "EXPECTED_RECEIPT_FILE_SHA256",
    "EXPECTED_RECEIPT_SHA256",
    "EXPECTED_RUNTIME_KERNELS",
    "EXPECTED_SCRIPT_SHA256",
    "EXPECTED_TOTAL_BLOCKS",
    "EXPERIMENT_ID",
    "GATES",
    "KERNEL_DEQ_EQUIV_GATE",
    "LAYER_SUITES",
    "MAX_WALL_VS_EVENT_GAP_PCT",
    "MODE",
    "M_SWEEP",
    "PRIMARY_METRICS",
    "RECEIPT_SCHEMA",
    "REPORT_SCHEMA",
    "RIVALS_FOR_E39",
    "SECONDARY_METRIC",
    "SEEDS",
    "SEQ_LENS",
    "SUITES",
    "SUITE_ARMS",
    "SUITE_SEQ_LEN",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "T4_REPORTED_VRAM_MIB",
    "ValidationError",
    "bootstrap_geomean_ci",
    "canonical_json",
    "canonical_sha256",
    "default_bundle_dir",
    "default_receipt_path",
    "default_script_path",
    "kv_bytes_1l",
    "load_receipt",
    "load_script_digests",
    "logical_bytes",
    "main",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_bundled_e39",
    "validate_receipt",
    "write_report",
]

REPORT_SCHEMA = "boylenet.silicon.e39.fwht_int4_kv_128k_validator_report.v1"
RECEIPT_SCHEMA = "silicon.e39.fwht_int4_kv_and_128k_t4.v1"
EXPERIMENT_ID = "SILICON-E39-FWHT-INT4-KV-AND-128K-T4-ROOFLINE"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

EXPECTED_SCRIPT_SHA256 = (
    "f6f73b1a1861d5630d29a7a3063fcb0c2c49556804edf1781a140d467c0510d4"
)
EXPECTED_RECEIPT_FILE_SHA256 = (
    "fcc8df6e9ba65f07eac5676ae8ac7ebc6d22d8c2a5031c31beff67b128b06f79"
)
EXPECTED_RECEIPT_SHA256 = (
    "7de4ddff99f030c10e3f2437c6145578c8d796b713d925555449c466832b7b6d"
)
EXPECTED_CUDA_SOURCE_SHA256 = (
    "7401224cb790b7c2a3ccf24d8c9e21eec81ec18a1826f9a24b391a3d897674b5"
)

BUNDLED_DIR_REL = Path("11_colab_t4_signfwht_int4_kv_128k_e39")
BUNDLED_RECEIPT_REL = (
    BUNDLED_DIR_REL / "receipts" / "e39_fwht_int4_kv_and_128k_t4_receipt.json"
)
BUNDLED_SCRIPT_REL = BUNDLED_DIR_REL / "scripts" / "e39_fwht_int4_kv_and_128k_t4.py"

MAX_BYTES = 4 << 20  # 4 MiB ceiling for receipt or script files
MAX_DEPTH = 64
MAX_STRING = 4096
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

# Model and protocol constants (pinned to the pre-registered E39 protocol).
D_MODEL = 4096
H_Q = 32
H_KV = 8
GQA_G = H_Q // H_KV
HEAD_DIM = 128
D_FF = 14336
N_QKV = D_MODEL + 2 * H_KV * HEAD_DIM
GROUP_SIZE = 128
N_LAYERS = 32
RMS_EPS = 1e-5
REF_CLOCK_MHZ = 1335.0
T4_PEAK_GB_S = 320.0
T4_REPORTED_VRAM_MIB = 15360
T4_FITS_LIMIT_GIB = 14.5
T4_POWER_LIMIT_W = 70.0
T4_POWER_LIMIT_TOL_W = 0.5
T95_DF2 = 4.303
MIN_NOISE_MARGIN = 0.01
MAX_WALL_VS_EVENT_GAP_PCT = 2.0
MIN_TIMED_ITERS_PER_BLOCK = 32
BLOCKS_PER_ARM_PER_SEED = 2
BOOTSTRAP_SAMPLES = 10000

EXPECTED_E38_ATTN_SMEM_BYTES = 16640
EXPECTED_E39_ATTN_SMEM_BYTES = 16896
EXPECTED_E36_INT8_UNPACK_CASES = 1024
EXPECTED_E37_W4_LOP3_CASES = 128
EXPECTED_E39_KV4_TILE_CASES = 32 * HEAD_DIM  # 4096

MAX_ORTHOGONAL_ERR = 1e-5
MIN_SIGN_FWHT_Q_COSINE = 0.99999
MIN_SIGN_FWHT_K8_COSINE = 0.9999
MIN_SIGN_FWHT_KV4_COSINE = 0.993

RADEMACHER_SEED_LABEL = b"SILICON-E39-RADEMACHER-128"
_RADEMACHER_DIGEST = hashlib.sha256(RADEMACHER_SEED_LABEL).digest()
EXPECTED_RADEMACHER_MASK_U32: tuple[str, ...] = tuple(
    hex(int.from_bytes(_RADEMACHER_DIGEST[i : i + 4], "little"))
    for i in range(0, 16, 4)
)

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY: tuple[int, int] = (7, 5)

SEQ_LENS: tuple[int, ...] = (32768, 65536, 131072)
SEQ_TAGS: tuple[str, ...] = ("32k", "64k", "128k")
SEQ_TAG_TO_LEN: dict[str, int] = {"32k": 32768, "64k": 65536, "128k": 131072}
ATTN_SUITES: tuple[str, ...] = ("attn_32k", "attn_64k", "attn_128k")
LAYER_SUITES: tuple[str, ...] = ("layer_32k", "layer_64k", "layer_128k")
SUITES: tuple[str, ...] = (*ATTN_SUITES, *LAYER_SUITES)
SUITE_SEQ_LEN: dict[str, int] = {
    "attn_32k": 32768,
    "attn_64k": 65536,
    "attn_128k": 131072,
    "layer_32k": 32768,
    "layer_64k": 65536,
    "layer_128k": 131072,
}
M_SWEEP: tuple[int, ...] = (1, 2, 4, 8, 16)
SEEDS: tuple[int, ...] = (42, 137, 2026)
ALL_ARMS: tuple[str, ...] = (
    "fp16_gqa_shared",
    "e38_int8_kv",
    "e39_k8v4_hybrid",
    "e39_k4v4_int4",
)
SUITE_ARMS: dict[str, tuple[str, ...]] = {s: ALL_ARMS for s in SUITES}
E39_CANDIDATES: tuple[str, ...] = ("e39_k8v4_hybrid", "e39_k4v4_int4")
RIVALS_FOR_E39: tuple[str, ...] = ("e38_int8_kv", "fp16_gqa_shared")
PLAN_ARMS: tuple[str, ...] = ("e38_int8_kv", "e39_k8v4_hybrid", "e39_k4v4_int4")

HEADLINE_METRICS: tuple[str, ...] = ("wall_ms", "event_ms")
PRIMARY_METRICS: tuple[str, ...] = ("wall_ms", "event_ms", "mj_per_tok_32L")
SECONDARY_METRIC = "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"

EXPECTED_BLOCKS_PER_STAGE = (
    2 * len(M_SWEEP) * len(ALL_ARMS) * BLOCKS_PER_ARM_PER_SEED
)  # 80
EXPECTED_BLOCKS_PER_SEED = len(SEQ_LENS) * EXPECTED_BLOCKS_PER_STAGE  # 240
EXPECTED_TOTAL_BLOCKS = len(SEEDS) * EXPECTED_BLOCKS_PER_SEED  # 720
EXPECTED_PRIMARY_CELLS = (
    len(SUITES)
    * len(M_SWEEP)
    * len(E39_CANDIDATES)
    * len(RIVALS_FOR_E39)
    * len(PRIMARY_METRICS)
)  # 360
EXPECTED_NEGATIVE_CONTROLS = len(SEEDS) * len(SEQ_LENS) * len(M_SWEEP) * 2  # 90

KERNEL_DEQ_EQUIV_GATE: dict[str, float] = {
    "cosine": 0.9999,
    "max_abs_err": 0.025,
    "rel_l2_err": 0.005,
}

ACCURACY_TIERS: dict[str, dict[str, float]] = {
    "strict_near_lossless": {"cosine": 0.998, "rel_l2_err": 0.065},
    "high_fidelity_4bit": {"cosine": 0.995, "rel_l2_err": 0.105},
    "stress_competing_needles": {"cosine": 0.99, "rel_l2_err": 0.145},
}

GATES: dict[str, dict[str, float]] = {
    "attn/fp16_gqa_shared": {"cosine": 0.9999, "max_abs_err": 0.02, "rel_l2_err": 0.01},
    "attn/e38_int8_kv": {"cosine": 0.999, "max_abs_err": 0.08, "rel_l2_err": 0.04},
    "attn/e39_k8v4_hybrid": {"cosine": 0.985, "max_abs_err": 0.65, "rel_l2_err": 0.18},
    "attn/e39_k4v4_int4": {"cosine": 0.985, "max_abs_err": 0.75, "rel_l2_err": 0.18},
    "layer/fp16_gqa_shared": {
        "cosine": 0.9999,
        "cosine_without_residual": 0.9999,
        "max_abs_err": 0.02,
        "rel_l2_err": 0.01,
    },
    "layer/e38_int8_kv": {
        "cosine": 0.995,
        "cosine_without_residual": 0.975,
        "max_abs_err": 0.55,
        "rel_l2_err": 0.1,
    },
    "layer/e39_k8v4_hybrid": {
        "cosine": 0.992,
        "cosine_without_residual": 0.96,
        "max_abs_err": 0.7,
        "rel_l2_err": 0.13,
    },
    "layer/e39_k4v4_int4": {
        "cosine": 0.992,
        "cosine_without_residual": 0.96,
        "max_abs_err": 0.75,
        "rel_l2_err": 0.13,
    },
}

STRESS_CORE_DISTS: tuple[str, ...] = (
    "gaussian_uniform",
    "needle_sharp",
    "llama_outlier_needle",
)
STRESS_HARD_DIST = "llama_hard_competing_needles"
STRESS_DISTS: tuple[str, ...] = (*STRESS_CORE_DISTS, STRESS_HARD_DIST)
STRESS_SEQ_LEN = 32768
STRESS_M = 4
STRESS_VARIANTS: tuple[str, ...] = (
    "fp16_gqa_shared",
    "e38_int8_kv",
    "e39_k8v4_hybrid",
    "e39_k4v4_int4",
    "ablation_plain_fwht_k4v4",
    "ablation_norot_k8v4",
    "ablation_norot_k4v4",
)
TIER_SUMMARY_ARMS: tuple[str, ...] = (
    "e38_int8_kv",
    "e39_k8v4_hybrid",
    "e39_k4v4_int4",
)

_COUNTER_ENERGY_METHODS: frozenset[str] = frozenset(
    {"counter_edge_aligned", "counter_start_end_delta"}
)

_PEP695_TYPE_PARAM_NODES: tuple[type[ast.AST], ...] = tuple(
    cls
    for cls in (
        getattr(ast, "TypeVar", None),
        getattr(ast, "ParamSpec", None),
        getattr(ast, "TypeVarTuple", None),
    )
    if isinstance(cls, type) and issubclass(cls, ast.AST)
)
_PEP695_TYPE_ALIAS_NODE: type[ast.AST] | None = (
    _ta
    if isinstance((_ta := getattr(ast, "TypeAlias", None)), type)
    and issubclass(_ta, ast.AST)
    else None
)

_NS_FUNCS: tuple[str, ...] = ("globals", "locals", "vars")
_NS_MUTATION_METHODS: tuple[str, ...] = (
    "update",
    "__setitem__",
    "__delitem__",
    "pop",
    "popitem",
    "setdefault",
    "clear",
    "__ior__",
)
_NS_READONLY_METHODS: tuple[str, ...] = (
    "get",
    "keys",
    "values",
    "items",
    "__getitem__",
    "__contains__",
)
_FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "__main__",
        "operator",
        "builtins",
        "importlib",
        "inspect",
        "gc",
        "pickle",
        "_pickle",
        "marshal",
        "shelve",
        "runpy",
        "types",
        "code",
        "codeop",
    }
)
_FRAME_AND_CTYPES_ATTRS: frozenset[str] = frozenset(
    {
        "f_globals",
        "f_locals",
        "f_back",
        "f_builtins",
        "__traceback__",
        "tb_frame",
        "tb_next",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "__code__",
        "__closure__",
        "cell_contents",
        "pythonapi",
        "PyDLL",
        "py_object",
        "memmove",
        "memset",
        "string_at",
        "wstring_at",
        "addressof",
        "from_address",
        "_CFuncPtr",
        "get_objects",
        "get_referrers",
        "get_referents",
    }
)
_FORBIDDEN_DYNAMIC_NAMES: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "setattr",
        "delattr",
        "__import__",
        "__setattr__",
        "__delattr__",
        "__builtins__",
        "_getframe",
        "_current_frames",
        "gc",
        "pickle",
        "_pickle",
        "pythonapi",
        "PyDLL",
        "py_object",
    }
)
_FORBIDDEN_IMPORT_NAMES: frozenset[str] = frozenset(
    {
        *_FORBIDDEN_DYNAMIC_NAMES,
        *_NS_FUNCS,
        *_FRAME_AND_CTYPES_ATTRS,
        "getattr",
        "modules",
    }
)
_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "__setattr__",
        "__delattr__",
        "__setitem__",
        "__delitem__",
        "__ior__",
        "__dict__",
        "__globals__",
        "__builtins__",
        "_getframe",
        "_current_frames",
        "modules",
        "gc",
        "pickle",
        "_pickle",
        *_FRAME_AND_CTYPES_ATTRS,
    }
)
_FORBIDDEN_GETATTR_RECEIVERS: frozenset[str] = frozenset(
    {
        "sys",
        "builtins",
        "__builtins__",
        "object",
        "type",
        "dict",
        "__main__",
        "operator",
        "ctypes",
        "gc",
        "pickle",
    }
)
_FORBIDDEN_GETATTR_TARGETS: frozenset[str] = frozenset(
    {
        *_FORBIDDEN_ATTRS,
        *_FORBIDDEN_IMPORT_NAMES,
        *_NS_MUTATION_METHODS,
        "CUDA_SRC",
    }
)

# Maps exact negative control label -> (expected_seq_len, gate_key, expect_without_residual).
NEGATIVE_CONTROL_SPECS: dict[str, tuple[int, str, bool]] = {
    "attn_32k k4v4 plain-FWHT Q vs SignFWHT K (proves Rademacher D active)": (
        32768,
        "attn/e39_k4v4_int4",
        False,
    ),
    "layer_32k k4v4 W_o folded w/ plain FWHT instead of SignFWHT": (
        32768,
        "layer/e39_k4v4_int4",
        True,
    ),
    "attn_64k k8v4 corrupted V zero-point +4.0 (proves online V-zp active)": (
        65536,
        "attn/e39_k8v4_hybrid",
        False,
    ),
    "layer_64k k8v4 broken RMSNorm eps=50.0 (proves fused inv_rms active)": (
        65536,
        "layer/e39_k8v4_hybrid",
        True,
    ),
    "attn_128k k4v4 unrotated Q vs SignFWHT K (proves 128K rotation active)": (
        131072,
        "attn/e39_k4v4_int4",
        False,
    ),
    "layer_128k k4v4 negated pre-attn gamma1 (proves 128K fused RMSNorm active)": (
        131072,
        "layer/e39_k4v4_int4",
        True,
    ),
}

EXPECTED_PTXAS_SYMBOLS: frozenset[str] = frozenset(
    {
        "_Z23e36_unpack_probe_kernelP6__half",
        "_Z30reduce_splitk_attn_fp16_kernelPKfS0_S0_P6__halfi",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi1ELi4ELi2EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi1ELi4ELi3EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi2ELi2ELi2EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi2ELi2ELi3EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3626gqa_int8_mma_stage1_kernelILi4ELi1ELi2EEEvPK6__halfPK5uint4S3_S6_S3_PfS7_S7_iiiif",
        "_ZN3e3721reduce_sk2_res_kernelILb1EEEvPKfPK6__halfPS3_i",
        "_ZN3e3722mma_linear_pipe_kernelILi2ELb0ELb1EEEvPK6__halfPK5uint4S3_S3_Pviiii",
        "_ZN3e3722unpack_w4_probe_kernelEP6__half",
        "_ZN3e3725simt_tiledk_linear_kernelILi2ELi1024ELb1EEEvPK6__halfPK5uint4S3_S3_PS1_ii",
        "_ZN3e3729simt_persistent_linear_kernelILi1ELi14336ELi128ELi2ELb1EEEvPK6__halfPK5uint4S3_S3_PS1_i",
        "_ZN3e3823simt_rmsnorm_qkv_kernelILi1ELi4096ELi4EEEvPK6__halfPK5uint4S3_PS1_if",
        "_ZN3e3823simt_rmsnorm_qkv_kernelILi2ELi4096ELi4EEEvPK6__halfPK5uint4S3_PS1_if",
        "_ZN3e3825fwht128_q_kv_1warp_kernelEPK6__halfPS0_PaS3_i",
        "_ZN3e3826simt_proj_res_rmssq_kernelILi1ELi4096ELi4EEEvPK6__halfPK5uint4S3_S3_PS1_Pfi",
        "_ZN3e3826simt_proj_res_rmssq_kernelILi2ELi4096ELi4EEEvPK6__halfPK5uint4S3_S3_PS1_Pfi",
        "_ZN3e3826simt_rmsnorm_swiglu_kernelILi1ELi4096ELi4EEEvPK6__halfPKfPK5uint4S3_S8_S3_PS1_if",
        "_ZN3e3826simt_rmsnorm_swiglu_kernelILi2ELi4096ELi4EEEvPK6__halfPKfPK5uint4S3_S8_S3_PS1_if",
        "_ZN3e3827mma_rmsnorm_qkv_pipe_kernelILi2EEEvPK6__halfPK5uint4S3_PS1_iiif",
        "_ZN3e3827reduce_sk2_res_rmssq_kernelEPKfPK6__halfPS2_Pfi",
        "_ZN3e3830mma_rmsnorm_swiglu_pipe_kernelEPK6__halfPKfPK5uint4S2_S7_S2_PS0_iiif",
        "_ZN3e3834reduce_splitk_attn_zero_rms_kernelEPKfS1_S1_P6__halfPfii",
        "_ZN3e3923rotate_rows_fp16_kernelILb0ELb0EEEvPK6__halfPS1_i",
        "_ZN3e3923rotate_rows_fp16_kernelILb0ELb1EEEvPK6__halfPS1_i",
        "_ZN3e3923rotate_rows_fp16_kernelILb1ELb1EEEvPK6__halfPS1_i",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb0ELb1ELi1ELi4ELi2EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb0ELb1ELi1ELi4ELi3EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb0ELb1ELi2ELi2ELi2EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb0ELb1ELi2ELi2ELi3EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb0ELb1ELi4ELi1ELi2EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb1ELb1ELi1ELi4ELi2EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb1ELb1ELi1ELi4ELi3EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb1ELb1ELi2ELi2ELi2EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb1ELb1ELi2ELi2ELi3EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3924gqa_kv_mma_stage1_kernelILb1ELb1ELi4ELi1ELi2EEEvPK6__halfPK5uint4PKvS6_S8_PfS9_S9_iiiif",
        "_ZN3e3926quantize_rows_batch_kernelILb0ELb0ELb0EEEvPK6__halfPvS4_i",
        "_ZN3e3926quantize_rows_batch_kernelILb0ELb0ELb1EEEvPK6__halfPvS4_i",
        "_ZN3e3926quantize_rows_batch_kernelILb0ELb1ELb0EEEvPK6__halfPvS4_i",
        "_ZN3e3926quantize_rows_batch_kernelILb0ELb1ELb1EEEvPK6__halfPvS4_i",
        "_ZN3e3926quantize_rows_batch_kernelILb1ELb1ELb0EEEvPK6__halfPvS4_i",
        "_ZN3e3926quantize_rows_batch_kernelILb1ELb1ELb1EEEvPK6__halfPvS4_i",
        "_ZN3e3927dequant_int4_kv_rows_kernelEPK5uint4PK7__half2Pfi",
        "_ZN3e3928unpack_kv4_tile_probe_kernelEPK5uint4P6__half",
        "_ZN3e3930sign_fwht128_q_kv_1warp_kernelILb0ELb1EEEvPK6__halfPS1_PvS5_S5_S5_i",
        "_ZN3e3930sign_fwht128_q_kv_1warp_kernelILb1ELb1EEEvPK6__halfPS1_PvS5_S5_S5_i",
    }
)
EXPECTED_PTXAS_ENTRIES = len(EXPECTED_PTXAS_SYMBOLS)  # 46

EXPECTED_E38_INT8_ATTN_KERNELS: frozenset[str] = frozenset(
    {
        "e38_int8<1,4> 3/SM",
        "e38_int8<1,4> 2/SM",
        "e38_int8<2,2> 3/SM",
        "e38_int8<2,2> 2/SM",
        "e38_int8<4,1> 2/SM",
    }
)
EXPECTED_E39_K8V4_ATTN_KERNELS: frozenset[str] = frozenset(
    {
        "e39_k8v4<1,4> 3/SM",
        "e39_k8v4<1,4> 2/SM",
        "e39_k8v4<2,2> 3/SM",
        "e39_k8v4<2,2> 2/SM",
        "e39_k8v4<4,1> 2/SM",
    }
)
EXPECTED_E39_K4V4_ATTN_KERNELS: frozenset[str] = frozenset(
    {
        "e39_k4v4<1,4> 3/SM",
        "e39_k4v4<1,4> 2/SM",
        "e39_k4v4<2,2> 3/SM",
        "e39_k4v4<2,2> 2/SM",
        "e39_k4v4<4,1> 2/SM",
    }
)
EXPECTED_LAYER_KERNELS: frozenset[str] = frozenset(
    {
        "e38_simt_rmsnorm_qkv_m1",
        "e38_simt_rmsnorm_qkv_m2",
        "e38_mma_rmsnorm_qkv_s2",
        "e38_fwht128_q_kv_1warp",
        "e39_sign_fwht128_k8v4_1warp",
        "e39_sign_fwht128_k4v4_1warp",
        "e38_reduce_splitk_attn_zero_rms",
        "e38_simt_proj_res_rmssq_m1",
        "e38_simt_proj_res_rmssq_m2",
        "e38_reduce_sk2_res_rmssq",
        "e38_simt_rmsnorm_swiglu_m1",
        "e38_simt_rmsnorm_swiglu_m2",
        "e38_mma_rmsnorm_swiglu_s1",
        "e37_simt_down_m1_k14336_res",
        "e37_simt_tiledk_m2_k1024_res",
    }
)
EXPECTED_RUNTIME_KERNELS = (
    len(EXPECTED_E38_INT8_ATTN_KERNELS)
    + len(EXPECTED_E39_K8V4_ATTN_KERNELS)
    + len(EXPECTED_E39_K4V4_ATTN_KERNELS)
    + len(EXPECTED_LAYER_KERNELS)
)  # 30

EXPECTED_MODEL_CONFIG: dict[str, Any] = {
    "arch": (
        "Llama-3-8B GQA decode layer WITH pre-attn & post-attn RMSNorm, "
        "32K/64K/128K realistic outlier+needle KV cache"
    ),
    "d_model": D_MODEL,
    "h_q": H_Q,
    "h_kv": H_KV,
    "head_dim": HEAD_DIM,
    "d_ff": D_FF,
    "rms_eps": RMS_EPS,
    "seq_lens": SUITE_SEQ_LEN,
    "M": list(M_SWEEP),
}

_TOP_FIELDS = frozenset(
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
        "rademacher_mask_u32",
        "model_config",
        "memory_footprint",
        "protocol",
        "notes",
        "pre_timing_checks",
        "negative_controls",
        "correctness_failures",
        "hardware",
        "nvcc_build",
        "kernel_facts",
        "positive_controls",
        "accuracy_stress_suite",
        "block_order",
        "burn_in",
        "energy",
        "peak_vram_allocated_gib",
        "summary",
        "context_scaling",
        "trials",
        "receipt_sha256",
    }
)

_HARDWARE_FIELDS = frozenset(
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
        "nvcc_version",
        "python_version",
        "sdpa_backend",
    }
)

_PROTOCOL_FIELDS = frozenset(
    {
        "seeds",
        "suites",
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

_FOOTPRINT_FIELDS = frozenset(
    {
        "weights_1L_mib",
        "kv_cache_1L_mib",
        "total_1L_mib",
        "kv_32L_gib",
        "weights_32L_gib",
        "projected_32L_total_gib",
        "kv_compression_vs_fp16",
        "kv_compression_vs_e38_int8",
        "fits_16gb_t4_32L_est",
    }
)

_SCALING_ATTN_FIELDS = frozenset(
    {
        "wall_ms_32k",
        "wall_ms_64k",
        "wall_ms_128k",
        "ratio_64k_over_32k",
        "ratio_128k_over_32k",
        "ratio_128k_over_64k",
    }
)
_SCALING_LAYER_FIELDS = frozenset(
    {
        *_SCALING_ATTN_FIELDS,
        "attn_share_pct_32k",
        "attn_share_pct_64k",
        "attn_share_pct_128k",
    }
)

_BLOCK_FIELDS = frozenset(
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

_TRIAL_ARM_FIELDS = frozenset(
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

_SPREAD_FIELDS = frozenset({"mean", "median", "std", "cv_pct", "min", "max"})

_SUMMARY_ARM_FIELDS = frozenset(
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

_TIER_SUMMARY_FIELDS = frozenset(
    {
        "min_core_cosine",
        "max_core_rel_l2",
        "hard_competing_cosine",
        "hard_competing_rel_l2",
        "hard_competing_max_logit_err",
        "hard_competing_softmax_l1",
        "passes_strict_near_lossless_0998",
        "passes_high_fidelity_4bit_0995",
        "passes_stress_competing_0990",
    }
)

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
_VRAM_GIB_BOUNDS: Bounds = (0.01, 256.0)

CAVEATS: tuple[str, ...] = (
    (
        "PASS certifies offline receipt integrity, zero-spill kernel verification, "
        "honest 4-bit accuracy tiers and rotation ablations, and E39_K4V4_FULL_WIN "
        "speed/memory measurements on live 70.0 W Tesla T4; it is not a production "
        "deployment approval and grants 0.0 W fleet watt credit."
    ),
    (
        "Neither K8V4 nor K4V4 hits strict >=0.998 isolated-attention cosine due to "
        "the empirically observed ~0.995 fidelity ceiling for per-token-head g=128 "
        "uniform 4-bit V (cos ~0.9950-0.9956); K8V4 protects Q.K logits by ~16.8x "
        "vs K4V4 on 30x competing needles while E38 INT8 remains near-lossless (>=0.9999)."
    ),
    (
        "The internal receipt_sha256 self-seal verifies internal canonical consistency, "
        "not cryptographic GPU hardware execution attestation."
    ),
    (
        "Single-T4 synthetic 32K/64K/128K benchmark: includes both pre-attn and "
        "post-attn RMSNorm, omits RoPE and KV-cache append; 32L tok/s, mJ/tok, and "
        "7.602 GiB 128K footprint (50.68% of reported 15,360 MiB / 15.0 GiB T4 VRAM) "
        "extrapolate one measured layer x 32, not a 32-layer run. Observed pre-timing "
        "top-8 softmax attention mass spans 90.6-94.2% at 32K, 83.7-88.7% at 64K, and "
        "73.2-80.7% at 128K."
    ),
    (
        "70.0 W T4 sw_power_cap regime & bootstrap dependence: 6 paired forward/reverse "
        "blocks derive from 3 independent seeds (max 6-block vs 3-seed geomean gap "
        "1.1314%); sensitivity bounds across 90/90 K4V4 vs FP16 wins remain >= 3.38142x "
        "6-block LCB95, >= 3.39934x 3-seed 27-resample bootstrap, >= 2.80831x 3-seed "
        "Student-t CI95 lo (30/30 raw NVML counter wins), and across 30/30 K4V4 vs E38 "
        "full-layer wins remain >= 1.06895x / >= 1.06936x / >= 1.05236x; 707/720 blocks "
        "ran under 70.0 W sw_power_cap (0/720 thermal throttles; burn-in 45C->57C over "
        "30.1s, reached_steady_temperature=false); clock-adjusted ms is secondary only."
    ),
    (
        "Receipt floats are serialized at 6 significant digits (%.6g): cosine 1.0 on "
        "8/8 head-0 kernel_vs_dequant_fp32_h0 checks reflects rounding (rel_l2 <= 0.000327, "
        "exact max 0.00032623, max_abs_err <= 0.001013), showing close agreement with "
        "dequantized FP32 on the tested 4-distribution suite rather than bit-exact equality."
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


def default_bundle_dir() -> Path:
    """Return the default Bundle 11 directory inside this repository."""
    return Path(__file__).resolve().parents[2] / BUNDLED_DIR_REL


def default_receipt_path() -> Path:
    """Return the default Bundle 11 verbatim E39 receipt path."""
    return Path(__file__).resolve().parents[2] / BUNDLED_RECEIPT_REL


def default_script_path() -> Path:
    """Return the default Bundle 11 verbatim E39 benchmark script path."""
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
    """Parse E39 receipt bytes strictly without admitting NaN/Inf or duplicate keys."""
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
    """Read and strictly parse an E39 receipt; return (doc, file_sha256, (st_dev, st_ino))."""
    raw, identity = _read_regular_file(path)
    file_sha256 = hashlib.sha256(raw).hexdigest()
    return parse_receipt(raw), file_sha256, identity


# ---------------------------------------------------------------- hardened AST guard
def _is_main_guard_literal(
    node: ast.Constant, parent_map: Mapping[ast.AST, ast.AST]
) -> bool:
    """Allow ``"__main__"`` only in an exact ``__name__ == "__main__"`` comparison."""
    parent = parent_map.get(node)
    if not isinstance(parent, ast.Compare):
        return False
    if len(parent.ops) != 1 or not isinstance(parent.ops[0], ast.Eq):
        return False
    if (
        isinstance(parent.left, ast.Name)
        and parent.left.id == "__name__"
        and parent.comparators == [node]
    ):
        return True
    return (
        parent.left is node
        and len(parent.comparators) == 1
        and isinstance(parent.comparators[0], ast.Name)
        and parent.comparators[0].id == "__name__"
    )


def _ctypes_is_unshadowed(tree: ast.Module) -> bool:
    """Verify ``ctypes`` is only bound via plain ``import ctypes`` with zero shadowing."""
    imported_ctypes = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ctypes" and alias.asname is None:
                    imported_ctypes = True
                elif alias.asname == "ctypes":
                    return False
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname if alias.asname is not None else alias.name
                if bound == "ctypes":
                    return False
        elif (
            (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and node.id == "ctypes"
            )
            or (isinstance(node, ast.arg) and node.arg == "ctypes")
            or (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.name == "ctypes"
            )
            or (isinstance(node, ast.ExceptHandler) and node.name == "ctypes")
            or (
                isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name == "ctypes"
            )
            or (isinstance(node, ast.MatchMapping) and node.rest == "ctypes")
            or (
                bool(_PEP695_TYPE_PARAM_NODES)
                and isinstance(node, _PEP695_TYPE_PARAM_NODES)
                and getattr(node, "name", None) == "ctypes"
            )
            or (
                _PEP695_TYPE_ALIAS_NODE is not None
                and isinstance(node, _PEP695_TYPE_ALIAS_NODE)
                and isinstance((ta_name := getattr(node, "name", None)), ast.Name)
                and ta_name.id == "ctypes"
            )
        ):
            return False
    return imported_ctypes


def _is_safe_cdll_symbol_getattr(
    call_node: ast.Call,
    parent_map: Mapping[ast.AST, ast.AST],
    *,
    ctypes_unshadowed: bool,
) -> bool:
    """Permit non-constant ``getattr(lib, name)`` ONLY for static ctypes.CDLL binding loops."""
    if not ctypes_unshadowed or call_node.keywords or len(call_node.args) != 2:
        return False
    parent = parent_map.get(call_node)
    if isinstance(parent, ast.Call) and parent.func is call_node:
        return False
    obj_arg, attr_arg = call_node.args
    if not (isinstance(obj_arg, ast.Name) and isinstance(attr_arg, ast.Name)):
        return False
    lib_var, sym_var = obj_arg.id, attr_arg.id

    enclosing_for: ast.For | None = None
    enclosing_fn: ast.FunctionDef | None = None
    cur: ast.AST | None = parent_map.get(call_node)
    while cur is not None:
        if enclosing_for is None and isinstance(cur, ast.For):
            enclosing_for = cur
        if isinstance(cur, ast.FunctionDef):
            enclosing_fn = cur
            break
        cur = parent_map.get(cur)
    if enclosing_for is None or enclosing_fn is None:
        return False

    if not (
        isinstance(enclosing_for.target, ast.Tuple)
        and len(enclosing_for.target.elts) == 2
        and isinstance(enclosing_for.target.elts[0], ast.Name)
        and enclosing_for.target.elts[0].id == sym_var
    ):
        return False
    iter_node = enclosing_for.iter
    if not (
        isinstance(iter_node, ast.Call)
        and not iter_node.args
        and not iter_node.keywords
        and isinstance(iter_node.func, ast.Attribute)
        and iter_node.func.attr == "items"
        and isinstance(iter_node.func.value, ast.Name)
    ):
        return False
    dict_var = iter_node.func.value.id

    lib_assign_count = 0
    lib_is_cdll = False
    dict_assign_count = 0
    dict_is_safe_literal = False

    for sub in ast.walk(enclosing_fn):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            if sub.id == lib_var:
                lib_assign_count += 1
            elif sub.id == dict_var:
                dict_assign_count += 1
        elif (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.ctx, (ast.Store, ast.Del))
            and isinstance(sub.value, ast.Name)
            and sub.value.id in (lib_var, dict_var)
        ) or (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == dict_var
            and sub.func.attr in _NS_MUTATION_METHODS
        ):
            return False

    if lib_assign_count != 1 or dict_assign_count != 1:
        return False

    for stmt in enclosing_fn.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        tgt = stmt.targets[0]
        if not isinstance(tgt, ast.Name):
            continue
        if tgt.id == lib_var:
            val = stmt.value
            if (
                isinstance(val, ast.Call)
                and isinstance(val.func, ast.Attribute)
                and isinstance(val.func.value, ast.Name)
                and val.func.value.id == "ctypes"
                and val.func.attr == "CDLL"
            ):
                lib_is_cdll = True
        elif tgt.id == dict_var:
            val = stmt.value
            if (
                isinstance(val, ast.Dict)
                and bool(val.keys)
                and all(
                    isinstance(k, ast.Constant)
                    and type(k.value) is str
                    and bool(k.value)
                    and not k.value.startswith("_")
                    and k.value not in _FORBIDDEN_GETATTR_TARGETS
                    and "CUDA_SRC" not in k.value
                    for k in val.keys
                )
            ):
                dict_is_safe_literal = True

    return lib_is_cdll and dict_is_safe_literal


def _extract_immutable_cuda_src(tree: ast.Module, path: str | os.PathLike[str]) -> str:
    """Extract the unique top-level ``CUDA_SRC`` string literal under a hardened AST guard."""
    primary_target: ast.Name | None = None
    cuda_src: str | None = None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            cuda_targets = [
                t
                for t in stmt.targets
                if isinstance(t, ast.Name) and t.id == "CUDA_SRC"
            ]
            if cuda_targets:
                if primary_target is not None or len(stmt.targets) != 1:
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} rebinds or multi-assigns CUDA_SRC at line {stmt.lineno}",
                    )
                if not (
                    isinstance(stmt.value, ast.Constant)
                    and type(stmt.value.value) is str
                    and bool(stmt.value.value.strip())
                ):
                    _fail(
                        "CUDA_SRC_NOT_LITERAL",
                        f"{path} assigns non-literal or empty value to CUDA_SRC at line {stmt.lineno}",
                    )
                primary_target = cuda_targets[0]
                cuda_src = stmt.value.value

    if primary_target is None or cuda_src is None:
        _fail("CUDA_SRC_MISSING", f"{path} has no top-level string literal CUDA_SRC")

    parent_map: dict[ast.AST, ast.AST] = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    ctypes_unshadowed = _ctypes_is_unshadowed(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id == "CUDA_SRC":
                if (
                    isinstance(node.ctx, (ast.Store, ast.Del))
                    and node is not primary_target
                ):
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} mutates or rebinds CUDA_SRC at line {getattr(node, 'lineno', '?')}",
                    )
            elif node.id in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} references or shadows forbidden dynamic symbol {node.id} "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
            elif node.id in _NS_FUNCS and isinstance(node.ctx, ast.Load):
                parent = parent_map.get(node)
                if not (isinstance(parent, ast.Call) and parent.func is node):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} references namespace builtin {node.id} without direct call "
                        f"at line {getattr(node, 'lineno', '?')}",
                    )
            elif node.id == "getattr" and isinstance(node.ctx, ast.Load):
                parent = parent_map.get(node)
                if not (isinstance(parent, ast.Call) and parent.func is node):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} aliases getattr without direct call "
                        f"at line {getattr(node, 'lineno', '?')}",
                    )
        elif isinstance(node, ast.Attribute):
            if node.attr == "CUDA_SRC" and isinstance(node.ctx, (ast.Store, ast.Del)):
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} mutates attribute CUDA_SRC at line {getattr(node, 'lineno', '?')}",
                )
            if node.attr == "__doc__" and isinstance(node.ctx, (ast.Store, ast.Del)):
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} mutates __doc__ attribute at line {getattr(node, 'lineno', '?')}",
                )
            if node.attr in _FORBIDDEN_ATTRS:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} accesses forbidden attribute .{node.attr} "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            if "CUDA_SRC" in node.names:
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} declares global/nonlocal CUDA_SRC at line {node.lineno}",
                )
            for name in node.names:
                if name in _FORBIDDEN_DYNAMIC_NAMES:
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} declares global/nonlocal {name} at line {node.lineno}",
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} shadows CUDA_SRC with definition at line {node.lineno}",
                )
            if node.name in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} shadows forbidden symbol {node.name} with definition at line {node.lineno}",
                )
        elif _PEP695_TYPE_PARAM_NODES and isinstance(node, _PEP695_TYPE_PARAM_NODES):
            tname = getattr(node, "name", None)
            if tname == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} binds CUDA_SRC as PEP 695 type parameter "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
            if tname in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} shadows forbidden symbol {tname} as PEP 695 type parameter "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif (
            _PEP695_TYPE_ALIAS_NODE is not None
            and isinstance(node, _PEP695_TYPE_ALIAS_NODE)
            and isinstance((ta_name := getattr(node, "name", None)), ast.Name)
        ):
            if ta_name.id == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} binds CUDA_SRC as PEP 695 TypeAlias "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
            if ta_name.id in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} shadows forbidden symbol {ta_name.id} as PEP 695 TypeAlias "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif isinstance(node, ast.arg):
            if node.arg == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} shadows CUDA_SRC as parameter at line {getattr(node, 'lineno', '?')}",
                )
            if node.arg in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} shadows forbidden symbol {node.arg} as parameter "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif isinstance(node, ast.ExceptHandler):
            if node.name == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} binds CUDA_SRC in except handler at line {node.lineno}",
                )
            if node.name in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} binds forbidden symbol {node.name} in except handler at line {node.lineno}",
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root_mod = parts[0]
                if (
                    alias.name == "*"
                    or alias.asname == "CUDA_SRC"
                    or (alias.asname is None and root_mod == "CUDA_SRC")
                ):
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} imports CUDA_SRC alias at line {node.lineno}",
                    )
                if any(part in _FORBIDDEN_MODULES for part in parts) or (
                    alias.asname in _FORBIDDEN_DYNAMIC_NAMES
                ):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} imports or aliases forbidden module {alias.name!r} "
                        f"(as {alias.asname!r}) at line {node.lineno}",
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_parts = (node.module or "").split(".")
            if any(part in _FORBIDDEN_MODULES for part in mod_parts):
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} imports from forbidden module {node.module!r} at line {node.lineno}",
                )
            for alias in node.names:
                if alias.name == "*":
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} uses wildcard import '*' at line {node.lineno}",
                    )
                if alias.asname == "CUDA_SRC" or (
                    alias.asname is None and alias.name.split(".", 1)[0] == "CUDA_SRC"
                ):
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} imports CUDA_SRC alias at line {node.lineno}",
                    )
                if (
                    alias.name in _FORBIDDEN_IMPORT_NAMES
                    or alias.asname in _FORBIDDEN_DYNAMIC_NAMES
                ):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} imports or aliases forbidden symbol {alias.name!r} "
                        f"(as {alias.asname!r}) at line {node.lineno}",
                    )
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} binds CUDA_SRC in match pattern at line {getattr(node, 'lineno', '?')}",
                )
            if node.name in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} binds forbidden symbol {node.name} in match pattern "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif isinstance(node, ast.MatchMapping):
            if node.rest == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} binds CUDA_SRC in match mapping at line {getattr(node, 'lineno', '?')}",
                )
            if node.rest in _FORBIDDEN_DYNAMIC_NAMES:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} binds forbidden symbol {node.rest} in match mapping "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif isinstance(node, ast.MatchClass):
            if isinstance(node.cls, ast.Name) and node.cls.id == "CUDA_SRC":
                _fail(
                    "CUDA_SRC_REBOUND",
                    f"{path} matches CUDA_SRC as MatchClass at line {getattr(node, 'lineno', '?')}",
                )
            for kwd_attr in node.kwd_attrs:
                if kwd_attr == "CUDA_SRC" or "CUDA_SRC" in kwd_attr:
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} matches CUDA_SRC attribute in MatchClass "
                        f"at line {getattr(node, 'lineno', '?')}",
                    )
                if (
                    kwd_attr in _FORBIDDEN_ATTRS
                    or kwd_attr in _FORBIDDEN_GETATTR_TARGETS
                ):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} accesses forbidden attribute {kwd_attr!r} via MatchClass "
                        f"at line {getattr(node, 'lineno', '?')}",
                    )
        elif isinstance(node, ast.Constant) and type(node.value) is str:
            if "CUDA_SRC" in node.value:
                _fail(
                    "CUDA_SRC_DYNAMIC_REF",
                    f"{path} contains string/docstring reference to CUDA_SRC "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
            if node.value == "__main__" and not _is_main_guard_literal(
                node, parent_map
            ):
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} references '__main__' outside __name__ guard "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in _NS_FUNCS
        ):
            _fail(
                "CUDA_SRC_DYNAMIC_MUTATION",
                f"{path} mutates namespace dict at line {node.lineno}",
            )
        elif isinstance(node, ast.Call):
            fn = node.func
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr in _NS_MUTATION_METHODS
                and isinstance(fn.value, ast.Call)
                and isinstance(fn.value.func, ast.Name)
                and fn.value.func.id in _NS_FUNCS
            ):
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} mutates namespace via {fn.value.func.id}().{fn.attr}() at line {node.lineno}",
                )
            if isinstance(fn, ast.Name) and fn.id in _NS_FUNCS:
                parent = parent_map.get(node)
                is_readonly_method_call = (
                    isinstance(parent, ast.Attribute)
                    and parent.value is node
                    and parent.attr in _NS_READONLY_METHODS
                    and isinstance((grandparent := parent_map.get(parent)), ast.Call)
                    and grandparent.func is parent
                )
                is_readonly_subscript = (
                    isinstance(parent, ast.Subscript)
                    and parent.value is node
                    and isinstance(parent.ctx, ast.Load)
                )
                is_readonly_membership = (
                    isinstance(parent, ast.Compare)
                    and len(parent.ops) == 1
                    and isinstance(parent.ops[0], (ast.In, ast.NotIn))
                    and parent.comparators == [node]
                )
                if not (
                    is_readonly_method_call
                    or is_readonly_subscript
                    or is_readonly_membership
                ):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} aliases, passes, or mutates {fn.id}() namespace dict "
                        f"at line {node.lineno}",
                    )
            if isinstance(fn, ast.Name) and fn.id == "getattr":
                if node.keywords or len(node.args) < 2:
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} uses malformed getattr() call at line {node.lineno}",
                    )
                recv, attr_arg = node.args[0], node.args[1]
                if (
                    isinstance(recv, ast.Call)
                    and isinstance(recv.func, ast.Name)
                    and recv.func.id in _NS_FUNCS
                ) or (
                    isinstance(recv, ast.Name)
                    and recv.id in _FORBIDDEN_GETATTR_RECEIVERS
                ):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} calls getattr() on forbidden/namespace receiver "
                        f"at line {node.lineno}",
                    )
                if isinstance(attr_arg, ast.Constant) and type(attr_arg.value) is str:
                    if (
                        attr_arg.value in _FORBIDDEN_GETATTR_TARGETS
                        or "CUDA_SRC" in attr_arg.value
                    ):
                        _fail(
                            "CUDA_SRC_DYNAMIC_MUTATION",
                            f"{path} calls getattr() for forbidden attribute "
                            f"{attr_arg.value!r} at line {node.lineno}",
                        )
                elif not _is_safe_cdll_symbol_getattr(
                    node, parent_map, ctypes_unshadowed=ctypes_unshadowed
                ):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} uses non-constant getattr() at line {node.lineno}",
                    )

    return cuda_src


def load_script_digests(
    path: str | os.PathLike[str],
) -> tuple[str, str, tuple[int, int]]:
    """Read an E39 benchmark script safely and return (file_sha256, cuda_src_sha256, id)."""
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
    cuda_src = _extract_immutable_cuda_src(tree, path)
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
    fields: frozenset[str],
    where: str,
    optional: frozenset[str] = frozenset(),
) -> Row:
    if not isinstance(value, dict):
        _fail("SCHEMA", f"{where} must be an object")
    missing = fields - value.keys()
    unknown = value.keys() - fields - optional
    if missing or unknown:
        _fail(
            "SCHEMA",
            f"{where} missing={sorted(missing)} unknown={sorted(map(repr, unknown))}",
        )
    return value


def _num(value: Any, where: str, bounds: Bounds) -> float:
    if type(value) not in (int, float):
        _fail("SCHEMA", f"{where} must be a number (bool rejected)")
    val = float(value)
    if not math.isfinite(val):
        _fail("NON_FINITE", f"{where}={value!r} is non-finite")
    if not bounds[0] <= val <= bounds[1]:
        _fail("OUT_OF_RANGE", f"{where}={val!r} outside [{bounds[0]}, {bounds[1]}]")
    return val


def _int(value: Any, where: str, low: int, high: int) -> int:
    if type(value) is not int:
        _fail("SCHEMA", f"{where} must be an integer (bool rejected)")
    if not low <= value <= high:
        _fail("OUT_OF_RANGE", f"{where}={value} outside [{low}, {high}]")
    return value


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


def _exact_int_list(value: Any, expected: Sequence[int], where: str, code: str) -> None:
    if (
        not isinstance(value, list)
        or len(value) != len(expected)
        or any(type(x) is not int for x in value)
        or value != list(expected)
    ):
        _fail(code, f"{where}={value!r}, expected {list(expected)!r}")


def _exact_str_list(value: Any, expected: Sequence[str], where: str, code: str) -> None:
    if (
        not isinstance(value, list)
        or len(value) != len(expected)
        or any(type(x) is not str for x in value)
        or value != list(expected)
    ):
        _fail(code, f"{where}={value!r}, expected {list(expected)!r}")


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
def kv_bytes_1l(seq_len: int, arm: str) -> int:
    """Exact single-layer KV-cache byte footprint matching E39 protocol."""
    if arm == "fp16_gqa_shared":
        return 2 * H_KV * seq_len * HEAD_DIM * 2
    if arm == "e38_int8_kv":
        return 2 * H_KV * seq_len * (HEAD_DIM + 2)
    if arm == "e39_k8v4_hybrid":
        return H_KV * seq_len * ((HEAD_DIM + 2) + (HEAD_DIM // 2 + 4))
    if arm == "e39_k4v4_int4":
        return 2 * H_KV * seq_len * (HEAD_DIM // 2 + 4)
    _fail("SCHEMA", f"unknown arm {arm!r}")


def logical_bytes(suite: str, arm: str) -> int:
    """Minimum logical bytes moved per iteration (matching the E39 protocol formula)."""
    if suite not in SUITE_SEQ_LEN:
        _fail("SCHEMA", f"unknown suite {suite!r}")
    if arm not in SUITE_ARMS[suite]:
        _fail("SCHEMA", f"unknown arm {arm!r} for suite {suite!r}")
    kv = kv_bytes_1l(SUITE_SEQ_LEN[suite], arm)
    if suite.startswith("attn_"):
        return kv
    n_weights = (
        N_QKV * D_MODEL + D_MODEL * D_MODEL + (2 * D_FF) * D_MODEL + D_MODEL * D_FF
    )
    gamma_bytes = 2 * D_MODEL * 2
    if arm == "fp16_gqa_shared":
        return kv + n_weights * 2 + gamma_bytes
    return kv + n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + gamma_bytes


def _expected_memory_footprint(
    seq_len: int, arm: str, *, reported_vram_mib: int = T4_REPORTED_VRAM_MIB
) -> Row:
    n_weights = (
        N_QKV * D_MODEL + D_MODEL * D_MODEL + (2 * D_FF) * D_MODEL + D_MODEL * D_FF
    )
    gamma_bytes = 2 * D_MODEL * 2
    w_fp16 = n_weights * 2 + gamma_bytes
    w_w4 = n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + gamma_bytes
    w_b = w_fp16 if arm == "fp16_gqa_shared" else w_w4
    kv_b = kv_bytes_1l(seq_len, arm)
    tot_1l = w_b + kv_b
    tot_32l_gib = (tot_1l * N_LAYERS) / (1 << 30)
    reported_vram_gib = reported_vram_mib / 1024.0
    return {
        "weights_1L_mib": w_b / (1 << 20),
        "kv_cache_1L_mib": kv_b / (1 << 20),
        "total_1L_mib": tot_1l / (1 << 20),
        "kv_32L_gib": (kv_b * N_LAYERS) / (1 << 30),
        "weights_32L_gib": (w_b * N_LAYERS) / (1 << 30),
        "projected_32L_total_gib": tot_32l_gib,
        "pct_of_reported_t4_vram": 100.0 * tot_32l_gib / reported_vram_gib,
        "kv_compression_vs_fp16": kv_bytes_1l(seq_len, "fp16_gqa_shared") / kv_b,
        "kv_compression_vs_e38_int8": kv_bytes_1l(seq_len, "e38_int8_kv") / kv_b,
        "fits_16gb_t4_32L_est": tot_32l_gib < T4_FITS_LIMIT_GIB,
    }


def _gate_name(suite: str, arm: str) -> str:
    kind = "attn" if suite.startswith("attn_") else "layer"
    return f"{kind}/{arm}"


def _evaluate_gate(
    metrics: Mapping[str, Any],
    limits: Mapping[str, float],
    label: str,
) -> list[str]:
    """Fail-closed gate evaluator: any missing, None, bool, non-finite, or out-of-limit metric fails."""
    failures: list[str] = []
    for key, limit in limits.items():
        val = metrics.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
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
    fields = {"cosine", "max_abs_err", "rel_l2_err"}
    if expect_finite_flag:
        fields.add("finite")
    if expect_without_residual:
        fields.add("cosine_without_residual")
    obj = _obj(raw, frozenset(fields), where)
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


def _expected_stage_block_schedule(seed: int, seq_len: int) -> list[str]:
    """Deterministically reconstruct the exact 80-block forward+reverse order for ``(seed, seq_len)``."""
    tag = {32768: "32k", 65536: "64k", 131072: "128k"}[seq_len]
    stage_suites = [f"attn_{tag}", f"layer_{tag}"]
    rng = random.Random(f"e39-{seed}-{seq_len}")
    groups = [(suite, m) for suite in stage_suites for m in M_SWEEP]
    rng.shuffle(groups)
    schedule: list[tuple[str, int, str]] = []
    for suite, m in groups:
        order = list(SUITE_ARMS[suite])
        rng.shuffle(order)
        schedule.extend((suite, m, arm) for arm in order)
    schedule.extend(schedule[::-1])
    return [f"{suite} M={m} {arm}" for suite, m, arm in schedule]


@functools.lru_cache(maxsize=2048)
def _bootstrap_geomean_ci_cached(
    ratios: tuple[float, ...],
    seed_key: str,
    n_boot: int,
) -> tuple[float, float, float]:
    """Pure deterministic paired bootstrap on geometric mean (immutable cached result)."""
    rng = random.Random(f"e39-boot-{seed_key}")
    n = len(ratios)
    logs = tuple(math.log(r) for r in ratios)
    getbits = rng.getrandbits
    if n == 6:
        sums: list[float] = []
        append = sums.append
        for _ in range(n_boot):
            while (a := getbits(3)) >= 6:
                pass
            while (b := getbits(3)) >= 6:
                pass
            while (c := getbits(3)) >= 6:
                pass
            while (d := getbits(3)) >= 6:
                pass
            while (e := getbits(3)) >= 6:
                pass
            while (f := getbits(3)) >= 6:
                pass
            append(logs[a] + logs[b] + logs[c] + logs[d] + logs[e] + logs[f])
    elif n == 3:
        sums = []
        append = sums.append
        for _ in range(n_boot):
            while (a := getbits(2)) >= 3:
                pass
            while (b := getbits(2)) >= 3:
                pass
            while (c := getbits(2)) >= 3:
                pass
            append(logs[a] + logs[b] + logs[c])
    else:
        randrange = rng.randrange
        sums = [sum(logs[randrange(n)] for _ in range(n)) for _ in range(n_boot)]
    sums.sort()
    inv_n = 1.0 / n
    lcb95 = math.exp(sums[int(0.05 * n_boot)] * inv_n)
    lo95 = math.exp(sums[int(0.025 * n_boot)] * inv_n)
    hi95 = math.exp(sums[min(n_boot - 1, int(0.975 * n_boot))] * inv_n)
    return lcb95, lo95, hi95


def bootstrap_geomean_ci(
    ratios: Sequence[float],
    seed_key: str,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> tuple[float, list[float]]:
    """Deterministic paired bootstrap on geometric mean matching E39 script verbatim."""
    if len(ratios) < 1:
        _fail("SCHEMA", f"empty ratio list for bootstrap {seed_key}")
    lcb95, lo95, hi95 = _bootstrap_geomean_ci_cached(tuple(ratios), seed_key, n_boot)
    return lcb95, [lo95, hi95]


def _exact_3seed_27_bootstrap_lcb95(ratios: Sequence[float]) -> float:
    """Exact 27-resample one-sided 95% lower bound over 3 independent seeds."""
    logs = tuple(math.log(r) for r in ratios)
    n = len(logs)
    boots = sorted(
        math.exp(sum(combo) / n) for combo in itertools.product(logs, repeat=n)
    )
    return boots[int(0.05 * len(boots))]


def _classify_pair(
    lcb95: float,
    ci95_hi: float,
    geomean: float,
    min_ratio: float,
    max_ratio: float,
    margin: float,
) -> str:
    if lcb95 > 1.0 and geomean >= 1.0 + margin and min_ratio > 1.0:
        return "WIN"
    if ci95_hi < 1.0 and geomean <= 1.0 / (1.0 + margin) and max_ratio < 1.0:
        return "LOSS"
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

    _obj(doc, _TOP_FIELDS, "receipt")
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
    if (
        not isinstance(doc["verdict_reasons"], list)
        or not doc["verdict_reasons"]
        or not all(type(item) is str and bool(item) for item in doc["verdict_reasons"])
    ):
        _fail("SCHEMA", "verdict_reasons must be a non-empty list of non-empty strings")
    _exact_str_list(
        doc["headline_metrics"], HEADLINE_METRICS, "headline_metrics", "SCHEMA"
    )
    if doc["secondary_metric"] != SECONDARY_METRIC:
        _fail("SCHEMA", f"secondary_metric must be {SECONDARY_METRIC!r}")
    if not isinstance(doc["notes"], list) or not all(
        type(item) is str and bool(item) for item in doc["notes"]
    ):
        _fail("SCHEMA", "notes must be a list of non-empty strings")
    _num(doc["peak_vram_allocated_gib"], "peak_vram_allocated_gib", _VRAM_GIB_BOUNDS)

    _exact_str_list(
        doc["rademacher_mask_u32"],
        EXPECTED_RADEMACHER_MASK_U32,
        "rademacher_mask_u32",
        "RADEMACHER_MASK_MISMATCH",
    )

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
        elif key == "seq_lens":
            sl_obj = _obj(
                model_cfg["seq_lens"], frozenset(SUITES), "model_config.seq_lens"
            )
            for s in SUITES:
                got_sl = _int(sl_obj[s], f"model_config.seq_lens.{s}", 1, 1 << 24)
                if got_sl != SUITE_SEQ_LEN[s]:
                    _fail(
                        "SCHEMA",
                        f"model_config.seq_lens.{s}={got_sl}, expected {SUITE_SEQ_LEN[s]}",
                    )
        elif key == "rms_eps":
            got_eps = _num(model_cfg["rms_eps"], "model_config.rms_eps", (1e-12, 1.0))
            if got_eps != RMS_EPS:
                _fail("SCHEMA", f"model_config.rms_eps={got_eps}, expected {RMS_EPS}")
        elif type(model_cfg[key]) is not type(expected) or model_cfg[key] != expected:
            _fail(
                "SCHEMA",
                f"model_config.{key}={model_cfg[key]!r}, expected {expected!r}",
            )

    proto = _obj(doc["protocol"], _PROTOCOL_FIELDS, "protocol")
    _exact_int_list(proto["seeds"], SEEDS, "protocol.seeds", "SEED_MISMATCH")
    suites_obj = _obj(proto["suites"], frozenset(SUITES), "protocol.suites")
    for s in SUITES:
        _exact_str_list(suites_obj[s], SUITE_ARMS[s], f"protocol.suites.{s}", "SCHEMA")
    if (
        _int(proto["blocks_per_seed"], "protocol.blocks_per_seed", 1, 10000)
        != EXPECTED_BLOCKS_PER_SEED
    ):
        _fail("SCHEMA", f"protocol.blocks_per_seed must be {EXPECTED_BLOCKS_PER_SEED}")
    if (
        _int(proto["total_blocks"], "protocol.total_blocks", 1, 100000)
        != EXPECTED_TOTAL_BLOCKS
    ):
        _fail("SCHEMA", f"protocol.total_blocks must be {EXPECTED_TOTAL_BLOCKS}")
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
    _num(proto["block_window_s"], "protocol.block_window_s", (0.01, 3600.0))
    _num(proto["warmup_s_per_block"], "protocol.warmup_s_per_block", (0.0, 3600.0))
    if (
        _int(proto["bootstrap_samples"], "protocol.bootstrap_samples", 100, 1000000)
        != BOOTSTRAP_SAMPLES
    ):
        _fail("SCHEMA", f"protocol.bootstrap_samples must be {BOOTSTRAP_SAMPLES}")
    if (
        _num(proto["reference_clock_mhz"], "protocol.reference_clock_mhz", _POS_MHZ)
        != REF_CLOCK_MHZ
    ):
        _fail("SCHEMA", f"protocol.reference_clock_mhz must be {REF_CLOCK_MHZ}")
    arms_obj = _obj(proto["arms"], frozenset(ALL_ARMS), "protocol.arms")
    for arm in ALL_ARMS:
        _str(arms_obj[arm], f"protocol.arms.{arm}")
    _str(proto["ordering"], "protocol.ordering")

    gate_top_fields = frozenset(
        (
            *GATES.keys(),
            "kernel_dequant_equivalence",
            "accuracy_tiers",
            "max_wall_vs_event_gap_pct",
            "zero_register_spills",
        )
    )
    gates_obj = _obj(doc["gates"], gate_top_fields, "gates")
    for gname, expected_limits in GATES.items():
        gentry = _obj(gates_obj[gname], frozenset(expected_limits), f"gates.{gname}")
        for metric, want_limit in expected_limits.items():
            got_limit = _num(gentry[metric], f"gates.{gname}.{metric}", (0.0, 10.0))
            if got_limit != want_limit:
                _fail(
                    "GATE_TAMPERED",
                    f"gates.{gname}.{metric}={got_limit}, expected pre-registered {want_limit}",
                )
    kdeq_obj = _obj(
        gates_obj["kernel_dequant_equivalence"],
        frozenset(KERNEL_DEQ_EQUIV_GATE),
        "gates.kernel_dequant_equivalence",
    )
    for metric, want_limit in KERNEL_DEQ_EQUIV_GATE.items():
        got_limit = _num(
            kdeq_obj[metric], f"gates.kernel_dequant_equivalence.{metric}", (0.0, 10.0)
        )
        if got_limit != want_limit:
            _fail(
                "GATE_TAMPERED",
                f"gates.kernel_dequant_equivalence.{metric}={got_limit}, expected {want_limit}",
            )
    tiers_obj = _obj(
        gates_obj["accuracy_tiers"],
        frozenset(ACCURACY_TIERS),
        "gates.accuracy_tiers",
    )
    for tname, tlimits in ACCURACY_TIERS.items():
        tentry = _obj(
            tiers_obj[tname], frozenset(tlimits), f"gates.accuracy_tiers.{tname}"
        )
        for metric, want_limit in tlimits.items():
            got_limit = _num(
                tentry[metric], f"gates.accuracy_tiers.{tname}.{metric}", (0.0, 10.0)
            )
            if got_limit != want_limit:
                _fail(
                    "GATE_TAMPERED",
                    f"gates.accuracy_tiers.{tname}.{metric}={got_limit}, expected {want_limit}",
                )
    got_gap_limit = _num(
        gates_obj["max_wall_vs_event_gap_pct"],
        "gates.max_wall_vs_event_gap_pct",
        (0.0, 100.0),
    )
    if got_gap_limit != MAX_WALL_VS_EVENT_GAP_PCT:
        _fail(
            "GATE_TAMPERED",
            f"gates.max_wall_vs_event_gap_pct={got_gap_limit}, expected {MAX_WALL_VS_EVENT_GAP_PCT}",
        )
    if (
        _bool(gates_obj["zero_register_spills"], "gates.zero_register_spills")
        is not True
    ):
        _fail("GATE_TAMPERED", "gates.zero_register_spills must be true")

    return doc


def _verify_memory_footprint(doc: Row, *, reported_vram_mib: int) -> Row:
    ctx_keys = frozenset(f"context_{tag}" for tag in SEQ_TAGS)
    mf_root = _obj(doc["memory_footprint"], ctx_keys, "memory_footprint")
    summary: Row = {}
    for tag in SEQ_TAGS:
        ckey = f"context_{tag}"
        seq_len = SEQ_TAG_TO_LEN[tag]
        mf_ctx = _obj(mf_root[ckey], frozenset(ALL_ARMS), f"memory_footprint.{ckey}")
        ctx_out: Row = {}
        for arm in ALL_ARMS:
            where = f"memory_footprint.{ckey}.{arm}"
            entry = _obj(mf_ctx[arm], _FOOTPRINT_FIELDS, where)
            want = _expected_memory_footprint(
                seq_len, arm, reported_vram_mib=reported_vram_mib
            )
            for num_field in (
                "weights_1L_mib",
                "kv_cache_1L_mib",
                "total_1L_mib",
                "kv_32L_gib",
                "weights_32L_gib",
                "projected_32L_total_gib",
                "kv_compression_vs_fp16",
                "kv_compression_vs_e38_int8",
            ):
                rep_val = _num(entry[num_field], f"{where}.{num_field}", _POS_RATIO)
                _check_close(
                    rep_val,
                    float(want[num_field]),
                    f"{where}.{num_field}",
                    rel_tol=1e-4,
                )
            rep_fits = _bool(
                entry["fits_16gb_t4_32L_est"], f"{where}.fits_16gb_t4_32L_est"
            )
            if rep_fits != bool(want["fits_16gb_t4_32L_est"]):
                _fail(
                    "DERIVED_MISMATCH",
                    f"{where}.fits_16gb_t4_32L_est={rep_fits} != {want['fits_16gb_t4_32L_est']}",
                )
            ctx_out[arm] = {
                "weights_1L_mib": round(float(want["weights_1L_mib"]), 4),
                "kv_cache_1L_mib": round(float(want["kv_cache_1L_mib"]), 4),
                "total_1L_mib": round(float(want["total_1L_mib"]), 4),
                "kv_32L_gib": round(float(want["kv_32L_gib"]), 4),
                "weights_32L_gib": round(float(want["weights_32L_gib"]), 4),
                "projected_32L_total_gib": round(
                    float(want["projected_32L_total_gib"]), 4
                ),
                "pct_of_reported_t4_vram": round(
                    float(want["pct_of_reported_t4_vram"]), 4
                ),
                "kv_compression_vs_fp16": round(
                    float(want["kv_compression_vs_fp16"]), 4
                ),
                "kv_compression_vs_e38_int8": round(
                    float(want["kv_compression_vs_e38_int8"]), 4
                ),
                "fits_16gb_t4_32L_est": bool(want["fits_16gb_t4_32L_est"]),
            }
        summary[ckey] = ctx_out
    return summary


def _verify_hardware_and_build(
    doc: Row,
    holds: set[str],
    flags: set[str],
    derived_failures: list[str],
) -> tuple[Row, Row]:
    hw = _obj(doc["hardware"], _HARDWARE_FIELDS, "hardware")
    gpu_name = _str(hw["gpu_name"], "hardware.gpu_name")
    for field in (
        "driver_version",
        "gpu_uuid_sha8",
        "cuda_version_torch",
        "torch_version",
        "nvcc_version",
        "python_version",
        "sdpa_backend",
    ):
        _str(hw[field], f"hardware.{field}")
    memory_total_mib = _int(
        hw["memory_total_mib"], "hardware.memory_total_mib", 1, 1 << 24
    )
    power_limit_w = _num(hw["power_limit_w"], "hardware.power_limit_w", _POS_W)
    _num(hw["temp_c_at_start"], "hardware.temp_c_at_start", _TEMP_BOUNDS)
    cc = hw["compute_capability"]
    if (
        not isinstance(cc, list)
        or len(cc) != 2
        or any(type(part) is not int for part in cc)
    ):
        _fail("SCHEMA", "hardware.compute_capability must be [major, minor]")
    if gpu_name != GPU_NAME or tuple(cc) != COMPUTE_CAPABILITY:
        holds.add("NOT_SM75_TESLA_T4")
    if abs(power_limit_w - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.add("POWER_LIMIT_NOT_70W_T4")

    nvcc = _obj(
        doc["nvcc_build"],
        frozenset(
            {
                "flags",
                "seconds",
                "total_stack_bytes",
                "total_spill_bytes",
                "zero_register_spills",
                "ptxas",
            }
        ),
        "nvcc_build",
    )
    if not isinstance(nvcc["flags"], list) or not all(
        type(f) is str and bool(f) for f in nvcc["flags"]
    ):
        _fail("SCHEMA", "nvcc_build.flags must be a list of strings")
    _num(nvcc["seconds"], "nvcc_build.seconds", (0.0, 86400.0))
    rep_total_stack = _int(
        nvcc["total_stack_bytes"], "nvcc_build.total_stack_bytes", 0, 1 << 30
    )
    rep_total_spills = _int(
        nvcc["total_spill_bytes"], "nvcc_build.total_spill_bytes", 0, 1 << 30
    )
    rep_zero_spills = _bool(
        nvcc["zero_register_spills"], "nvcc_build.zero_register_spills"
    )
    ptxas = _obj(nvcc["ptxas"], EXPECTED_PTXAS_SYMBOLS, "nvcc_build.ptxas")

    e36_ptxas_count = 0
    e37_ptxas_count = 0
    e38_ptxas_count = 0
    e39_ptxas_count = 0
    ptxas_zero_spill_count = 0
    calc_total_spills = 0
    calc_total_stack = 0
    for sym, raw_entry in ptxas.items():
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
        calc_total_spills += store_b + load_b
        calc_total_stack += stack_b
        if stack_b == 0 and store_b == 0 and load_b == 0:
            ptxas_zero_spill_count += 1
        if "e36" in sym and "gqa_int8_mma_stage1_kernel" in sym:
            e36_ptxas_count += 1
            if smem_b != EXPECTED_E38_ATTN_SMEM_BYTES:
                holds.add("E38_ATTN_KERNEL_SMEM_MISMATCH")
        if (
            "e39" in sym
            and "gqa_kv_mma_stage1_kernel" in sym
            and smem_b != EXPECTED_E39_ATTN_SMEM_BYTES
        ):
            holds.add("E39_ATTN_KERNEL_SMEM_MISMATCH")
        if "e37" in sym:
            e37_ptxas_count += 1
        if "e38" in sym:
            e38_ptxas_count += 1
        if "e39" in sym:
            e39_ptxas_count += 1

    if e36_ptxas_count == 0:
        _fail(
            "SCHEMA", "nvcc_build.ptxas missing E36/E38 INT8 stage-1 attention symbols"
        )
    if e37_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E37 kernel symbols")
    if e38_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E38 kernel symbols")
    if e39_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E39 kernel symbols")
    if rep_total_stack != calc_total_stack:
        _fail(
            "DERIVED_MISMATCH",
            f"nvcc_build.total_stack_bytes={rep_total_stack} != sum(ptxas stack)={calc_total_stack}",
        )
    if rep_total_spills != calc_total_spills:
        _fail(
            "DERIVED_MISMATCH",
            f"nvcc_build.total_spill_bytes={rep_total_spills} != sum(ptxas spills)={calc_total_spills}",
        )
    calc_zero_spills = calc_total_stack == 0 and calc_total_spills == 0
    if rep_zero_spills != calc_zero_spills:
        _fail(
            "DERIVED_MISMATCH",
            f"nvcc_build.zero_register_spills={rep_zero_spills} contradicts "
            f"spills={calc_total_spills}, stack={calc_total_stack}",
        )
    if calc_total_spills != 0:
        holds.add("KERNEL_REGISTER_SPILL_DETECTED")
    if calc_total_stack != 0:
        holds.add("KERNEL_STACK_FRAME_NONZERO")
    if calc_total_spills + calc_total_stack != 0:
        derived_failures.append(
            f"register spills detected: {calc_total_spills + calc_total_stack} bytes"
        )

    kf = _obj(
        doc["kernel_facts"],
        frozenset(
            {
                "num_sm",
                "all_kernels_local_bytes_zero",
                "e38_int8_attn_kernels",
                "e39_k8v4_attn_kernels",
                "e39_k4v4_attn_kernels",
                "layer_kernels",
                "plan",
            }
        ),
        "kernel_facts",
    )
    num_sm = _int(kf["num_sm"], "kernel_facts.num_sm", 1, 1024)
    rep_all_local_zero = _bool(
        kf["all_kernels_local_bytes_zero"], "kernel_facts.all_kernels_local_bytes_zero"
    )

    e38_k_obj = _obj(
        kf["e38_int8_attn_kernels"],
        EXPECTED_E38_INT8_ATTN_KERNELS,
        "kernel_facts.e38_int8_attn_kernels",
    )
    k8v4_k_obj = _obj(
        kf["e39_k8v4_attn_kernels"],
        EXPECTED_E39_K8V4_ATTN_KERNELS,
        "kernel_facts.e39_k8v4_attn_kernels",
    )
    k4v4_k_obj = _obj(
        kf["e39_k4v4_attn_kernels"],
        EXPECTED_E39_K4V4_ATTN_KERNELS,
        "kernel_facts.e39_k4v4_attn_kernels",
    )
    lay_k_obj = _obj(
        kf["layer_kernels"],
        EXPECTED_LAYER_KERNELS,
        "kernel_facts.layer_kernels",
    )

    parsed_tables: dict[str, dict[str, Row]] = {
        "e38_int8_kv": {},
        "e39_k8v4_hybrid": {},
        "e39_k4v4_int4": {},
        "layer_kernels": {},
    }
    group_zero_local: dict[str, int] = {k: 0 for k in parsed_tables}
    runtime_zero_local_count = 0

    for section, raw_map, dst_key, want_smem in (
        (
            "e38_int8_attn_kernels",
            e38_k_obj,
            "e38_int8_kv",
            EXPECTED_E38_ATTN_SMEM_BYTES,
        ),
        (
            "e39_k8v4_attn_kernels",
            k8v4_k_obj,
            "e39_k8v4_hybrid",
            EXPECTED_E39_ATTN_SMEM_BYTES,
        ),
        (
            "e39_k4v4_attn_kernels",
            k4v4_k_obj,
            "e39_k4v4_int4",
            EXPECTED_E39_ATTN_SMEM_BYTES,
        ),
        ("layer_kernels", lay_k_obj, "layer_kernels", None),
    ):
        dst = parsed_tables[dst_key]
        for kname, kraw in raw_map.items():
            where = f"kernel_facts.{section}.{kname}"
            kentry = _obj(
                kraw,
                frozenset(
                    {"registers", "shared_bytes", "local_bytes", "max_blocks_per_sm"}
                ),
                where,
            )
            regs = _int(kentry["registers"], f"{where}.registers", 1, 255)
            shared_b = _int(kentry["shared_bytes"], f"{where}.shared_bytes", 0, 1 << 20)
            local_b = _int(kentry["local_bytes"], f"{where}.local_bytes", 0, 1 << 20)
            max_blk = _int(
                kentry["max_blocks_per_sm"], f"{where}.max_blocks_per_sm", 1, 64
            )
            if local_b == 0:
                runtime_zero_local_count += 1
                group_zero_local[dst_key] += 1
            if want_smem is not None and shared_b != want_smem:
                hold_code = (
                    "E38_ATTN_KERNEL_SMEM_MISMATCH"
                    if dst_key == "e38_int8_kv"
                    else "E39_ATTN_KERNEL_SMEM_MISMATCH"
                )
                holds.add(hold_code)
            dst[kname] = {
                "registers": regs,
                "shared_bytes": shared_b,
                "local_bytes": local_b,
                "max_blocks_per_sm": max_blk,
            }

    total_runtime = sum(len(tbl) for tbl in parsed_tables.values())
    calc_all_local_zero = runtime_zero_local_count == total_runtime
    if rep_all_local_zero != calc_all_local_zero:
        _fail(
            "DERIVED_MISMATCH",
            f"kernel_facts.all_kernels_local_bytes_zero={rep_all_local_zero} "
            f"contradicts recomputed {calc_all_local_zero}",
        )
    if not calc_all_local_zero:
        holds.add("KERNEL_LOCAL_BYTES_NONZERO")

    plan_root = _obj(kf["plan"], frozenset(PLAN_ARMS), "kernel_facts.plan")
    plan_summary: dict[str, Row] = {}
    for mname in PLAN_ARMS:
        pm_obj = _obj(
            plan_root[mname],
            frozenset(str(m) for m in M_SWEEP),
            f"kernel_facts.plan.{mname}",
        )
        attn_tbl = parsed_tables[mname]
        mode_plan: dict[str, Row] = {}
        for m in M_SWEEP:
            where = f"kernel_facts.plan.{mname}.{m}"
            pentry = _obj(
                pm_obj[str(m)],
                frozenset(
                    {
                        "attn_kernel",
                        "num_splits",
                        "ctas",
                        "waves",
                        "layer_launches",
                        "spill_free",
                    }
                ),
                where,
            )
            kname = _str(pentry["attn_kernel"], f"{where}.attn_kernel")
            if kname not in attn_tbl:
                _fail("SCHEMA", f"{where} references unknown attn_kernel {kname!r}")
            splits = _int(pentry["num_splits"], f"{where}.num_splits", 1, 1024)
            ctas = _int(pentry["ctas"], f"{where}.ctas", 1, 65536)
            waves = _num(pentry["waves"], f"{where}.waves", _POS_RATIO)
            launches = _int(pentry["layer_launches"], f"{where}.layer_launches", 1, 100)
            spill_free = _bool(pentry["spill_free"], f"{where}.spill_free")
            if ctas != splits * H_KV:
                _fail(
                    "DERIVED_MISMATCH", f"{where}.ctas={ctas}, expected {splits * H_KV}"
                )
            expected_waves = ctas / (num_sm * attn_tbl[kname]["max_blocks_per_sm"])
            _check_close(waves, expected_waves, f"{where}.waves", rel_tol=1e-4)
            want_l = 7 if m <= 2 else 9
            if launches != want_l:
                _fail(
                    "SCHEMA",
                    f"{where}.layer_launches={launches}, expected {want_l}",
                )
            expected_spill_free = attn_tbl[kname]["local_bytes"] == 0
            if spill_free != expected_spill_free:
                _fail(
                    "DERIVED_MISMATCH",
                    f"{where}.spill_free={spill_free} contradicts local_bytes",
                )
            if not spill_free:
                holds.add("KERNEL_LOCAL_BYTES_NONZERO")
            mode_plan[str(m)] = {
                "attn_kernel": kname,
                "num_splits": splits,
                "ctas": ctas,
                "waves": waves,
                "layer_launches": launches,
                "spill_free": spill_free,
            }
        plan_summary[mname] = mode_plan

    burn = _obj(
        doc["burn_in"],
        frozenset(
            {"seconds", "temp_c_start", "temp_c_end", "reached_steady_temperature"}
        ),
        "burn_in",
    )
    _num(burn["seconds"], "burn_in.seconds", (0.0, 86400.0))
    _num(burn["temp_c_start"], "burn_in.temp_c_start", _TEMP_BOUNDS)
    _num(burn["temp_c_end"], "burn_in.temp_c_end", _TEMP_BOUNDS)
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
        holds.add("ENERGY_FALLBACK_USED")
    elif "fallback" in energy_source.casefold():
        _fail(
            "DERIVED_MISMATCH",
            f"energy.source={energy_source!r} contradicts energy.is_fallback=false",
        )

    return (
        {
            "gpu_name": gpu_name,
            "compute_capability": cc,
            "memory_total_mib": memory_total_mib,
            "power_limit_w": power_limit_w,
            "driver_version": hw["driver_version"],
            "torch_version": hw["torch_version"],
            "nvcc_version": hw["nvcc_version"],
            "sdpa_backend": hw["sdpa_backend"],
            "energy_source": energy["source"],
            "energy_is_fallback": energy["is_fallback"],
            "burn_in_steady": burn["reached_steady_temperature"],
            "peak_vram_allocated_gib": doc["peak_vram_allocated_gib"],
        },
        {
            "num_sm": num_sm,
            "ptxas_entries_checked": len(ptxas),
            "ptxas_zero_spill_entries": ptxas_zero_spill_count,
            "e36_ptxas_kernels_checked": e36_ptxas_count,
            "e37_ptxas_kernels_checked": e37_ptxas_count,
            "e38_ptxas_kernels_checked": e38_ptxas_count,
            "e39_ptxas_kernels_checked": e39_ptxas_count,
            "total_spill_bytes": calc_total_spills,
            "total_stack_bytes": calc_total_stack,
            "all_kernels_local_bytes_zero": calc_all_local_zero,
            "runtime_kernels_checked": total_runtime,
            "runtime_zero_local_kernels": runtime_zero_local_count,
            "e38_int8_attn_runtime_kernels": len(parsed_tables["e38_int8_kv"]),
            "e39_k8v4_attn_runtime_kernels": len(parsed_tables["e39_k8v4_hybrid"]),
            "e39_k4v4_attn_runtime_kernels": len(parsed_tables["e39_k4v4_int4"]),
            "layer_runtime_kernels": len(parsed_tables["layer_kernels"]),
            "e39_runtime_zero_local_kernels": (
                group_zero_local["e39_k8v4_hybrid"]
                + group_zero_local["e39_k4v4_int4"]
                + sum(
                    1
                    for k, info in parsed_tables["layer_kernels"].items()
                    if k.startswith("e39_") and info["local_bytes"] == 0
                )
            ),
            "e39_runtime_kernels_total": (
                len(parsed_tables["e39_k8v4_hybrid"])
                + len(parsed_tables["e39_k4v4_int4"])
                + sum(1 for k in parsed_tables["layer_kernels"] if k.startswith("e39_"))
            ),
            "runtime_kernel_tables": parsed_tables,
            "plan": plan_summary,
        },
    )


def _verify_block_order(doc: Row) -> int:
    block_order = _obj(
        doc["block_order"], frozenset(str(seed) for seed in SEEDS), "block_order"
    )
    total_scheduled = 0
    for seed in SEEDS:
        by_tag = _obj(
            block_order[str(seed)],
            frozenset(SEQ_TAGS),
            f"block_order.{seed}",
        )
        for tag in SEQ_TAGS:
            seq = by_tag[tag]
            if not isinstance(seq, list) or not all(type(item) is str for item in seq):
                _fail("SCHEMA", f"block_order.{seed}.{tag} must be a list of strings")
            expected = _expected_stage_block_schedule(seed, SEQ_TAG_TO_LEN[tag])
            if seq != expected:
                _fail(
                    "BLOCK_ORDER_MISMATCH",
                    f"block_order.{seed}.{tag} does not match deterministic forward+reverse schedule",
                )
            half = len(seq) // 2
            if seq[:half] != seq[half:][::-1]:
                _fail(
                    "BLOCK_ORDER_MISMATCH",
                    f"block_order.{seed}.{tag} is not exact reverse-paired",
                )
            total_scheduled += len(seq)
    return total_scheduled


def _verify_accuracy_stress_suite(
    doc: Row,
    holds: set[str],
    derived_failures: list[str],
) -> tuple[Row, dict[str, Row]]:
    suite_obj = _obj(
        doc["accuracy_stress_suite"],
        frozenset({"distributions", "tier_summary"}),
        "accuracy_stress_suite",
    )
    dists_obj = _obj(
        suite_obj["distributions"],
        frozenset(STRESS_DISTS),
        "accuracy_stress_suite.distributions",
    )

    parsed_dists: dict[str, dict[str, Row]] = {}
    stress_rows: list[Row] = []
    equiv_checks = 0
    equiv_min_cos = 1.0
    equiv_max_rel_l2 = 0.0
    equiv_max_abs_err = 0.0
    logit_ratio_by_dist: dict[str, float] = {}

    for dist in STRESS_DISTS:
        dwhere = f"accuracy_stress_suite.distributions.{dist}"
        dentry = _obj(
            dists_obj[dist],
            frozenset({"description", "seq_len", "M", "top8_softmax_mass", "variants"}),
            dwhere,
        )
        _str(dentry["description"], f"{dwhere}.description")
        if _int(dentry["seq_len"], f"{dwhere}.seq_len", 1, 1 << 24) != STRESS_SEQ_LEN:
            _fail("SCHEMA", f"{dwhere}.seq_len must be {STRESS_SEQ_LEN}")
        if _int(dentry["M"], f"{dwhere}.M", 1, 64) != STRESS_M:
            _fail("SCHEMA", f"{dwhere}.M must be {STRESS_M}")
        top8_mass = _num(
            dentry["top8_softmax_mass"], f"{dwhere}.top8_softmax_mass", _FRAC_BOUNDS
        )

        v_obj = _obj(
            dentry["variants"], frozenset(STRESS_VARIANTS), f"{dwhere}.variants"
        )
        parsed_v: dict[str, Row] = {}
        for vname in STRESS_VARIANTS:
            vwhere = f"{dwhere}.variants.{vname}"
            has_eq = vname in E39_CANDIDATES
            vfields = {
                "finite",
                "cosine",
                "max_abs_err",
                "rel_l2_err",
                "max_logit_err_h0",
                "softmax_l1_err_h0",
            }
            if has_eq:
                vfields.add("kernel_vs_dequant_fp32_h0")
            ventry = _obj(v_obj[vname], frozenset(vfields), vwhere)
            finite_v = _bool(ventry["finite"], f"{vwhere}.finite")
            cos_v = _num(ventry["cosine"], f"{vwhere}.cosine", _COSINE_BOUNDS)
            max_abs_v = _num(
                ventry["max_abs_err"], f"{vwhere}.max_abs_err", _NONNEG_ERR
            )
            rel_l2_v = _num(ventry["rel_l2_err"], f"{vwhere}.rel_l2_err", _NONNEG_ERR)
            logit_err_v = _num(
                ventry["max_logit_err_h0"], f"{vwhere}.max_logit_err_h0", _NONNEG_ERR
            )
            sm_l1_v = _num(
                ventry["softmax_l1_err_h0"], f"{vwhere}.softmax_l1_err_h0", _NONNEG_ERR
            )
            if not finite_v:
                derived_failures.append(f"{vwhere}: non-finite stress output")
            deq_rel_l2: float | None = None
            deq_cos: float | None = None
            if has_eq:
                eq = _validate_metric_dict(
                    ventry["kernel_vs_dequant_fp32_h0"],
                    f"{vwhere}.kernel_vs_dequant_fp32_h0",
                    expect_finite_flag=True,
                    expect_without_residual=False,
                )
                equiv_checks += 1
                eq_fails = _evaluate_gate(
                    eq, KERNEL_DEQ_EQUIV_GATE, f"stress {dist} {vname} kernel_vs_deq"
                )
                if eq["finite"] is not True:
                    eq_fails.append(f"stress {dist} {vname} kernel_vs_deq: non-finite")
                if eq_fails:
                    derived_failures.extend(eq_fails)
                    holds.add("KERNEL_DEQUANT_EQUIV_FAILED")
                if type(eq["cosine"]) is float:
                    equiv_min_cos = min(equiv_min_cos, eq["cosine"])
                    deq_cos = eq["cosine"]
                if type(eq["rel_l2_err"]) is float:
                    equiv_max_rel_l2 = max(equiv_max_rel_l2, eq["rel_l2_err"])
                    deq_rel_l2 = eq["rel_l2_err"]
                if type(eq["max_abs_err"]) is float:
                    equiv_max_abs_err = max(equiv_max_abs_err, eq["max_abs_err"])
            parsed_v[vname] = {
                "finite": finite_v,
                "cosine": cos_v,
                "max_abs_err": max_abs_v,
                "rel_l2_err": rel_l2_v,
                "max_logit_err_h0": logit_err_v,
                "softmax_l1_err_h0": sm_l1_v,
            }
            stress_rows.append(
                {
                    "distribution": dist,
                    "top8_softmax_mass": top8_mass,
                    "variant": vname,
                    "cosine": cos_v,
                    "rel_l2_err": rel_l2_v,
                    "max_abs_err": max_abs_v,
                    "max_logit_err_h0": logit_err_v,
                    "softmax_l1_err_h0": sm_l1_v,
                    "deq_h0_cosine": deq_cos,
                    "deq_h0_rel_l2": deq_rel_l2,
                }
            )
        parsed_dists[dist] = parsed_v

        k8_lerr = float(parsed_v["e39_k8v4_hybrid"]["max_logit_err_h0"])
        k4_lerr = float(parsed_v["e39_k4v4_int4"]["max_logit_err_h0"])
        if k8_lerr <= 0.0 or k8_lerr >= k4_lerr:
            holds.add("K8V4_LOGIT_NOT_SHARPER_THAN_K4V4")
        else:
            logit_ratio_by_dist[dist] = round(k4_lerr / k8_lerr, 4)

    ts_root = _obj(
        suite_obj["tier_summary"],
        frozenset(TIER_SUMMARY_ARMS),
        "accuracy_stress_suite.tier_summary",
    )
    recomputed_tiers: dict[str, Row] = {}
    for arm in TIER_SUMMARY_ARMS:
        twhere = f"accuracy_stress_suite.tier_summary.{arm}"
        rep = _obj(ts_root[arm], _TIER_SUMMARY_FIELDS, twhere)
        min_core_cos = min(
            float(parsed_dists[d][arm]["cosine"]) for d in STRESS_CORE_DISTS
        )
        max_core_rel = max(
            float(parsed_dists[d][arm]["rel_l2_err"]) for d in STRESS_CORE_DISTS
        )
        hard_v = parsed_dists[STRESS_HARD_DIST][arm]
        hard_cos = float(hard_v["cosine"])
        hard_rel = float(hard_v["rel_l2_err"])
        hard_lerr = float(hard_v["max_logit_err_h0"])
        hard_pl1 = float(hard_v["softmax_l1_err_h0"])

        _check_close(
            _num(rep["min_core_cosine"], f"{twhere}.min_core_cosine", _COSINE_BOUNDS),
            min_core_cos,
            f"{twhere}.min_core_cosine",
            rel_tol=1e-5,
        )
        _check_close(
            _num(rep["max_core_rel_l2"], f"{twhere}.max_core_rel_l2", _NONNEG_ERR),
            max_core_rel,
            f"{twhere}.max_core_rel_l2",
            rel_tol=1e-5,
        )
        _check_close(
            _num(
                rep["hard_competing_cosine"],
                f"{twhere}.hard_competing_cosine",
                _COSINE_BOUNDS,
            ),
            hard_cos,
            f"{twhere}.hard_competing_cosine",
            rel_tol=1e-5,
        )
        _check_close(
            _num(
                rep["hard_competing_rel_l2"],
                f"{twhere}.hard_competing_rel_l2",
                _NONNEG_ERR,
            ),
            hard_rel,
            f"{twhere}.hard_competing_rel_l2",
            rel_tol=1e-5,
        )
        _check_close(
            _num(
                rep["hard_competing_max_logit_err"],
                f"{twhere}.hard_competing_max_logit_err",
                _NONNEG_ERR,
            ),
            hard_lerr,
            f"{twhere}.hard_competing_max_logit_err",
            rel_tol=1e-5,
        )
        _check_close(
            _num(
                rep["hard_competing_softmax_l1"],
                f"{twhere}.hard_competing_softmax_l1",
                _NONNEG_ERR,
            ),
            hard_pl1,
            f"{twhere}.hard_competing_softmax_l1",
            rel_tol=1e-5,
        )

        calc_strict = (
            min_core_cos >= ACCURACY_TIERS["strict_near_lossless"]["cosine"]
            and max_core_rel <= ACCURACY_TIERS["strict_near_lossless"]["rel_l2_err"]
        )
        calc_hf4 = (
            min_core_cos >= ACCURACY_TIERS["high_fidelity_4bit"]["cosine"]
            and max_core_rel <= ACCURACY_TIERS["high_fidelity_4bit"]["rel_l2_err"]
        )
        calc_stress = (
            hard_cos >= ACCURACY_TIERS["stress_competing_needles"]["cosine"]
            and hard_rel <= ACCURACY_TIERS["stress_competing_needles"]["rel_l2_err"]
        )
        for flag_name, calc_flag in (
            ("passes_strict_near_lossless_0998", calc_strict),
            ("passes_high_fidelity_4bit_0995", calc_hf4),
            ("passes_stress_competing_0990", calc_stress),
        ):
            rep_flag = _bool(rep[flag_name], f"{twhere}.{flag_name}")
            if rep_flag != calc_flag:
                _fail(
                    "DERIVED_MISMATCH",
                    f"{twhere}.{flag_name}={rep_flag} contradicts recomputed {calc_flag}",
                )

        recomputed_tiers[arm] = {
            "min_core_cosine": min_core_cos,
            "max_core_rel_l2": max_core_rel,
            "hard_competing_cosine": hard_cos,
            "hard_competing_rel_l2": hard_rel,
            "hard_competing_max_logit_err": hard_lerr,
            "hard_competing_softmax_l1": hard_pl1,
            "passes_strict_near_lossless_0998": calc_strict,
            "passes_high_fidelity_4bit_0995": calc_hf4,
            "passes_stress_competing_0990": calc_stress,
        }

    norot_hard_cos = float(
        parsed_dists[STRESS_HARD_DIST]["ablation_norot_k4v4"]["cosine"]
    )
    plain_fwht_outlier_cos = float(
        parsed_dists["llama_outlier_needle"]["ablation_plain_fwht_k4v4"]["cosine"]
    )
    if norot_hard_cos >= ACCURACY_TIERS["stress_competing_needles"]["cosine"]:
        holds.add("ABLATION_NOROT_K4V4_NO_COLLAPSE")
    if plain_fwht_outlier_cos >= ACCURACY_TIERS["high_fidelity_4bit"]["cosine"]:
        holds.add("ABLATION_PLAIN_FWHT_NO_DC_SPIKE")
    for cand in E39_CANDIDATES:
        if not (
            recomputed_tiers[cand]["passes_high_fidelity_4bit_0995"]
            and recomputed_tiers[cand]["passes_stress_competing_0990"]
        ):
            holds.add("E39_ACCURACY_TIER_NOT_MET")

    return (
        {
            "kernel_dequant_equiv_checks": equiv_checks,
            "kernel_dequant_equiv_min_cosine": equiv_min_cos,
            "kernel_dequant_equiv_max_rel_l2": equiv_max_rel_l2,
            "kernel_dequant_equiv_max_abs_err": equiv_max_abs_err,
            "ablation_norot_k4v4_hard_cosine": norot_hard_cos,
            "ablation_plain_fwht_k4v4_outlier_cosine": plain_fwht_outlier_cos,
            "k8v4_vs_k4v4_logit_protection_ratio": logit_ratio_by_dist,
            "tier_summary": recomputed_tiers,
            "stress_table_rows": stress_rows,
        },
        recomputed_tiers,
    )


def _verify_controls_and_prechecks(
    doc: Row,
    holds: set[str],
    derived_failures: list[str],
) -> tuple[Row, dict[str, Row]]:
    pc = _obj(
        doc["positive_controls"],
        frozenset(
            {
                "hadamard_orthogonal_max_abs_err",
                "sign_hadamard_orthogonal_max_abs_err",
                "e36_int8_unpack_exact",
                "e36_int8_unpack_wrong_bias_exact",
                "e37_w4_lop3_unpack_exact",
                "e37_w4_lop3_unpack_wrong_bias_exact",
                "e39_kv4_tile_pack_unpack_exact",
                "e39_sign_fwht_1warp_q_rot",
                "e39_sign_fwht_1warp_k_int8",
                "e39_sign_fwht_1warp_k_int4_asym",
                "e39_sign_fwht_1warp_v_int4_asym",
                "pass",
            }
        ),
        "positive_controls",
    )
    had_err = _num(
        pc["hadamard_orthogonal_max_abs_err"],
        "positive_controls.hadamard_orthogonal_max_abs_err",
        _NONNEG_ERR,
    )
    sign_had_err = _num(
        pc["sign_hadamard_orthogonal_max_abs_err"],
        "positive_controls.sign_hadamard_orthogonal_max_abs_err",
        _NONNEG_ERR,
    )
    e36_exact = _int(
        pc["e36_int8_unpack_exact"],
        "positive_controls.e36_int8_unpack_exact",
        0,
        EXPECTED_E36_INT8_UNPACK_CASES,
    )
    e36_wrong = _int(
        pc["e36_int8_unpack_wrong_bias_exact"],
        "positive_controls.e36_int8_unpack_wrong_bias_exact",
        0,
        EXPECTED_E36_INT8_UNPACK_CASES,
    )
    w4_exact = _int(
        pc["e37_w4_lop3_unpack_exact"],
        "positive_controls.e37_w4_lop3_unpack_exact",
        0,
        EXPECTED_E37_W4_LOP3_CASES,
    )
    w4_wrong = _int(
        pc["e37_w4_lop3_unpack_wrong_bias_exact"],
        "positive_controls.e37_w4_lop3_unpack_wrong_bias_exact",
        0,
        EXPECTED_E37_W4_LOP3_CASES,
    )
    kv4_exact = _int(
        pc["e39_kv4_tile_pack_unpack_exact"],
        "positive_controls.e39_kv4_tile_pack_unpack_exact",
        0,
        EXPECTED_E39_KV4_TILE_CASES,
    )
    q_rot = _validate_metric_dict(
        pc["e39_sign_fwht_1warp_q_rot"],
        "positive_controls.e39_sign_fwht_1warp_q_rot",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    k_i8 = _validate_metric_dict(
        pc["e39_sign_fwht_1warp_k_int8"],
        "positive_controls.e39_sign_fwht_1warp_k_int8",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    k_i4 = _validate_metric_dict(
        pc["e39_sign_fwht_1warp_k_int4_asym"],
        "positive_controls.e39_sign_fwht_1warp_k_int4_asym",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    v_i4 = _validate_metric_dict(
        pc["e39_sign_fwht_1warp_v_int4_asym"],
        "positive_controls.e39_sign_fwht_1warp_v_int4_asym",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    stored_pc_pass = _bool(pc["pass"], "positive_controls.pass")
    recomputed_pc_pass = (
        had_err < MAX_ORTHOGONAL_ERR
        and sign_had_err < MAX_ORTHOGONAL_ERR
        and e36_exact == EXPECTED_E36_INT8_UNPACK_CASES
        and e36_wrong == 0
        and w4_exact == EXPECTED_E37_W4_LOP3_CASES
        and w4_wrong == 0
        and kv4_exact == EXPECTED_E39_KV4_TILE_CASES
        and q_rot["finite"] is True
        and type(q_rot["cosine"]) is float
        and q_rot["cosine"] >= MIN_SIGN_FWHT_Q_COSINE
        and k_i8["finite"] is True
        and type(k_i8["cosine"]) is float
        and k_i8["cosine"] >= MIN_SIGN_FWHT_K8_COSINE
        and k_i4["finite"] is True
        and type(k_i4["cosine"]) is float
        and k_i4["cosine"] >= MIN_SIGN_FWHT_KV4_COSINE
        and v_i4["finite"] is True
        and type(v_i4["cosine"]) is float
        and v_i4["cosine"] >= MIN_SIGN_FWHT_KV4_COSINE
    )
    if stored_pc_pass != recomputed_pc_pass:
        _fail(
            "DERIVED_MISMATCH",
            f"positive_controls.pass={stored_pc_pass} contradicts recomputed {recomputed_pc_pass}",
        )
    if not recomputed_pc_pass:
        holds.add("POSITIVE_CONTROLS_FAILED")

    accuracy_summary, recomputed_tiers = _verify_accuracy_stress_suite(
        doc, holds, derived_failures
    )

    pre = _obj(
        doc["pre_timing_checks"],
        frozenset(str(seed) for seed in SEEDS),
        "pre_timing_checks",
    )
    pre_arm_count = 0
    top8_min = 1.0
    top8_max = 0.0
    top8_by_tag: dict[str, list[float]] = {tag: [] for tag in SEQ_TAGS}

    for seed in SEEDS:
        by_tag = _obj(pre[str(seed)], frozenset(SEQ_TAGS), f"pre_timing_checks.{seed}")
        for tag in SEQ_TAGS:
            by_m = _obj(
                by_tag[tag],
                frozenset(str(m) for m in M_SWEEP),
                f"pre_timing_checks.{seed}.{tag}",
            )
            attn_s, layer_s = f"attn_{tag}", f"layer_{tag}"
            for m in M_SWEEP:
                cell = _obj(
                    by_m[str(m)],
                    frozenset({attn_s, layer_s}),
                    f"pre_timing_checks.{seed}.{tag}.{m}",
                )
                for suite, is_attn in ((attn_s, True), (layer_s, False)):
                    expected_keys = (
                        frozenset((*ALL_ARMS, "top8_softmax_mass"))
                        if is_attn
                        else frozenset(ALL_ARMS)
                    )
                    sg_obj = _obj(
                        cell[suite],
                        expected_keys,
                        f"pre_timing_checks.{seed}.{tag}.{m}.{suite}",
                    )
                    if is_attn:
                        t8 = _num(
                            sg_obj["top8_softmax_mass"],
                            f"pre_timing_checks.{seed}.{tag}.{m}.{suite}.top8_softmax_mass",
                            _FRAC_BOUNDS,
                        )
                        top8_min = min(top8_min, t8)
                        top8_max = max(top8_max, t8)
                        top8_by_tag[tag].append(t8)
                    for arm in ALL_ARMS:
                        where = f"pre_timing_checks.{seed}.{tag}.{m}.{suite}.{arm}"
                        metrics = _validate_metric_dict(
                            sg_obj[arm],
                            where,
                            expect_finite_flag=True,
                            expect_without_residual=not is_attn,
                        )
                        pre_arm_count += 1
                        if metrics["finite"] is not True:
                            derived_failures.append(f"{where}: non-finite output")
                        derived_failures.extend(
                            _evaluate_gate(
                                metrics, GATES[_gate_name(suite, arm)], where
                            )
                        )

    top8_ranges = {
        tag: {
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
            "min_pct": round(100.0 * min(vals), 4),
            "max_pct": round(100.0 * max(vals), 4),
            "count": len(vals),
        }
        for tag, vals in top8_by_tag.items()
    }

    neg_raw = doc["negative_controls"]
    if not isinstance(neg_raw, list):
        _fail("SCHEMA", "negative_controls must be a list")
    seen_neg: set[tuple[int, int, int, str]] = set()
    neg_rejected_count = 0
    for idx, item in enumerate(neg_raw):
        where = f"negative_controls[{idx}]"
        entry = _obj(
            item,
            frozenset({"seed", "seq_len", "M", "control", "metrics", "rejected"}),
            where,
        )
        seed = _int(entry["seed"], f"{where}.seed", 1, INT64_MAX)
        seq_len = _int(entry["seq_len"], f"{where}.seq_len", 1, 1 << 24)
        m = _int(entry["M"], f"{where}.M", 1, 64)
        ctrl = _str(entry["control"], f"{where}.control")
        if ctrl not in NEGATIVE_CONTROL_SPECS:
            _fail("SCHEMA", f"{where}.control unknown: {ctrl!r}")
        want_seq_len, gate_key, expect_no_res = NEGATIVE_CONTROL_SPECS[ctrl]
        if seq_len != want_seq_len:
            _fail(
                "SCHEMA",
                f"{where}.seq_len={seq_len} disagrees with control {ctrl!r} (expected {want_seq_len})",
            )
        key = (seed, seq_len, m, ctrl)
        if key in seen_neg:
            _fail("SCHEMA", f"duplicate negative control {key!r}")
        seen_neg.add(key)
        metrics = _validate_metric_dict(
            entry["metrics"],
            f"{where}.metrics",
            expect_finite_flag=True,
            expect_without_residual=expect_no_res,
        )
        stored_rejected = _bool(entry["rejected"], f"{where}.rejected")
        recomputed_rejected = bool(_evaluate_gate(metrics, GATES[gate_key], where))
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
                f"negative control not rejected: seed {seed} L={seq_len} M={m} {ctrl}"
            )

    expected_neg = {
        (seed, seq_len, m, ctrl)
        for seed in SEEDS
        for m in M_SWEEP
        for ctrl, (seq_len, _, _) in NEGATIVE_CONTROL_SPECS.items()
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
            "e39_kv4_tile_pack_unpack_exact": kv4_exact,
            "e39_kv4_tile_cases": EXPECTED_E39_KV4_TILE_CASES,
            "e37_w4_lop3_unpack_exact": w4_exact,
            "e37_w4_lop3_cases": EXPECTED_E37_W4_LOP3_CASES,
            "e37_w4_lop3_unpack_wrong_bias_exact": w4_wrong,
            "e36_int8_unpack_exact": e36_exact,
            "e36_int8_unpack_cases": EXPECTED_E36_INT8_UNPACK_CASES,
            "e36_int8_unpack_wrong_bias_exact": e36_wrong,
            "sign_fwht_1warp_q_rot_cosine": q_rot["cosine"],
            "sign_fwht_1warp_k_int8_cosine": k_i8["cosine"],
            "sign_fwht_1warp_k_int4_cosine": k_i4["cosine"],
            "sign_fwht_1warp_v_int4_cosine": v_i4["cosine"],
            "pre_timing_arm_checks": pre_arm_count,
            "pre_timing_top8_softmax_mass_min": round(top8_min, 6),
            "pre_timing_top8_softmax_mass_max": round(top8_max, 6),
            "pre_timing_top8_softmax_mass_by_length": top8_ranges,
            "negative_controls_total": len(seen_neg),
            "negative_controls_rejected": neg_rejected_count,
            "accuracy_stress_suite": accuracy_summary,
        },
        recomputed_tiers,
    )


def _verify_spread(raw: Any, values: list[float], where: str) -> None:
    obj = _obj(raw, _SPREAD_FIELDS, where)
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


def _verify_paired_metric(
    raw_entry: Any,
    parsed_trials: Sequence[Row],
    suite: str,
    m: int,
    cand: str,
    rival: str,
    metric: str,
    where: str,
) -> Row:
    is_primary = metric != SECONDARY_METRIC
    want_fields = (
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
        if is_primary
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
    rep_p = _obj(raw_entry, want_fields, where)

    ratios = [
        float(t["arms"][rival][metric]) / float(t["arms"][cand][metric])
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
    calc_27_lcb95 = _exact_3seed_27_bootstrap_lcb95(ratios)

    bkey = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
    block_ratios: list[float] = []
    if is_primary:
        for t in parsed_trials:
            for rb, cb in zip(
                t["arms"][rival]["blocks"],
                t["arms"][cand]["blocks"],
                strict=True,
            ):
                block_ratios.append(float(rb[bkey]) / float(cb[bkey]))

    boot_src = block_ratios if len(block_ratios) >= 2 else ratios
    calc_lcb95, calc_bci95 = bootstrap_geomean_ci(
        boot_src, f"{suite}-M{m}-{cand}-{rival}-{metric}"
    )
    gm_6block = (
        math.exp(statistics.fmean(math.log(r) for r in block_ratios))
        if block_ratios
        else calc_gm
    )
    gap_6v3_pct = 100.0 * abs(gm_6block - calc_gm) / calc_gm

    rep_ps = rep_p["per_seed"]
    if not isinstance(rep_ps, list) or len(rep_ps) != len(SEEDS):
        _fail("SCHEMA", f"{where}.per_seed must have {len(SEEDS)} floats")
    for idx_r, (rep_r, calc_r) in enumerate(zip(rep_ps, ratios, strict=True)):
        _check_close(
            _num(rep_r, f"{where}.per_seed[{idx_r}]", _POS_RATIO),
            calc_r,
            f"{where}.per_seed[{idx_r}]",
            code="FABRICATED_SUMMARY",
        )

    rep_pb = rep_p["per_block"]
    if is_primary:
        if not isinstance(rep_pb, list) or len(rep_pb) != len(block_ratios):
            _fail("SCHEMA", f"{where}.per_block must have {len(block_ratios)} floats")
        for idx_b, (rep_br, calc_br) in enumerate(
            zip(rep_pb, block_ratios, strict=True)
        ):
            _check_close(
                _num(rep_br, f"{where}.per_block[{idx_b}]", _POS_RATIO),
                calc_br,
                f"{where}.per_block[{idx_b}]",
                code="FABRICATED_SUMMARY",
            )
    elif rep_pb is not None:
        _fail("SCHEMA", f"{where}.per_block must be null")

    _check_close(
        _num(rep_p["geomean"], f"{where}.geomean", _POS_RATIO),
        calc_gm,
        f"{where}.geomean",
        code="FABRICATED_SUMMARY",
    )
    _check_close(
        _num(rep_p["min"], f"{where}.min", _POS_RATIO),
        calc_min,
        f"{where}.min",
        code="FABRICATED_SUMMARY",
    )
    _check_close(
        _num(rep_p["max"], f"{where}.max", _POS_RATIO),
        calc_max,
        f"{where}.max",
        code="FABRICATED_SUMMARY",
    )

    rep_tci = rep_p["student_t_ci95"]
    if not isinstance(rep_tci, list) or len(rep_tci) != 2:
        _fail("SCHEMA", f"{where}.student_t_ci95 must be [lo, hi]")
    _check_close(
        _num(rep_tci[0], f"{where}.student_t_ci95[0]", _POS_RATIO),
        calc_t_lo,
        f"{where}.student_t_ci95[0]",
        rel_tol=1e-4,
        code="FABRICATED_SUMMARY",
    )
    _check_close(
        _num(rep_tci[1], f"{where}.student_t_ci95[1]", _POS_RATIO),
        calc_t_hi,
        f"{where}.student_t_ci95[1]",
        rel_tol=1e-4,
        code="FABRICATED_SUMMARY",
    )

    _check_close(
        _num(rep_p["bootstrap_lcb95"], f"{where}.bootstrap_lcb95", _POS_RATIO),
        calc_lcb95,
        f"{where}.bootstrap_lcb95",
        rel_tol=1e-4,
        code="FABRICATED_SUMMARY",
    )
    rep_bci = rep_p["bootstrap_ci95"]
    if not isinstance(rep_bci, list) or len(rep_bci) != 2:
        _fail("SCHEMA", f"{where}.bootstrap_ci95 must be [lo, hi]")
    _check_close(
        _num(rep_bci[0], f"{where}.bootstrap_ci95[0]", _POS_RATIO),
        calc_bci95[0],
        f"{where}.bootstrap_ci95[0]",
        rel_tol=1e-4,
        code="FABRICATED_SUMMARY",
    )
    _check_close(
        _num(rep_bci[1], f"{where}.bootstrap_ci95[1]", _POS_RATIO),
        calc_bci95[1],
        f"{where}.bootstrap_ci95[1]",
        rel_tol=1e-4,
        code="FABRICATED_SUMMARY",
    )

    result: Row = {
        "suite": suite,
        "M": m,
        "cand": cand,
        "rival": rival,
        "metric": metric,
        "geomean": round(calc_gm, 6),
        "geomean_6block_unweighted": round(gm_6block, 6),
        "gap_6block_vs_3seed_pct": round(gap_6v3_pct, 6),
        "min_seed_ratio": round(calc_min, 6),
        "max_seed_ratio": round(calc_max, 6),
        "bootstrap_lcb95": round(calc_lcb95, 6),
        "bootstrap_ci95_lo": round(calc_bci95[0], 6),
        "bootstrap_ci95_hi": round(calc_bci95[1], 6),
        "bootstrap_3seed_27_lcb95": round(calc_27_lcb95, 6),
        "student_t_ci95_lo": round(calc_t_lo, 6),
        "student_t_ci95_hi": round(calc_t_hi, 6),
    }
    if is_primary:
        calc_margin = MIN_NOISE_MARGIN
        for t in parsed_trials:
            for arm_name in (rival, cand):
                ba = float(t["arms"][arm_name]["blocks"][0][bkey])
                bb = float(t["arms"][arm_name]["blocks"][1][bkey])
                calc_margin = max(calc_margin, ba / bb - 1.0, bb / ba - 1.0)
        rep_margin = _num(rep_p["noise_margin"], f"{where}.noise_margin", (0.0, 1e6))
        margin_abs_tol = 2e-5 * (1.0 + max(calc_margin, rep_margin))
        _check_close(
            rep_margin,
            calc_margin,
            f"{where}.noise_margin",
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
        rep_call = _str(rep_p["call"], f"{where}.call")
        if rep_call != calc_call:
            _fail(
                "FABRICATED_SUMMARY",
                f"{where}.call={rep_call!r} contradicts recomputed "
                f"{calc_call!r} (lcb95={calc_lcb95:.6f}, geomean={calc_gm:.6f}, "
                f"min={calc_min:.6f}, margin={calc_margin:.6f})",
            )
        result["noise_margin"] = round(calc_margin, 6)
        result["call"] = calc_call
    return result


def _verify_trials_and_rederive(
    doc: Row,
    holds: set[str],
    flags: set[str],
    derived_failures: list[str],
    recomputed_tiers: Mapping[str, Row],
    *,
    energy_is_fallback: bool,
) -> Row:
    trials_root = _obj(doc["trials"], frozenset(SUITES), "trials")
    summary_root = _obj(doc["summary"], frozenset(SUITES), "summary")

    total_blocks = 0
    total_trials = 0
    total_timed_iters = 0
    power_capped_blocks = 0
    thermally_throttled_blocks = 0
    blocks_gap_gt_2pct = 0
    max_trial_wall_event_gap_pct = 0.0
    max_block_wall_event_gap_pct = 0.0
    meas_temp_min = math.inf
    meas_temp_max = -math.inf

    worst_timed: dict[str, dict[str, dict[str, float]]] = {
        kind: {
            arm: {
                "min_cosine": 1.0,
                "min_cosine_without_residual": 1.0,
                "max_abs_err": 0.0,
                "max_rel_l2": 0.0,
            }
            for arm in ALL_ARMS
        }
        for kind in ("attn", "layer")
    }

    recomputed_arm_means: dict[str, dict[int, dict[str, Row]]] = {
        s: {m: {} for m in M_SWEEP} for s in SUITES
    }

    primary_calls: list[Row] = []
    secondary_calls: list[Row] = []
    direct_k4_vs_k8_calls: list[Row] = []
    raw_counter_non_wins_vs_fp16: list[Row] = []
    raw_counter_wins_fp16_by_cand: dict[str, int] = {c: 0 for c in E39_CANDIDATES}
    raw_counter_total_fp16_by_cand: dict[str, int] = {c: 0 for c in E39_CANDIDATES}

    min_k4_fp16_lcb95 = math.inf
    min_k4_fp16_27_lcb95 = math.inf
    min_k4_fp16_t_lo = math.inf
    min_k8_fp16_lcb95 = math.inf
    min_k8_fp16_27_lcb95 = math.inf
    min_k8_fp16_t_lo = math.inf
    min_k4_e38_layer_lcb95 = math.inf
    min_k4_e38_layer_27_lcb95 = math.inf
    min_k4_e38_layer_t_lo = math.inf
    min_k4_e38_attn_win_lcb95 = math.inf
    min_k4_e38_attn_win_27_lcb95 = math.inf
    min_k4_e38_attn_win_t_lo = math.inf

    max_6v3_gap_pct = 0.0
    max_6v3_gap_cell: Row | None = None

    attn_table_rows: list[Row] = []
    layer_table_rows: list[Row] = []

    for suite in SUITES:
        is_attn = suite.startswith("attn_")
        kind = "attn" if is_attn else "layer"
        suite_arms = SUITE_ARMS[suite]
        trials_by_m = _obj(
            trials_root[suite], frozenset(str(m) for m in M_SWEEP), f"trials.{suite}"
        )
        summary_by_m = _obj(
            summary_root[suite], frozenset(str(m) for m in M_SWEEP), f"summary.{suite}"
        )
        for m in M_SWEEP:
            raw_trials = trials_by_m[str(m)]
            if not isinstance(raw_trials, list):
                _fail("SCHEMA", f"trials.{suite}.{m} must be a list")
            if len(raw_trials) < len(SEEDS):
                _fail(
                    "MISSING_SEED",
                    f"trials.{suite}.{m} has {len(raw_trials)} trials, expected {len(SEEDS)}",
                )
            if len(raw_trials) > len(SEEDS):
                _fail(
                    "SEED_MISMATCH",
                    f"trials.{suite}.{m} has {len(raw_trials)} trials, expected {len(SEEDS)}",
                )
            got_seeds: list[int] = []
            parsed_trials: list[Row] = []

            for t_idx, raw_t in enumerate(raw_trials):
                t_where = f"trials.{suite}.{m}[{t_idx}]"
                t_obj = _obj(raw_t, frozenset({"seed", "arms"}), t_where)
                seed = _int(t_obj["seed"], f"{t_where}.seed", 1, INT64_MAX)
                got_seeds.append(seed)
                arms_obj = _obj(t_obj["arms"], frozenset(suite_arms), f"{t_where}.arms")
                parsed_arms: dict[str, Row] = {}

                for arm in suite_arms:
                    a_where = f"{t_where}.arms.{arm}"
                    a_obj = _obj(arms_obj[arm], _TRIAL_ARM_FIELDS, a_where)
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
                        b_obj = _obj(raw_b, _BLOCK_FIELDS, b_where)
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
                        calc_b_gap = 100.0 * abs(b_wall - b_event) / b_event
                        _check_close(
                            b_gap,
                            calc_b_gap,
                            f"{b_where}.wall_vs_event_gap_pct",
                            rel_tol=1e-4,
                            abs_tol=2e-3,
                        )
                        max_block_wall_event_gap_pct = max(
                            max_block_wall_event_gap_pct, calc_b_gap
                        )
                        if calc_b_gap > MAX_WALL_VS_EVENT_GAP_PCT:
                            blocks_gap_gt_2pct += 1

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
                        b_energy_method = _str(
                            b_obj["energy_method"], f"{b_where}.energy_method"
                        )
                        if (
                            not energy_is_fallback
                            and b_energy_method not in _COUNTER_ENERGY_METHODS
                        ):
                            _fail(
                                "DERIVED_MISMATCH",
                                f"{b_where}.energy_method={b_energy_method!r} contradicts "
                                f"energy.is_fallback=false (expected one of "
                                f"{sorted(_COUNTER_ENERGY_METHODS)})",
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
                        meas_temp_min = min(meas_temp_min, b_t_start, b_t_end)
                        meas_temp_max = max(meas_temp_max, b_t_start, b_t_end)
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
                                "wall_vs_event_gap_pct": calc_b_gap,
                                "mj_per_iteration": b_mj,
                                "raw_counter_mj_per_iteration": b_raw_mj,
                                "avg_power_w": b_w,
                                "energy_method": b_energy_method,
                                "sm_clock_mhz": b_clk,
                                "temp_c_start": b_t_start,
                                "temp_c_end": b_t_end,
                                "throttle_bits": b_bits,
                            }
                        )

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
                    calc_eff_bw = logical_bytes(suite, arm) / 1e9 / (calc_wall / 1000.0)
                    calc_gap = 100.0 * abs(calc_wall - calc_event) / calc_event
                    calc_within_2pct = calc_gap <= MAX_WALL_VS_EVENT_GAP_PCT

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
                    rep_within_2pct = _bool(
                        a_obj["wall_vs_event_within_2pct"],
                        f"{a_where}.wall_vs_event_within_2pct",
                    )
                    max_trial_wall_event_gap_pct = max(
                        max_trial_wall_event_gap_pct, calc_gap
                    )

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
                    if rep_within_2pct != calc_within_2pct:
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{a_where}.wall_vs_event_within_2pct={rep_within_2pct} "
                            f"contradicts gap={calc_gap:.4f}%",
                        )
                    if not calc_within_2pct:
                        holds.add("WALL_VS_EVENT_GAP_EXCEEDS_2PCT")
                        derived_failures.append(
                            f"{a_where}: wall_vs_event_gap_pct={calc_gap:.4f}% > {MAX_WALL_VS_EVENT_GAP_PCT}%"
                        )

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

                    per_iter = _obj(
                        a_obj["per_iteration_event_ms"],
                        _SPREAD_FIELDS,
                        f"{a_where}.per_iteration_event_ms",
                    )
                    pi_mean = _num(
                        per_iter["mean"],
                        f"{a_where}.per_iteration_event_ms.mean",
                        _POS_MS,
                    )
                    pi_median = _num(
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
                    if not (
                        pi_min <= pi_mean <= pi_max and pi_min <= pi_median <= pi_max
                    ):
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{a_where}.per_iteration_event_ms mean/median outside [min, max]",
                        )
                    _check_close(
                        pi_mean,
                        calc_event,
                        f"{a_where}.per_iteration_event_ms.mean",
                        rel_tol=5e-5,
                    )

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

                    corr = _validate_metric_dict(
                        a_obj["correctness"],
                        f"{a_where}.correctness",
                        expect_finite_flag=False,
                        expect_without_residual=not is_attn,
                    )
                    derived_failures.extend(
                        _evaluate_gate(corr, GATES[_gate_name(suite, arm)], a_where)
                    )
                    w_k = worst_timed[kind][arm]
                    if type(corr["cosine"]) is float:
                        w_k["min_cosine"] = min(w_k["min_cosine"], corr["cosine"])
                    if type(corr.get("cosine_without_residual")) is float:
                        w_k["min_cosine_without_residual"] = min(
                            w_k["min_cosine_without_residual"],
                            float(corr["cosine_without_residual"]),
                        )
                    if type(corr["max_abs_err"]) is float:
                        w_k["max_abs_err"] = max(
                            w_k["max_abs_err"], corr["max_abs_err"]
                        )
                    if type(corr["rel_l2_err"]) is float:
                        w_k["max_rel_l2"] = max(w_k["max_rel_l2"], corr["rel_l2_err"])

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
                    f"trials.{suite}.{m} seeds={got_seeds!r}, expected {list(SEEDS)!r}",
                )

            s_cell = _obj(
                summary_by_m[str(m)],
                frozenset({"arms", "comparisons"}),
                f"summary.{suite}.{m}",
            )
            s_arms = _obj(
                s_cell["arms"], frozenset(suite_arms), f"summary.{suite}.{m}.arms"
            )
            cell_worst_cos: dict[str, float] = {}
            for arm in suite_arms:
                sa_where = f"summary.{suite}.{m}.arms.{arm}"
                sa = _obj(s_arms[arm], _SUMMARY_ARM_FIELDS, sa_where)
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
                        f"{sa_where}.wall_vs_event_within_2pct contradicts max gap",
                    )
                calc_tok_s_mean = statistics.fmean(
                    float(t["tok_s_32L"]) for t in arm_trials
                )
                _check_close(
                    _num(sa["tok_s_32L"], f"{sa_where}.tok_s_32L", _POS_RATIO),
                    calc_tok_s_mean,
                    f"{sa_where}.tok_s_32L",
                )
                _check_close(
                    _num(sa["avg_power_w"], f"{sa_where}.avg_power_w", _POS_W),
                    statistics.fmean(float(t["avg_power_w"]) for t in arm_trials),
                    f"{sa_where}.avg_power_w",
                )
                calc_eff = statistics.fmean(
                    float(t["effective_memory_gb_s"]) for t in arm_trials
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
                    expect_without_residual=not is_attn,
                )
                for ck, cv in sa_worst.items():
                    cvals = [t["correctness"][ck] for t in arm_trials]
                    non_none: list[float] = [float(v) for v in cvals if v is not None]
                    want_worst = (
                        None
                        if len(non_none) != len(cvals)
                        else (min if ck.startswith("cosine") else max)(non_none)
                    )
                    if cv != want_worst:
                        _fail(
                            "DERIVED_MISMATCH",
                            f"{sa_where}.worst.{ck}={cv!r} != recomputed {want_worst!r}",
                        )
                if type(sa_worst["cosine"]) is float:
                    cell_worst_cos[arm] = float(sa_worst["cosine"])

                recomputed_arm_means[suite][m][arm] = {
                    "wall_ms": statistics.fmean(
                        float(t["wall_ms"]) for t in arm_trials
                    ),
                    "event_ms": statistics.fmean(
                        float(t["event_ms"]) for t in arm_trials
                    ),
                    "mj_per_tok_32L": statistics.fmean(
                        float(t["mj_per_tok_32L"]) for t in arm_trials
                    ),
                    SECONDARY_METRIC: statistics.fmean(
                        float(t[SECONDARY_METRIC]) for t in arm_trials
                    ),
                    "tok_s_32L": calc_tok_s_mean,
                    "sm_clock_mhz": statistics.fmean(
                        float(t["sm_clock_mhz"]) for t in arm_trials
                    ),
                    "effective_memory_gb_s": calc_eff,
                }

            s_comp = _obj(
                s_cell["comparisons"],
                frozenset((*E39_CANDIDATES, "k4v4_vs_k8v4")),
                f"summary.{suite}.{m}.comparisons",
            )
            cell_pairs: dict[tuple[str, str, str], Row] = {}
            for cand in E39_CANDIDATES:
                sc_obj = _obj(
                    s_comp[cand],
                    frozenset(RIVALS_FOR_E39),
                    f"summary.{suite}.{m}.comparisons.{cand}",
                )
                for rival in RIVALS_FOR_E39:
                    sr_obj = _obj(
                        sc_obj[rival],
                        frozenset((*PRIMARY_METRICS, SECONDARY_METRIC)),
                        f"summary.{suite}.{m}.comparisons.{cand}.{rival}",
                    )
                    for metric in (*PRIMARY_METRICS, SECONDARY_METRIC):
                        m_where = (
                            f"summary.{suite}.{m}.comparisons.{cand}.{rival}.{metric}"
                        )
                        rec = _verify_paired_metric(
                            sr_obj[metric],
                            parsed_trials,
                            suite,
                            m,
                            cand,
                            rival,
                            metric,
                            m_where,
                        )
                        cell_pairs[(cand, rival, metric)] = rec
                        if metric != SECONDARY_METRIC:
                            primary_calls.append(rec)
                            gap_val = float(rec["gap_6block_vs_3seed_pct"])
                            if gap_val > max_6v3_gap_pct:
                                max_6v3_gap_pct = gap_val
                                max_6v3_gap_cell = {
                                    "suite": suite,
                                    "M": m,
                                    "cand": cand,
                                    "rival": rival,
                                    "metric": metric,
                                    "geomean_3seed_weighted": rec["geomean"],
                                    "geomean_6block_unweighted": rec[
                                        "geomean_6block_unweighted"
                                    ],
                                }
                            if rival == "fp16_gqa_shared":
                                if cand == "e39_k4v4_int4":
                                    min_k4_fp16_lcb95 = min(
                                        min_k4_fp16_lcb95, float(rec["bootstrap_lcb95"])
                                    )
                                    min_k4_fp16_27_lcb95 = min(
                                        min_k4_fp16_27_lcb95,
                                        float(rec["bootstrap_3seed_27_lcb95"]),
                                    )
                                    min_k4_fp16_t_lo = min(
                                        min_k4_fp16_t_lo,
                                        float(rec["student_t_ci95_lo"]),
                                    )
                                else:
                                    min_k8_fp16_lcb95 = min(
                                        min_k8_fp16_lcb95, float(rec["bootstrap_lcb95"])
                                    )
                                    min_k8_fp16_27_lcb95 = min(
                                        min_k8_fp16_27_lcb95,
                                        float(rec["bootstrap_3seed_27_lcb95"]),
                                    )
                                    min_k8_fp16_t_lo = min(
                                        min_k8_fp16_t_lo,
                                        float(rec["student_t_ci95_lo"]),
                                    )
                            elif (
                                cand == "e39_k4v4_int4"
                                and rival == "e38_int8_kv"
                                and metric in HEADLINE_METRICS
                            ):
                                if not is_attn:
                                    min_k4_e38_layer_lcb95 = min(
                                        min_k4_e38_layer_lcb95,
                                        float(rec["bootstrap_lcb95"]),
                                    )
                                    min_k4_e38_layer_27_lcb95 = min(
                                        min_k4_e38_layer_27_lcb95,
                                        float(rec["bootstrap_3seed_27_lcb95"]),
                                    )
                                    min_k4_e38_layer_t_lo = min(
                                        min_k4_e38_layer_t_lo,
                                        float(rec["student_t_ci95_lo"]),
                                    )
                                elif rec["call"] == "WIN":
                                    min_k4_e38_attn_win_lcb95 = min(
                                        min_k4_e38_attn_win_lcb95,
                                        float(rec["bootstrap_lcb95"]),
                                    )
                                    min_k4_e38_attn_win_27_lcb95 = min(
                                        min_k4_e38_attn_win_27_lcb95,
                                        float(rec["bootstrap_3seed_27_lcb95"]),
                                    )
                                    min_k4_e38_attn_win_t_lo = min(
                                        min_k4_e38_attn_win_t_lo,
                                        float(rec["student_t_ci95_lo"]),
                                    )
                        else:
                            secondary_calls.append(rec)

                    if rival == "fp16_gqa_shared" and all(
                        t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"] is not None
                        and t["arms"][cand]["mj_per_tok_32L_raw_counter_delta"]
                        is not None
                        for t in parsed_trials
                    ):
                        raw_counter_total_fp16_by_cand[cand] += 1
                        raw_ratios = [
                            float(t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"])
                            / float(t["arms"][cand]["mj_per_tok_32L_raw_counter_delta"])
                            for t in parsed_trials
                        ]
                        raw_blk_ratios = [
                            float(rb["raw_counter_mj_per_iteration"])
                            / float(cb["raw_counter_mj_per_iteration"])
                            for t in parsed_trials
                            for rb, cb in zip(
                                t["arms"][rival]["blocks"],
                                t["arms"][cand]["blocks"],
                                strict=True,
                            )
                        ]
                        raw_gm = math.exp(
                            statistics.fmean(math.log(r) for r in raw_ratios)
                        )
                        raw_margin = MIN_NOISE_MARGIN
                        for t in parsed_trials:
                            for arm_name in (rival, cand):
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
                                raw_margin = max(
                                    raw_margin, ba / bb - 1.0, bb / ba - 1.0
                                )
                        raw_lcb, raw_bci = bootstrap_geomean_ci(
                            raw_blk_ratios,
                            f"raw-{suite}-M{m}-{cand}-{rival}-mj_per_tok_32L",
                        )
                        raw_call = _classify_pair(
                            raw_lcb,
                            raw_bci[1],
                            raw_gm,
                            min(raw_ratios),
                            max(raw_ratios),
                            raw_margin,
                        )
                        if raw_call == "WIN":
                            raw_counter_wins_fp16_by_cand[cand] += 1
                        else:
                            raw_counter_non_wins_vs_fp16.append(
                                {
                                    "suite": suite,
                                    "M": m,
                                    "cand": cand,
                                    "rival": rival,
                                    "geomean": round(raw_gm, 6),
                                    "call": raw_call,
                                }
                            )

            sk_obj = _obj(
                s_comp["k4v4_vs_k8v4"],
                frozenset(PRIMARY_METRICS),
                f"summary.{suite}.{m}.comparisons.k4v4_vs_k8v4",
            )
            direct_by_metric: dict[str, Row] = {}
            for metric in PRIMARY_METRICS:
                k_where = f"summary.{suite}.{m}.comparisons.k4v4_vs_k8v4.{metric}"
                drec = _verify_paired_metric(
                    sk_obj[metric],
                    parsed_trials,
                    suite,
                    m,
                    "e39_k4v4_int4",
                    "e39_k8v4_hybrid",
                    metric,
                    k_where,
                )
                direct_by_metric[metric] = drec
                direct_k4_vs_k8_calls.append(drec)

            am = recomputed_arm_means[suite][m]
            k4_e38_w = cell_pairs[("e39_k4v4_int4", "e38_int8_kv", "wall_ms")]
            k8_e38_w = cell_pairs[("e39_k8v4_hybrid", "e38_int8_kv", "wall_ms")]
            k4_fp_w = cell_pairs[("e39_k4v4_int4", "fp16_gqa_shared", "wall_ms")]
            if is_attn:
                attn_table_rows.append(
                    {
                        "suite": suite,
                        "M": m,
                        "k4v4_wall_ms": am["e39_k4v4_int4"]["wall_ms"],
                        "k4v4_event_ms": am["e39_k4v4_int4"]["event_ms"],
                        "k4v4_sm_clock_mhz": am["e39_k4v4_int4"]["sm_clock_mhz"],
                        "k4v4_eff_gb_s": am["e39_k4v4_int4"]["effective_memory_gb_s"],
                        "k8v4_wall_ms": am["e39_k8v4_hybrid"]["wall_ms"],
                        "e38_wall_ms": am["e38_int8_kv"]["wall_ms"],
                        "fp16_wall_ms": am["fp16_gqa_shared"]["wall_ms"],
                        "k4v4_vs_e38_x": k4_e38_w["geomean"],
                        "k4v4_vs_e38_call": k4_e38_w["call"],
                        "k4v4_vs_e38_lcb95": k4_e38_w["bootstrap_lcb95"],
                        "k8v4_vs_e38_x": k8_e38_w["geomean"],
                        "k8v4_vs_e38_call": k8_e38_w["call"],
                        "k4v4_vs_fp16_x": k4_fp_w["geomean"],
                        "k4v4_vs_fp16_lcb95": k4_fp_w["bootstrap_lcb95"],
                        "k4v4_vs_k8v4_x": direct_by_metric["wall_ms"]["geomean"],
                        "k4v4_vs_k8v4_call": direct_by_metric["wall_ms"]["call"],
                        "k4v4_worst_cosine": cell_worst_cos["e39_k4v4_int4"],
                    }
                )
            else:
                k4_e38_mj = cell_pairs[
                    ("e39_k4v4_int4", "e38_int8_kv", "mj_per_tok_32L")
                ]
                k4_fp_clk = cell_pairs[
                    ("e39_k4v4_int4", "fp16_gqa_shared", SECONDARY_METRIC)
                ]
                layer_table_rows.append(
                    {
                        "suite": suite,
                        "M": m,
                        "k4v4_wall_ms": am["e39_k4v4_int4"]["wall_ms"],
                        "k4v4_event_ms": am["e39_k4v4_int4"]["event_ms"],
                        "k4v4_tok_s_32L": am["e39_k4v4_int4"]["tok_s_32L"],
                        "k4v4_mj_per_tok_32L": am["e39_k4v4_int4"]["mj_per_tok_32L"],
                        "k4v4_sm_clock_mhz": am["e39_k4v4_int4"]["sm_clock_mhz"],
                        "k8v4_wall_ms": am["e39_k8v4_hybrid"]["wall_ms"],
                        "e38_wall_ms": am["e38_int8_kv"]["wall_ms"],
                        "fp16_wall_ms": am["fp16_gqa_shared"]["wall_ms"],
                        "k4v4_vs_e38_x": k4_e38_w["geomean"],
                        "k4v4_vs_e38_call": k4_e38_w["call"],
                        "k4v4_vs_e38_lcb95": k4_e38_w["bootstrap_lcb95"],
                        "k8v4_vs_e38_x": k8_e38_w["geomean"],
                        "k8v4_vs_e38_call": k8_e38_w["call"],
                        "k4v4_vs_fp16_x": k4_fp_w["geomean"],
                        "k4v4_vs_fp16_lcb95": k4_fp_w["bootstrap_lcb95"],
                        "k4v4_vs_fp16_clk_adj_x": k4_fp_clk["geomean"],
                        "k4v4_mj_vs_e38_x": k4_e38_mj["geomean"],
                        "k4v4_mj_vs_e38_call": k4_e38_mj["call"],
                        "k4v4_worst_cosine": cell_worst_cos["e39_k4v4_int4"],
                    }
                )

    cs_root = _obj(
        doc["context_scaling"], frozenset({"attn", "layer"}), "context_scaling"
    )
    k4_layer_128_over_32: list[float] = []
    for kind in ("attn", "layer"):
        cs_kind = _obj(
            cs_root[kind],
            frozenset(str(m) for m in M_SWEEP),
            f"context_scaling.{kind}",
        )
        want_fields = _SCALING_ATTN_FIELDS if kind == "attn" else _SCALING_LAYER_FIELDS
        for m in M_SWEEP:
            cs_m = _obj(
                cs_kind[str(m)],
                frozenset(ALL_ARMS),
                f"context_scaling.{kind}.{m}",
            )
            for arm in ALL_ARMS:
                sc_where = f"context_scaling.{kind}.{m}.{arm}"
                sc_obj = _obj(cs_m[arm], want_fields, sc_where)
                w32 = float(recomputed_arm_means[f"{kind}_32k"][m][arm]["wall_ms"])
                w64 = float(recomputed_arm_means[f"{kind}_64k"][m][arm]["wall_ms"])
                w128 = float(recomputed_arm_means[f"{kind}_128k"][m][arm]["wall_ms"])
                expected_vals: dict[str, float] = {
                    "wall_ms_32k": w32,
                    "wall_ms_64k": w64,
                    "wall_ms_128k": w128,
                    "ratio_64k_over_32k": w64 / w32,
                    "ratio_128k_over_32k": w128 / w32,
                    "ratio_128k_over_64k": w128 / w64,
                }
                if kind == "layer":
                    for tag in SEQ_TAGS:
                        aw = float(
                            recomputed_arm_means[f"attn_{tag}"][m][arm]["wall_ms"]
                        )
                        lw = float(
                            recomputed_arm_means[f"layer_{tag}"][m][arm]["wall_ms"]
                        )
                        expected_vals[f"attn_share_pct_{tag}"] = 100.0 * aw / lw
                for sfield, want_v in expected_vals.items():
                    rep_v = _num(sc_obj[sfield], f"{sc_where}.{sfield}", _POS_RATIO)
                    _check_close(
                        rep_v,
                        want_v,
                        f"{sc_where}.{sfield}",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )
                if kind == "layer" and arm == "e39_k4v4_int4":
                    k4_layer_128_over_32.append(expected_vals["ratio_128k_over_32k"])

    if power_capped_blocks > 0:
        flags.add(
            f"SW_POWER_CAP_OBSERVED_{power_capped_blocks}_OF_{total_blocks}_BLOCKS"
        )
    if thermally_throttled_blocks > 0:
        flags.add(f"THERMAL_THROTTLE_OBSERVED_{thermally_throttled_blocks}_BLOCKS")
    if blocks_gap_gt_2pct > 0:
        flags.add(
            f"SINGLE_BLOCK_WALL_VS_EVENT_GAP_EXCEEDS_2PCT_{blocks_gap_gt_2pct}_OF_{total_blocks}_BLOCKS"
        )
    if raw_counter_non_wins_vs_fp16:
        flags.add("RAW_COUNTER_ENERGY_SENSITIVITY_NON_WIN_CELLS_VS_FP16")

    stored_cf = doc["correctness_failures"]
    if not isinstance(stored_cf, list) or not all(
        type(item) is str for item in stored_cf
    ):
        _fail("SCHEMA", "correctness_failures must be a list of strings")
    if bool(stored_cf) != bool(derived_failures):
        _fail(
            "DERIVED_MISMATCH",
            f"stored correctness_failures presence={bool(stored_cf)} "
            f"(count={len(stored_cf)}) contradicts recomputed "
            f"presence={bool(derived_failures)} (count={len(derived_failures)})",
        )

    def _tallies(cand: str, rival: str, prefix: str) -> tuple[int, int, int]:
        sub = [
            c
            for c in primary_calls
            if c["cand"] == cand
            and c["rival"] == rival
            and str(c["suite"]).startswith(prefix)
            and c["metric"] in HEADLINE_METRICS
        ]
        return (
            sum(1 for c in sub if c["call"] == "WIN"),
            sum(1 for c in sub if c["call"] == "LOSS"),
            len(sub),
        )

    k4_a_w, k4_a_l, k4_a_n = _tallies("e39_k4v4_int4", "e38_int8_kv", "attn_")
    k4_l_w, k4_l_l, k4_l_n = _tallies("e39_k4v4_int4", "e38_int8_kv", "layer_")
    k8_a_w, k8_a_l, k8_a_n = _tallies("e39_k8v4_hybrid", "e38_int8_kv", "attn_")
    k8_l_w, k8_l_l, k8_l_n = _tallies("e39_k8v4_hybrid", "e38_int8_kv", "layer_")

    k4_fp16_lat = [
        c
        for c in primary_calls
        if c["cand"] == "e39_k4v4_int4"
        and c["rival"] == "fp16_gqa_shared"
        and c["metric"] in HEADLINE_METRICS
    ]
    k8_fp16_lat = [
        c
        for c in primary_calls
        if c["cand"] == "e39_k8v4_hybrid"
        and c["rival"] == "fp16_gqa_shared"
        and c["metric"] in HEADLINE_METRICS
    ]
    k4_fp16_all_lat = all(c["call"] == "WIN" for c in k4_fp16_lat)
    k8_fp16_all_lat = all(c["call"] == "WIN" for c in k8_fp16_lat)
    k4_fp16_all3 = sum(
        1
        for c in primary_calls
        if c["cand"] == "e39_k4v4_int4"
        and c["rival"] == "fp16_gqa_shared"
        and c["call"] == "WIN"
    )
    k8_fp16_all3 = sum(
        1
        for c in primary_calls
        if c["cand"] == "e39_k8v4_hybrid"
        and c["rival"] == "fp16_gqa_shared"
        and c["call"] == "WIN"
    )

    t4 = recomputed_tiers["e39_k4v4_int4"]
    t8 = recomputed_tiers["e39_k8v4_hybrid"]
    k4_acc_ok = bool(t4["passes_high_fidelity_4bit_0995"]) and bool(
        t4["passes_stress_competing_0990"]
    )
    k8_acc_ok = bool(t8["passes_high_fidelity_4bit_0995"]) and bool(
        t8["passes_stress_competing_0990"]
    )

    if derived_failures or len(primary_calls) != EXPECTED_PRIMARY_CELLS:
        derived_verdict = "E39_REJECTED_FAIL_CLOSED"
    elif (
        k4_acc_ok
        and k4_a_l == 0
        and k4_l_l == 0
        and k4_a_w >= 24
        and k4_l_w >= 20
        and k4_fp16_all_lat
    ):
        derived_verdict = "E39_K4V4_FULL_WIN"
    elif (
        (not k4_acc_ok)
        and k8_acc_ok
        and k8_a_l == 0
        and k8_l_l == 0
        and k8_a_w >= 20
        and k8_l_w >= 16
        and k8_fp16_all_lat
    ):
        derived_verdict = "E39_K8V4_HYBRID_CHAMPION_K4V4_ACCURACY_LIMITED"
    elif (k4_a_l == 0 and k4_l_l == 0 and k4_a_w >= 16 and k4_fp16_all_lat) or (
        k8_a_l == 0 and k8_l_l == 0 and k8_a_w >= 16 and k8_fp16_all_lat
    ):
        derived_verdict = "E39_SPEED_WIN_WITH_4BIT_ACCURACY_TRADEOFF"
    elif (k4_a_w + k4_l_w > k4_a_l + k4_l_l) or (k8_a_w + k8_l_w > k8_a_l + k8_l_l):
        derived_verdict = "E39_PARTIAL_OR_PARITY"
    else:
        derived_verdict = "E38_REMAINS_CHAMPION"

    stored_verdict = str(doc["verdict"])
    if stored_verdict != derived_verdict:
        _fail(
            "VERDICT_MISMATCH",
            f"receipt verdict={stored_verdict!r} contradicts recomputed {derived_verdict!r} "
            f"(k4v4 vs e38: attn={k4_a_w}/{k4_a_n} win {k4_a_l} loss, "
            f"layer={k4_l_w}/{k4_l_n} win {k4_l_l} loss; "
            f"k8v4 vs e38: attn={k8_a_w}/{k8_a_n} win {k8_a_l} loss, "
            f"layer={k8_l_w}/{k8_l_n} win {k8_l_l} loss; "
            f"correctness_failures={len(derived_failures)})",
        )

    if derived_failures:
        holds.add("CORRECTNESS_GATES_FAILED")
    if k4_fp16_all3 != 90 or k8_fp16_all3 != 90:
        holds.add("PERFORMANCE_NOT_90_OF_90_VS_FP16")
    if k4_a_l > 0 or k4_l_l > 0 or k8_a_l > 0 or k8_l_l > 0:
        holds.add("PERFORMANCE_LOSS_VS_E38")
    if derived_verdict != "E39_K4V4_FULL_WIN":
        holds.add("RECEIPT_VERDICT_NOT_E39_K4V4_FULL_WIN")

    k4_128k_walls = [
        float(recomputed_arm_means["layer_128k"][m]["e39_k4v4_int4"]["wall_ms"])
        for m in M_SWEEP
    ]
    k4_128k_toks = [
        float(recomputed_arm_means["layer_128k"][m]["e39_k4v4_int4"]["tok_s_32L"])
        for m in M_SWEEP
    ]

    def _opt_round(val: float) -> float | None:
        return round(val, 6) if math.isfinite(val) else None

    return {
        "total_blocks": total_blocks,
        "total_arm_trials": total_trials,
        "total_timed_iterations": total_timed_iters,
        "measurement_temp_c_min": meas_temp_min,
        "measurement_temp_c_max": meas_temp_max,
        "power_capped_blocks": power_capped_blocks,
        "thermally_throttled_blocks": thermally_throttled_blocks,
        "single_blocks_gap_gt_2pct": blocks_gap_gt_2pct,
        "max_trial_wall_vs_event_gap_pct": round(max_trial_wall_event_gap_pct, 6),
        "max_block_wall_vs_event_gap_pct": round(max_block_wall_event_gap_pct, 6),
        "primary_cells_total": len(primary_calls),
        "secondary_cells_total": len(secondary_calls),
        "direct_k4v4_vs_k8v4_cells_total": len(direct_k4_vs_k8_calls),
        "k4v4_vs_e38_attn_lat_wins": k4_a_w,
        "k4v4_vs_e38_attn_lat_losses": k4_a_l,
        "k4v4_vs_e38_attn_lat_total": k4_a_n,
        "k4v4_vs_e38_layer_lat_wins": k4_l_w,
        "k4v4_vs_e38_layer_lat_losses": k4_l_l,
        "k4v4_vs_e38_layer_lat_total": k4_l_n,
        "k8v4_vs_e38_attn_lat_wins": k8_a_w,
        "k8v4_vs_e38_attn_lat_losses": k8_a_l,
        "k8v4_vs_e38_attn_lat_total": k8_a_n,
        "k8v4_vs_e38_layer_lat_wins": k8_l_w,
        "k8v4_vs_e38_layer_lat_losses": k8_l_l,
        "k8v4_vs_e38_layer_lat_total": k8_l_n,
        "k4v4_vs_fp16_primary_wins": k4_fp16_all3,
        "k8v4_vs_fp16_primary_wins": k8_fp16_all3,
        "min_k4v4_vs_fp16_bootstrap_lcb95": _opt_round(min_k4_fp16_lcb95),
        "min_k4v4_vs_fp16_3seed_27_bootstrap_lcb95": _opt_round(min_k4_fp16_27_lcb95),
        "min_k4v4_vs_fp16_student_t_ci95_lo": _opt_round(min_k4_fp16_t_lo),
        "min_k8v4_vs_fp16_bootstrap_lcb95": _opt_round(min_k8_fp16_lcb95),
        "min_k8v4_vs_fp16_3seed_27_bootstrap_lcb95": _opt_round(min_k8_fp16_27_lcb95),
        "min_k8v4_vs_fp16_student_t_ci95_lo": _opt_round(min_k8_fp16_t_lo),
        "min_k4v4_vs_e38_layer_bootstrap_lcb95": _opt_round(min_k4_e38_layer_lcb95),
        "min_k4v4_vs_e38_layer_3seed_27_bootstrap_lcb95": _opt_round(
            min_k4_e38_layer_27_lcb95
        ),
        "min_k4v4_vs_e38_layer_student_t_ci95_lo": _opt_round(min_k4_e38_layer_t_lo),
        "min_k4v4_vs_e38_attn_win_bootstrap_lcb95": _opt_round(
            min_k4_e38_attn_win_lcb95
        ),
        "min_k4v4_vs_e38_attn_win_3seed_27_bootstrap_lcb95": _opt_round(
            min_k4_e38_attn_win_27_lcb95
        ),
        "min_k4v4_vs_e38_attn_win_student_t_ci95_lo": _opt_round(
            min_k4_e38_attn_win_t_lo
        ),
        "max_unweighted_6block_vs_3seed_gap_pct": round(max_6v3_gap_pct, 4),
        "max_unweighted_6block_vs_3seed_gap_cell": max_6v3_gap_cell,
        "raw_counter_energy_wins_vs_fp16_k4v4": raw_counter_wins_fp16_by_cand[
            "e39_k4v4_int4"
        ],
        "raw_counter_energy_total_vs_fp16_k4v4": raw_counter_total_fp16_by_cand[
            "e39_k4v4_int4"
        ],
        "raw_counter_energy_wins_vs_fp16_k8v4": raw_counter_wins_fp16_by_cand[
            "e39_k8v4_hybrid"
        ],
        "raw_counter_energy_total_vs_fp16_k8v4": raw_counter_total_fp16_by_cand[
            "e39_k8v4_hybrid"
        ],
        "derived_receipt_verdict": derived_verdict,
        "correctness_failures_count": len(derived_failures),
        "scaling_128k_summary": {
            "k4v4_128k_layer_wall_ms_min": round(min(k4_128k_walls), 4),
            "k4v4_128k_layer_wall_ms_max": round(max(k4_128k_walls), 4),
            "k4v4_128k_layer_tok_s_32l_min": round(min(k4_128k_toks), 1),
            "k4v4_128k_layer_tok_s_32l_max": round(max(k4_128k_toks), 1),
            "k4v4_32k_layer_m16_tok_s_32l": round(
                float(
                    recomputed_arm_means["layer_32k"][16]["e39_k4v4_int4"]["tok_s_32L"]
                ),
                1,
            ),
            "k4v4_64k_layer_m16_tok_s_32l": round(
                float(
                    recomputed_arm_means["layer_64k"][16]["e39_k4v4_int4"]["tok_s_32L"]
                ),
                1,
            ),
            "k4v4_128k_over_32k_layer_ratio_min": round(min(k4_layer_128_over_32), 4),
            "k4v4_128k_over_32k_layer_ratio_max": round(max(k4_layer_128_over_32), 4),
        },
        "worst_timed_errors": worst_timed,
        "attn_table_rows": attn_table_rows,
        "layer_table_rows": layer_table_rows,
        "primary_cells": primary_calls,
        "raw_counter_energy_sensitivity_non_wins_vs_fp16": raw_counter_non_wins_vs_fp16,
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
    """Validate an E39 receipt and independently re-derive all 720 blocks and 360+ paired cells.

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
    derived_failures: list[str] = []

    if admitted["simulation_only"] is not False:
        holds.add("E39_SIMULATED_RECEIPT_IS_NOT_EVIDENCE")
    if admitted["status"] != "COMPLETE":
        holds.add("RECEIPT_STATUS_NOT_COMPLETE")

    hardware_summary, kernel_summary = _verify_hardware_and_build(
        admitted, holds, flags, derived_failures
    )
    footprint_summary = _verify_memory_footprint(
        admitted, reported_vram_mib=int(hardware_summary["memory_total_mib"])
    )
    scheduled_blocks = _verify_block_order(admitted)
    controls_summary, recomputed_tiers = _verify_controls_and_prechecks(
        admitted, holds, derived_failures
    )
    trials_summary = _verify_trials_and_rederive(
        admitted,
        holds,
        flags,
        derived_failures,
        recomputed_tiers,
        energy_is_fallback=bool(hardware_summary["energy_is_fallback"]),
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
            "rademacher_mask_u32": list(EXPECTED_RADEMACHER_MASK_U32),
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
        "memory_footprint": footprint_summary,
        "kernels": kernel_summary,
        "controls": controls_summary,
        "performance": trials_summary,
        "caveats": list(CAVEATS),
    }
    report["report_sha256"] = canonical_sha256(report, "report_sha256")
    return report


def validate_bundled_e39(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Load and verify the bundled Bundle 11 E39 receipt + script with all digests pinned."""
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
    """Compact human-readable summary of an E39 validation report."""
    perf = report["performance"]
    ctrl = report["controls"]
    acc = ctrl["accuracy_stress_suite"]
    ts = acc["tier_summary"]
    top8 = ctrl["pre_timing_top8_softmax_mass_by_length"]
    dig = report["digests"]
    env = report["envelope"]
    hw = report["hardware"]
    kern = report["kernels"]
    sc128 = perf["scaling_128k_summary"]
    fp128 = report["memory_footprint"]["context_128k"]["e39_k4v4_int4"]
    lines = [
        (
            f"SILICON E39-SIGNFWHT-INT4-KV-128K {report['verdict']} [{report['mode']}] "
            f"receipt_verdict={env['derived_receipt_verdict']}"
        ),
        (
            f"K4V4 vs E38 latency: attn={perf['k4v4_vs_e38_attn_lat_wins']}/{perf['k4v4_vs_e38_attn_lat_total']} "
            f"WIN ({perf['k4v4_vs_e38_attn_lat_losses']} LOSS), "
            f"layer={perf['k4v4_vs_e38_layer_lat_wins']}/{perf['k4v4_vs_e38_layer_lat_total']} "
            f"WIN ({perf['k4v4_vs_e38_layer_lat_losses']} LOSS) | "
            f"K8V4 vs E38: attn={perf['k8v4_vs_e38_attn_lat_wins']}/{perf['k8v4_vs_e38_attn_lat_total']} WIN, "
            f"layer={perf['k8v4_vs_e38_layer_lat_wins']}/{perf['k8v4_vs_e38_layer_lat_total']} WIN"
        ),
        (
            f"Paired vs FP16-GQA: K4V4={perf['k4v4_vs_fp16_primary_wins']}/90 WIN "
            f"(min 10k-boot LCB95={perf['min_k4v4_vs_fp16_bootstrap_lcb95']}x, "
            f"3-seed 27-boot={perf['min_k4v4_vs_fp16_3seed_27_bootstrap_lcb95']}x, "
            f"Student-t={perf['min_k4v4_vs_fp16_student_t_ci95_lo']}x, "
            f"raw NVML={perf['raw_counter_energy_wins_vs_fp16_k4v4']}/{perf['raw_counter_energy_total_vs_fp16_k4v4']}) | "
            f"K8V4={perf['k8v4_vs_fp16_primary_wins']}/90 WIN "
            f"(min 10k-boot LCB95={perf['min_k8v4_vs_fp16_bootstrap_lcb95']}x)"
        ),
        (
            f"128K Layer (L=131,072): K4V4 wall={sc128['k4v4_128k_layer_wall_ms_min']}-"
            f"{sc128['k4v4_128k_layer_wall_ms_max']} ms, "
            f"32L tok/s={sc128['k4v4_128k_layer_tok_s_32l_min']}-"
            f"{sc128['k4v4_128k_layer_tok_s_32l_max']} "
            f"(M=16 32K/64K/128K={sc128['k4v4_32k_layer_m16_tok_s_32l']}/"
            f"{sc128['k4v4_64k_layer_m16_tok_s_32l']}/{sc128['k4v4_128k_layer_tok_s_32l_max']}), "
            f"32L footprint={fp128['projected_32L_total_gib']:.3f} GiB "
            f"({fp128['pct_of_reported_t4_vram']:.2f}% of {hw['memory_total_mib']} MiB VRAM; "
            f"KV={fp128['kv_32L_gib']:.3f} GiB, fits_16GB={fp128['fits_16gb_t4_32L_est']})"
        ),
        (
            f"Accuracy & Ablations: K4V4 core={ts['e39_k4v4_int4']['min_core_cosine']:.6f} "
            f"hard={ts['e39_k4v4_int4']['hard_competing_cosine']:.6f} | "
            f"K8V4 core={ts['e39_k8v4_hybrid']['min_core_cosine']:.6f} "
            f"hard={ts['e39_k8v4_hybrid']['hard_competing_cosine']:.6f} | "
            f"norot_k4={acc['ablation_norot_k4v4_hard_cosine']:.6f}, "
            f"plain_fwht_k4={acc['ablation_plain_fwht_k4v4_outlier_cosine']:.6f}, "
            f"deq_equiv={acc['kernel_dequant_equiv_checks']}/8 (max_rel_l2={acc['kernel_dequant_equiv_max_rel_l2']})"
        ),
        (
            f"Pre-timing top-8 attn mass: 32K={top8['32k']['min_pct']:.1f}-{top8['32k']['max_pct']:.1f}%, "
            f"64K={top8['64k']['min_pct']:.1f}-{top8['64k']['max_pct']:.1f}%, "
            f"128K={top8['128k']['min_pct']:.1f}-{top8['128k']['max_pct']:.1f}%"
        ),
        (
            f"Trials: {perf['total_arm_trials']} arm trials, {perf['total_blocks']} blocks, "
            f"{perf['total_timed_iterations']} timed iters; "
            f"max trial gap={perf['max_trial_wall_vs_event_gap_pct']}% "
            f"(single-block max={perf['max_block_wall_vs_event_gap_pct']}%); "
            f"GPU={hw['gpu_name']} ({hw['power_limit_w']} W)"
        ),
        (
            f"Kernels: {kern['ptxas_zero_spill_entries']}/{kern['ptxas_entries_checked']} "
            f"PTXAS entries zero-spill (spills={kern['total_spill_bytes']}B, "
            f"stack={kern['total_stack_bytes']}B); "
            f"{kern['runtime_zero_local_kernels']}/{kern['runtime_kernels_checked']} "
            f"queried runtime kernels local_bytes==0 ({kern['all_kernels_local_bytes_zero']})"
        ),
        (
            f"Controls: positive_pass={ctrl['positive_controls_pass']} "
            f"(KV4={ctrl['e39_kv4_tile_pack_unpack_exact']}/{ctrl['e39_kv4_tile_cases']}, "
            f"W4_LOP3={ctrl['e37_w4_lop3_unpack_exact']}/{ctrl['e37_w4_lop3_cases']}, "
            f"INT8={ctrl['e36_int8_unpack_exact']}/{ctrl['e36_int8_unpack_cases']}), "
            f"prechecks={ctrl['pre_timing_arm_checks']}, "
            f"neg_rejected={ctrl['negative_controls_rejected']}/{ctrl['negative_controls_total']}"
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
    """Render re-derived E39 accuracy, attention, full-layer, footprint, and kernel tables."""
    perf = report["performance"]
    ctrl = report["controls"]
    acc = ctrl["accuracy_stress_suite"]
    kern = report["kernels"]
    fp = report["memory_footprint"]
    hw = report["hardware"]

    lines: list[str] = [
        "#### Suite A — 4-Distribution Real-GPU Stress Suite & Rotation Ablations (`L = 32,768`, `M = 4`, vs Exact FP32 Attention)",
        "",
        (
            "| Distribution (`top8` mass) | Variant | Cosine | Rel L2 | Max Abs Err | "
            "Max Logit Err (H0) | Softmax L1 (H0) | Kernel vs Deq FP32 (H0 Rel L2) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in acc["stress_table_rows"]:
        deq_cell = (
            f"`cos {row['deq_h0_cosine']:.6f}` (`{row['deq_h0_rel_l2']:.8f}`)"
            if row["deq_h0_rel_l2"] is not None
            else "—"
        )
        lines.append(
            f"| `{row['distribution']}` (`{row['top8_softmax_mass']:.4f}`) | `{row['variant']}` | "
            f"`{row['cosine']:.6f}` | `{row['rel_l2_err']:.6f}` | `{row['max_abs_err']:.6f}` | "
            f"`{row['max_logit_err_h0']:.6f}` | `{row['softmax_l1_err_h0']:.6f}` | {deq_cell} |"
        )

    lines.extend(
        [
            "",
            "#### Suite B — Attention Isolation (`attn_32k`, `attn_64k`, `attn_128k`)",
            "",
            (
                "| Suite | `M` | `k4v4` Wall (ms) | `k4v4` Event (ms) | `k4v4` SM Clk (MHz) | "
                "`k4v4` Eff GB/s | `k8v4` Wall (ms) | `e38` Wall (ms) | `fp16` Wall (ms) | "
                "`k4v4` vs `e38` (Call / LCB) | `k8v4` vs `e38` (Call) | "
                "`k4v4` vs `fp16` (LCB) | `k4v4` vs `k8v4` (Call) | Worst `k4v4` Cos |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|",
        ]
    )
    for row in perf["attn_table_rows"]:
        k4_e38 = (
            f"**`{row['k4v4_vs_e38_x']:.4f}×`** (`{row['k4v4_vs_e38_call']}` / `{row['k4v4_vs_e38_lcb95']:.4f}×`)"
            if row["k4v4_vs_e38_call"] == "WIN"
            else f"`{row['k4v4_vs_e38_x']:.4f}×` (`{row['k4v4_vs_e38_call']}` / `{row['k4v4_vs_e38_lcb95']:.4f}×`)"
        )
        k8_e38 = (
            f"**`{row['k8v4_vs_e38_x']:.4f}×`** (`{row['k8v4_vs_e38_call']}`)"
            if row["k8v4_vs_e38_call"] == "WIN"
            else f"`{row['k8v4_vs_e38_x']:.4f}×` (`{row['k8v4_vs_e38_call']}`)"
        )
        k4_k8 = (
            f"**`{row['k4v4_vs_k8v4_x']:.4f}×`** (`{row['k4v4_vs_k8v4_call']}`)"
            if row["k4v4_vs_k8v4_call"] == "WIN"
            else f"`{row['k4v4_vs_k8v4_x']:.4f}×` (`{row['k4v4_vs_k8v4_call']}`)"
        )
        lines.append(
            f"| `{row['suite']}` | `{row['M']}` | `{row['k4v4_wall_ms']:.4f}` | "
            f"`{row['k4v4_event_ms']:.4f}` | `{row['k4v4_sm_clock_mhz']:.1f}` | "
            f"`{row['k4v4_eff_gb_s']:.1f}` | `{row['k8v4_wall_ms']:.4f}` | "
            f"`{row['e38_wall_ms']:.4f}` | `{row['fp16_wall_ms']:.4f}` | "
            f"{k4_e38} | {k8_e38} | "
            f"**`{row['k4v4_vs_fp16_x']:.4f}×`** (`{row['k4v4_vs_fp16_lcb95']:.4f}×`) | "
            f"{k4_k8} | `{row['k4v4_worst_cosine']:.6f}` |"
        )

    lines.extend(
        [
            "",
            "#### Suite C — Full Decode Layer (`layer_32k`, `layer_64k`, `layer_128k`, Pre-Attn & Post-Attn RMSNorm + GQA + SwiGLU)",
            "",
            (
                "| Suite | `M` | `k4v4` Wall (ms) | `k4v4` Event (ms) | `k4v4` 32L tok/s | "
                "`k4v4` 32L mJ/tok | `k4v4` SM Clk (MHz) | `k8v4` Wall (ms) | `e38` Wall (ms) | "
                "`fp16` Wall (ms) | `k4v4` vs `e38` (Call / LCB) | `k8v4` vs `e38` (Call) | "
                "`k4v4` vs `fp16` (LCB / ClkAdj) | `k4v4` mJ vs `e38` (Call) | Worst `k4v4` Cos |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|",
        ]
    )
    for row in perf["layer_table_rows"]:
        k8_e38 = (
            f"**`{row['k8v4_vs_e38_x']:.4f}×`** (`{row['k8v4_vs_e38_call']}`)"
            if row["k8v4_vs_e38_call"] == "WIN"
            else f"`{row['k8v4_vs_e38_x']:.4f}×` (`{row['k8v4_vs_e38_call']}`)"
        )
        mj_e38 = (
            f"**`{row['k4v4_mj_vs_e38_x']:.4f}×`** (`{row['k4v4_mj_vs_e38_call']}`)"
            if row["k4v4_mj_vs_e38_call"] == "WIN"
            else f"`{row['k4v4_mj_vs_e38_x']:.4f}×` (`{row['k4v4_mj_vs_e38_call']}`)"
        )
        lines.append(
            f"| `{row['suite']}` | `{row['M']}` | `{row['k4v4_wall_ms']:.4f}` | "
            f"`{row['k4v4_event_ms']:.4f}` | `{row['k4v4_tok_s_32L']:.1f}` | "
            f"`{row['k4v4_mj_per_tok_32L']:.2f}` | `{row['k4v4_sm_clock_mhz']:.1f}` | "
            f"`{row['k8v4_wall_ms']:.4f}` | `{row['e38_wall_ms']:.4f}` | "
            f"`{row['fp16_wall_ms']:.4f}` | "
            f"**`{row['k4v4_vs_e38_x']:.4f}×`** (`{row['k4v4_vs_e38_call']}` / `{row['k4v4_vs_e38_lcb95']:.4f}×`) | "
            f"{k8_e38} | "
            f"**`{row['k4v4_vs_fp16_x']:.4f}×`** (`{row['k4v4_vs_fp16_lcb95']:.4f}×` / `{row['k4v4_vs_fp16_clk_adj_x']:.3f}×`) | "
            f"{mj_e38} | `{row['k4v4_worst_cosine']:.6f}` |"
        )

    lines.extend(
        [
            "",
            (
                "#### Projected 32-Layer Memory Footprint "
                f"(`Llama-3-8B`, Reported T4 VRAM `{hw['memory_total_mib']:,} MiB` = "
                f"`{hw['memory_total_mib'] / 1024.0:.1f} GiB`, Headroom `< 14.5 GiB`)"
            ),
            "",
            (
                "| Context | Arm | Weights (1L) | KV Cache (1L) | Total (1L) | "
                f"KV Cache (32L) | Projected 32L Total | % of {hw['memory_total_mib']:,} MiB VRAM | "
                "KV vs FP16 | KV vs E38 | Fits T4? |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for tag in SEQ_TAGS:
        ckey = f"context_{tag}"
        for arm in ALL_ARMS:
            finfo = fp[ckey][arm]
            fits = "**Yes**" if finfo["fits_16gb_t4_32L_est"] else "No (OOM)"
            lines.append(
                f"| `{tag.upper()}` | `{arm}` | `{finfo['weights_1L_mib']:.2f} MiB` | "
                f"`{finfo['kv_cache_1L_mib']:.2f} MiB` | `{finfo['total_1L_mib']:.2f} MiB` | "
                f"`{finfo['kv_32L_gib']:.3f} GiB` | `{finfo['projected_32L_total_gib']:.3f} GiB` | "
                f"`{finfo['pct_of_reported_t4_vram']:.2f}%` | "
                f"`{finfo['kv_compression_vs_fp16']:.3f}×` | "
                f"`{finfo['kv_compression_vs_e38_int8']:.3f}×` | {fits} |"
            )

    lines.extend(
        [
            "",
            (
                "#### E39 Runtime Launch Plan & Spill Verification ("
                f"`{kern['ptxas_zero_spill_entries']}/{kern['ptxas_entries_checked']}` PTXAS + "
                f"`{kern['runtime_zero_local_kernels']}/{kern['runtime_kernels_checked']}` "
                "Runtime Kernels Zero Spill)"
            ),
            "",
            "| Arm | `M` | Attention Kernel | Splits | CTAs | Waves | Layer Launches | Spill-Free |",
            "|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for mname in PLAN_ARMS:
        for m in M_SWEEP:
            entry = kern["plan"][mname][str(m)]
            lines.append(
                f"| `{mname}` | `{m}` | `{entry['attn_kernel']}` | `{entry['num_splits']}` | "
                f"`{entry['ctas']}` | `{entry['waves']:.2f}` | `{entry['layer_launches']}` | "
                f"`{str(entry['spill_free']).lower()}` |"
            )

    lines.extend(
        [
            "",
            (
                "#### E39 Queried Runtime Kernels ("
                f"`{kern['e39_runtime_zero_local_kernels']}/{kern['e39_runtime_kernels_total']}` "
                "Zero `local_bytes`)"
            ),
            "",
            "| Kernel | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    e39_rt: dict[str, Row] = {}
    for tbl_key in ("e39_k8v4_hybrid", "e39_k4v4_int4"):
        e39_rt.update(kern["runtime_kernel_tables"][tbl_key])
    for kname, kinfo in kern["runtime_kernel_tables"]["layer_kernels"].items():
        if kname.startswith("e39_"):
            e39_rt[kname] = kinfo
    for kname in sorted(e39_rt):
        kinfo = e39_rt[kname]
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
    temp = f".silicon-e39-report-{secrets.token_hex(12)}.tmp"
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
            "Validate a SILICON E39 SignFWHT128 INT4 KV-Cache & 128K Tesla T4 (sm_75) "
            "receipt and independently re-derive all 720 blocks and 360+ paired cells."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help=(
            "validate the bundled Bundle 11 receipt & script with all four canonical "
            "SHA-256 digests immutably locked (rejects --expected-*, --receipt, "
            "--script, and --no-script overrides)"
        ),
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to E39 receipt JSON (default: bundled Bundle 11 receipt)",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="path to E39 benchmark script for script_sha256 & CUDA_SRC check (default: bundled script)",
    )
    parser.add_argument(
        "--no-script",
        action="store_true",
        help="skip on-disk benchmark script SHA-256 and CUDA_SRC AST verification",
    )
    parser.add_argument(
        "--expected-receipt-file-sha256",
        help="pin expected 64-hex SHA-256 of the raw receipt file bytes",
    )
    parser.add_argument(
        "--expected-receipt-sha256",
        help="pin expected 64-hex internal canonical receipt_sha256 self-seal",
    )
    parser.add_argument(
        "--expected-script-sha256",
        help="pin expected 64-hex SHA-256 of the benchmark script",
    )
    parser.add_argument(
        "--expected-cuda-source-sha256",
        help="pin expected 64-hex SHA-256 of the embedded CUDA_SRC string",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "summary"),
        default=None,
        help="output format (default: json)",
    )
    parser.add_argument(
        "--json",
        dest="as_json_flag",
        action="store_true",
        help="shorthand for --format json",
    )
    parser.add_argument(
        "--out",
        help="atomically write the JSON report to this path",
    )
    args = parser.parse_args(argv)

    if args.as_json_flag and args.format not in (None, "json"):
        parser.error("--json cannot be combined with --format markdown or summary")
    fmt = args.format if args.format is not None else "json"

    if args.no_script and args.script is not None:
        parser.error("--no-script cannot be combined with --script")

    if args.archived:
        overrides = [
            flag
            for flag, present in (
                ("--receipt", args.receipt is not None),
                ("--script", args.script is not None),
                ("--no-script", bool(args.no_script)),
                (
                    "--expected-receipt-file-sha256",
                    args.expected_receipt_file_sha256 is not None,
                ),
                ("--expected-receipt-sha256", args.expected_receipt_sha256 is not None),
                ("--expected-script-sha256", args.expected_script_sha256 is not None),
                (
                    "--expected-cuda-source-sha256",
                    args.expected_cuda_source_sha256 is not None,
                ),
            )
            if present
        ]
        if overrides:
            parser.error(
                f"--archived/--pinned is immutably locked and cannot be combined with "
                f"{', '.join(overrides)}"
            )
        receipt_path = default_receipt_path()
        script_path: Path | None = default_script_path()
        expected_file_sha: str | None = EXPECTED_RECEIPT_FILE_SHA256
        expected_seal_sha: str | None = EXPECTED_RECEIPT_SHA256
        expected_script_sha: str | None = EXPECTED_SCRIPT_SHA256
        expected_cuda_sha: str | None = EXPECTED_CUDA_SOURCE_SHA256
    else:
        receipt_path = (
            args.receipt if args.receipt is not None else default_receipt_path()
        )
        script_path = (
            None
            if args.no_script
            else (args.script if args.script is not None else default_script_path())
        )
        expected_file_sha = args.expected_receipt_file_sha256
        expected_seal_sha = args.expected_receipt_sha256
        expected_script_sha = args.expected_script_sha256
        expected_cuda_sha = args.expected_cuda_source_sha256

    as_json = fmt == "json"
    published: tuple[int, int] | None = None

    try:
        input_paths: list[Path] = [receipt_path]
        doc, receipt_file_sha, receipt_id = load_receipt(receipt_path)
        input_ids: list[tuple[int, int]] = [receipt_id]

        script_sha: str | None = None
        cuda_sha: str | None = None
        if script_path is not None:
            input_paths.append(script_path)
            script_sha, cuda_sha, script_id = load_script_digests(script_path)
            input_ids.append(script_id)

        report = validate_receipt(
            doc,
            receipt_file_sha256=receipt_file_sha,
            expected_receipt_file_sha256=expected_file_sha,
            expected_receipt_sha256=expected_seal_sha,
            script_sha256_actual=script_sha,
            expected_script_sha256=expected_script_sha,
            cuda_source_sha256_actual=cuda_sha,
            expected_cuda_source_sha256=expected_cuda_sha,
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
