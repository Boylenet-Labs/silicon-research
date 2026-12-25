"""SILICON E38: Zero-spill fused RMSNorm + W4A16 QKV/SwiGLU & 64K scaling validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -O``-safe) validator for the Operation SILICON E38 Tesla T4 (``sm_75``)
head-to-head benchmark receipt covering both 32K (``layer_32k``, ``L = 32,768``) and
64K (``layer_64k``, ``L = 65,536``) Llama-3-8B decode layers with pre-attention and
post-attention RMSNorm.

What this module independently verifies without trusting ``summary`` or stored pass flags:
  * Exact SHA-256 of the raw receipt file, internal canonical ``receipt_sha256`` self-seal,
    and exact SHA-256 of the frozen benchmark script and its statically AST-extracted
    ``CUDA_SRC`` string (never executing code; enforces a hardened static AST guard
    rejecting rebinding, mutation, shadowing including PEP 695 ``TypeVar``/``ParamSpec``/
    ``TypeVarTuple``/``TypeAlias``, ``MatchStar``/``MatchMapping``, ``ast.arg``,
    ``Nonlocal``/``Global``, wildcard imports, ``globals()``/``locals()``/``vars()``
    aliasing or mutation including ``popitem()`` and ``__ior__``, ``__main__``/
    ``operator``/``builtins``/``importlib``/``inspect``/``gc`` imports,
    ``from sys import _getframe`` / ``sys.modules``, ``.CUDA_SRC`` attribute Store/Del,
    ``__setattr__``/``__delattr__``, and non-constant ``getattr`` outside the proven-safe
    static ``ctypes.CDLL`` signature-table binding idiom — paired with cryptographic
    ``EXPECTED_SCRIPT_SHA256`` pinning in ``--pinned`` mode).
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict finite float & int64 parsing (rejecting ``NaN``/``Infinity``/overflow floats
    such as ``1e400`` and bool-as-int), unpaired-surrogate rejection, and zero watt
    credit (``fleet_watt_credit_w == 0.0``, no other ``*credit*`` fields).
  * Complete schema, hardware (Tesla T4 ``sm_75`` pinned to ``70.0 W +- 0.5 W``),
    footprint, and protocol verification: all 3 seeds (``42``, ``137``, ``2026``), all
    5 ``M`` values (``1, 2, 4, 8, 16``), both suites (``layer_32k`` 5 arms, ``layer_64k``
    4 arms), all 270 randomized forward-then-reverse blocks, deterministic ``block_order``
    reconstruction, exact memory footprint recomputation (``7.41 GiB`` projected 32L at
    64K vs ``21.00``/``45.00 GiB`` FP16 OOM), and zero register spills with zero
    default-0 fallbacks across all 39/39 pinned ``nvcc``/``ptxas`` entries (explicit
    integer ``0`` for ``stack_bytes``, ``spill_store_bytes``, ``spill_load_bytes``) and
    all 31/31 queried runtime ``kernel_facts`` kernels (5 E36 + 14 E37 + 12 E38,
    ``local_bytes == 0``, E36 attention ``16,640 B`` SMEM).
  * Independent re-verification of all positive controls (``128/128`` W4 LOP3 unpack,
    ``1024/1024`` E36 INT8 unpack, ``0`` wrong bias, Hadamard identity, INT8 KV roundtrip,
    1-warp CUDA FWHT128 Q-rot/KV-INT8, standalone CUDA RMSNorm), all 135 arm + 30 direct
    E38-vs-E37 + 90 component equivalence pre-timing checks, all 75/75 negative controls
    (re-evaluating gates against raw control metrics), per-block ``energy_method`` vs
    ``energy.is_fallback`` consistency, and all 135 timed arm correctness and
    ``wall_vs_event_gap_pct <= 2.0%`` checks.
  * Bottom-up arithmetic recomputation of every trial from its 2 raw blocks, every summary
    statistic from its 3 raw trials, all 20 64K-vs-32K scaling entries, and all 105 paired
    comparisons (30 vs ``e37_fused`` + 75 vs E36/FP16 rivals) plus 35 secondary clock-adj
    comparisons including the exact deterministic 10,000-resample paired bootstrap directly
    from raw ``trials`` and ``blocks``, plus sensitivity diagnostics (6-block vs 3-seed
    gap, exact 27-resample 3-seed bootstrap, paired 3-seed Student-t lower bound, and
    25/25 raw NVML counter energy wins), certifying honest ``E38_PARTIAL_OR_PARITY``
    (``75/75 E38_WIN`` vs E36 & FP16 rivals, ``0`` losses vs E37) or ``E38_BEATS_E37``
    and failing closed on any contradiction, fabricated summary, or flipped verdict.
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
from typing import Any, NoReturn, Protocol, TextIO

__all__ = [
    "ALL_ARMS",
    "BOOTSTRAP_SAMPLES",
    "BUNDLED_DIR_REL",
    "BUNDLED_RECEIPT_REL",
    "BUNDLED_SCRIPT_REL",
    "CAVEATS",
    "EXPECTED_CUDA_SOURCE_SHA256",
    "EXPECTED_E36_KERNELS",
    "EXPECTED_E37_HEADLINE_CELLS",
    "EXPECTED_E37_KERNELS",
    "EXPECTED_E38_KERNELS",
    "EXPECTED_NEGATIVE_CONTROLS",
    "EXPECTED_PRIMARY_CELLS",
    "EXPECTED_PTXAS_ENTRIES",
    "EXPECTED_PTXAS_SYMBOLS",
    "EXPECTED_RECEIPT_FILE_SHA256",
    "EXPECTED_RECEIPT_SHA256",
    "EXPECTED_RIVAL_NON_E37_CELLS",
    "EXPECTED_RUNTIME_KERNELS",
    "EXPECTED_SCRIPT_SHA256",
    "EXPERIMENT_ID",
    "GATES",
    "MAX_WALL_VS_EVENT_GAP_PCT",
    "MIN_COMPONENT_COSINE",
    "MIN_DIRECT_COSINE",
    "MIN_RMSNORM_COSINE",
    "MODE",
    "M_SWEEP",
    "PRIMARY_METRICS",
    "RECEIPT_SCHEMA",
    "REPORT_SCHEMA",
    "SECONDARY_METRIC",
    "SEEDS",
    "SUITES",
    "SUITE_ARMS",
    "SUITE_RIVALS",
    "SUITE_SEQ_LEN",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "ValidationError",
    "bootstrap_geomean_ci",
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
    "validate_bundled_e38",
    "validate_receipt",
    "write_report",
]

REPORT_SCHEMA = "boylenet.silicon.e38.rmsnorm_64k_t4_validator_report.v1"
RECEIPT_SCHEMA = "silicon.e38.fused_rmsnorm_e37_and_64k.v1"
EXPERIMENT_ID = "SILICON-E38-RMSNORM-FUSED-E37-AND-64K-SCALING"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

EXPECTED_SCRIPT_SHA256 = (
    "cde3a09b1100c45978eeb48de1c7809060fbf5d620004f1b706795b0fc270d41"
)
EXPECTED_RECEIPT_FILE_SHA256 = (
    "17005f5ad3d2aa9c800861ee915d3ed31bdba0b7f8bd03ff690c4601ab460eff"
)
EXPECTED_RECEIPT_SHA256 = (
    "af9b8ab0533fa2403c7e84491df0254939d22a5c95dee5683fb8d56e22a52856"
)
EXPECTED_CUDA_SOURCE_SHA256 = (
    "069948c2fd47d6c6a0e2e5de1a24cf397df33113b887ac12bf57b79bcf94ff8a"
)

BUNDLED_DIR_REL = Path("10_colab_t4_fused_rmsnorm_64k_e38")
BUNDLED_RECEIPT_REL = (
    BUNDLED_DIR_REL / "receipts" / "e38_fused_rmsnorm_e37_and_64k_receipt.json"
)
BUNDLED_SCRIPT_REL = BUNDLED_DIR_REL / "scripts" / "e38_fused_rmsnorm_e37_and_64k.py"

MAX_BYTES = 4 << 20  # 4 MiB ceiling for receipt or script files
MAX_DEPTH = 64
MAX_STRING = 4096
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

# Model and protocol constants (pinned to the pre-registered E38 protocol).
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
T4_FITS_LIMIT_GIB = 14.5
T95_DF2 = 4.303
MIN_NOISE_MARGIN = 0.01
MAX_WALL_VS_EVENT_GAP_PCT = 2.0
MIN_TIMED_ITERS_PER_BLOCK = 40
BLOCKS_PER_ARM_PER_SEED = 2
BOOTSTRAP_SAMPLES = 10000
EXPECTED_E36_SMEM_BYTES = 16640
EXPECTED_E36_INT8_UNPACK_CASES = 1024
EXPECTED_E37_W4_LOP3_CASES = 128

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY: tuple[int, int] = (7, 5)
T4_POWER_LIMIT_W = 70.0
T4_POWER_LIMIT_TOL_W = 0.5

SUITES: tuple[str, ...] = ("layer_32k", "layer_64k")
SUITE_SEQ_LEN: dict[str, int] = {"layer_32k": 32768, "layer_64k": 65536}
M_SWEEP: tuple[int, ...] = (1, 2, 4, 8, 16)
SEEDS: tuple[int, ...] = (42, 137, 2026)
ALL_ARMS: tuple[str, ...] = (
    "fp16_baseline",
    "fp16_gqa_shared",
    "e36_int8",
    "e37_fused",
    "e38_fused",
)
SUITE_ARMS: dict[str, tuple[str, ...]] = {
    "layer_32k": (
        "fp16_baseline",
        "fp16_gqa_shared",
        "e36_int8",
        "e37_fused",
        "e38_fused",
    ),
    "layer_64k": (
        "fp16_baseline",
        "fp16_gqa_shared",
        "e37_fused",
        "e38_fused",
    ),
}
SUITE_RIVALS: dict[str, tuple[str, ...]] = {
    "layer_32k": ("e37_fused", "e36_int8", "fp16_gqa_shared", "fp16_baseline"),
    "layer_64k": ("e37_fused", "fp16_gqa_shared", "fp16_baseline"),
}
HEADLINE_METRICS: tuple[str, ...] = ("wall_ms", "event_ms")
PRIMARY_METRICS: tuple[str, ...] = ("wall_ms", "event_ms", "mj_per_tok_32L")
SECONDARY_METRIC = "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"

EXPECTED_BLOCKS_PER_SEED = (
    sum(len(SUITE_ARMS[s]) for s in SUITES) * len(M_SWEEP) * BLOCKS_PER_ARM_PER_SEED
)  # 90
EXPECTED_TOTAL_BLOCKS = len(SEEDS) * EXPECTED_BLOCKS_PER_SEED  # 270
EXPECTED_PRIMARY_CELLS = (
    sum(len(SUITE_RIVALS[s]) for s in SUITES) * len(M_SWEEP) * len(PRIMARY_METRICS)
)  # 105
EXPECTED_RIVAL_NON_E37_CELLS = (
    sum(len([r for r in SUITE_RIVALS[s] if r != "e37_fused"]) for s in SUITES)
    * len(M_SWEEP)
    * len(PRIMARY_METRICS)
)  # 75
EXPECTED_E37_HEADLINE_CELLS = len(SUITES) * len(M_SWEEP) * len(HEADLINE_METRICS)  # 20
EXPECTED_NEGATIVE_CONTROLS = len(SEEDS) * len(M_SWEEP) * 5  # 75

MIN_COMPONENT_COSINE = 0.9999
MIN_RMSNORM_COSINE = 0.99999
MIN_DIRECT_COSINE = 0.995
MAX_HADAMARD_SQ_ERR = 1e-5
MIN_FWHT_Q_ROT_COSINE = 0.99999
MIN_INT8_KV_COSINE = 0.9999

GATES: dict[str, dict[str, float]] = {
    "layer_32k/fp16": {
        "cosine": 0.9999,
        "cosine_without_residual": 0.9999,
        "max_abs_err": 0.02,
        "rel_l2_err": 0.01,
    },
    "layer_32k/quant": {
        "cosine": 0.995,
        "cosine_without_residual": 0.975,
        "max_abs_err": 0.5,
        "rel_l2_err": 0.1,
    },
    "layer_64k/fp16": {
        "cosine": 0.9999,
        "cosine_without_residual": 0.9999,
        "max_abs_err": 0.02,
        "rel_l2_err": 0.01,
    },
    "layer_64k/quant": {
        "cosine": 0.995,
        "cosine_without_residual": 0.975,
        "max_abs_err": 0.5,
        "rel_l2_err": 0.1,
    },
    "component_w4_equivalence": {
        "cosine": 0.9999,
        "max_abs_err": 0.03,
        "rel_l2_err": 0.005,
    },
    "e38_vs_e37_direct": {
        "cosine": 0.995,
        "max_abs_err": 0.55,
        "rel_l2_err": 0.1,
    },
    "fwht128": {
        "cosine": 0.9999,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.003,
    },
    "rmsnorm_standalone": {
        "cosine": 0.99999,
        "max_abs_err": 0.005,
        "rel_l2_err": 0.001,
    },
}

_COMPONENT_W4_NAMES: tuple[str, ...] = (
    "e38_fused_rmsnorm_qkv_vs_fp32_w4",
    "e38_proj_res_rmssq_vs_fp32_w4",
    "e38_fused_rmsnorm_swiglu_vs_fp32_w4",
    "e38_down_proj_res_vs_fp32_w4",
)
_COMPONENT_ALL_NAMES: frozenset[str] = frozenset(
    (
        *_COMPONENT_W4_NAMES,
        "standalone_rmsnorm_vs_fp32",
        "e38_fwht128_q_rot_vs_hadamard",
    )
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
    {"__main__", "operator", "builtins", "importlib", "inspect", "gc"}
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
    }
)
_FORBIDDEN_IMPORT_NAMES: frozenset[str] = frozenset(
    {
        *_FORBIDDEN_DYNAMIC_NAMES,
        *_NS_FUNCS,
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

NEGATIVE_CONTROL_SPECS: dict[str, tuple[str, bool]] = {
    "32k layer with W_o not folded by (I x H)": ("layer_32k/quant", True),
    "64k layer with W_o not folded by (I x H)": ("layer_64k/quant", True),
    "32k layer with negated pre-attn RMSNorm gamma1": ("layer_32k/quant", True),
    "32k layer with 3.5x mis-scaled post-attn RMSNorm gamma2": (
        "layer_32k/quant",
        True,
    ),
    "32k layer with broken RMSNorm eps=50.0 (proves online inv_rms active)": (
        "layer_32k/quant",
        True,
    ),
}

_EXPECTED_PTXAS_SYMBOLS: frozenset[str] = frozenset(
    {
        "_Z20w4a16_simt_m1_kernelPK6__halfPK5uint4S1_PS_ii",
        "_Z21fused_add_fp16_kernelPK6__halfS1_PS_i",
        "_Z22reduce_sk2_fp16_kernelPKfP6__halfi",
        "_Z23e36_unpack_probe_kernelP6__half",
        "_Z24fused_swiglu_fp16_kernelPK6__halfPS_ii",
        "_Z24w4a16_wmma_splitk_kernelPK6__halfPK5uint4S1_Pfiiii",
        "_Z30reduce_splitk_attn_fp16_kernelPKfS0_S0_P6__halfi",
        "_Z30rmsnorm_fp16_standalone_kernelPK6__halfS1_PS_f",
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
        "_ZN3e3832simt_tiledk_m2_bk3584_res_kernelEPK6__halfPK5uint4S2_S2_PS0_ii",
        "_ZN3e3834reduce_splitk_attn_zero_rms_kernelEPKfS1_S1_P6__halfPfii",
    }
)
EXPECTED_PTXAS_SYMBOLS: frozenset[str] = _EXPECTED_PTXAS_SYMBOLS
EXPECTED_PTXAS_ENTRIES = len(_EXPECTED_PTXAS_SYMBOLS)  # 39

_E36_ATTN_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "e36<1,4> 3/SM",
        "e36<1,4> 2/SM",
        "e36<2,2> 3/SM",
        "e36<2,2> 2/SM",
        "e36<4,1> 2/SM",
    }
)
_E37_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "rmsnorm_standalone",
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
_E38_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "e38_simt_rmsnorm_qkv_m1",
        "e38_simt_rmsnorm_qkv_m2",
        "e38_mma_rmsnorm_qkv_s2",
        "e38_fwht128_q_kv_1warp",
        "e38_reduce_splitk_attn_zero_rms",
        "e38_simt_proj_res_rmssq_m1",
        "e38_simt_proj_res_rmssq_m2",
        "e38_reduce_sk2_res_rmssq",
        "e38_simt_rmsnorm_swiglu_m1",
        "e38_simt_rmsnorm_swiglu_m2",
        "e38_mma_rmsnorm_swiglu_s1",
        "e38_simt_tiledk_m2_bk3584_res",
    }
)
EXPECTED_E36_KERNELS: frozenset[str] = _E36_ATTN_KERNEL_NAMES
EXPECTED_E37_KERNELS: frozenset[str] = _E37_KERNEL_NAMES
EXPECTED_E38_KERNELS: frozenset[str] = _E38_KERNEL_NAMES
EXPECTED_RUNTIME_KERNELS = (
    len(_E36_ATTN_KERNEL_NAMES) + len(_E37_KERNEL_NAMES) + len(_E38_KERNEL_NAMES)
)  # 31

EXPECTED_MODEL_CONFIG: dict[str, Any] = {
    "arch": (
        "Llama-3-8B decode layer WITH pre-attn and post-attn RMSNorm, "
        "synthetic weights, 32K & 64K KV cache"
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
        "block_order",
        "burn_in",
        "energy",
        "peak_vram_allocated_gib",
        "summary",
        "scaling_64k_vs_32k",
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
        "triton_version",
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
        "projected_32L_gib",
        "fits_16gb_t4_32L_est",
    }
)

_SCALING_FIELDS = frozenset(
    {
        "wall_ms_64k_over_32k",
        "event_ms_64k_over_32k",
        "mj_per_tok_64k_over_32k",
        "clock_adj_ms_64k_over_32k",
        "tok_s_retention_64k_over_32k",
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
        "75/75 paired wins vs E36 & FP16 rivals, and 0 losses vs E37 (honest "
        "E38_PARTIAL_OR_PARITY under 70 W T4 power cap); it is not a production "
        "deployment approval and grants 0.0 W fleet watt credit."
    ),
    (
        "The internal receipt_sha256 self-seal verifies internal canonical consistency, "
        "not cryptographic GPU execution attestation."
    ),
    (
        "Single-T4 synthetic 32K/64K layer benchmark: includes both pre-attn and "
        "post-attn RMSNorm, omits RoPE and KV-cache append; 32L tok/s, mJ/tok, and "
        "7.41 GiB 64K footprint extrapolate one measured layer x 32, not a 32-layer run."
    ),
    (
        "E38 vs E37 roofline parity: against an optimal float4 L2-resident CUDA RMSNorm "
        "(~13 us total, ~1% of layer), 70 W sw_power_cap throttles SM clocks (485 vs 494 MHz "
        "at M=1 32K) to equalize raw wall time (0.996x-1.003x, TIE). Clock-adjusted ms at "
        "1335 MHz is a secondary estimate and never enters the headline verdict."
    ),
    (
        "Receipt floats are serialized at 6 significant digits (%.6g): cosine 1.000000 "
        "on component checks reflects rounding (max rel L2 up to 0.000815), not bit-exact "
        "equality. Offline gamma folding quantizes W*gamma rather than W alone, yielding "
        "direct E38-vs-E37 cosine >= 0.997359."
    ),
    (
        "Bootstrap dependence & thermal regime: 6 paired forward/reverse blocks derive "
        "from 3 independent seeds (max weighted-3-seed vs unweighted-6-block geomean "
        "discrepancy 0.0751%); sensitivity bounds across all 75 E36/FP16 rival wins "
        "remain strictly above 1.0x (10k-boot LCB95 >= 1.289865x, exact 27-resample "
        "3-seed bootstrap LCB95 >= 1.295302x, paired 3-seed Student-t CI95 lo >= "
        "1.236386x, raw NVML counter deltas retain 25/25 energy wins). Burn-in ran "
        "64C->78C (40.1s, reached_steady_temperature: false) and measurement ran "
        "75C->81C with 270/270 blocks under 70 W sw_power_cap and 0/270 thermal throttles."
    ),
    (
        "Frozen script build_so() uses default-0 dict lookups when summing PTXAS spills; "
        "this validator enforces strict schema presence (zero default-0) across all "
        "39 pinned PTXAS symbols and all 31 queried runtime kernels."
    ),
)


def default_bundle_dir() -> Path:
    """Return the bundled Bundle 10 directory relative to the repository root."""
    return Path(__file__).resolve().parents[2] / BUNDLED_DIR_REL


def default_receipt_path() -> Path:
    """Return the bundled Bundle 10 live T4 receipt path."""
    return Path(__file__).resolve().parents[2] / BUNDLED_RECEIPT_REL


def default_script_path() -> Path:
    """Return the bundled Bundle 10 verbatim benchmark script path."""
    return Path(__file__).resolve().parents[2] / BUNDLED_SCRIPT_REL


class ValidationError(ValueError):
    """A receipt, script, manifest, or output path that must be refused (CLI exit 2)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _fail(code: str, detail: str) -> NoReturn:
    raise ValidationError(code, detail)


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
    """Parse E38 receipt bytes strictly without admitting NaN/Inf or duplicate keys."""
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
    """Read and strictly parse an E38 receipt; return (doc, file_sha256, (st_dev, st_ino))."""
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


def _is_safe_cdll_symbol_getattr(
    call_node: ast.Call, parent_map: Mapping[ast.AST, ast.AST]
) -> bool:
    """Permit non-constant ``getattr(lib, name)`` ONLY for static ctypes.CDLL binding loops.

    Specifically requires:
      * ``call_node`` is ``getattr(lib_var, sym_var)`` with 2 positional Name args, no
        keywords, and is NOT itself immediately called.
      * Inside an enclosing ``FunctionDef`` where ``lib_var`` is assigned uniquely from
        ``ctypes.CDLL(...)`` and never mutated/reassigned.
      * Inside a ``for sym_var, _ in dict_var.items():`` loop in that same function where
        ``dict_var`` is assigned uniquely to a literal ``ast.Dict`` whose keys are all
        safe non-dunder string literals (never ``CUDA_SRC`` or forbidden names) and
        ``dict_var`` is never mutated/reassigned.
    """
    if call_node.keywords or len(call_node.args) != 2:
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

    # Verify loop header: for sym_var, ... in dict_var.items():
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

    # Verify unique safe definitions of lib_var and dict_var inside enclosing_fn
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
    """Extract the unique top-level ``CUDA_SRC`` string literal under a hardened AST guard.

    Never executes code. Rejects rebinding, shadowing (including PEP 695 ``TypeVar``/
    ``ParamSpec``/``TypeVarTuple``/``TypeAlias``, ``MatchStar``, ``MatchMapping``,
    ``ast.arg``, ``Nonlocal``/``Global``), wildcard imports, forbidden module/symbol
    imports (``__main__``, ``operator``, ``builtins``, ``importlib``, ``inspect``,
    ``from sys import _getframe``), ``.CUDA_SRC`` Store/Del attributes, ``__setattr__``/
    ``__delattr__``/``__dict__``/``__globals__``/``sys.modules`` access, non-constant
    ``getattr`` (except the proven-safe static ``ctypes.CDLL`` signature-table binding
    idiom), dynamic string references to ``CUDA_SRC``, and ``globals()``/``locals()``/
    ``vars()`` aliasing or mutation (including ``popitem()`` and ``__ior__``), while
    permitting strictly read-only lookups such as ``globals().get("__file__")`` and
    ``vars(self).values()``. Paired with cryptographic ``EXPECTED_SCRIPT_SHA256`` pinning
    in ``--pinned`` mode.
    """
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
                    f"{path} references forbidden dynamic symbol {node.id} "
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
            if node.attr in _FORBIDDEN_ATTRS:
                _fail(
                    "CUDA_SRC_DYNAMIC_MUTATION",
                    f"{path} accesses forbidden attribute .{node.attr} "
                    f"at line {getattr(node, 'lineno', '?')}",
                )
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and "CUDA_SRC" in node.names:
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} declares global/nonlocal CUDA_SRC at line {node.lineno}",
            )
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == "CUDA_SRC"
        ):
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} shadows CUDA_SRC with definition at line {node.lineno}",
            )
        elif (
            _PEP695_TYPE_PARAM_NODES
            and isinstance(node, _PEP695_TYPE_PARAM_NODES)
            and getattr(node, "name", None) == "CUDA_SRC"
        ):
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} binds CUDA_SRC as PEP 695 type parameter "
                f"at line {getattr(node, 'lineno', '?')}",
            )
        elif (
            _PEP695_TYPE_ALIAS_NODE is not None
            and isinstance(node, _PEP695_TYPE_ALIAS_NODE)
            and isinstance((ta_name := getattr(node, "name", None)), ast.Name)
            and ta_name.id == "CUDA_SRC"
        ):
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} binds CUDA_SRC as PEP 695 TypeAlias "
                f"at line {getattr(node, 'lineno', '?')}",
            )
        elif isinstance(node, ast.arg) and node.arg == "CUDA_SRC":
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} shadows CUDA_SRC as parameter at line {getattr(node, 'lineno', '?')}",
            )
        elif isinstance(node, ast.ExceptHandler) and node.name == "CUDA_SRC":
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} binds CUDA_SRC in except handler at line {node.lineno}",
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if (
                    alias.name == "*"
                    or alias.asname == "CUDA_SRC"
                    or (alias.asname is None and root_mod == "CUDA_SRC")
                ):
                    _fail(
                        "CUDA_SRC_REBOUND",
                        f"{path} imports CUDA_SRC alias at line {node.lineno}",
                    )
                if root_mod in _FORBIDDEN_MODULES:
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} imports forbidden module {alias.name!r} at line {node.lineno}",
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_root = (node.module or "").split(".", 1)[0]
            if mod_root in _FORBIDDEN_MODULES:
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
                if alias.name in _FORBIDDEN_IMPORT_NAMES:
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} imports forbidden symbol {alias.name!r} at line {node.lineno}",
                    )
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name == "CUDA_SRC":
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} binds CUDA_SRC in match pattern at line {getattr(node, 'lineno', '?')}",
            )
        elif isinstance(node, ast.MatchMapping) and node.rest == "CUDA_SRC":
            _fail(
                "CUDA_SRC_REBOUND",
                f"{path} binds CUDA_SRC in match mapping at line {getattr(node, 'lineno', '?')}",
            )
        elif isinstance(node, ast.Constant) and type(node.value) is str:
            if "CUDA_SRC" in node.value:
                _fail(
                    "CUDA_SRC_DYNAMIC_REF",
                    f"{path} contains string reference to CUDA_SRC at line {getattr(node, 'lineno', '?')}",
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
                elif not _is_safe_cdll_symbol_getattr(node, parent_map):
                    _fail(
                        "CUDA_SRC_DYNAMIC_MUTATION",
                        f"{path} uses non-constant getattr() at line {node.lineno}",
                    )

    return cuda_src


def load_script_digests(
    path: str | os.PathLike[str],
) -> tuple[str, str, tuple[int, int]]:
    """Read an E38 benchmark script safely and return (file_sha256, cuda_src_sha256, id)."""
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
def logical_bytes(suite: str, arm: str) -> int:
    """Minimum logical bytes moved per iteration (matching the E38 protocol formula)."""
    if suite not in SUITE_SEQ_LEN:
        _fail("SCHEMA", f"unknown suite {suite!r}")
    if arm not in SUITE_ARMS[suite]:
        _fail("SCHEMA", f"unknown arm {arm!r} for suite {suite!r}")
    seq_len = SUITE_SEQ_LEN[suite]
    int8_kv = 2 * H_KV * seq_len * (HEAD_DIM + 2)
    fp16_kv = 2 * H_KV * seq_len * HEAD_DIM * 2
    n_weights = (
        N_QKV * D_MODEL + D_MODEL * D_MODEL + (2 * D_FF) * D_MODEL + D_MODEL * D_FF
    )
    gamma_bytes = 2 * D_MODEL * 2
    if arm.startswith("fp16"):
        w_bytes = n_weights * 2 + gamma_bytes
        kv = fp16_kv if arm == "fp16_gqa_shared" else fp16_kv * (GQA_G + 1 + GQA_G)
        return kv + w_bytes
    w_bytes = n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + gamma_bytes
    return int8_kv + w_bytes


def _expected_memory_footprint(suite: str, arm: str) -> Row:
    seq_len = SUITE_SEQ_LEN[suite]
    n_weights = (
        N_QKV * D_MODEL + D_MODEL * D_MODEL + (2 * D_FF) * D_MODEL + D_MODEL * D_FF
    )
    gamma_bytes = 2 * D_MODEL * 2
    w_fp16 = n_weights * 2 + gamma_bytes
    w_w4 = n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + gamma_bytes
    fp16_kv = 2 * H_KV * seq_len * HEAD_DIM * 2
    fp16_kv_exp = fp16_kv * GQA_G
    int8_kv = 2 * H_KV * seq_len * (HEAD_DIM + 2)
    if arm == "fp16_baseline":
        w_b, kv_b = w_fp16, fp16_kv_exp
    elif arm == "fp16_gqa_shared":
        w_b, kv_b = w_fp16, fp16_kv
    else:
        w_b, kv_b = w_w4, int8_kv
    tot_1l = w_b + kv_b
    tot_32l_gib = (tot_1l * N_LAYERS) / (1 << 30)
    return {
        "weights_1L_mib": w_b / (1 << 20),
        "kv_cache_1L_mib": kv_b / (1 << 20),
        "total_1L_mib": tot_1l / (1 << 20),
        "projected_32L_gib": tot_32l_gib,
        "fits_16gb_t4_32L_est": tot_32l_gib < T4_FITS_LIMIT_GIB,
    }


def _gate_name(suite: str, arm: str) -> str:
    kind = "fp16" if arm.startswith("fp16") else "quant"
    return f"{suite}/{kind}"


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


def _expected_block_schedule(seed: int) -> list[str]:
    """Deterministically reconstruct the exact forward+reverse block order for ``seed``."""
    rng = random.Random(f"e38-{seed}")
    groups = [(suite, m) for suite in SUITES for m in M_SWEEP]
    rng.shuffle(groups)
    schedule: list[tuple[str, int, str]] = []
    for suite, m in groups:
        order = list(SUITE_ARMS[suite])
        rng.shuffle(order)
        schedule.extend((suite, m, arm) for arm in order)
    schedule.extend(schedule[::-1])
    return [f"{suite} M={m} {arm}" for suite, m, arm in schedule]


def bootstrap_geomean_ci(
    ratios: Sequence[float],
    seed_key: str,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> tuple[float, list[float]]:
    """Deterministic paired bootstrap on geometric mean matching E38 script verbatim."""
    rng = random.Random(f"e38-boot-{seed_key}")
    n = len(ratios)
    if n < 1:
        _fail("SCHEMA", f"empty ratio list for bootstrap {seed_key}")
    logs = tuple(math.log(r) for r in ratios)
    randrange = rng.randrange
    if n == 6:
        sums = [
            logs[randrange(6)]
            + logs[randrange(6)]
            + logs[randrange(6)]
            + logs[randrange(6)]
            + logs[randrange(6)]
            + logs[randrange(6)]
            for _ in range(n_boot)
        ]
    elif n == 3:
        sums = [
            logs[randrange(3)] + logs[randrange(3)] + logs[randrange(3)]
            for _ in range(n_boot)
        ]
    else:
        sums = [sum(logs[randrange(n)] for _ in range(n)) for _ in range(n_boot)]
    sums.sort()
    inv_n = 1.0 / n
    lcb95 = math.exp(sums[int(0.05 * n_boot)] * inv_n)
    lo95 = math.exp(sums[int(0.025 * n_boot)] * inv_n)
    hi95 = math.exp(sums[min(n_boot - 1, int(0.975 * n_boot))] * inv_n)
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
        return "E38_WIN"
    if ci95_hi < 1.0 and geomean <= 1.0 / (1.0 + margin) and max_ratio < 1.0:
        return "E38_LOSS"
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
        (*GATES.keys(), "max_wall_vs_event_gap_pct", "zero_register_spills")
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


def _verify_memory_footprint(doc: Row) -> Row:
    mf_root = _obj(doc["memory_footprint"], frozenset(SUITES), "memory_footprint")
    summary: Row = {}
    for suite in SUITES:
        mf_suite = _obj(
            mf_root[suite], frozenset(SUITE_ARMS[suite]), f"memory_footprint.{suite}"
        )
        suite_out: Row = {}
        for arm in SUITE_ARMS[suite]:
            where = f"memory_footprint.{suite}.{arm}"
            entry = _obj(mf_suite[arm], _FOOTPRINT_FIELDS, where)
            want = _expected_memory_footprint(suite, arm)
            for num_field in (
                "weights_1L_mib",
                "kv_cache_1L_mib",
                "total_1L_mib",
                "projected_32L_gib",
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
            suite_out[arm] = {
                "weights_1L_mib": round(float(want["weights_1L_mib"]), 4),
                "kv_cache_1L_mib": round(float(want["kv_cache_1L_mib"]), 4),
                "total_1L_mib": round(float(want["total_1L_mib"]), 4),
                "projected_32L_gib": round(float(want["projected_32L_gib"]), 4),
                "fits_16gb_t4_32L_est": bool(want["fits_16gb_t4_32L_est"]),
            }
        summary[suite] = suite_out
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
        "triton_version",
        "nvcc_version",
        "python_version",
        "sdpa_backend",
    ):
        _str(hw[field], f"hardware.{field}")
    _int(hw["memory_total_mib"], "hardware.memory_total_mib", 1, 1 << 24)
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
        holds.add("POWER_LIMIT_NOT_70W")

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
    ptxas = _obj(nvcc["ptxas"], _EXPECTED_PTXAS_SYMBOLS, "nvcc_build.ptxas")

    e36_ptxas_count = 0
    e37_ptxas_count = 0
    e38_ptxas_count = 0
    zero_spill_ptxas_count = 0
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
            zero_spill_ptxas_count += 1
        if "e36" in sym and "gqa_int8_mma_stage1_kernel" in sym:
            e36_ptxas_count += 1
            if smem_b != EXPECTED_E36_SMEM_BYTES:
                holds.add("E36_KERNEL_SMEM_MISMATCH")
        if "e37" in sym:
            e37_ptxas_count += 1
        if "e38" in sym:
            e38_ptxas_count += 1

    if e36_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E36 stage-1 attention kernel symbols")
    if e37_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E37 kernel symbols")
    if e38_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E38 kernel symbols")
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
                "e36_attention_kernels",
                "e37_kernels",
                "e38_fused_kernels",
                "plan",
            }
        ),
        "kernel_facts",
    )
    num_sm = _int(kf["num_sm"], "kernel_facts.num_sm", 1, 1024)
    rep_all_local_zero = _bool(
        kf["all_kernels_local_bytes_zero"], "kernel_facts.all_kernels_local_bytes_zero"
    )

    e36_k_obj = _obj(
        kf["e36_attention_kernels"],
        _E36_ATTN_KERNEL_NAMES,
        "kernel_facts.e36_attention_kernels",
    )
    e37_k_obj = _obj(
        kf["e37_kernels"],
        _E37_KERNEL_NAMES,
        "kernel_facts.e37_kernels",
    )
    e38_k_obj = _obj(
        kf["e38_fused_kernels"],
        _E38_KERNEL_NAMES,
        "kernel_facts.e38_fused_kernels",
    )

    parsed_e36_k: dict[str, Row] = {}
    parsed_e37_k: dict[str, Row] = {}
    parsed_e38_k: dict[str, Row] = {}
    calc_all_local_zero = True
    zero_local_runtime_count = 0

    for section, raw_map, dst, check_e36_smem in (
        ("e36_attention_kernels", e36_k_obj, parsed_e36_k, True),
        ("e37_kernels", e37_k_obj, parsed_e37_k, False),
        ("e38_fused_kernels", e38_k_obj, parsed_e38_k, False),
    ):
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
                zero_local_runtime_count += 1
            else:
                calc_all_local_zero = False
            if check_e36_smem and shared_b != EXPECTED_E36_SMEM_BYTES:
                holds.add("E36_KERNEL_SMEM_MISMATCH")
            dst[kname] = {
                "registers": regs,
                "shared_bytes": shared_b,
                "local_bytes": local_b,
                "max_blocks_per_sm": max_blk,
            }

    if rep_all_local_zero != calc_all_local_zero:
        _fail(
            "DERIVED_MISMATCH",
            f"kernel_facts.all_kernels_local_bytes_zero={rep_all_local_zero} "
            f"contradicts recomputed {calc_all_local_zero}",
        )
    if not calc_all_local_zero:
        holds.add("KERNEL_LOCAL_BYTES_NONZERO")

    plan = _obj(kf["plan"], frozenset(str(m) for m in M_SWEEP), "kernel_facts.plan")
    plan_summary: dict[str, Row] = {}
    for m in M_SWEEP:
        where = f"kernel_facts.plan.{m}"
        pentry = _obj(
            plan[str(m)],
            frozenset(
                {
                    "attn_kernel",
                    "num_splits",
                    "ctas",
                    "waves",
                    "e38_launches",
                    "e37_launches",
                    "spill_free",
                }
            ),
            where,
        )
        kname = _str(pentry["attn_kernel"], f"{where}.attn_kernel")
        if kname not in parsed_e36_k:
            _fail("SCHEMA", f"{where} references unknown attn_kernel {kname!r}")
        splits = _int(pentry["num_splits"], f"{where}.num_splits", 1, 1024)
        ctas = _int(pentry["ctas"], f"{where}.ctas", 1, 65536)
        waves = _num(pentry["waves"], f"{where}.waves", _POS_RATIO)
        e38_launches = _int(pentry["e38_launches"], f"{where}.e38_launches", 1, 100)
        e37_launches = _int(pentry["e37_launches"], f"{where}.e37_launches", 1, 100)
        spill_free = _bool(pentry["spill_free"], f"{where}.spill_free")
        if ctas != splits * H_KV:
            _fail("DERIVED_MISMATCH", f"{where}.ctas={ctas}, expected {splits * H_KV}")
        expected_waves = ctas / (num_sm * parsed_e36_k[kname]["max_blocks_per_sm"])
        _check_close(waves, expected_waves, f"{where}.waves", rel_tol=1e-4)
        want_e38_l = 7 if m <= 2 else 9
        want_e37_l = 9 if m <= 2 else 11
        if e38_launches != want_e38_l:
            _fail(
                "SCHEMA",
                f"{where}.e38_launches={e38_launches}, expected {want_e38_l}",
            )
        if e37_launches != want_e37_l:
            _fail(
                "SCHEMA",
                f"{where}.e37_launches={e37_launches}, expected {want_e37_l}",
            )
        expected_spill_free = parsed_e36_k[kname]["local_bytes"] == 0
        if spill_free != expected_spill_free:
            _fail(
                "DERIVED_MISMATCH",
                f"{where}.spill_free={spill_free} contradicts local_bytes",
            )
        if not spill_free:
            holds.add("KERNEL_LOCAL_BYTES_NONZERO")
        plan_summary[str(m)] = {
            "attn_kernel": kname,
            "num_splits": splits,
            "ctas": ctas,
            "waves": waves,
            "e38_launches": e38_launches,
            "e37_launches": e37_launches,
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
            "driver_version": hw["driver_version"],
            "torch_version": hw["torch_version"],
            "triton_version": hw["triton_version"],
            "nvcc_version": hw["nvcc_version"],
            "sdpa_backend": hw["sdpa_backend"],
            "power_limit_w": power_limit_w,
            "energy_source": energy["source"],
            "energy_is_fallback": energy["is_fallback"],
            "burn_in_steady": burn["reached_steady_temperature"],
            "peak_vram_allocated_gib": doc["peak_vram_allocated_gib"],
        },
        {
            "num_sm": num_sm,
            "ptxas_entries_checked": len(ptxas),
            "ptxas_zero_spill_entries": zero_spill_ptxas_count,
            "e36_ptxas_kernels_checked": e36_ptxas_count,
            "e37_ptxas_kernels_checked": e37_ptxas_count,
            "e38_ptxas_kernels_checked": e38_ptxas_count,
            "total_spill_bytes": calc_total_spills,
            "total_stack_bytes": calc_total_stack,
            "all_kernels_local_bytes_zero": calc_all_local_zero,
            "runtime_kernels_checked": (
                len(parsed_e36_k) + len(parsed_e37_k) + len(parsed_e38_k)
            ),
            "runtime_zero_local_bytes_kernels": zero_local_runtime_count,
            "e36_runtime_kernels": len(parsed_e36_k),
            "e37_runtime_kernels": len(parsed_e37_k),
            "e38_runtime_kernels": len(parsed_e38_k),
            "e38_runtime_zero_local_bytes_kernels": sum(
                1 for kinfo in parsed_e38_k.values() if kinfo["local_bytes"] == 0
            ),
            "e36_attention_kernels": parsed_e36_k,
            "e37_kernels": parsed_e37_k,
            "e38_fused_kernels": parsed_e38_k,
            "plan": plan_summary,
        },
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


def _verify_controls_and_prechecks(
    doc: Row,
    holds: set[str],
    derived_failures: list[str],
) -> Row:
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
                "e38_cuda_fwht128_1warp_q_rot",
                "e38_cuda_fwht128_1warp_kv_int8",
                "cuda_rmsnorm_standalone_m16",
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
    fwht_q = _validate_metric_dict(
        pc["e38_cuda_fwht128_1warp_q_rot"],
        "positive_controls.e38_cuda_fwht128_1warp_q_rot",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    fwht_kv = _validate_metric_dict(
        pc["e38_cuda_fwht128_1warp_kv_int8"],
        "positive_controls.e38_cuda_fwht128_1warp_kv_int8",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    rms_pc = _validate_metric_dict(
        pc["cuda_rmsnorm_standalone_m16"],
        "positive_controls.cuda_rmsnorm_standalone_m16",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    stored_pc_pass = _bool(pc["pass"], "positive_controls.pass")
    rt_cos = rt["cosine"]
    fwht_q_cos = fwht_q["cosine"]
    fwht_kv_cos = fwht_kv["cosine"]
    rms_pc_cos = rms_pc["cosine"]
    recomputed_pc_pass = (
        had_err < MAX_HADAMARD_SQ_ERR
        and rt["finite"] is True
        and type(rt_cos) is float
        and rt_cos >= MIN_INT8_KV_COSINE
        and e36_exact == EXPECTED_E36_INT8_UNPACK_CASES
        and e36_wrong == 0
        and w4_exact == EXPECTED_E37_W4_LOP3_CASES
        and w4_wrong == 0
        and fwht_q["finite"] is True
        and type(fwht_q_cos) is float
        and fwht_q_cos >= MIN_FWHT_Q_ROT_COSINE
        and fwht_kv["finite"] is True
        and type(fwht_kv_cos) is float
        and fwht_kv_cos >= MIN_INT8_KV_COSINE
        and rms_pc["finite"] is True
        and type(rms_pc_cos) is float
        and rms_pc_cos >= MIN_RMSNORM_COSINE
    )
    if stored_pc_pass != recomputed_pc_pass:
        _fail(
            "DERIVED_MISMATCH",
            f"positive_controls.pass={stored_pc_pass} contradicts recomputed {recomputed_pc_pass}",
        )
    if not recomputed_pc_pass:
        holds.add("POSITIVE_CONTROLS_FAILED")

    # 2. Pre-timing checks (3 seeds x 5 M x (layer_32k [5+1] + layer_64k [4+1] + 6 comp))
    pre = _obj(
        doc["pre_timing_checks"],
        frozenset(str(seed) for seed in SEEDS),
        "pre_timing_checks",
    )
    pre_arm_count = 0
    pre_direct_count = 0
    pre_component_count = 0
    min_direct_cos = 1.0
    max_direct_rel_l2 = 0.0
    min_comp_w4_cos = 1.0
    max_comp_w4_rel_l2 = 0.0
    min_fwht_cos = 1.0
    min_rmsnorm_cos = 1.0

    for seed in SEEDS:
        by_m = _obj(
            pre[str(seed)],
            frozenset(str(m) for m in M_SWEEP),
            f"pre_timing_checks.{seed}",
        )
        for m in M_SWEEP:
            cell = _obj(
                by_m[str(m)],
                frozenset((*SUITES, "component_equivalence")),
                f"pre_timing_checks.{seed}.{m}",
            )
            for suite in SUITES:
                suite_arms = SUITE_ARMS[suite]
                sg_obj = _obj(
                    cell[suite],
                    frozenset((*suite_arms, "e38_vs_e37_direct")),
                    f"pre_timing_checks.{seed}.{m}.{suite}",
                )
                for arm in suite_arms:
                    where = f"pre_timing_checks.{seed}.{m}.{suite}.{arm}"
                    metrics = _validate_metric_dict(
                        sg_obj[arm],
                        where,
                        expect_finite_flag=True,
                        expect_without_residual=True,
                    )
                    pre_arm_count += 1
                    if metrics["finite"] is not True:
                        derived_failures.append(f"{where}: non-finite output")
                    derived_failures.extend(
                        _evaluate_gate(metrics, GATES[_gate_name(suite, arm)], where)
                    )

                direct_where = f"pre_timing_checks.{seed}.{m}.{suite}.e38_vs_e37_direct"
                direct = _validate_metric_dict(
                    sg_obj["e38_vs_e37_direct"],
                    direct_where,
                    expect_finite_flag=True,
                    expect_without_residual=False,
                )
                pre_direct_count += 1
                if direct["finite"] is not True:
                    derived_failures.append(f"{direct_where}: non-finite output")
                derived_failures.extend(
                    _evaluate_gate(direct, GATES["e38_vs_e37_direct"], direct_where)
                )
                if type(direct["cosine"]) is float:
                    min_direct_cos = min(min_direct_cos, direct["cosine"])
                else:
                    min_direct_cos = -1.0
                if type(direct["rel_l2_err"]) is float:
                    max_direct_rel_l2 = max(max_direct_rel_l2, direct["rel_l2_err"])

            comp_obj = _obj(
                cell["component_equivalence"],
                _COMPONENT_ALL_NAMES,
                f"pre_timing_checks.{seed}.{m}.component_equivalence",
            )
            for cname in sorted(_COMPONENT_ALL_NAMES):
                cwhere = f"pre_timing_checks.{seed}.{m}.component_equivalence.{cname}"
                cmetrics = _validate_metric_dict(
                    comp_obj[cname],
                    cwhere,
                    expect_finite_flag=True,
                    expect_without_residual=False,
                )
                pre_component_count += 1
                if cmetrics["finite"] is not True:
                    derived_failures.append(f"{cwhere}: non-finite output")
                if cname.startswith("standalone_rmsnorm"):
                    gname = "rmsnorm_standalone"
                elif cname.startswith("e38_fwht128"):
                    gname = "fwht128"
                else:
                    gname = "component_w4_equivalence"
                derived_failures.extend(_evaluate_gate(cmetrics, GATES[gname], cwhere))
                if cname.startswith("standalone_rmsnorm"):
                    min_rmsnorm_cos = (
                        min(min_rmsnorm_cos, cmetrics["cosine"])
                        if type(cmetrics["cosine"]) is float
                        else -1.0
                    )
                elif cname.startswith("e38_fwht128"):
                    min_fwht_cos = (
                        min(min_fwht_cos, cmetrics["cosine"])
                        if type(cmetrics["cosine"]) is float
                        else -1.0
                    )
                else:
                    if type(cmetrics["cosine"]) is float:
                        min_comp_w4_cos = min(min_comp_w4_cos, cmetrics["cosine"])
                    else:
                        min_comp_w4_cos = -1.0
                    if type(cmetrics["rel_l2_err"]) is float:
                        max_comp_w4_rel_l2 = max(
                            max_comp_w4_rel_l2, cmetrics["rel_l2_err"]
                        )

    if min_direct_cos < MIN_DIRECT_COSINE:
        holds.add("E38_DIRECT_COSINE_BELOW_0_995")
    if min_comp_w4_cos < MIN_COMPONENT_COSINE:
        holds.add("E38_COMPONENT_W4_COSINE_BELOW_0_9999")
    if min_fwht_cos < MIN_COMPONENT_COSINE:
        holds.add("E38_FWHT128_COSINE_BELOW_0_9999")
    if min_rmsnorm_cos < MIN_RMSNORM_COSINE:
        holds.add("E38_RMSNORM_COSINE_BELOW_0_99999")

    # 3. Negative controls (3 seeds x 5 M x 5 controls = 75)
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
        gate_key, expect_no_res = NEGATIVE_CONTROL_SPECS[ctrl]
        key = (seed, m, ctrl)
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

    return {
        "positive_controls_pass": recomputed_pc_pass,
        "e37_w4_lop3_unpack_exact": w4_exact,
        "e37_w4_lop3_cases": EXPECTED_E37_W4_LOP3_CASES,
        "e37_w4_lop3_unpack_wrong_bias_exact": w4_wrong,
        "e36_int8_unpack_exact": e36_exact,
        "e36_int8_unpack_cases": EXPECTED_E36_INT8_UNPACK_CASES,
        "e36_int8_unpack_wrong_bias_exact": e36_wrong,
        "int8_kv_roundtrip_cosine": rt_cos,
        "e38_cuda_fwht128_1warp_q_rot_cosine": fwht_q_cos,
        "e38_cuda_fwht128_1warp_kv_int8_cosine": fwht_kv_cos,
        "cuda_rmsnorm_standalone_m16_cosine": rms_pc_cos,
        "pre_timing_arm_checks": pre_arm_count,
        "pre_timing_direct_checks": pre_direct_count,
        "pre_timing_component_checks": pre_component_count,
        "negative_controls_total": len(seen_neg),
        "negative_controls_rejected": neg_rejected_count,
        "min_e38_vs_e37_direct_cosine": min_direct_cos,
        "max_e38_vs_e37_direct_rel_l2": max_direct_rel_l2,
        "min_component_w4_cosine": min_comp_w4_cos,
        "max_component_w4_rel_l2": max_comp_w4_rel_l2,
        "min_fwht128_cosine": min_fwht_cos,
        "min_rmsnorm_cosine": min_rmsnorm_cos,
    }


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


def _verify_trials_and_rederive(
    doc: Row,
    holds: set[str],
    flags: set[str],
    derived_failures: list[str],
    *,
    energy_is_fallback: bool,
    power_limit_w: float,
) -> Row:
    trials_root = _obj(doc["trials"], frozenset(SUITES), "trials")
    summary_root = _obj(doc["summary"], frozenset(SUITES), "summary")

    total_blocks = 0
    total_trials = 0
    total_timed_iters = 0
    power_capped_blocks = 0
    thermally_throttled_blocks = 0
    meas_temp_min_c = math.inf
    meas_temp_max_c = -math.inf
    max_trial_wall_event_gap_pct = 0.0
    max_block_wall_event_gap_pct = 0.0

    worst_e38: dict[str, dict[str, float]] = {
        suite: {
            "min_cosine": 1.0,
            "min_cosine_without_residual": 1.0,
            "max_abs_err": 0.0,
            "max_rel_l2": 0.0,
        }
        for suite in SUITES
    }

    # Computed arm means per (suite, M, arm) for bottom-up 64K-vs-32K scaling & tables
    recomputed_arm_means: dict[str, dict[int, dict[str, Row]]] = {
        s: {m: {} for m in M_SWEEP} for s in SUITES
    }
    recomputed_pair_stats: dict[str, dict[int, dict[str, dict[str, Row]]]] = {
        s: {m: {} for m in M_SWEEP} for s in SUITES
    }

    primary_calls: list[Row] = []
    raw_counter_non_wins_vs_rivals: list[Row] = []
    raw_counter_energy_wins_vs_rivals = 0
    raw_counter_energy_total_vs_rivals = 0
    min_rival_lcb95 = math.inf
    min_rival_3seed_27_lcb95 = math.inf
    min_rival_student_t_ci95_lo = math.inf
    max_unweighted_6blk_gap_pct = 0.0
    max_unweighted_6blk_gap_cell: Row | None = None

    for suite in SUITES:
        suite_arms = SUITE_ARMS[suite]
        suite_rivals = SUITE_RIVALS[suite]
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
                            holds.add("BLOCK_WALL_VS_EVENT_GAP_EXCEEDS_2PCT")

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
                        _evaluate_gate(corr, GATES[_gate_name(suite, arm)], a_where)
                    )
                    if arm == "e38_fused":
                        w_s = worst_e38[suite]
                        if type(corr["cosine"]) is float:
                            w_s["min_cosine"] = min(w_s["min_cosine"], corr["cosine"])
                        if type(corr.get("cosine_without_residual")) is float:
                            w_s["min_cosine_without_residual"] = min(
                                w_s["min_cosine_without_residual"],
                                float(corr["cosine_without_residual"]),
                            )
                        if type(corr["max_abs_err"]) is float:
                            w_s["max_abs_err"] = max(
                                w_s["max_abs_err"], corr["max_abs_err"]
                            )
                        if type(corr["rel_l2_err"]) is float:
                            w_s["max_rel_l2"] = max(
                                w_s["max_rel_l2"], corr["rel_l2_err"]
                            )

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

            # Verify summary[suite][M].arms against recomputed raw trials
            s_cell = _obj(
                summary_by_m[str(m)],
                frozenset({"arms", "e38_vs"}),
                f"summary.{suite}.{m}",
            )
            s_arms = _obj(
                s_cell["arms"], frozenset(suite_arms), f"summary.{suite}.{m}.arms"
            )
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
                    expect_without_residual=True,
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
                    "worst_cosine": min(
                        float(t["correctness"]["cosine"]) for t in arm_trials
                    ),
                }

            # Independently recompute ALL 105 primary + 35 secondary paired comparisons from raw trials/blocks
            s_vs = _obj(
                s_cell["e38_vs"],
                frozenset(suite_rivals),
                f"summary.{suite}.{m}.e38_vs",
            )
            for rival in suite_rivals:
                recomputed_pair_stats[suite][m][rival] = {}
                sr = _obj(
                    s_vs[rival],
                    frozenset((*PRIMARY_METRICS, SECONDARY_METRIC)),
                    f"summary.{suite}.{m}.e38_vs.{rival}",
                )
                for metric in (*PRIMARY_METRICS, SECONDARY_METRIC):
                    m_where = f"summary.{suite}.{m}.e38_vs.{rival}.{metric}"
                    is_primary_metric = metric != SECONDARY_METRIC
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
                    rep_p = _obj(sr[metric], want_fields, m_where)

                    ratios = [
                        float(t["arms"][rival][metric])
                        / float(t["arms"]["e38_fused"][metric])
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

                    bkey = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
                    block_ratios: list[float] = []
                    if is_primary_metric:
                        for t in parsed_trials:
                            for rb, eb in zip(
                                t["arms"][rival]["blocks"],
                                t["arms"]["e38_fused"]["blocks"],
                                strict=True,
                            ):
                                block_ratios.append(float(rb[bkey]) / float(eb[bkey]))

                    boot_src = block_ratios if len(block_ratios) >= 2 else ratios
                    calc_lcb95, calc_bci95 = bootstrap_geomean_ci(
                        boot_src, f"{suite}-M{m}-{rival}-{metric}"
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

                    rep_pb = rep_p["per_block"]
                    if is_primary_metric:
                        if not isinstance(rep_pb, list) or len(rep_pb) != len(
                            block_ratios
                        ):
                            _fail(
                                "SCHEMA",
                                f"{m_where}.per_block must have {len(block_ratios)} floats",
                            )
                        for idx_b, (rep_br, calc_br) in enumerate(
                            zip(rep_pb, block_ratios, strict=True)
                        ):
                            _check_close(
                                _num(
                                    rep_br, f"{m_where}.per_block[{idx_b}]", _POS_RATIO
                                ),
                                calc_br,
                                f"{m_where}.per_block[{idx_b}]",
                                code="FABRICATED_SUMMARY",
                            )
                    elif rep_pb is not None:
                        _fail("SCHEMA", f"{m_where}.per_block must be null")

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
                            for arm_name in (rival, "e38_fused"):
                                ba = float(t["arms"][arm_name]["blocks"][0][bkey])
                                bb = float(t["arms"][arm_name]["blocks"][1][bkey])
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
                                f"{calc_call!r} (lcb95={calc_lcb95:.6f}, geomean={calc_gm:.6f}, "
                                f"min={calc_min:.6f}, margin={calc_margin:.6f})",
                            )
                        primary_calls.append(
                            {
                                "suite": suite,
                                "M": m,
                                "rival": rival,
                                "metric": metric,
                                "geomean": round(calc_gm, 6),
                                "min_seed_ratio": round(calc_min, 6),
                                "max_seed_ratio": round(calc_max, 6),
                                "bootstrap_lcb95": round(calc_lcb95, 6),
                                "bootstrap_ci95_lo": round(calc_bci95[0], 6),
                                "bootstrap_ci95_hi": round(calc_bci95[1], 6),
                                "noise_margin": round(calc_margin, 6),
                                "call": calc_call,
                            }
                        )
                        if rival != "e37_fused":
                            min_rival_lcb95 = min(min_rival_lcb95, calc_lcb95)
                            min_rival_student_t_ci95_lo = min(
                                min_rival_student_t_ci95_lo, calc_t_lo
                            )
                            min_rival_3seed_27_lcb95 = min(
                                min_rival_3seed_27_lcb95,
                                _exact_3seed_27_bootstrap_lcb95(ratios),
                            )
                        gm_6blk = math.exp(
                            statistics.fmean(math.log(br) for br in block_ratios)
                        )
                        gap_pct = abs(gm_6blk - calc_gm) / calc_gm * 100.0
                        if gap_pct > max_unweighted_6blk_gap_pct:
                            max_unweighted_6blk_gap_pct = gap_pct
                            max_unweighted_6blk_gap_cell = {
                                "suite": suite,
                                "M": m,
                                "rival": rival,
                                "metric": metric,
                                "geomean_3seed_weighted": round(calc_gm, 6),
                                "geomean_6block_unweighted": round(gm_6blk, 6),
                            }
                        recomputed_pair_stats[suite][m][rival][metric] = {
                            "geomean": calc_gm,
                            "bootstrap_lcb95": calc_lcb95,
                            "call": calc_call,
                        }
                    else:
                        recomputed_pair_stats[suite][m][rival][metric] = {
                            "geomean": calc_gm,
                            "bootstrap_lcb95": calc_lcb95,
                        }

                # Diagnostic: raw NVML counter delta energy sensitivity vs E36 & FP16 rivals
                if rival != "e37_fused" and all(
                    t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"] is not None
                    and t["arms"]["e38_fused"]["mj_per_tok_32L_raw_counter_delta"]
                    is not None
                    for t in parsed_trials
                ):
                    raw_counter_energy_total_vs_rivals += 1
                    raw_ratios = [
                        float(t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"])
                        / float(
                            t["arms"]["e38_fused"]["mj_per_tok_32L_raw_counter_delta"]
                        )
                        for t in parsed_trials
                    ]
                    raw_blk_ratios = [
                        float(rb["raw_counter_mj_per_iteration"])
                        / float(eb["raw_counter_mj_per_iteration"])
                        for t in parsed_trials
                        for rb, eb in zip(
                            t["arms"][rival]["blocks"],
                            t["arms"]["e38_fused"]["blocks"],
                            strict=True,
                        )
                    ]
                    raw_gm = math.exp(statistics.fmean(math.log(r) for r in raw_ratios))
                    raw_margin = MIN_NOISE_MARGIN
                    for t in parsed_trials:
                        for arm_name in (rival, "e38_fused"):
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
                    raw_lcb, raw_bci = bootstrap_geomean_ci(
                        raw_blk_ratios, f"raw-{suite}-M{m}-{rival}-mj_per_tok_32L"
                    )
                    raw_call = _classify_pair(
                        raw_lcb,
                        raw_bci[1],
                        raw_gm,
                        min(raw_ratios),
                        max(raw_ratios),
                        raw_margin,
                    )
                    if raw_call == "E38_WIN":
                        raw_counter_energy_wins_vs_rivals += 1
                    else:
                        raw_counter_non_wins_vs_rivals.append(
                            {
                                "suite": suite,
                                "M": m,
                                "rival": rival,
                                "geomean": round(raw_gm, 6),
                                "bootstrap_lcb95": round(raw_lcb, 6),
                                "min_seed_ratio": round(min(raw_ratios), 6),
                                "noise_margin": round(raw_margin, 6),
                                "call": raw_call,
                            }
                        )

    # Bottom-up verification of scaling_64k_vs_32k across all 5 M x 4 arms = 20 rows
    scaling_root = _obj(
        doc["scaling_64k_vs_32k"],
        frozenset(str(m) for m in M_SWEEP),
        "scaling_64k_vs_32k",
    )
    e38_retentions: list[float] = []
    e38_retention_by_m: dict[int, float] = {}
    for m in M_SWEEP:
        sc_m = _obj(
            scaling_root[str(m)],
            frozenset(SUITE_ARMS["layer_64k"]),
            f"scaling_64k_vs_32k.{m}",
        )
        for arm in SUITE_ARMS["layer_64k"]:
            sc_where = f"scaling_64k_vs_32k.{m}.{arm}"
            sc_obj = _obj(sc_m[arm], _SCALING_FIELDS, sc_where)
            m32 = recomputed_arm_means["layer_32k"][m][arm]
            m64 = recomputed_arm_means["layer_64k"][m][arm]
            expected_ratios = {
                "wall_ms_64k_over_32k": m64["wall_ms"] / m32["wall_ms"],
                "event_ms_64k_over_32k": m64["event_ms"] / m32["event_ms"],
                "mj_per_tok_64k_over_32k": m64["mj_per_tok_32L"]
                / m32["mj_per_tok_32L"],
                "clock_adj_ms_64k_over_32k": m64[SECONDARY_METRIC]
                / m32[SECONDARY_METRIC],
                "tok_s_retention_64k_over_32k": m64["tok_s_32L"] / m32["tok_s_32L"],
            }
            for sfield, want_r in expected_ratios.items():
                rep_r = _num(sc_obj[sfield], f"{sc_where}.{sfield}", _POS_RATIO)
                _check_close(
                    rep_r,
                    want_r,
                    f"{sc_where}.{sfield}",
                    rel_tol=1e-4,
                    code="FABRICATED_SUMMARY",
                )
            if arm == "e38_fused":
                ret = expected_ratios["tok_s_retention_64k_over_32k"]
                e38_retentions.append(ret)
                e38_retention_by_m[m] = ret

    if power_capped_blocks > 0:
        flags.add(
            f"SW_POWER_CAP_OBSERVED_{power_capped_blocks}_OF_{total_blocks}_BLOCKS"
        )
    if thermally_throttled_blocks > 0:
        flags.add(f"THERMAL_THROTTLE_OBSERVED_{thermally_throttled_blocks}_BLOCKS")
    if raw_counter_non_wins_vs_rivals:
        flags.add("RAW_COUNTER_ENERGY_SENSITIVITY_NON_WIN_CELLS_VS_E36_FP16")

    # Cross-check stored correctness_failures presence against re-derived failures.
    # The frozen script aggregates post-timing correctness / wall-vs-event failures
    # once per (suite, M, arm) across seeds, whereas this validator records each
    # failing seed individually; compare presence (bool) so honest multi-seed failing
    # receipts produce HOLD rather than false DERIVED_MISMATCH (matching E36/E37).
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

    # Re-derive headline verdict matching E38 pre-registered VERDICT_RULE verbatim
    e37_all = [c for c in primary_calls if c["rival"] == "e37_fused"]
    e37_lat = [c for c in e37_all if c["metric"] in HEADLINE_METRICS]
    e37_32k = [c for c in e37_lat if c["suite"] == "layer_32k"]
    e37_64k = [c for c in e37_lat if c["suite"] == "layer_64k"]
    other_rivals = [c for c in primary_calls if c["rival"] != "e37_fused"]

    w32 = sum(1 for c in e37_32k if c["call"] == "E38_WIN")
    l32 = sum(1 for c in e37_32k if c["call"] == "E38_LOSS")
    w64 = sum(1 for c in e37_64k if c["call"] == "E38_WIN")
    l64 = sum(1 for c in e37_64k if c["call"] == "E38_LOSS")
    tot_w_lat = w32 + w64
    tot_l_lat = l32 + l64

    e37_all_wins = sum(1 for c in e37_all if c["call"] == "E38_WIN")
    e37_all_ties = sum(1 for c in e37_all if c["call"] == "TIE")
    e37_all_losses = sum(1 for c in e37_all if c["call"] == "E38_LOSS")

    rival_wins = sum(1 for c in other_rivals if c["call"] == "E38_WIN")
    rival_ties = sum(1 for c in other_rivals if c["call"] == "TIE")
    rival_losses = sum(1 for c in other_rivals if c["call"] == "E38_LOSS")
    other_all_win = rival_wins == len(other_rivals)

    if derived_failures or len(primary_calls) != EXPECTED_PRIMARY_CELLS:
        derived_verdict = "E38_REJECTED_FAIL_CLOSED"
    elif tot_l_lat == 0 and w32 == len(e37_32k) and w64 >= 6 and other_all_win:
        derived_verdict = "E38_BEATS_E37"
    elif other_all_win and (
        (tot_l_lat == 0 and tot_w_lat >= 0) or tot_w_lat > tot_l_lat
    ):
        derived_verdict = "E38_PARTIAL_OR_PARITY"
    else:
        derived_verdict = "E37_REMAINS_CHAMPION"

    stored_verdict = str(doc["verdict"])
    if stored_verdict != derived_verdict:
        _fail(
            "VERDICT_MISMATCH",
            f"receipt verdict={stored_verdict!r} contradicts recomputed {derived_verdict!r} "
            f"(vs E36/FP16 wins={rival_wins}/{len(other_rivals)}, "
            f"vs E37 lat wins={tot_w_lat}/20 losses={tot_l_lat}, "
            f"correctness_failures={len(derived_failures)})",
        )

    if derived_failures:
        holds.add("CORRECTNESS_GATES_FAILED")
    if (
        rival_wins != EXPECTED_RIVAL_NON_E37_CELLS
        or rival_ties != 0
        or rival_losses != 0
    ):
        holds.add("PERFORMANCE_NOT_75_OF_75_RIVAL_WINS")
    if e37_all_losses > 0:
        holds.add("PERFORMANCE_LOSS_VS_E37")
    if derived_verdict not in ("E38_BEATS_E37", "E38_PARTIAL_OR_PARITY"):
        holds.add("RECEIPT_VERDICT_NOT_QUALIFYING")
    if (
        derived_verdict == "E38_PARTIAL_OR_PARITY"
        and e37_all_wins == 0
        and e37_all_losses == 0
        and abs(power_limit_w - T4_POWER_LIMIT_W) <= T4_POWER_LIMIT_TOL_W
        and power_capped_blocks > 0
    ):
        flags.add("E38_VS_E37_PARITY_UNDER_70W_POWER_CAP")

    e38_64k_walls = [
        float(recomputed_arm_means["layer_64k"][m]["e38_fused"]["wall_ms"])
        for m in M_SWEEP
    ]
    e38_64k_toks = [
        float(recomputed_arm_means["layer_64k"][m]["e38_fused"]["tok_s_32L"])
        for m in M_SWEEP
    ]

    table_rows: list[Row] = []
    for suite in SUITES:
        for m in M_SWEEP:
            arms_m = recomputed_arm_means[suite][m]
            pairs_m = recomputed_pair_stats[suite][m]
            row: Row = {
                "suite": suite,
                "M": m,
                "e38_wall_ms": round(float(arms_m["e38_fused"]["wall_ms"]), 4),
                "e38_event_ms": round(float(arms_m["e38_fused"]["event_ms"]), 4),
                "e38_clk_adj_ms": round(
                    float(arms_m["e38_fused"][SECONDARY_METRIC]), 4
                ),
                "e38_mj_per_tok_32L": round(
                    float(arms_m["e38_fused"]["mj_per_tok_32L"]), 2
                ),
                "e38_tok_s_32L": round(float(arms_m["e38_fused"]["tok_s_32L"]), 1),
                "e38_sm_clock_mhz": round(
                    float(arms_m["e38_fused"]["sm_clock_mhz"]), 1
                ),
                "e37_sm_clock_mhz": round(
                    float(arms_m["e37_fused"]["sm_clock_mhz"]), 1
                ),
                "e37_wall_ms": round(float(arms_m["e37_fused"]["wall_ms"]), 4),
                "fp16_gqa_shared_wall_ms": round(
                    float(arms_m["fp16_gqa_shared"]["wall_ms"]), 4
                ),
                "fp16_baseline_wall_ms": round(
                    float(arms_m["fp16_baseline"]["wall_ms"]), 4
                ),
                "wall_vs_e37_x": round(
                    float(pairs_m["e37_fused"]["wall_ms"]["geomean"]), 4
                ),
                "wall_vs_e37_call": str(pairs_m["e37_fused"]["wall_ms"]["call"]),
                "clk_adj_vs_e37_x": round(
                    float(pairs_m["e37_fused"][SECONDARY_METRIC]["geomean"]), 4
                ),
                "mj_vs_e37_x": round(
                    float(pairs_m["e37_fused"]["mj_per_tok_32L"]["geomean"]), 4
                ),
                "wall_vs_fp16_gqa_x": round(
                    float(pairs_m["fp16_gqa_shared"]["wall_ms"]["geomean"]), 4
                ),
                "wall_vs_fp16_gqa_lcb95": round(
                    float(pairs_m["fp16_gqa_shared"]["wall_ms"]["bootstrap_lcb95"]), 4
                ),
                "clk_adj_vs_fp16_gqa_x": round(
                    float(pairs_m["fp16_gqa_shared"][SECONDARY_METRIC]["geomean"]), 3
                ),
                "mj_vs_fp16_gqa_x": round(
                    float(pairs_m["fp16_gqa_shared"]["mj_per_tok_32L"]["geomean"]), 4
                ),
                "wall_vs_fp16_base_x": round(
                    float(pairs_m["fp16_baseline"]["wall_ms"]["geomean"]), 4
                ),
                "wall_vs_fp16_base_lcb95": round(
                    float(pairs_m["fp16_baseline"]["wall_ms"]["bootstrap_lcb95"]), 4
                ),
                "clk_adj_vs_fp16_base_x": round(
                    float(pairs_m["fp16_baseline"][SECONDARY_METRIC]["geomean"]), 3
                ),
                "mj_vs_fp16_base_x": round(
                    float(pairs_m["fp16_baseline"]["mj_per_tok_32L"]["geomean"]), 4
                ),
                "e38_eff_bw_gb_s": round(
                    float(arms_m["e38_fused"]["effective_memory_gb_s"]), 2
                ),
                "e38_worst_cosine": float(arms_m["e38_fused"]["worst_cosine"]),
            }
            if suite == "layer_32k":
                row["e36_wall_ms"] = round(float(arms_m["e36_int8"]["wall_ms"]), 4)
                row["wall_vs_e36_x"] = round(
                    float(pairs_m["e36_int8"]["wall_ms"]["geomean"]), 4
                )
                row["wall_vs_e36_lcb95"] = round(
                    float(pairs_m["e36_int8"]["wall_ms"]["bootstrap_lcb95"]), 4
                )
                row["mj_vs_e36_x"] = round(
                    float(pairs_m["e36_int8"]["mj_per_tok_32L"]["geomean"]), 4
                )
            else:
                row["tok_s_retention_pct"] = round(e38_retention_by_m[m] * 100.0, 1)
            table_rows.append(row)

    return {
        "total_blocks": total_blocks,
        "total_arm_trials": total_trials,
        "total_timed_iterations": total_timed_iters,
        "power_capped_blocks": power_capped_blocks,
        "thermally_throttled_blocks": thermally_throttled_blocks,
        "measurement_temp_c_min": meas_temp_min_c,
        "measurement_temp_c_max": meas_temp_max_c,
        "max_trial_wall_vs_event_gap_pct": round(max_trial_wall_event_gap_pct, 6),
        "max_block_wall_vs_event_gap_pct": round(max_block_wall_event_gap_pct, 6),
        "primary_cells_total": len(primary_calls),
        "rival_non_e37_cells_total": len(other_rivals),
        "rival_non_e37_wins": rival_wins,
        "rival_non_e37_ties": rival_ties,
        "rival_non_e37_losses": rival_losses,
        "min_rival_non_e37_bootstrap_lcb95": (
            round(min_rival_lcb95, 6) if math.isfinite(min_rival_lcb95) else None
        ),
        "min_rival_non_e37_3seed_27_bootstrap_lcb95": (
            round(min_rival_3seed_27_lcb95, 6)
            if math.isfinite(min_rival_3seed_27_lcb95)
            else None
        ),
        "min_rival_non_e37_student_t_ci95_lo": (
            round(min_rival_student_t_ci95_lo, 6)
            if math.isfinite(min_rival_student_t_ci95_lo)
            else None
        ),
        "max_unweighted_6block_vs_3seed_gap_pct": round(max_unweighted_6blk_gap_pct, 4),
        "max_unweighted_6block_vs_3seed_gap_cell": max_unweighted_6blk_gap_cell,
        "raw_counter_energy_wins_vs_rivals": raw_counter_energy_wins_vs_rivals,
        "raw_counter_energy_total_vs_rivals": raw_counter_energy_total_vs_rivals,
        "vs_e37_primary_cells_total": len(e37_all),
        "vs_e37_primary_wins": e37_all_wins,
        "vs_e37_primary_ties": e37_all_ties,
        "vs_e37_primary_losses": e37_all_losses,
        "vs_e37_headline_32k_wins": w32,
        "vs_e37_headline_32k_losses": l32,
        "vs_e37_headline_64k_wins": w64,
        "vs_e37_headline_64k_losses": l64,
        "derived_receipt_verdict": derived_verdict,
        "correctness_failures_count": len(derived_failures),
        "scaling_64k_summary": {
            "e38_64k_wall_ms_min": round(min(e38_64k_walls), 4),
            "e38_64k_wall_ms_max": round(max(e38_64k_walls), 4),
            "e38_64k_tok_s_32l_min": round(min(e38_64k_toks), 1),
            "e38_64k_tok_s_32l_max": round(max(e38_64k_toks), 1),
            "e38_tok_s_retention_min": round(min(e38_retentions), 6),
            "e38_tok_s_retention_max": round(max(e38_retentions), 6),
        },
        "e38_worst_timed_errors": {
            "layer_32k_min_cosine": worst_e38["layer_32k"]["min_cosine"],
            "layer_32k_min_cosine_without_residual": worst_e38["layer_32k"][
                "min_cosine_without_residual"
            ],
            "layer_32k_max_abs_err": worst_e38["layer_32k"]["max_abs_err"],
            "layer_32k_max_rel_l2": worst_e38["layer_32k"]["max_rel_l2"],
            "layer_64k_min_cosine": worst_e38["layer_64k"]["min_cosine"],
            "layer_64k_min_cosine_without_residual": worst_e38["layer_64k"][
                "min_cosine_without_residual"
            ],
            "layer_64k_max_abs_err": worst_e38["layer_64k"]["max_abs_err"],
            "layer_64k_max_rel_l2": worst_e38["layer_64k"]["max_rel_l2"],
        },
        "table_rows": table_rows,
        "primary_cells": primary_calls,
        "raw_counter_energy_sensitivity_non_wins_vs_rivals": raw_counter_non_wins_vs_rivals,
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
    """Validate an E38 receipt and independently re-derive all 270 blocks and 105 paired cells.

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
        holds.add("E38_SIMULATED_RECEIPT_IS_NOT_EVIDENCE")
    if admitted["status"] != "COMPLETE":
        holds.add("RECEIPT_STATUS_NOT_COMPLETE")

    footprint_summary = _verify_memory_footprint(admitted)
    hardware_summary, kernel_summary = _verify_hardware_and_build(
        admitted, holds, flags, derived_failures
    )
    scheduled_blocks = _verify_block_order(admitted)
    controls_summary = _verify_controls_and_prechecks(admitted, holds, derived_failures)
    trials_summary = _verify_trials_and_rederive(
        admitted,
        holds,
        flags,
        derived_failures,
        energy_is_fallback=bool(hardware_summary["energy_is_fallback"]),
        power_limit_w=float(hardware_summary["power_limit_w"]),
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
        "memory_footprint": footprint_summary,
        "kernels": kernel_summary,
        "controls": controls_summary,
        "performance": trials_summary,
        "caveats": list(CAVEATS),
    }
    report["report_sha256"] = canonical_sha256(report, "report_sha256")
    return report


def validate_bundled_e38(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Load and verify the bundled Bundle 10 E38 receipt + script with all digests pinned."""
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
    """Compact human-readable summary of an E38 validation report."""
    perf = report["performance"]
    ctrl = report["controls"]
    dig = report["digests"]
    env = report["envelope"]
    kern = report["kernels"]
    sc64 = perf["scaling_64k_summary"]
    fp64 = report["memory_footprint"]["layer_64k"]
    worst = perf["e38_worst_timed_errors"]
    lines = [
        (
            f"SILICON E38-RMSNORM-64K {report['verdict']} [{report['mode']}] "
            f"receipt_verdict={env['derived_receipt_verdict']}"
        ),
        (
            f"Paired vs E36/FP16: {perf['rival_non_e37_wins']}/{perf['rival_non_e37_cells_total']} "
            f"E38_WIN (ties={perf['rival_non_e37_ties']}, losses={perf['rival_non_e37_losses']}; "
            f"min 10k-boot LCB95={perf['min_rival_non_e37_bootstrap_lcb95']}x, "
            f"min 27-resample 3-seed LCB95={perf['min_rival_non_e37_3seed_27_bootstrap_lcb95']}x, "
            f"min Student-t CI95 lo={perf['min_rival_non_e37_student_t_ci95_lo']}x; "
            f"raw NVML counter energy wins="
            f"{perf['raw_counter_energy_wins_vs_rivals']}/{perf['raw_counter_energy_total_vs_rivals']}) | "
            f"vs E37: {perf['vs_e37_primary_wins']} win, {perf['vs_e37_primary_ties']} tie, "
            f"{perf['vs_e37_primary_losses']} loss ({perf['vs_e37_primary_cells_total']} cells)"
        ),
        (
            f"64K Scaling (L=65,536): wall={sc64['e38_64k_wall_ms_min']}-{sc64['e38_64k_wall_ms_max']} ms, "
            f"32L tok/s={sc64['e38_64k_tok_s_32l_min']}-{sc64['e38_64k_tok_s_32l_max']}, "
            f"32K->64K retention={sc64['e38_tok_s_retention_min'] * 100:.1f}%-"
            f"{sc64['e38_tok_s_retention_max'] * 100:.1f}%, "
            f"32L footprint={fp64['e38_fused']['projected_32L_gib']} GiB "
            f"(fits_16GB={fp64['e38_fused']['fits_16gb_t4_32L_est']})"
        ),
        (
            f"Trials: {perf['total_arm_trials']} arm trials, {perf['total_blocks']} blocks, "
            f"{perf['total_timed_iterations']} timed iters; "
            f"max wall-vs-event gap={perf['max_trial_wall_vs_event_gap_pct']}% "
            f"(block={perf['max_block_wall_vs_event_gap_pct']}%)"
        ),
        (
            f"Kernels: {kern['ptxas_zero_spill_entries']}/{kern['ptxas_entries_checked']} PTXAS entries zero-spill "
            f"(spills={kern['total_spill_bytes']}B, stack={kern['total_stack_bytes']}B); "
            f"{kern['runtime_zero_local_bytes_kernels']}/{kern['runtime_kernels_checked']} queried runtime kernels "
            f"({kern['e36_runtime_kernels']} E36 + {kern['e37_runtime_kernels']} E37 + "
            f"{kern['e38_runtime_kernels']} E38) local_bytes==0 ({kern['all_kernels_local_bytes_zero']})"
        ),
        (
            f"Controls: positive_pass={ctrl['positive_controls_pass']} "
            f"(W4_LOP3={ctrl['e37_w4_lop3_unpack_exact']}/{ctrl['e37_w4_lop3_cases']}, "
            f"INT8={ctrl['e36_int8_unpack_exact']}/{ctrl['e36_int8_unpack_cases']}), "
            f"prechecks={ctrl['pre_timing_arm_checks']} arm + {ctrl['pre_timing_direct_checks']} direct "
            f"+ {ctrl['pre_timing_component_checks']} comp, "
            f"neg_rejected={ctrl['negative_controls_rejected']}/{ctrl['negative_controls_total']}"
        ),
        (
            f"Equivalence & timed accuracy: min_comp_w4_cos={ctrl['min_component_w4_cosine']} "
            f"(rel_l2={ctrl['max_component_w4_rel_l2']}), "
            f"min_e38_vs_e37_cos={ctrl['min_e38_vs_e37_direct_cosine']}, "
            f"timed_32k_min_cos={worst['layer_32k_min_cosine']}, "
            f"timed_64k_min_cos={worst['layer_64k_min_cosine']}"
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
    """Render re-derived E38 Suite 1 (32K), Suite 2 (64K), footprint, and kernel tables."""
    perf = report["performance"]
    kern = report["kernels"]
    fp = report["memory_footprint"]
    plan = kern["plan"]
    e38_k = kern["e38_fused_kernels"]
    rows_by_suite: dict[str, list[Row]] = {"layer_32k": [], "layer_64k": []}
    for row in perf["table_rows"]:
        rows_by_suite[row["suite"]].append(row)

    lines: list[str] = [
        "#### Suite 1 — `layer_32k` (`L = 32,768`, Full Pre-Norm Layer with Pre-Attn & Post-Attn RMSNorm)",
        "",
        (
            "| `M` | `e38` Wall (ms) | `e38` Event (ms) | `e38` ClkAdj (ms) | "
            "`e38` 32L mJ/tok | `e38` 32L tok/s | SM Clk E38 / E37 (MHz) | "
            "`e37` Wall (ms) | `e36` Wall (ms) | `fp16_gqa` Wall (ms) | `fp16_base` Wall (ms) | "
            "Wall vs E37 (Call / ClkAdj) | Wall vs E36 (95% LCB) | "
            "Wall vs FP16-GQA (LCB) | Wall vs FP16-Base (LCB) | Worst E38 Cos |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows_by_suite["layer_32k"]:
        lines.append(
            f"| `{row['M']}` | `{row['e38_wall_ms']:.4f}` | `{row['e38_event_ms']:.4f}` | "
            f"`{row['e38_clk_adj_ms']:.4f}` | `{row['e38_mj_per_tok_32L']:.2f}` | "
            f"`{row['e38_tok_s_32L']:.1f}` | `{row['e38_sm_clock_mhz']:.1f} / {row['e37_sm_clock_mhz']:.1f}` | "
            f"`{row['e37_wall_ms']:.4f}` | `{row['e36_wall_ms']:.4f}` | "
            f"`{row['fp16_gqa_shared_wall_ms']:.4f}` | `{row['fp16_baseline_wall_ms']:.4f}` | "
            f"`{row['wall_vs_e37_x']:.4f}×` (`{row['wall_vs_e37_call']}` / `{row['clk_adj_vs_e37_x']:.4f}×`) | "
            f"**`{row['wall_vs_e36_x']:.4f}×`** (`{row['wall_vs_e36_lcb95']:.4f}×`) | "
            f"**`{row['wall_vs_fp16_gqa_x']:.4f}×`** (`{row['wall_vs_fp16_gqa_lcb95']:.4f}×`) | "
            f"**`{row['wall_vs_fp16_base_x']:.4f}×`** (`{row['wall_vs_fp16_base_lcb95']:.4f}×`) | "
            f"`{row['e38_worst_cosine']:.6f}` |"
        )

    lines.extend(
        [
            "",
            "#### Suite 2 — `layer_64k` (`L = 65,536`, Ultra-Long Context Scaling on Single 16 GB Tesla T4)",
            "",
            (
                "| `M` | `e38` Wall (ms) | `e38` Event (ms) | `e38` ClkAdj (ms) | "
                "`e38` 32L mJ/tok | `e38` 32L tok/s | 32K→64K Retention | SM Clk E38 / E37 (MHz) | "
                "`e37` Wall (ms) | `fp16_gqa` Wall (ms) | `fp16_base` Wall (ms) | "
                "Wall vs E37 (Call / ClkAdj) | Wall vs FP16-GQA (LCB / ClkAdj) | "
                "Wall vs FP16-Base (LCB / ClkAdj) | Worst E38 Cos |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for row in rows_by_suite["layer_64k"]:
        lines.append(
            f"| `{row['M']}` | `{row['e38_wall_ms']:.4f}` | `{row['e38_event_ms']:.4f}` | "
            f"`{row['e38_clk_adj_ms']:.4f}` | `{row['e38_mj_per_tok_32L']:.2f}` | "
            f"`{row['e38_tok_s_32L']:.1f}` | `{row['tok_s_retention_pct']:.1f}%` | "
            f"`{row['e38_sm_clock_mhz']:.1f} / {row['e37_sm_clock_mhz']:.1f}` | "
            f"`{row['e37_wall_ms']:.4f}` | `{row['fp16_gqa_shared_wall_ms']:.4f}` | "
            f"`{row['fp16_baseline_wall_ms']:.4f}` | "
            f"`{row['wall_vs_e37_x']:.4f}×` (`{row['wall_vs_e37_call']}` / `{row['clk_adj_vs_e37_x']:.4f}×`) | "
            f"**`{row['wall_vs_fp16_gqa_x']:.4f}×`** (`{row['wall_vs_fp16_gqa_lcb95']:.4f}×` / `{row['clk_adj_vs_fp16_gqa_x']:.3f}×`) | "
            f"**`{row['wall_vs_fp16_base_x']:.4f}×`** (`{row['wall_vs_fp16_base_lcb95']:.4f}×` / `{row['clk_adj_vs_fp16_base_x']:.3f}×`) | "
            f"`{row['e38_worst_cosine']:.6f}` |"
        )

    lines.extend(
        [
            "",
            "#### Projected 32-Layer Memory Footprint (`Llama-3-8B`, 16 GB Tesla T4 Headroom `< 14.5 GiB`)",
            "",
            "| Suite | Arm | Weights (1L) | KV Cache (1L) | Total (1L) | Projected 32L | Fits 16 GB T4? |",
            "|---|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for suite in SUITES:
        for arm in SUITE_ARMS[suite]:
            finfo = fp[suite][arm]
            fits = "**Yes**" if finfo["fits_16gb_t4_32L_est"] else "No (OOM)"
            lines.append(
                f"| `{suite}` | `{arm}` | `{finfo['weights_1L_mib']:.2f} MiB` | "
                f"`{finfo['kv_cache_1L_mib']:.2f} MiB` | `{finfo['total_1L_mib']:.2f} MiB` | "
                f"`{finfo['projected_32L_gib']:.2f} GiB` | {fits} |"
            )

    lines.extend(
        [
            "",
            (
                "#### E38 Runtime Launch Plan & Spill-Free Kernel Occupancy ("
                f"`{kern['ptxas_zero_spill_entries']}/{kern['ptxas_entries_checked']}` PTXAS + "
                f"`{kern['runtime_zero_local_bytes_kernels']}/{kern['runtime_kernels_checked']}` "
                "Runtime Kernels Zero Spill)"
            ),
            "",
            "| `M` | Attention Kernel | Splits | CTAs | Waves | E38 Launches | E37 Launches | Spill-Free |",
            "|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for m in M_SWEEP:
        entry = plan[str(m)]
        lines.append(
            f"| `{m}` | `{entry['attn_kernel']}` | `{entry['num_splits']}` | "
            f"`{entry['ctas']}` | `{entry['waves']:.2f}` | `{entry['e38_launches']}` | "
            f"`{entry['e37_launches']}` | `{str(entry['spill_free']).lower()}` |"
        )

    lines.extend(
        [
            "",
            (
                "#### E38 Fused RMSNorm, W4A16 & 1-Warp FWHT128 Runtime Kernels ("
                f"`{kern['e38_runtime_zero_local_bytes_kernels']}/{kern['e38_runtime_kernels']}` "
                "Zero `local_bytes`)"
            ),
            "",
            "| Kernel | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for kname in sorted(e38_k):
        kinfo = e38_k[kname]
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
    temp = f".silicon-e38-report-{secrets.token_hex(12)}.tmp"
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
            if written is None or written <= 0:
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
                if written is None or written <= 0:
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
            "Validate a SILICON E38 Fused RMSNorm + W4A16 & 64K Tesla T4 (sm_75) "
            "receipt and independently re-derive all 270 blocks and 105 paired cells."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to E38 receipt JSON (default: bundled Bundle 10 receipt)",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="path to E38 benchmark script for script_sha256 & CUDA_SRC check (default: bundled script)",
    )
    parser.add_argument(
        "--no-script",
        action="store_true",
        help="skip on-disk benchmark script SHA-256 and CUDA_SRC AST verification",
    )
    parser.add_argument(
        "--pinned",
        action="store_true",
        help="pin receipt file, self-seal, script, and CUDA_SRC digests to Bundle 10 constants",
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
        default="json",
    )
    parser.add_argument(
        "--out",
        help="atomically write the JSON report to this path",
    )
    args = parser.parse_args(argv)
    if args.no_script and args.script is not None:
        parser.error("--no-script cannot be combined with --script")

    receipt_path = args.receipt if args.receipt is not None else default_receipt_path()
    script_path = (
        None
        if args.no_script
        else (args.script if args.script is not None else default_script_path())
    )
    expected_file_sha = args.expected_receipt_file_sha256 or (
        EXPECTED_RECEIPT_FILE_SHA256 if args.pinned else None
    )
    expected_seal_sha = args.expected_receipt_sha256 or (
        EXPECTED_RECEIPT_SHA256 if args.pinned else None
    )
    expected_script_sha = args.expected_script_sha256 or (
        EXPECTED_SCRIPT_SHA256 if args.pinned else None
    )
    expected_cuda_sha = args.expected_cuda_source_sha256 or (
        EXPECTED_CUDA_SOURCE_SHA256 if args.pinned else None
    )
    as_json = args.format == "json"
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
        if args.format == "markdown":
            text = render_markdown(report)
        elif args.format == "summary":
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
