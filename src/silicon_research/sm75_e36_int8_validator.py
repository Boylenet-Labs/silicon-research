"""SILICON E36-INT8: Tesla T4 (SM75) 32K receipt validator & 60/60-win re-deriver.

Offline, pure-standard-library, zero-``assert`` (``python3 -O``-safe) validator for
the Bundle 08 SILICON E36-INT8 Turing SM75 ``mma.sync.m16n8k8`` + ``ldmatrix`` 32K
head-to-head Tesla T4 receipt.

What this module independently verifies without trusting ``summary`` or stored pass flags:
  * Exact SHA-256 of the raw receipt file, internal canonical ``receipt_sha256`` self-seal,
    and (when supplied or in bundled/pinned mode) exact SHA-256 of the benchmark script
    and its AST-extracted ``CUDA_SRC`` string (never executing the script).
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict exact-int (never ``bool`` or ``float``) and finite float parsing (rejecting
    ``NaN``/``Infinity``), unpaired-surrogate rejection, and zero watt credit
    (``fleet_watt_credit_w == 0.0``, no other ``*credit*`` keys).
  * Complete schema & coverage verification: all 3 seeds (``3601``, ``7717``, ``90210``),
    all 5 ``M`` values (``1, 2, 4, 8, 16``), both regimes (``attention``, ``layer``),
    all 4 arms, all 240 randomized forward-then-reverse blocks, deterministic
    ``block_order`` reconstruction, spill-free ``nvcc``/``ptxas`` & ``kernel_facts``
    (16,640 B SMEM, 1 KV pass).
  * Independent re-verification of all positive controls (``1024/1024`` exact INT8 unpack,
    ``0/1024`` wrong bias, Hadamard/FWHT error bounds, INT8 KV roundtrip cosine >= 0.9999),
    all 10 short-context checks, all 120 arm pre-timing checks + 15 direct E36-vs-E35
    checks, all 45 negative controls (re-evaluating gates against raw control metrics),
    and all 120 timed arm correctness records (including attention cosine >= 0.9999).
  * Bottom-up arithmetic recomputation of every trial from its 2 raw blocks, every
    summary statistic from its 3 raw trials, and all 60 primary paired comparisons
    (``{attention, layer} x {1,2,4,8,16} x {e35_hybrid, fp16_gqa_shared} x
    {wall_ms, event_ms, mj_per_tok_32L}``) plus 30 secondary ``fp16_baseline``
    comparisons directly from raw ``trials``, failing closed on any contradiction,
    tampered summary, or flipped win.
  * Transparent reporting of scope limits and the raw-NVML-counter energy sensitivity at
    ``M=4`` layer vs ``e35_hybrid``.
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
    "ALL_RIVALS",
    "ARMS",
    "BUNDLED_DIR_REL",
    "BUNDLED_RECEIPT_REL",
    "BUNDLED_SCRIPT_REL",
    "CAVEATS",
    "EXPECTED_CUDA_SOURCE_SHA256",
    "EXPECTED_PRIMARY_CELLS",
    "EXPECTED_RECEIPT_FILE_SHA256",
    "EXPECTED_RECEIPT_SHA256",
    "EXPECTED_SCRIPT_SHA256",
    "EXPECTED_SECONDARY_CELLS",
    "EXPERIMENT_ID",
    "GATES",
    "MIN_ATTENTION_COSINE",
    "MODE",
    "M_SWEEP",
    "PRIMARY_METRICS",
    "PRIMARY_RIVALS",
    "RECEIPT_SCHEMA",
    "REGIMES",
    "REPORT_SCHEMA",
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
    "validate_bundled_e36",
    "validate_receipt",
    "write_report",
]

REPORT_SCHEMA = "boylenet.silicon.e36.int8_t4_validator_report.v1"
RECEIPT_SCHEMA = "boylenet.silicon.e36.validated_vs_e35_and_fp16_32k.v1"
EXPERIMENT_ID = "SILICON-E36-INT8-VS-E35-AND-FP16-32K-M1-TO-M16"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

EXPECTED_SCRIPT_SHA256 = (
    "ae8772bac77cddaddad244ed0a80555df37cff6ca34a0ea6c6a769153c415068"
)
EXPECTED_RECEIPT_FILE_SHA256 = (
    "089063c7be4ea4cd6ccc7f2cf5d23b25dffbe542969dc93b5e10b7ac2b33a41c"
)
EXPECTED_RECEIPT_SHA256 = (
    "79d648061361d4a3f9891f9606065961a8fedf7f94a4aa541c99b36c46df258a"
)
EXPECTED_CUDA_SOURCE_SHA256 = (
    "ec5288c42f25fa4ff56eebb00fed6a1c9e506328ae6618cbce64c3c24413f264"
)

BUNDLED_DIR_REL = Path("08_colab_t4_e36_int8_unified_ptx_32k")
BUNDLED_RECEIPT_REL = (
    BUNDLED_DIR_REL / "receipts" / "e36_validated_vs_e35_and_fp16_32k_receipt.json"
)
BUNDLED_SCRIPT_REL = (
    BUNDLED_DIR_REL / "scripts" / "e36_validated_vs_e35_and_fp16_32k.py"
)

MAX_BYTES = 4 << 20  # 4 MiB ceiling for receipt or script files
MAX_DEPTH = 64
MAX_STRING = 4096
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

# Model and protocol constants (pinned to the pre-registered E36 protocol).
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
MIN_NOISE_MARGIN = 0.01
MIN_TIMED_ITERS_PER_BLOCK = 40
BLOCKS_PER_ARM_PER_SEED = 2
EXPECTED_SMEM_BYTES = 16640
EXPECTED_UNPACK_CASES = 1024

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY = [7, 5]

REGIMES: tuple[str, ...] = ("attention", "layer")
M_SWEEP: tuple[int, ...] = (1, 2, 4, 8, 16)
SEEDS: tuple[int, ...] = (3601, 7717, 90210)
ARMS: tuple[str, ...] = (
    "fp16_baseline",
    "fp16_gqa_shared",
    "e35_hybrid",
    "e36_int8",
)
PRIMARY_RIVALS: tuple[str, ...] = ("e35_hybrid", "fp16_gqa_shared")
ALL_RIVALS: tuple[str, ...] = ("e35_hybrid", "fp16_gqa_shared", "fp16_baseline")
HEADLINE_METRICS: tuple[str, ...] = ("wall_ms", "event_ms")
PRIMARY_METRICS: tuple[str, ...] = ("wall_ms", "event_ms", "mj_per_tok_32L")
SECONDARY_METRIC = "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"
EXPECTED_PRIMARY_CELLS = (
    len(REGIMES) * len(M_SWEEP) * len(PRIMARY_RIVALS) * len(PRIMARY_METRICS)
)  # 60
EXPECTED_SECONDARY_CELLS = len(REGIMES) * len(M_SWEEP) * len(PRIMARY_METRICS)  # 30
SHORT_CONTEXT_SEQS: tuple[int, ...] = (64, 1024)

MIN_ATTENTION_COSINE = 0.9999
MAX_HADAMARD_SQ_ERR = 1e-5
MAX_FWHT_VS_HAD_ERR = 1e-3

GATES: dict[str, dict[str, float]] = {
    "attention/fp16": {
        "cosine": MIN_ATTENTION_COSINE,
        "max_abs_err": 0.002,
        "rel_l2_err": 0.002,
    },
    "attention/quant": {
        "cosine": MIN_ATTENTION_COSINE,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.0141,
    },
    "layer/fp16": {
        "cosine": MIN_ATTENTION_COSINE,
        "cosine_without_residual": MIN_ATTENTION_COSINE,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.01,
    },
    "layer/quant": {
        "cosine": 0.995,
        "cosine_without_residual": 0.985,
        "max_abs_err": 0.1,
        "rel_l2_err": 0.1,
    },
    "attention/e36_vs_e35_direct": {
        "cosine": 0.99999,
        "max_abs_err": 0.001,
        "rel_l2_err": 0.0045,
    },
}

NEGATIVE_CONTROL_REGIMES: dict[str, str] = {
    "attention output left in Hadamard space": "attention",
    "layer with W_o not folded by (I x H)": "layer",
    "attention output doubled (cosine is still 1)": "attention",
}

EXPECTED_MODEL_CONFIG: dict[str, Any] = {
    "arch": "Llama-3-8B-shaped decode layer, synthetic weights and KV cache",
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
        "short_context_checks",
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
        "process_id",
    }
)

_PROTOCOL_KEYS = frozenset(
    {
        "seeds",
        "blocks_per_arm_per_seed",
        "min_timed_iters_per_block",
        "block_window_s",
        "warmup_s_per_block",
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

CAVEATS: tuple[str, ...] = (
    (
        "PASS certifies offline receipt integrity and 60/60 paired benchmark win "
        "re-derivation only; fleet_watt_credit_w is strictly 0.0 W."
    ),
    (
        "The internal receipt_sha256 self-seal verifies internal consistency, not "
        "cryptographic GPU execution attestation."
    ),
    (
        "Single-T4 synthetic 32K layer benchmark: omits RMSNorm, RoPE, and KV append; "
        "32L tok/s and mJ/tok extrapolate one measured layer x 32; quantized layer "
        "error includes W4 weight error."
    ),
    (
        "Clock-adjusted ms at 1335 MHz is a secondary estimate and never enters the "
        "benchmark verdict."
    ),
    (
        "Substituting raw NVML counter deltas for edge-aligned energy estimates turns "
        "M=4 layer vs e35_hybrid into a TIE under the same block noise rule, though "
        "E36 still consumes less measured energy on every seed."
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
    """``<repo>/08_colab_t4_e36_int8_unified_ptx_32k`` next to ``src/``."""
    return Path(__file__).resolve().parents[2] / BUNDLED_DIR_REL


def default_receipt_path() -> Path:
    """Bundled E36-INT8 live Tesla T4 receipt path."""
    return Path(__file__).resolve().parents[2] / BUNDLED_RECEIPT_REL


def default_script_path() -> Path:
    """Bundled E36-INT8 benchmark script path."""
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
    """Parse E36 receipt bytes strictly without admitting NaN/Inf or duplicate keys."""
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
    """Read and strictly parse an E36 receipt; return (doc, file_sha256, (st_dev, st_ino))."""
    raw, identity = _read_regular_file(path)
    file_sha256 = hashlib.sha256(raw).hexdigest()
    return parse_receipt(raw), file_sha256, identity


def load_script_digests(
    path: str | os.PathLike[str],
) -> tuple[str, str, tuple[int, int]]:
    """Read an E36 benchmark script safely and return (file_sha256, cuda_src_sha256, id).

    Uses static ``ast.parse`` to locate module-level ``CUDA_SRC``; never executes code.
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

    # Reject any other binding, deletion, import, def/class, or global mutation of CUDA_SRC.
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
def logical_bytes(regime: str, arm: str, m: int) -> int:
    """Minimum logical bytes moved per iteration (matching the E36 protocol formula)."""
    if regime not in REGIMES:
        _fail("SCHEMA", f"unknown regime {regime!r}")
    if arm not in ARMS:
        _fail("SCHEMA", f"unknown arm {arm!r}")
    if type(m) is not int or m < 1:
        _fail("OUT_OF_RANGE", f"M must be an exact integer >= 1, got {m!r}")
    int8_kv = 2 * H_KV * SEQ_LEN * (HEAD_DIM + 2)
    fp16_kv = 2 * H_KV * SEQ_LEN * HEAD_DIM * 2
    n_weights = (
        N_QKV * D_MODEL + D_MODEL * D_MODEL + (2 * D_FF) * D_MODEL + D_MODEL * D_FF
    )
    if arm.startswith("fp16"):
        kv = fp16_kv if arm == "fp16_gqa_shared" else fp16_kv * GQA_G
        if regime == "layer" and arm == "fp16_baseline":
            kv += fp16_kv * (1 + GQA_G)
        return kv + (n_weights * 2 if regime == "layer" else 0)
    passes = 1 if arm == "e36_int8" else (GQA_G if m == 1 else (m * GQA_G + 15) // 16)
    weights = n_weights // 2 + (n_weights // GROUP_SIZE) * 2
    return int8_kv * passes + (weights if regime == "layer" else 0)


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
    rng = random.Random(f"e36-{seed}")
    groups = [(m, regime) for m in M_SWEEP for regime in REGIMES]
    rng.shuffle(groups)
    schedule: list[tuple[int, str, str]] = []
    for m, regime in groups:
        order = list(ARMS)
        rng.shuffle(order)
        schedule.extend((m, regime, arm) for arm in order)
    schedule.extend(schedule[::-1])
    return [f"M={m} {regime} {arm}" for m, regime, arm in schedule]


def _classify_pair(
    geomean: float,
    min_ratio: float,
    max_ratio: float,
    margin: float,
) -> str:
    if geomean >= 1.0 + margin and min_ratio > 1.0:
        return "E36_WIN"
    if geomean <= 1.0 / (1.0 + margin) and max_ratio < 1.0:
        return "E36_LOSS"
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
        _num(proto["reference_clock_mhz"], "protocol.reference_clock_mhz", _POS_MHZ)
        != REF_CLOCK_MHZ
    ):
        _fail("SCHEMA", f"protocol.reference_clock_mhz must be {REF_CLOCK_MHZ}")
    arms_obj = _obj(proto["arms"], frozenset(ARMS), "protocol.arms")
    for arm in ARMS:
        _str(arms_obj[arm], f"protocol.arms.{arm}")
    _str(proto["ordering"], "protocol.ordering")

    gates_obj = _obj(doc["gates"], frozenset(GATES), "gates")
    for gname, expected_limits in GATES.items():
        gentry = _obj(gates_obj[gname], frozenset(expected_limits), f"gates.{gname}")
        for metric, want_limit in expected_limits.items():
            got_limit = _num(gentry[metric], f"gates.{gname}.{metric}", (0.0, 10.0))
            if got_limit != want_limit:
                _fail(
                    "GATE_TAMPERED",
                    f"gates.{gname}.{metric}={got_limit}, expected pre-registered {want_limit}",
                )

    return doc


def _verify_hardware_and_build(
    doc: Row, holds: set[str], flags: set[str]
) -> tuple[Row, Row]:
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
    _int(hw["process_id"], "hardware.process_id", 1, INT64_MAX)
    cc = hw["compute_capability"]
    if (
        not isinstance(cc, list)
        or len(cc) != 2
        or any(type(part) is not int for part in cc)
    ):
        _fail("SCHEMA", "hardware.compute_capability must be [major, minor]")
    if gpu_name != GPU_NAME or cc != COMPUTE_CAPABILITY:
        holds.add("NOT_SM75_TESLA_T4")

    nvcc = _obj(
        doc["nvcc_build"], frozenset({"flags", "seconds", "ptxas"}), "nvcc_build"
    )
    if not isinstance(nvcc["flags"], list) or not all(
        type(f) is str and bool(f) for f in nvcc["flags"]
    ):
        _fail("SCHEMA", "nvcc_build.flags must be a list of strings")
    _num(nvcc["seconds"], "nvcc_build.seconds", (0.0, 86400.0))
    ptxas = nvcc["ptxas"]
    if not isinstance(ptxas, dict) or not ptxas:
        _fail("SCHEMA", "nvcc_build.ptxas must be a non-empty object")
    e36_ptxas_count = 0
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
        if "e36" in sym and "gqa_int8_mma_stage1_kernel" in sym:
            e36_ptxas_count += 1
            if stack_b != 0 or store_b != 0 or load_b != 0:
                holds.add("E36_KERNEL_SPILL_DETECTED")
            if smem_b != EXPECTED_SMEM_BYTES:
                holds.add("E36_KERNEL_SMEM_MISMATCH")
    if e36_ptxas_count == 0:
        _fail("SCHEMA", "nvcc_build.ptxas missing E36 stage-1 kernel symbols")

    kf = _obj(
        doc["kernel_facts"],
        frozenset({"num_sm", "kernels", "e36_plan", "note"}),
        "kernel_facts",
    )
    num_sm = _int(kf["num_sm"], "kernel_facts.num_sm", 1, 1024)
    _str(kf["note"], "kernel_facts.note")
    kernels = kf["kernels"]
    if not isinstance(kernels, dict) or not kernels:
        _fail("SCHEMA", "kernel_facts.kernels must be a non-empty object")
    parsed_kernels: dict[str, Row] = {}
    for kname, kraw in kernels.items():
        kentry = _obj(
            kraw,
            frozenset(
                {"registers", "shared_bytes", "local_bytes", "max_blocks_per_sm"}
            ),
            f"kernel_facts.kernels.{kname}",
        )
        regs = _int(
            kentry["registers"], f"kernel_facts.kernels.{kname}.registers", 1, 255
        )
        shared_b = _int(
            kentry["shared_bytes"],
            f"kernel_facts.kernels.{kname}.shared_bytes",
            0,
            1 << 20,
        )
        local_b = _int(
            kentry["local_bytes"],
            f"kernel_facts.kernels.{kname}.local_bytes",
            0,
            1 << 20,
        )
        max_blk = _int(
            kentry["max_blocks_per_sm"],
            f"kernel_facts.kernels.{kname}.max_blocks_per_sm",
            1,
            64,
        )
        parsed_kernels[kname] = {
            "registers": regs,
            "shared_bytes": shared_b,
            "local_bytes": local_b,
            "max_blocks_per_sm": max_blk,
        }
        if kname.startswith("e36"):
            if local_b != 0:
                holds.add("E36_KERNEL_SPILL_DETECTED")
            if shared_b != EXPECTED_SMEM_BYTES:
                holds.add("E36_KERNEL_SMEM_MISMATCH")

    plan = _obj(
        kf["e36_plan"], frozenset(str(m) for m in M_SWEEP), "kernel_facts.e36_plan"
    )
    plan_summary: dict[str, Row] = {}
    for m in M_SWEEP:
        pentry = _obj(
            plan[str(m)],
            frozenset(
                {"kernel", "num_splits", "ctas", "waves", "spill_free", "kv_passes"}
            ),
            f"kernel_facts.e36_plan.{m}",
        )
        kname = _str(pentry["kernel"], f"kernel_facts.e36_plan.{m}.kernel")
        if kname not in parsed_kernels:
            _fail(
                "SCHEMA",
                f"kernel_facts.e36_plan.{m} references unknown kernel {kname!r}",
            )
        if not kname.startswith("e36"):
            _fail(
                "SCHEMA",
                f"kernel_facts.e36_plan.{m} must reference an e36* kernel, got {kname!r}",
            )
        kinfo = parsed_kernels[kname]
        if kinfo["local_bytes"] != 0:
            holds.add("E36_KERNEL_SPILL_DETECTED")
        if kinfo["shared_bytes"] != EXPECTED_SMEM_BYTES:
            holds.add("E36_KERNEL_SMEM_MISMATCH")
        splits = _int(pentry["num_splits"], f"e36_plan.{m}.num_splits", 1, 1024)
        ctas = _int(pentry["ctas"], f"e36_plan.{m}.ctas", 1, 65536)
        waves = _num(pentry["waves"], f"e36_plan.{m}.waves", _POS_RATIO)
        spill_free = _bool(pentry["spill_free"], f"e36_plan.{m}.spill_free")
        kv_passes = _int(pentry["kv_passes"], f"e36_plan.{m}.kv_passes", 1, 64)
        if ctas != splits * H_KV:
            _fail(
                "DERIVED_MISMATCH",
                f"kernel_facts.e36_plan.{m}.ctas={ctas}, expected {splits * H_KV}",
            )
        expected_waves = ctas / (num_sm * parsed_kernels[kname]["max_blocks_per_sm"])
        _check_close(
            waves, expected_waves, f"kernel_facts.e36_plan.{m}.waves", rel_tol=1e-4
        )
        if not spill_free:
            holds.add("E36_KERNEL_SPILL_DETECTED")
        if kv_passes != 1:
            holds.add("E36_KV_PASSES_NOT_ONE")
        plan_summary[str(m)] = {
            "kernel": kname,
            "registers": parsed_kernels[kname]["registers"],
            "shared_bytes": parsed_kernels[kname]["shared_bytes"],
            "local_bytes": parsed_kernels[kname]["local_bytes"],
            "max_blocks_per_sm": parsed_kernels[kname]["max_blocks_per_sm"],
            "num_splits": splits,
            "ctas": ctas,
            "waves": waves,
            "spill_free": spill_free,
            "kv_passes": kv_passes,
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
    _str(energy["source"], "energy.source")
    _str(energy["counter_probe"], "energy.counter_probe")
    if _bool(energy["is_fallback"], "energy.is_fallback"):
        holds.add("ENERGY_FALLBACK_USED")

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
            "energy_source": energy["source"],
            "energy_is_fallback": energy["is_fallback"],
            "burn_in_steady": burn["reached_steady_temperature"],
        },
        {
            "num_sm": num_sm,
            "e36_ptxas_kernels_checked": e36_ptxas_count,
            "e36_plan": plan_summary,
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


def _verify_controls_and_prechecks(doc: Row, holds: set[str]) -> tuple[Row, list[str]]:
    derived_failures: list[str] = []

    # 1. Positive controls
    pc = _obj(
        doc["positive_controls"],
        frozenset(
            {
                "hadamard_squared_is_identity_max_abs_err",
                "fwht_kernel_vs_hadamard_max_abs_err",
                "int8_kv_roundtrip",
                "int8_unpack_exact",
                "int8_unpack_exact_with_wrong_bias",
                "int8_unpack_cases",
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
    fwht_err = _num(
        pc["fwht_kernel_vs_hadamard_max_abs_err"],
        "positive_controls.fwht_kernel_vs_hadamard_max_abs_err",
        _NONNEG_ERR,
    )
    rt = _validate_metric_dict(
        pc["int8_kv_roundtrip"],
        "positive_controls.int8_kv_roundtrip",
        expect_finite_flag=True,
        expect_without_residual=False,
    )
    unpack_cases = _int(
        pc["int8_unpack_cases"], "positive_controls.int8_unpack_cases", 1, 1 << 20
    )
    unpack_exact = _int(
        pc["int8_unpack_exact"], "positive_controls.int8_unpack_exact", 0, unpack_cases
    )
    unpack_wrong = _int(
        pc["int8_unpack_exact_with_wrong_bias"],
        "positive_controls.int8_unpack_exact_with_wrong_bias",
        0,
        unpack_cases,
    )
    stored_pc_pass = _bool(pc["pass"], "positive_controls.pass")
    rt_cos = rt["cosine"]
    recomputed_pc_pass = (
        had_err < MAX_HADAMARD_SQ_ERR
        and fwht_err < MAX_FWHT_VS_HAD_ERR
        and rt["finite"] is True
        and type(rt_cos) is float
        and rt_cos >= MIN_ATTENTION_COSINE
        and unpack_cases == EXPECTED_UNPACK_CASES
        and unpack_exact == EXPECTED_UNPACK_CASES
        and unpack_wrong == 0
    )
    if stored_pc_pass != recomputed_pc_pass:
        _fail(
            "DERIVED_MISMATCH",
            f"positive_controls.pass={stored_pc_pass} contradicts recomputed {recomputed_pc_pass}",
        )
    if not recomputed_pc_pass:
        holds.add("POSITIVE_CONTROLS_FAILED")

    # 2. Pre-timing checks (3 seeds x 5 M x (4 attention + 1 direct + 4 layer))
    pre = _obj(
        doc["pre_timing_checks"],
        frozenset(str(seed) for seed in SEEDS),
        "pre_timing_checks",
    )
    pre_arm_count = 0
    pre_direct_count = 0
    min_e36_attn_cos = 1.0
    max_direct_rel_l2 = 0.0
    for seed in SEEDS:
        by_m = _obj(
            pre[str(seed)],
            frozenset(str(m) for m in M_SWEEP),
            f"pre_timing_checks.{seed}",
        )
        for m in M_SWEEP:
            cell = _obj(
                by_m[str(m)],
                frozenset(REGIMES),
                f"pre_timing_checks.{seed}.{m}",
            )
            attn_obj = _obj(
                cell["attention"],
                frozenset((*ARMS, "e36_vs_e35_direct")),
                f"pre_timing_checks.{seed}.{m}.attention",
            )
            for arm in ARMS:
                where = f"pre_timing_checks.{seed}.{m}.attention.{arm}"
                metrics = _validate_metric_dict(
                    attn_obj[arm],
                    where,
                    expect_finite_flag=True,
                    expect_without_residual=False,
                )
                pre_arm_count += 1
                if metrics["finite"] is not True:
                    derived_failures.append(f"{where}: non-finite output")
                derived_failures.extend(
                    _evaluate_gate(metrics, GATES[_gate_key("attention", arm)], where)
                )
                if arm == "e36_int8" and type(metrics["cosine"]) is float:
                    min_e36_attn_cos = min(min_e36_attn_cos, metrics["cosine"])

            direct_where = f"pre_timing_checks.{seed}.{m}.attention.e36_vs_e35_direct"
            direct = _validate_metric_dict(
                attn_obj["e36_vs_e35_direct"],
                direct_where,
                expect_finite_flag=True,
                expect_without_residual=False,
            )
            pre_direct_count += 1
            if direct["finite"] is not True:
                derived_failures.append(f"{direct_where}: non-finite output")
            derived_failures.extend(
                _evaluate_gate(
                    direct, GATES["attention/e36_vs_e35_direct"], direct_where
                )
            )
            if type(direct["rel_l2_err"]) is float:
                max_direct_rel_l2 = max(max_direct_rel_l2, direct["rel_l2_err"])

            layer_obj = _obj(
                cell["layer"],
                frozenset(ARMS),
                f"pre_timing_checks.{seed}.{m}.layer",
            )
            for arm in ARMS:
                where = f"pre_timing_checks.{seed}.{m}.layer.{arm}"
                metrics = _validate_metric_dict(
                    layer_obj[arm],
                    where,
                    expect_finite_flag=True,
                    expect_without_residual=True,
                )
                pre_arm_count += 1
                if metrics["finite"] is not True:
                    derived_failures.append(f"{where}: non-finite output")
                derived_failures.extend(
                    _evaluate_gate(metrics, GATES[_gate_key("layer", arm)], where)
                )

    # 3. Short-context checks (S in {64, 1024} x M in {1, 2, 4, 8, 16})
    short_raw = doc["short_context_checks"]
    if not isinstance(short_raw, list):
        _fail("SCHEMA", "short_context_checks must be a list")
    seen_short: set[tuple[int, int]] = set()
    for idx, item in enumerate(short_raw):
        where = f"short_context_checks[{idx}]"
        entry = _obj(
            item,
            frozenset(
                {"seq_len", "M", "finite", "cosine", "max_abs_err", "rel_l2_err"}
            ),
            where,
        )
        seq_len = _int(entry["seq_len"], f"{where}.seq_len", 1, SEQ_LEN)
        m = _int(entry["M"], f"{where}.M", 1, 64)
        pair = (seq_len, m)
        if pair in seen_short:
            _fail(
                "SCHEMA",
                f"duplicate short_context_checks entry for (S={seq_len}, M={m})",
            )
        seen_short.add(pair)
        metrics = _validate_metric_dict(
            {
                "finite": entry["finite"],
                "cosine": entry["cosine"],
                "max_abs_err": entry["max_abs_err"],
                "rel_l2_err": entry["rel_l2_err"],
            },
            where,
            expect_finite_flag=True,
            expect_without_residual=False,
        )
        if metrics["finite"] is not True:
            derived_failures.append(f"{where}: non-finite output")
        derived_failures.extend(
            _evaluate_gate(metrics, GATES["attention/quant"], where)
        )
        if type(metrics["cosine"]) is float:
            min_e36_attn_cos = min(min_e36_attn_cos, metrics["cosine"])
    expected_short = {(s, m) for s in SHORT_CONTEXT_SEQS for m in M_SWEEP}
    if seen_short != expected_short:
        _fail(
            "SCHEMA",
            f"short_context_checks pairs mismatch: missing={sorted(expected_short - seen_short)}",
        )

    # 4. Negative controls (3 seeds x 5 M x 3 controls = 45)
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
        if ctrl not in NEGATIVE_CONTROL_REGIMES:
            _fail("SCHEMA", f"{where}.control unknown: {ctrl!r}")
        regime = NEGATIVE_CONTROL_REGIMES[ctrl]
        key = (seed, m, ctrl)
        if key in seen_neg:
            _fail("SCHEMA", f"duplicate negative control {key!r}")
        seen_neg.add(key)
        metrics = _validate_metric_dict(
            entry["metrics"],
            f"{where}.metrics",
            expect_finite_flag=True,
            expect_without_residual=(regime == "layer"),
        )
        stored_rejected = _bool(entry["rejected"], f"{where}.rejected")
        recomputed_rejected = (metrics["finite"] is not True) or bool(
            _evaluate_gate(metrics, GATES[_gate_key(regime, "e36_int8")], where)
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
        for ctrl in NEGATIVE_CONTROL_REGIMES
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
            "int8_unpack_exact": unpack_exact,
            "int8_unpack_cases": unpack_cases,
            "int8_unpack_exact_with_wrong_bias": unpack_wrong,
            "int8_kv_roundtrip_cosine": rt_cos,
            "pre_timing_arm_checks": pre_arm_count,
            "pre_timing_direct_checks": pre_direct_count,
            "short_context_checks": len(seen_short),
            "negative_controls_total": len(seen_neg),
            "negative_controls_rejected": neg_rejected_count,
            "min_e36_precheck_attention_cosine": min_e36_attn_cos,
            "max_e36_vs_e35_direct_rel_l2": max_direct_rel_l2,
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
    # 6-sig-fig input rounding can shift stdev by up to ~2e-5 * mean when CV is small.
    std_abs_tol = max(1e-7, 2e-5 * abs(calc_mean))
    _check_close(rep_std, calc_std, f"{where}.std", rel_tol=1e-4, abs_tol=std_abs_tol)
    _check_close(rep_cv, calc_cv, f"{where}.cv_pct", rel_tol=1e-4, abs_tol=2e-3)


def _verify_trials_and_rederive(
    doc: Row,
    holds: set[str],
    flags: set[str],
    derived_failures: list[str],
) -> Row:
    trials_root = _obj(doc["trials"], frozenset(REGIMES), "trials")
    summary_root = _obj(doc["summary"], frozenset(REGIMES), "summary")

    total_blocks = 0
    total_trials = 0
    total_timed_iters = 0
    power_capped_blocks = 0
    thermally_throttled_blocks = 0
    max_wall_event_gap_pct = 0.0
    worst_e36_attn_cos = 1.0
    worst_e36_attn_max_abs = 0.0
    worst_e36_attn_rel_l2 = 0.0
    worst_e36_layer_cos = 1.0
    worst_e36_layer_cos_no_res = 1.0
    worst_e36_layer_max_abs = 0.0
    worst_e36_layer_rel_l2 = 0.0

    primary_calls: list[Row] = []
    secondary_calls: list[Row] = []
    table_rows: list[Row] = []
    raw_counter_non_wins: list[Row] = []
    min_primary_ci95_lo = math.inf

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

                    # Validate the 2 raw blocks and recompute all trial-level metrics from them.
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
                        _str(b_obj["energy_method"], f"{b_where}.energy_method")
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
                                "energy_method": b_obj["energy_method"],
                                "sm_clock_mhz": b_clk,
                                "temp_c_start": b_t_start,
                                "temp_c_end": b_t_end,
                                "throttle_bits": b_bits,
                            }
                        )

                    # Recompute trial record from the 2 blocks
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
                        logical_bytes(regime, arm, m) / 1e9 / (calc_wall / 1000.0)
                    )
                    calc_gap = 100.0 * (calc_wall / calc_event - 1.0)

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
                        (-100.0, 1000.0),
                    )
                    max_wall_event_gap_pct = max(max_wall_event_gap_pct, abs(rep_gap))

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
                        expect_without_residual=(regime == "layer"),
                    )
                    derived_failures.extend(
                        _evaluate_gate(corr, GATES[_gate_key(regime, arm)], a_where)
                    )
                    if arm == "e36_int8":
                        if regime == "attention":
                            if type(corr["cosine"]) is float:
                                worst_e36_attn_cos = min(
                                    worst_e36_attn_cos, corr["cosine"]
                                )
                            if type(corr["max_abs_err"]) is float:
                                worst_e36_attn_max_abs = max(
                                    worst_e36_attn_max_abs, corr["max_abs_err"]
                                )
                            if type(corr["rel_l2_err"]) is float:
                                worst_e36_attn_rel_l2 = max(
                                    worst_e36_attn_rel_l2, corr["rel_l2_err"]
                                )
                        else:
                            if type(corr["cosine"]) is float:
                                worst_e36_layer_cos = min(
                                    worst_e36_layer_cos, corr["cosine"]
                                )
                            if type(corr.get("cosine_without_residual")) is float:
                                worst_e36_layer_cos_no_res = min(
                                    worst_e36_layer_cos_no_res,
                                    float(corr["cosine_without_residual"]),
                                )
                            if type(corr["max_abs_err"]) is float:
                                worst_e36_layer_max_abs = max(
                                    worst_e36_layer_max_abs, corr["max_abs_err"]
                                )
                            if type(corr["rel_l2_err"]) is float:
                                worst_e36_layer_rel_l2 = max(
                                    worst_e36_layer_rel_l2, corr["rel_l2_err"]
                                )

                    parsed_arms[arm] = {
                        "wall_ms": calc_wall,
                        "event_ms": calc_event,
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
                        "rep_sm_clock_mhz": rep_clk,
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
                frozenset({"arms", "e36_vs"}),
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
                calc_tok_mean = statistics.fmean(
                    float(t["tok_s_32L"]) for t in arm_trials
                )
                calc_w_mean = statistics.fmean(
                    float(t["avg_power_w"]) for t in arm_trials
                )
                calc_eff = statistics.fmean(
                    float(t["effective_memory_gb_s"]) for t in arm_trials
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
                    expect_without_residual=(regime == "layer"),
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
                    "effective_memory_gb_s": calc_eff,
                    "worst_cosine": sa_worst["cosine"],
                }

            # Independently recompute ALL paired comparisons directly from raw trials!
            s_vs = _obj(
                s_cell["e36_vs"], frozenset(ALL_RIVALS), f"summary.{regime}.{m}.e36_vs"
            )
            row_geomeans: dict[str, dict[str, float]] = {}
            for rival in ALL_RIVALS:
                sr = _obj(
                    s_vs[rival],
                    frozenset((*PRIMARY_METRICS, SECONDARY_METRIC)),
                    f"summary.{regime}.{m}.e36_vs.{rival}",
                )
                row_geomeans[rival] = {}
                for metric in (*PRIMARY_METRICS, SECONDARY_METRIC):
                    m_where = f"summary.{regime}.{m}.e36_vs.{rival}.{metric}"
                    is_primary_metric = metric != SECONDARY_METRIC
                    want_keys = (
                        frozenset(
                            {
                                "per_seed",
                                "geomean",
                                "min",
                                "max",
                                "ci95",
                                "noise_margin",
                                "call",
                            }
                        )
                        if is_primary_metric
                        else frozenset({"per_seed", "geomean", "min", "max", "ci95"})
                    )
                    rep_p = _obj(sr[metric], want_keys, m_where)

                    ratios = [
                        float(t["arms"][rival][metric])
                        / float(t["arms"]["e36_int8"][metric])
                        for t in parsed_trials
                    ]
                    logs = [math.log(r) for r in ratios]
                    mean_log = statistics.fmean(logs)
                    calc_gm = math.exp(mean_log)
                    calc_min = min(ratios)
                    calc_max = max(ratios)
                    half = T95_DF2 * statistics.stdev(logs) / math.sqrt(len(logs))
                    calc_ci_lo = math.exp(mean_log - half)
                    calc_ci_hi = math.exp(mean_log + half)
                    row_geomeans[rival][metric] = calc_gm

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
                    rep_ci = rep_p["ci95"]
                    if not isinstance(rep_ci, list) or len(rep_ci) != 2:
                        _fail("SCHEMA", f"{m_where}.ci95 must be [lo, hi]")
                    _check_close(
                        _num(rep_ci[0], f"{m_where}.ci95[0]", _POS_RATIO),
                        calc_ci_lo,
                        f"{m_where}.ci95[0]",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )
                    _check_close(
                        _num(rep_ci[1], f"{m_where}.ci95[1]", _POS_RATIO),
                        calc_ci_hi,
                        f"{m_where}.ci95[1]",
                        rel_tol=1e-4,
                        code="FABRICATED_SUMMARY",
                    )

                    if is_primary_metric:
                        blk_key = (
                            "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
                        )
                        calc_margin = MIN_NOISE_MARGIN
                        for t in parsed_trials:
                            for arm_name in (rival, "e36_int8"):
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
                            calc_gm, calc_min, calc_max, calc_margin
                        )
                        rep_call = _str(rep_p["call"], f"{m_where}.call")
                        if rep_call != calc_call:
                            _fail(
                                "FABRICATED_SUMMARY",
                                f"{m_where}.call={rep_call!r} contradicts recomputed "
                                f"{calc_call!r} (geomean={calc_gm:.6f}, min={calc_min:.6f}, "
                                f"margin={calc_margin:.6f})",
                            )
                        cell_entry: Row = {
                            "regime": regime,
                            "M": m,
                            "rival": rival,
                            "metric": metric,
                            "geomean": round(calc_gm, 6),
                            "min_seed_ratio": round(calc_min, 6),
                            "max_seed_ratio": round(calc_max, 6),
                            "ci95_lo": round(calc_ci_lo, 6),
                            "ci95_hi": round(calc_ci_hi, 6),
                            "noise_margin": round(calc_margin, 6),
                            "call": calc_call,
                        }
                        if rival in PRIMARY_RIVALS:
                            primary_calls.append(cell_entry)
                            min_primary_ci95_lo = min(min_primary_ci95_lo, calc_ci_lo)
                        else:
                            secondary_calls.append(cell_entry)

                # Diagnostic: raw NVML counter delta energy sensitivity (primary rivals only)
                if rival in PRIMARY_RIVALS and all(
                    t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"] is not None
                    and t["arms"]["e36_int8"]["mj_per_tok_32L_raw_counter_delta"]
                    is not None
                    for t in parsed_trials
                ):
                    raw_ratios = [
                        float(t["arms"][rival]["mj_per_tok_32L_raw_counter_delta"])
                        / float(
                            t["arms"]["e36_int8"]["mj_per_tok_32L_raw_counter_delta"]
                        )
                        for t in parsed_trials
                    ]
                    raw_gm = math.exp(statistics.fmean(math.log(r) for r in raw_ratios))
                    raw_margin = MIN_NOISE_MARGIN
                    for t in parsed_trials:
                        for arm_name in (rival, "e36_int8"):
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
                        raw_gm, min(raw_ratios), max(raw_ratios), raw_margin
                    )
                    if raw_call != "E36_WIN":
                        raw_counter_non_wins.append(
                            {
                                "regime": regime,
                                "M": m,
                                "rival": rival,
                                "geomean": round(raw_gm, 6),
                                "min_seed_ratio": round(min(raw_ratios), 6),
                                "noise_margin": round(raw_margin, 6),
                                "call": raw_call,
                            }
                        )

            table_rows.append(
                {
                    "regime": regime,
                    "M": m,
                    "e36_wall_ms": round(arm_means["e36_int8"]["wall_ms"], 4),
                    "e36_event_ms": round(arm_means["e36_int8"]["event_ms"], 4),
                    "e35_wall_ms": round(arm_means["e35_hybrid"]["wall_ms"], 4),
                    "fp16_gqa_shared_wall_ms": round(
                        arm_means["fp16_gqa_shared"]["wall_ms"], 4
                    ),
                    "fp16_baseline_wall_ms": round(
                        arm_means["fp16_baseline"]["wall_ms"], 4
                    ),
                    "e36_tok_s_32L": round(arm_means["e36_int8"]["tok_s_32L"], 2),
                    "e36_mj_per_tok_32L": round(
                        arm_means["e36_int8"]["mj_per_tok_32L"], 2
                    ),
                    "e36_eff_bw_gb_s": round(
                        arm_means["e36_int8"]["effective_memory_gb_s"], 2
                    ),
                    "e36_worst_cosine": arm_means["e36_int8"]["worst_cosine"],
                    "wall_vs_e35_x": round(row_geomeans["e35_hybrid"]["wall_ms"], 3),
                    "wall_vs_fp16_gqa_x": round(
                        row_geomeans["fp16_gqa_shared"]["wall_ms"], 3
                    ),
                    "wall_vs_fp16_base_x": round(
                        row_geomeans["fp16_baseline"]["wall_ms"], 3
                    ),
                    "mj_vs_e35_x": round(
                        row_geomeans["e35_hybrid"]["mj_per_tok_32L"], 3
                    ),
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

    # Cross-check stored correctness_failures and receipt verdict against re-derived verdict!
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

    primary_wins = sum(1 for c in primary_calls if c["call"] == "E36_WIN")
    primary_ties = sum(1 for c in primary_calls if c["call"] == "TIE")
    primary_losses = sum(1 for c in primary_calls if c["call"] == "E36_LOSS")
    secondary_wins = sum(1 for c in secondary_calls if c["call"] == "E36_WIN")

    if derived_failures or len(primary_calls) != EXPECTED_PRIMARY_CELLS:
        derived_verdict = "E36_REJECTED_FAIL_CLOSED"
    elif primary_wins == EXPECTED_PRIMARY_CELLS:
        derived_verdict = "E36_BEATS_E35_AND_FP16"
    elif primary_wins > 0:
        derived_verdict = "E36_MIXED"
    else:
        derived_verdict = "E36_NOT_BETTER"

    stored_verdict = str(doc["verdict"])
    if stored_verdict != derived_verdict:
        _fail(
            "VERDICT_MISMATCH",
            f"receipt verdict={stored_verdict!r} contradicts recomputed {derived_verdict!r} "
            f"(primary wins={primary_wins}/{EXPECTED_PRIMARY_CELLS}, "
            f"correctness_failures={len(derived_failures)})",
        )

    if derived_failures:
        holds.add("CORRECTNESS_GATES_FAILED")
    if worst_e36_attn_cos < MIN_ATTENTION_COSINE:
        holds.add("E36_ATTENTION_COSINE_BELOW_0_9999")
    if (
        primary_wins != EXPECTED_PRIMARY_CELLS
        or primary_ties != 0
        or primary_losses != 0
    ):
        holds.add("PERFORMANCE_NOT_60_OF_60_WINS")
    if (
        len(secondary_calls) != EXPECTED_SECONDARY_CELLS
        or secondary_wins != EXPECTED_SECONDARY_CELLS
    ):
        holds.add("SECONDARY_FP16_BASELINE_NOT_30_OF_30_WINS")
    if derived_verdict != "E36_BEATS_E35_AND_FP16":
        holds.add("RECEIPT_VERDICT_NOT_E36_BEATS_E35_AND_FP16")

    return {
        "total_blocks": total_blocks,
        "total_arm_trials": total_trials,
        "total_timed_iterations": total_timed_iters,
        "power_capped_blocks": power_capped_blocks,
        "thermally_throttled_blocks": thermally_throttled_blocks,
        "max_wall_vs_event_gap_pct": round(max_wall_event_gap_pct, 6),
        "primary_cells_total": len(primary_calls),
        "primary_wins": primary_wins,
        "primary_ties": primary_ties,
        "primary_losses": primary_losses,
        "secondary_fp16_baseline_total": len(secondary_calls),
        "secondary_fp16_baseline_wins": secondary_wins,
        "min_primary_ci95_lo": round(min_primary_ci95_lo, 6)
        if math.isfinite(min_primary_ci95_lo)
        else None,
        "derived_receipt_verdict": derived_verdict,
        "correctness_failures_count": len(derived_failures),
        "e36_worst_timed_errors": {
            "attention_min_cosine": worst_e36_attn_cos,
            "attention_max_abs_err": worst_e36_attn_max_abs,
            "attention_max_rel_l2": worst_e36_attn_rel_l2,
            "layer_min_cosine": worst_e36_layer_cos,
            "layer_min_cosine_without_residual": worst_e36_layer_cos_no_res,
            "layer_max_abs_err": worst_e36_layer_max_abs,
            "layer_max_rel_l2": worst_e36_layer_rel_l2,
        },
        "table_rows": table_rows,
        "primary_cells": primary_calls,
        "secondary_cells": secondary_calls,
        "raw_counter_energy_sensitivity_non_wins": raw_counter_non_wins,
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
    """Validate an E36-INT8 receipt and independently re-derive all 60/60 paired wins.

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
        holds.add("E36_SIMULATED_RECEIPT_IS_NOT_EVIDENCE")
    if admitted["status"] != "COMPLETE":
        holds.add("RECEIPT_STATUS_NOT_COMPLETE")

    hardware_summary, kernel_summary = _verify_hardware_and_build(
        admitted, holds, flags
    )
    scheduled_blocks = _verify_block_order(admitted)
    controls_summary, derived_failures = _verify_controls_and_prechecks(admitted, holds)
    if controls_summary["min_e36_precheck_attention_cosine"] < MIN_ATTENTION_COSINE:
        holds.add("E36_ATTENTION_COSINE_BELOW_0_9999")

    trials_summary = _verify_trials_and_rederive(
        admitted, holds, flags, derived_failures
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


def validate_bundled_e36(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Load and verify the bundled E36 receipt + script with all digests pinned."""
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
    """Compact human-readable summary of an E36 validation report."""
    perf = report["performance"]
    ctrl = report["controls"]
    dig = report["digests"]
    env = report["envelope"]
    worst = perf["e36_worst_timed_errors"]
    lines = [
        (
            f"SILICON E36-INT8 {report['verdict']} [{report['mode']}] "
            f"receipt_verdict={env['derived_receipt_verdict']}"
        ),
        (
            f"Primary paired wins: {perf['primary_wins']}/{perf['primary_cells_total']} "
            f"(ties={perf['primary_ties']}, losses={perf['primary_losses']}); "
            f"secondary fp16_baseline wins: "
            f"{perf['secondary_fp16_baseline_wins']}/{perf['secondary_fp16_baseline_total']}"
        ),
        (
            f"Trials: {perf['total_arm_trials']} arm trials, {perf['total_blocks']} blocks, "
            f"{perf['total_timed_iterations']} timed iters; "
            f"min 95% CI LCB={perf['min_primary_ci95_lo']}x"
        ),
        (
            f"Controls: positive_pass={ctrl['positive_controls_pass']} "
            f"(unpack={ctrl['int8_unpack_exact']}/{ctrl['int8_unpack_cases']}, "
            f"wrong_bias={ctrl['int8_unpack_exact_with_wrong_bias']}), "
            f"prechecks={ctrl['pre_timing_arm_checks']}+{ctrl['pre_timing_direct_checks']} direct, "
            f"short_ctx={ctrl['short_context_checks']}, "
            f"neg_rejected={ctrl['negative_controls_rejected']}/{ctrl['negative_controls_total']}"
        ),
        (
            f"Worst E36 timed errors: attn_min_cos={worst['attention_min_cosine']} "
            f"(max_abs={worst['attention_max_abs_err']}, rel_l2={worst['attention_max_rel_l2']}); "
            f"layer_min_cos={worst['layer_min_cosine']} "
            f"(no_res={worst['layer_min_cosine_without_residual']})"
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
    """Render re-derived E36-INT8 tables as GitHub-flavored Markdown."""
    perf = report["performance"]
    plan = report["kernels"]["e36_plan"]
    lines: list[str] = [
        "#### E36-INT8 Head-to-Head Re-Derived Summary (`S = 32768`, 3 Seeds × 2 Reverse-Ordered Blocks)",
        "",
        (
            "| Regime | `M` | `e36_int8` Wall (ms) | `e35_hybrid` Wall (ms) | "
            "`fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | "
            "Wall vs E35 | Wall vs Shared FP16 | Wall vs FP16 Base | "
            "mJ/tok vs E35 | mJ/tok vs Shared FP16 | `e36` 32L tok/s | "
            "`e36` 32L mJ/tok | `e36` Eff GB/s | Worst E36 Cosine |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in perf["table_rows"]:
        label = "Attention" if row["regime"] == "attention" else "Layer"
        lines.append(
            f"| {label} | `{row['M']}` | `{row['e36_wall_ms']:.4f}` | "
            f"`{row['e35_wall_ms']:.4f}` | `{row['fp16_gqa_shared_wall_ms']:.4f}` | "
            f"`{row['fp16_baseline_wall_ms']:.4f}` | `{row['wall_vs_e35_x']:.3f}×` | "
            f"`{row['wall_vs_fp16_gqa_x']:.3f}×` | `{row['wall_vs_fp16_base_x']:.3f}×` | "
            f"`{row['mj_vs_e35_x']:.3f}×` | `{row['mj_vs_fp16_gqa_x']:.3f}×` | "
            f"`{row['e36_tok_s_32L']:.2f}` | `{row['e36_mj_per_tok_32L']:.2f}` | "
            f"`{row['e36_eff_bw_gb_s']:.2f}` | `{row['e36_worst_cosine']:.6f}` |"
        )
    lines.extend(
        [
            "",
            "#### E36-INT8 Compiled Kernel Launch Plan (`nvcc` / `ptxas` + CUDA Runtime Occupancy)",
            "",
            "| `M` | Kernel Template | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM | Splits | CTAs | Waves | KV Passes | Spill-Free |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for m in M_SWEEP:
        entry = plan[str(m)]
        lines.append(
            f"| `{m}` | `{entry['kernel']}` | `{entry['registers']}` | "
            f"`{entry['shared_bytes']}` | `{entry['local_bytes']}` | "
            f"`{entry['max_blocks_per_sm']}` | `{entry['num_splits']}` | "
            f"`{entry['ctas']}` | `{entry['waves']:.2f}` | `{entry['kv_passes']}` | "
            f"`{str(entry['spill_free']).lower()}` |"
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
    temp = f".silicon-e36-report-{secrets.token_hex(12)}.tmp"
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
            "Validate a SILICON E36-INT8 Tesla T4 (sm_75) 32K receipt and "
            "independently re-derive all 60/60 primary paired wins."
        )
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to E36 receipt JSON (default: bundled Bundle 08 receipt)",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="path to E36 benchmark script for script_sha256 & CUDA_SRC check (default: bundled script)",
    )
    parser.add_argument(
        "--no-script",
        action="store_true",
        help="skip on-disk benchmark script SHA-256 and CUDA_SRC AST verification",
    )
    parser.add_argument(
        "--pinned",
        action="store_true",
        help="pin receipt file, self-seal, script, and CUDA_SRC digests to Bundle 08 constants",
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
