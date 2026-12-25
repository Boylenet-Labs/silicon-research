"""Tesla T4 (`sm_75`) 32K-context receipt analyzer and dual-regime roofline calculator.

Pure standard library: no GPU, no network, no third-party imports.

The module does two separate jobs and keeps them separate in its output:

1. **Receipt analysis (measured data).** Loads the Bundle 07 E31-E34 hardware
   receipts, re-derives every dependent field (speedup, 32-layer tokens/s,
   mJ/token, energy delta, clock-adjusted speedup, logical KV bandwidth) from the
   primary measured fields, and reports any row whose recorded value disagrees
   with the re-derivation. Every row of every receipt is reported, including the
   rows where the candidate engine is slower than the baseline.

2. **Roofline calculation (analytical model, not a measurement).** Computes a
   lower bound on single-layer latency from the bytes that must be streamed once
   (weights + KV cache) and the floating-point work, using the bandwidth and GEMM
   throughput measured on the same GPU model in Bundle 05. "Dual regime" means
   the bound is evaluated with the non-tensor-core (SIMT) throughput ceiling for
   `M == 1` and the tensor-core ceiling for `M >= 2`, mirroring the dispatch rule
   recorded in the receipts' `active_linear_kernel` field.

Validation uses explicit exceptions rather than `assert`, so behavior is
identical under `python3 -O`.

Usage:
    python3 src/silicon_research/sm75_32k_roofline.py --format markdown
    python3 src/silicon_research/sm75_32k_roofline.py --receipts DIR --format json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import sys
from collections.abc import Sequence

DEFAULT_BUNDLE_DIR = "07_colab_t4_all_cuda_32k_dual_regime"

# Projection depth used by the receipts' `*_32L_*` fields.
PROJECTED_LAYERS = 32

# `clock_conservative` in the receipts is `candidate_mhz <= baseline_mhz + 5.0`.
CLOCK_CONSERVATIVE_TOLERANCE_MHZ = 5.0

# Tensor-core tile height used by the M-shared attention kernel's logical
# KV-byte accounting (`eff_kv_bw_gb_s`): query rows are padded to tiles of 16.
ATTENTION_TILE_ROWS = 16

# Relative tolerance for re-deriving a rounded receipt field from other rounded
# receipt fields (latencies carry 4 decimals, power 2 decimals, clocks 1).
RELATIVE_TOLERANCE = 1.0e-3

_EXPERIMENT_TAG = re.compile(r"\bSILICON-(E\d+)-")

# E34 is the only receipt carrying recorded clock-adjusted speedups and the
# isolated attention-only ablation; analysis fails closed if it is omitted.
REQUIRED_EXPERIMENTS = frozenset({"E34"})

# Canonical draft-token sweep recorded by every Bundle 07 experiment (E31-E34).
EXPECTED_DRAFT_TOKENS = (1, 2, 4, 8, 16)
EXPECTED_LAYER_EXPERIMENTS = frozenset({"E31", "E32", "E33", "E34"})

WEIGHT_FORMATS = ("fp16", "w4a16")
KV_FORMATS = ("fp16", "int8")
CLOCK_MODES = ("symmetric", "conservative")


class ReceiptError(ValueError):
    """Raised when a receipt is malformed or fails its embedded integrity digest."""


def _require(condition: bool, message: str) -> None:
    """Raise `ValueError` when `condition` is false (survives `python3 -O`)."""
    if not condition:
        raise ValueError(message)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_positive_real(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value > 0


# --------------------------------------------------------------------------- #
# Model and hardware descriptions
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class LayerConfig:
    """One decoder layer of the benchmarked Llama-3-8B-shaped model."""

    d_model: int = 4096
    h_q: int = 32
    h_kv: int = 8
    head_dim: int = 128
    d_ff: int = 14336
    seq_len: int = 32768

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            _require(
                _is_positive_int(value),
                f"LayerConfig.{field.name} must be a positive integer, got {value!r}",
            )
        _require(
            self.h_q % self.h_kv == 0,
            f"h_q ({self.h_q}) must be a multiple of h_kv ({self.h_kv})",
        )
        _require(
            self.h_q * self.head_dim == self.d_model,
            f"h_q * head_dim ({self.h_q * self.head_dim}) must equal d_model "
            f"({self.d_model})",
        )

    @classmethod
    def from_receipt(cls, receipt: dict) -> LayerConfig:
        """Build the layer shape from a receipt's `model_config` block."""
        config = receipt.get("model_config")
        if not isinstance(config, dict):
            raise ReceiptError("receipt has no model_config object")
        names = [field.name for field in dataclasses.fields(cls)]
        missing = [name for name in names if name not in config]
        if missing:
            raise ReceiptError(f"model_config is missing fields: {missing}")
        try:
            return cls(**{name: config[name] for name in names})
        except ValueError as exc:
            raise ReceiptError(f"invalid model_config: {exc}") from exc

    @property
    def gqa_group(self) -> int:
        """Query heads sharing one KV head."""
        return self.h_q // self.h_kv

    def linear_shapes(self) -> dict[str, tuple[int, int]]:
        """`(out_features, in_features)` of the four timed linear projections."""
        return {
            "qkv_proj": (self.d_model + 2 * self.h_kv * self.head_dim, self.d_model),
            "o_proj": (self.d_model, self.d_model),
            "gate_up_proj": (2 * self.d_ff, self.d_model),
            "down_proj": (self.d_model, self.d_ff),
        }

    def linear_param_count(self) -> int:
        return sum(rows * cols for rows, cols in self.linear_shapes().values())


@dataclasses.dataclass(frozen=True)
class Sm75Hardware:
    """Tesla T4 ceilings. Defaults are the Bundle 05 measured receipt values.

    `mem_bw_gb_s` is the measured copy bandwidth (read + write bytes); it is a
    practical reference, not a hard limit, because a read-only fused kernel in
    Bundle 06 exceeded it. `spec_mem_bw_gb_s` is the vendor GDDR6 figure and
    gives the strict bound.

    `simt_peak_tflops` uses the measured FP32 GEMM peak as a proxy for
    non-tensor-core arithmetic throughput. That proxy is a model assumption.
    """

    mem_bw_gb_s: float = 241.54
    spec_mem_bw_gb_s: float = 320.0
    simt_peak_tflops: float = 6.275
    tensor_core_peak_tflops: float = 36.839
    tensor_core_sustained_tflops: float = 23.898
    sm_count: int = 40

    def __post_init__(self) -> None:
        for name in (
            "mem_bw_gb_s",
            "spec_mem_bw_gb_s",
            "simt_peak_tflops",
            "tensor_core_peak_tflops",
            "tensor_core_sustained_tflops",
        ):
            value = getattr(self, name)
            _require(
                _is_positive_real(value),
                f"Sm75Hardware.{name} must be a positive finite number, got {value!r}",
            )
        _require(
            _is_positive_int(self.sm_count),
            f"Sm75Hardware.sm_count must be a positive integer, got {self.sm_count!r}",
        )


# --------------------------------------------------------------------------- #
# Roofline model (analytical; not a measurement)
# --------------------------------------------------------------------------- #


def _check_draft_tokens(m: object) -> int:
    _require(_is_positive_int(m), f"M must be a positive integer, got {m!r}")
    return int(m)  # type: ignore[call-overload]


def weight_bytes(
    config: LayerConfig, weight_format: str = "w4a16", group_size: int = 128
) -> int:
    """Bytes of the four linear weight matrices, each read once per layer pass.

    `fp16`: 2 bytes per weight.
    `w4a16`: 4-bit packed weights plus one FP16 scale per `group_size` input
    columns of each output row.
    """
    _require(
        weight_format in WEIGHT_FORMATS,
        f"weight_format must be one of {WEIGHT_FORMATS}, got {weight_format!r}",
    )
    _require(
        _is_positive_int(group_size),
        f"group_size must be a positive integer, got {group_size!r}",
    )
    total = 0
    for rows, cols in config.linear_shapes().values():
        if weight_format == "fp16":
            total += 2 * rows * cols
        else:
            packed = (rows * cols + 1) // 2
            scales = 2 * rows * math.ceil(cols / group_size)
            total += packed + scales
    return total


def kv_cache_bytes(config: LayerConfig, kv_format: str = "int8") -> int:
    """Bytes of one layer's K and V caches at `seq_len`, each read once.

    `fp16`: 2 bytes per element (`h_kv` heads, no GQA expansion).
    `int8`: 1 byte per element plus one FP16 scale per (head, token).
    """
    _require(
        kv_format in KV_FORMATS,
        f"kv_format must be one of {KV_FORMATS}, got {kv_format!r}",
    )
    elements = 2 * config.h_kv * config.seq_len * config.head_dim
    if kv_format == "fp16":
        return 2 * elements
    return elements + 2 * (2 * config.h_kv * config.seq_len)


def layer_flops(config: LayerConfig, m: int) -> int:
    """Multiply-accumulate FLOPs for `m` tokens: linears plus `QK^T` and `PV`.

    Softmax, SwiGLU, residual adds and the FWHT rotation are excluded; they are
    lower-order terms next to the matrix products.
    """
    tokens = _check_draft_tokens(m)
    linear = 2 * tokens * config.linear_param_count()
    attention = 4 * tokens * config.h_q * config.seq_len * config.head_dim
    return linear + attention


def dispatch_regime(m: int) -> str:
    """Kernel family the receipts record for `m` draft tokens."""
    return "simt" if _check_draft_tokens(m) == 1 else "tensor_core"


def _regime_peak_tflops(hardware: Sm75Hardware, regime: str, sustained: bool) -> float:
    _require(
        regime in ("simt", "tensor_core"),
        f"regime must be 'simt' or 'tensor_core', got {regime!r}",
    )
    if regime == "simt":
        return hardware.simt_peak_tflops
    if sustained:
        return hardware.tensor_core_sustained_tflops
    return hardware.tensor_core_peak_tflops


@dataclasses.dataclass(frozen=True)
class RooflinePoint:
    """Lower bound on single-layer latency for `m` draft tokens."""

    m: int
    regime: str
    weight_format: str
    kv_format: str
    streamed_bytes: int
    flops: int
    arithmetic_intensity_flops_per_byte: float
    memory_bound_ms: float
    spec_memory_bound_ms: float
    compute_bound_ms: float
    bound_ms: float
    spec_bound_ms: float
    binding: str

    def bound_tokens_per_s(self, layers: int = PROJECTED_LAYERS) -> float:
        """Upper bound on `layers`-layer tokens/s implied by `bound_ms`."""
        _require(_is_positive_int(layers), f"layers must be positive, got {layers!r}")
        return self.m / (layers * self.bound_ms / 1000.0)


def roofline_point(
    hardware: Sm75Hardware,
    config: LayerConfig,
    m: int,
    *,
    weight_format: str = "w4a16",
    kv_format: str = "int8",
    regime: str | None = None,
    sustained: bool = False,
    group_size: int = 128,
) -> RooflinePoint:
    """Evaluate `max(bytes / bandwidth, flops / peak)` for one layer pass.

    `memory_bound_ms` uses the measured copy bandwidth and `spec_memory_bound_ms`
    the vendor bandwidth. `bound_ms` / `spec_bound_ms` take the larger of the
    respective memory bound and the compute bound.
    """
    tokens = _check_draft_tokens(m)
    chosen = dispatch_regime(tokens) if regime is None else regime
    peak_tflops = _regime_peak_tflops(hardware, chosen, sustained)
    streamed = weight_bytes(config, weight_format, group_size) + kv_cache_bytes(
        config, kv_format
    )
    flops = layer_flops(config, tokens)
    memory_ms = streamed / (hardware.mem_bw_gb_s * 1.0e9) * 1000.0
    spec_memory_ms = streamed / (hardware.spec_mem_bw_gb_s * 1.0e9) * 1000.0
    compute_ms = flops / (peak_tflops * 1.0e12) * 1000.0
    return RooflinePoint(
        m=tokens,
        regime=chosen,
        weight_format=weight_format,
        kv_format=kv_format,
        streamed_bytes=streamed,
        flops=flops,
        arithmetic_intensity_flops_per_byte=flops / streamed,
        memory_bound_ms=memory_ms,
        spec_memory_bound_ms=spec_memory_ms,
        compute_bound_ms=compute_ms,
        bound_ms=max(memory_ms, compute_ms),
        spec_bound_ms=max(spec_memory_ms, compute_ms),
        binding="memory" if memory_ms >= compute_ms else "compute",
    )


def crossover_m(
    hardware: Sm75Hardware,
    config: LayerConfig,
    regime: str,
    *,
    weight_format: str = "w4a16",
    kv_format: str = "int8",
    sustained: bool = False,
    group_size: int = 128,
) -> float:
    """Draft-token count at which the compute bound equals the memory bound.

    Below the returned (fractional) `M` the layer is bandwidth-bound; above it
    the layer is compute-bound for the given regime's arithmetic ceiling.
    """
    peak_tflops = _regime_peak_tflops(hardware, regime, sustained)
    streamed = weight_bytes(config, weight_format, group_size) + kv_cache_bytes(
        config, kv_format
    )
    memory_s = streamed / (hardware.mem_bw_gb_s * 1.0e9)
    per_token_s = layer_flops(config, 1) / (peak_tflops * 1.0e12)
    return memory_s / per_token_s


def roofline_fraction(measured_ms: float, bound_ms: float) -> float:
    """`bound_ms / measured_ms`: 1.0 means the measurement sits on the roofline."""
    _require(
        _is_positive_real(measured_ms), f"measured_ms must be > 0, got {measured_ms!r}"
    )
    _require(_is_positive_real(bound_ms), f"bound_ms must be > 0, got {bound_ms!r}")
    return bound_ms / measured_ms


# --------------------------------------------------------------------------- #
# Clock normalization
# --------------------------------------------------------------------------- #


def clock_adjusted_speedup(
    raw_speedup_x: float,
    baseline_mhz: float,
    candidate_mhz: float,
    mode: str = "symmetric",
) -> float:
    """Scale a raw speedup by the SM-clock ratio `baseline_mhz / candidate_mhz`.

    `symmetric` is the formula recorded in the E34 receipt: it lowers the
    speedup when the candidate ran at a higher SM clock and raises it when the
    candidate ran at a lower one. `conservative` never raises the speedup above
    its raw value.

    The full-ratio correction treats latency as inversely proportional to the SM
    clock. Memory-bound kernels depend on the (fixed) memory clock as well, so
    for them this over-corrects; it is a bounding adjustment, not a calibration.
    """
    _require(mode in CLOCK_MODES, f"mode must be one of {CLOCK_MODES}, got {mode!r}")
    for name, value in (
        ("raw_speedup_x", raw_speedup_x),
        ("baseline_mhz", baseline_mhz),
        ("candidate_mhz", candidate_mhz),
    ):
        _require(_is_positive_real(value), f"{name} must be > 0, got {value!r}")
    adjusted = raw_speedup_x * (baseline_mhz / candidate_mhz)
    if mode == "conservative":
        return min(raw_speedup_x, adjusted)
    return adjusted


def is_clock_conservative(baseline_mhz: float, candidate_mhz: float) -> bool:
    """Receipt rule: the candidate did not run at a meaningfully higher clock."""
    return candidate_mhz <= baseline_mhz + CLOCK_CONSERVATIVE_TOLERANCE_MHZ


# --------------------------------------------------------------------------- #
# Receipt loading and integrity
# --------------------------------------------------------------------------- #


def canonical_digest(payload: dict) -> str:
    """SHA-256 of sorted-key, compact-separator JSON (the receipts' digest mode)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_receipt_digest(receipt: dict) -> str:
    """Return the embedded `receipt_sha256` after confirming it self-verifies."""
    if not isinstance(receipt, dict):
        raise ReceiptError("receipt must be a JSON object")
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str):
        raise ReceiptError("receipt has no receipt_sha256 string")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    actual = canonical_digest(body)
    if actual != claimed:
        raise ReceiptError(
            f"embedded receipt_sha256 mismatch: claimed {claimed}, recomputed {actual}"
        )
    return claimed


def load_receipt(path: str | pathlib.Path) -> dict:
    """Read one receipt and verify its embedded digest and hardware provenance."""
    file_path = pathlib.Path(path)
    try:
        receipt = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReceiptError(f"cannot read receipt {file_path.name}: {exc}") from exc
    try:
        verify_receipt_digest(receipt)
    except ReceiptError as exc:
        raise ReceiptError(f"{file_path.name}: {exc}") from exc
    if receipt.get("simulation_only") is not False:
        raise ReceiptError(f"{file_path.name}: receipt is not a measured hardware run")
    tag = experiment_tag(receipt)
    if tag in EXPECTED_LAYER_EXPERIMENTS:
        try:
            layer_rows(receipt)
            if tag in REQUIRED_EXPERIMENTS:
                attention_rows(receipt)
        except ReceiptError as exc:
            raise ReceiptError(f"{file_path.name}: {exc}") from exc
    return receipt


def experiment_tag(receipt: dict) -> str:
    """Short experiment label (`E31` .. `E34`) parsed from `experiment_id`."""
    match = _EXPERIMENT_TAG.search(str(receipt.get("experiment_id", "")))
    if match is None:
        raise ReceiptError("experiment_id does not contain a SILICON-E<n>- tag")
    return match.group(1)


def load_receipts(directory: str | pathlib.Path) -> list[dict]:
    """Load every `receipt_*.json` in `directory`, ordered by experiment number."""
    root = pathlib.Path(directory)
    paths = sorted(root.glob("receipt_*.json"))
    if not paths:
        raise ReceiptError(f"no receipt_*.json files found in {root.name}")
    receipts = [load_receipt(path) for path in paths]
    receipts.sort(key=lambda receipt: int(experiment_tag(receipt)[1:]))
    tags = {experiment_tag(receipt) for receipt in receipts}
    missing = sorted(REQUIRED_EXPERIMENTS - tags)
    if missing:
        raise ReceiptError(f"missing required receipt(s) in {root.name}: {missing}")
    return receipts


# --------------------------------------------------------------------------- #
# Receipt rows
# --------------------------------------------------------------------------- #

_LAYER_FIELDS = (
    "M_draft_tokens",
    "active_linear_kernel",
    "eager_layer_ms",
    "unified_layer_ms",
    "eager_32L_tok_s",
    "unified_32L_tok_s",
    "eager_avg_w",
    "unified_avg_w",
    "eager_mj_per_tok_32L",
    "unified_mj_per_tok_32L",
    "energy_delta_pct",
    "eager_sm_mhz_avg",
    "unified_sm_mhz_avg",
    "clock_conservative",
)

_ATTENTION_FIELDS = (
    "M_draft_tokens",
    "attn_kernel",
    "sdpa_fp16_ms",
    "ours_int8kv_ms",
    "raw_speedup_x",
    "clock_adj_speedup_x",
    "sdpa_sm_mhz",
    "ours_sm_mhz",
    "eff_kv_bw_gb_s",
)


@dataclasses.dataclass(frozen=True)
class LayerRow:
    """One full-layer measurement: eager FP16 baseline vs the unified engine."""

    experiment: str
    m: int
    linear_kernel: str
    attn_kernel: str | None
    eager_ms: float
    unified_ms: float
    raw_speedup_x: float
    receipt_clock_adj_speedup_x: float | None
    eager_tok_s: float
    unified_tok_s: float
    eager_w: float
    unified_w: float
    eager_mj_per_tok: float
    unified_mj_per_tok: float
    energy_delta_pct: float
    eager_mhz: float
    unified_mhz: float
    clock_conservative: bool

    def clock_adjusted(self, mode: str = "symmetric") -> float:
        """Clock-adjusted speedup derived from this row's primary fields."""
        return clock_adjusted_speedup(
            self.raw_speedup_x, self.eager_mhz, self.unified_mhz, mode
        )

    @property
    def is_regression(self) -> bool:
        """True when the unified engine is slower than eager under either view."""
        return min(self.raw_speedup_x, self.clock_adjusted("conservative")) < 1.0

    @property
    def is_energy_regression(self) -> bool:
        return self.unified_mj_per_tok > self.eager_mj_per_tok


@dataclasses.dataclass(frozen=True)
class AttentionRow:
    """One attention-only measurement: FP16 SDPA vs the INT8-KV kernel."""

    experiment: str
    m: int
    attn_kernel: str
    sdpa_ms: float
    ours_ms: float
    raw_speedup_x: float
    receipt_clock_adj_speedup_x: float
    sdpa_mhz: float
    ours_mhz: float
    eff_kv_bw_gb_s: float

    @property
    def is_regression(self) -> bool:
        return min(self.raw_speedup_x, self.receipt_clock_adj_speedup_x) < 1.0


def _missing(row: dict, names: Sequence[str]) -> list[str]:
    return [name for name in names if name not in row]


def _validate_draft_token_coverage(
    tag: str, scope: str, m_values: Sequence[object]
) -> None:
    """Require exact, unique `M_draft_tokens` coverage with no booleans or extras."""
    expected = set(EXPECTED_DRAFT_TOKENS)
    seen: set[int] = set()
    duplicates: set[int] = set()
    for value in m_values:
        if not _is_positive_int(value):
            raise ReceiptError(
                f"{tag}: {scope} M_draft_tokens must be a positive integer, got {value!r}"
            )
        token_count = int(value)  # type: ignore[call-overload]
        if token_count in seen:
            duplicates.add(token_count)
        seen.add(token_count)
    if duplicates:
        raise ReceiptError(
            f"{tag}: {scope} has duplicate M_draft_tokens values: {sorted(duplicates)}"
        )
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        raise ReceiptError(
            f"{tag}: {scope} M_draft_tokens coverage mismatch: "
            f"missing={missing} extra={extra}"
        )


def layer_rows(receipt: dict) -> list[LayerRow]:
    """Normalize the full-layer rows of an E31-E34 receipt.

    E31-E33 store them under `results` with `speedup_x`; E34 stores them under
    `full_layer_results` with `raw_speedup_x` and `clock_adj_speedup_x`.
    """
    tag = experiment_tag(receipt)
    raw_rows = receipt.get("full_layer_results", receipt.get("results"))
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ReceiptError(f"{tag}: receipt has no full-layer result rows")
    rows: list[LayerRow] = []
    for raw in raw_rows:
        if not isinstance(raw, dict):
            raise ReceiptError(f"{tag}: full-layer row is not an object")
        missing = _missing(raw, _LAYER_FIELDS)
        speedup = raw.get("raw_speedup_x", raw.get("speedup_x"))
        if speedup is None:
            missing.append("speedup_x")
        if tag == "E34" and (
            "clock_adj_speedup_x" not in raw or raw["clock_adj_speedup_x"] is None
        ):
            missing.append("clock_adj_speedup_x")
        if missing:
            raise ReceiptError(f"{tag}: full-layer row is missing fields: {missing}")
        clock_adj = raw.get("clock_adj_speedup_x")
        if tag == "E34" and not _is_positive_real(clock_adj):
            raise ReceiptError(
                f"{tag}: full-layer row clock_adj_speedup_x must be a positive "
                f"finite number, got {clock_adj!r}"
            )
        rows.append(
            LayerRow(
                experiment=tag,
                m=raw["M_draft_tokens"],
                linear_kernel=raw["active_linear_kernel"],
                attn_kernel=raw.get("active_attn_kernel"),
                eager_ms=raw["eager_layer_ms"],
                unified_ms=raw["unified_layer_ms"],
                raw_speedup_x=speedup,
                receipt_clock_adj_speedup_x=clock_adj,
                eager_tok_s=raw["eager_32L_tok_s"],
                unified_tok_s=raw["unified_32L_tok_s"],
                eager_w=raw["eager_avg_w"],
                unified_w=raw["unified_avg_w"],
                eager_mj_per_tok=raw["eager_mj_per_tok_32L"],
                unified_mj_per_tok=raw["unified_mj_per_tok_32L"],
                energy_delta_pct=raw["energy_delta_pct"],
                eager_mhz=raw["eager_sm_mhz_avg"],
                unified_mhz=raw["unified_sm_mhz_avg"],
                clock_conservative=raw["clock_conservative"],
            )
        )
    if tag in EXPECTED_LAYER_EXPERIMENTS:
        _validate_draft_token_coverage(tag, "full-layer", [row.m for row in rows])
    return rows


def attention_rows(receipt: dict) -> list[AttentionRow]:
    """Normalize `attn_only_ablation` rows (required in the E34 receipt)."""
    tag = experiment_tag(receipt)
    if "attn_only_ablation" not in receipt:
        if tag == "E34":
            raise ReceiptError(f"{tag}: receipt has no attn_only_ablation rows")
        return []
    raw_rows = receipt["attn_only_ablation"]
    if not isinstance(raw_rows, list):
        raise ReceiptError(f"{tag}: attn_only_ablation is not a list")
    if tag == "E34" and not raw_rows:
        raise ReceiptError(f"{tag}: receipt has no attn_only_ablation rows")
    rows: list[AttentionRow] = []
    for raw in raw_rows:
        if not isinstance(raw, dict):
            raise ReceiptError(f"{tag}: attention row is not an object")
        missing = _missing(raw, _ATTENTION_FIELDS)
        if missing:
            raise ReceiptError(f"{tag}: attention row is missing fields: {missing}")
        if not _is_positive_real(raw["clock_adj_speedup_x"]):
            raise ReceiptError(
                f"{tag}: attention row clock_adj_speedup_x must be a positive "
                f"finite number, got {raw['clock_adj_speedup_x']!r}"
            )
        rows.append(
            AttentionRow(
                experiment=tag,
                m=raw["M_draft_tokens"],
                attn_kernel=raw["attn_kernel"],
                sdpa_ms=raw["sdpa_fp16_ms"],
                ours_ms=raw["ours_int8kv_ms"],
                raw_speedup_x=raw["raw_speedup_x"],
                receipt_clock_adj_speedup_x=raw["clock_adj_speedup_x"],
                sdpa_mhz=raw["sdpa_sm_mhz"],
                ours_mhz=raw["ours_sm_mhz"],
                eff_kv_bw_gb_s=raw["eff_kv_bw_gb_s"],
            )
        )
    if tag == "E34":
        _validate_draft_token_coverage(
            tag, "attn_only_ablation", [row.m for row in rows]
        )
    return rows


def logical_kv_bytes(config: LayerConfig, m: int) -> int:
    """INT8 KV bytes the receipt credits to one attention call.

    `M == 1` uses a per-query-head kernel that walks each KV head once per query
    head (`gqa_group` passes). `M >= 2` uses the M-shared kernel that walks the
    KV cache once per 16-row tile of `M * gqa_group` query rows.
    """
    tokens = _check_draft_tokens(m)
    one_pass = 2 * config.h_kv * config.seq_len * config.head_dim
    if tokens == 1:
        return one_pass * config.gqa_group
    return one_pass * math.ceil(tokens * config.gqa_group / ATTENTION_TILE_ROWS)


# --------------------------------------------------------------------------- #
# Internal-consistency checks (recorded value vs re-derivation)
# --------------------------------------------------------------------------- #


def _mismatch(
    label: str, recorded: float, derived: float, *, absolute: float = 0.0
) -> str | None:
    tolerance = max(absolute, RELATIVE_TOLERANCE * abs(derived))
    if abs(recorded - derived) <= tolerance:
        return None
    return f"{label}: recorded {recorded!r} vs re-derived {derived:.6g}"


def layer_row_discrepancies(row: LayerRow, layers: int = PROJECTED_LAYERS) -> list[str]:
    """Recorded fields of a full-layer row that disagree with their re-derivation."""
    eager_mj = row.eager_w * layers * row.eager_ms / row.m
    unified_mj = row.unified_w * layers * row.unified_ms / row.m
    checks = [
        _mismatch("speedup_x", row.raw_speedup_x, row.eager_ms / row.unified_ms),
        _mismatch(
            "eager_32L_tok_s",
            row.eager_tok_s,
            row.m / (layers * row.eager_ms / 1000.0),
            absolute=0.0051,
        ),
        _mismatch(
            "unified_32L_tok_s",
            row.unified_tok_s,
            row.m / (layers * row.unified_ms / 1000.0),
            absolute=0.0051,
        ),
        _mismatch("eager_mj_per_tok_32L", row.eager_mj_per_tok, eager_mj),
        _mismatch("unified_mj_per_tok_32L", row.unified_mj_per_tok, unified_mj),
        _mismatch(
            "energy_delta_pct",
            row.energy_delta_pct,
            (row.unified_mj_per_tok - row.eager_mj_per_tok)
            / row.eager_mj_per_tok
            * 100.0,
            absolute=0.0051,
        ),
    ]
    if row.receipt_clock_adj_speedup_x is not None:
        checks.append(
            _mismatch(
                "clock_adj_speedup_x",
                row.receipt_clock_adj_speedup_x,
                row.clock_adjusted("symmetric"),
            )
        )
    elif row.experiment == "E34":
        checks.append("clock_adj_speedup_x: missing required E34 field")
    problems = [check for check in checks if check is not None]
    if row.clock_conservative != is_clock_conservative(row.eager_mhz, row.unified_mhz):
        problems.append(
            f"clock_conservative: recorded {row.clock_conservative!r} disagrees with "
            f"{row.unified_mhz} <= {row.eager_mhz} + "
            f"{CLOCK_CONSERVATIVE_TOLERANCE_MHZ}"
        )
    return [f"{row.experiment} M={row.m} {problem}" for problem in problems]


def attention_row_discrepancies(row: AttentionRow, config: LayerConfig) -> list[str]:
    """Recorded fields of an attention-only row that disagree with re-derivation."""
    raw = row.sdpa_ms / row.ours_ms
    checks = [
        _mismatch("raw_speedup_x", row.raw_speedup_x, raw),
        _mismatch(
            "clock_adj_speedup_x",
            row.receipt_clock_adj_speedup_x,
            clock_adjusted_speedup(row.raw_speedup_x, row.sdpa_mhz, row.ours_mhz),
        ),
        _mismatch(
            "eff_kv_bw_gb_s",
            row.eff_kv_bw_gb_s,
            logical_kv_bytes(config, row.m) / 1.0e9 / (row.ours_ms / 1000.0),
            absolute=0.0051,
        ),
    ]
    return [
        f"{row.experiment} attention-only M={row.m} {check}"
        for check in checks
        if check is not None
    ]


# --------------------------------------------------------------------------- #
# Summary and rendering
# --------------------------------------------------------------------------- #


def _layer_summary(row: LayerRow, hardware: Sm75Hardware, config: LayerConfig) -> dict:
    unified_bound = roofline_point(hardware, config, row.m)
    eager_bound = roofline_point(
        hardware, config, row.m, weight_format="fp16", kv_format="fp16"
    )
    return {
        "M": row.m,
        "linear_kernel": row.linear_kernel,
        "attn_kernel": row.attn_kernel,
        "eager_layer_ms": row.eager_ms,
        "unified_layer_ms": row.unified_ms,
        "raw_speedup_x": row.raw_speedup_x,
        "receipt_clock_adj_speedup_x": row.receipt_clock_adj_speedup_x,
        "derived_clock_adj_symmetric_x": round(row.clock_adjusted("symmetric"), 4),
        "derived_clock_adj_conservative_x": round(
            row.clock_adjusted("conservative"), 4
        ),
        "eager_sm_mhz": row.eager_mhz,
        "unified_sm_mhz": row.unified_mhz,
        "clock_conservative": row.clock_conservative,
        "eager_32L_tok_s": row.eager_tok_s,
        "unified_32L_tok_s": row.unified_tok_s,
        "eager_avg_w": row.eager_w,
        "unified_avg_w": row.unified_w,
        "eager_mj_per_tok_32L": row.eager_mj_per_tok,
        "unified_mj_per_tok_32L": row.unified_mj_per_tok,
        "energy_delta_pct": row.energy_delta_pct,
        "is_regression": row.is_regression,
        "is_energy_regression": row.is_energy_regression,
        "model_unified_roofline_fraction": round(
            roofline_fraction(row.unified_ms, unified_bound.bound_ms), 4
        ),
        "model_unified_spec_roofline_fraction": round(
            roofline_fraction(row.unified_ms, unified_bound.spec_bound_ms), 4
        ),
        "model_eager_roofline_fraction": round(
            roofline_fraction(row.eager_ms, eager_bound.bound_ms), 4
        ),
    }


def _attention_summary(row: AttentionRow, hardware: Sm75Hardware) -> dict:
    return {
        "M": row.m,
        "attn_kernel": row.attn_kernel,
        "sdpa_fp16_ms": row.sdpa_ms,
        "ours_int8kv_ms": row.ours_ms,
        "raw_speedup_x": row.raw_speedup_x,
        "clock_adj_speedup_x": row.receipt_clock_adj_speedup_x,
        "sdpa_sm_mhz": row.sdpa_mhz,
        "ours_sm_mhz": row.ours_mhz,
        "eff_kv_bw_gb_s": row.eff_kv_bw_gb_s,
        "pct_of_measured_copy_bw": round(
            row.eff_kv_bw_gb_s / hardware.mem_bw_gb_s * 100.0, 1
        ),
        "is_regression": row.is_regression,
    }


def _roofline_summary(hardware: Sm75Hardware, config: LayerConfig) -> dict:
    points = []
    for m in (1, 2, 4, 8, 16):
        unified = roofline_point(hardware, config, m)
        eager = roofline_point(
            hardware, config, m, weight_format="fp16", kv_format="fp16"
        )
        points.append(
            {
                "M": m,
                "regime": unified.regime,
                "unified_streamed_mb": round(unified.streamed_bytes / 1.0e6, 3),
                "eager_streamed_mb": round(eager.streamed_bytes / 1.0e6, 3),
                "gflops": round(unified.flops / 1.0e9, 4),
                "unified_memory_bound_ms": round(unified.memory_bound_ms, 4),
                "unified_spec_memory_bound_ms": round(unified.spec_memory_bound_ms, 4),
                "unified_compute_bound_ms": round(unified.compute_bound_ms, 4),
                "unified_bound_ms": round(unified.bound_ms, 4),
                "unified_binding": unified.binding,
                "unified_bound_32L_tok_s": round(unified.bound_tokens_per_s(), 2),
                "eager_bound_ms": round(eager.bound_ms, 4),
            }
        )
    return {
        "status": "ANALYTICAL_MODEL_NOT_A_MEASUREMENT",
        "hardware_ceilings": dataclasses.asdict(hardware),
        "points": points,
        "crossover_m": {
            "simt_peak": round(crossover_m(hardware, config, "simt"), 2),
            "tensor_core_peak": round(crossover_m(hardware, config, "tensor_core"), 2),
            "tensor_core_sustained": round(
                crossover_m(hardware, config, "tensor_core", sustained=True), 2
            ),
        },
    }


def summarize(receipts: Sequence[dict], hardware: Sm75Hardware | None = None) -> dict:
    """Build the full JSON-serializable analysis of a set of receipts.

    Every row of every receipt is included. `discrepancies` lists recorded
    fields that could not be re-derived from the primary measurements.
    """
    if not receipts:
        raise ReceiptError("no receipts supplied")
    ceilings = hardware if hardware is not None else Sm75Hardware()
    config = LayerConfig.from_receipt(receipts[0])
    experiments = []
    regressions = []
    discrepancies: list[str] = []
    all_layer_rows: list[LayerRow] = []
    for receipt in receipts:
        if LayerConfig.from_receipt(receipt) != config:
            raise ReceiptError("receipts do not share one model_config")
        tag = experiment_tag(receipt)
        rows = layer_rows(receipt)
        attention = attention_rows(receipt)
        all_layer_rows.extend(rows)
        for row in rows:
            discrepancies.extend(layer_row_discrepancies(row))
            if row.is_regression or row.is_energy_regression:
                regressions.append(
                    {
                        "experiment": tag,
                        "scope": "full_layer",
                        "M": row.m,
                        "raw_speedup_x": row.raw_speedup_x,
                        "clock_adj_conservative_x": round(
                            row.clock_adjusted("conservative"), 4
                        ),
                        "energy_delta_pct": row.energy_delta_pct,
                    }
                )
        for row in attention:
            discrepancies.extend(attention_row_discrepancies(row, config))
            if row.is_regression:
                regressions.append(
                    {
                        "experiment": tag,
                        "scope": "attention_only",
                        "M": row.m,
                        "raw_speedup_x": row.raw_speedup_x,
                        "clock_adj_speedup_x": row.receipt_clock_adj_speedup_x,
                    }
                )
        experiments.append(
            {
                "experiment": tag,
                "experiment_id": receipt["experiment_id"],
                "executed_utc": receipt.get("executed_utc"),
                "receipt_sha256": verify_receipt_digest(receipt),
                "hardware": receipt.get("hardware"),
                "positive_controls": receipt.get("positive_controls"),
                "full_layer": [_layer_summary(row, ceilings, config) for row in rows],
                "attention_only": [
                    _attention_summary(row, ceilings) for row in attention
                ],
            }
        )
    seen_tags = {experiment["experiment"] for experiment in experiments}
    missing = sorted(REQUIRED_EXPERIMENTS - seen_tags)
    if missing:
        raise ReceiptError(f"missing required receipt(s): {missing}")
    fastest = max(all_layer_rows, key=lambda row: row.unified_tok_s)
    leanest = min(all_layer_rows, key=lambda row: row.unified_mj_per_tok)
    eager_m1 = [row.eager_ms for row in all_layer_rows if row.m == 1]
    return {
        "schema": "boylenet.silicon.sm75_32k_roofline_analysis.v1",
        "model_config": dataclasses.asdict(config),
        "projected_layers": PROJECTED_LAYERS,
        "experiments": experiments,
        "regressions": regressions,
        "discrepancies": discrepancies,
        "extremes_across_all_receipts": {
            "peak_unified_32L_tok_s": {
                "experiment": fastest.experiment,
                "M": fastest.m,
                "value": fastest.unified_tok_s,
            },
            "min_unified_mj_per_tok_32L": {
                "experiment": leanest.experiment,
                "M": leanest.m,
                "value": leanest.unified_mj_per_tok,
            },
            "eager_m1_layer_ms_range_same_workload": [min(eager_m1), max(eager_m1)],
        },
        "roofline_model": _roofline_summary(ceilings, config),
    }


def _fmt(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(summary: dict) -> str:
    """Render the summary as GitHub-flavored Markdown tables."""
    lines: list[str] = []
    for experiment in summary["experiments"]:
        tag = experiment["experiment"]
        lines.append(f"#### {tag} full layer (`{experiment['experiment_id']}`)")
        lines.append("")
        lines.append(
            "| `M` | Linear / attention kernel | Eager ms | Unified ms | Raw × | "
            "Clock-adj × (receipt) | Clock-adj × (derived sym. / cons.) | "
            "SM MHz eager → unified | 32L tok/s eager → unified | "
            "mJ/tok eager → unified | Energy Δ | Verdict |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|---|")
        for row in experiment["full_layer"]:
            kernels = f"`{row['linear_kernel']}`"
            if row["attn_kernel"] is not None:
                kernels += f" / `{row['attn_kernel']}`"
            verdict = "faster"
            if row["is_regression"]:
                verdict = "**REGRESSION (slower than eager)**"
            lines.append(
                f"| `{row['M']}` | {kernels} | `{row['eager_layer_ms']:.4f}` | "
                f"`{row['unified_layer_ms']:.4f}` | `{row['raw_speedup_x']:.4f}` | "
                f"`{_fmt(row['receipt_clock_adj_speedup_x'], 4)}` | "
                f"`{row['derived_clock_adj_symmetric_x']:.4f}` / "
                f"`{row['derived_clock_adj_conservative_x']:.4f}` | "
                f"`{row['eager_sm_mhz']:.1f}` → `{row['unified_sm_mhz']:.1f}` | "
                f"`{row['eager_32L_tok_s']:.2f}` → `{row['unified_32L_tok_s']:.2f}` | "
                f"`{row['eager_mj_per_tok_32L']:.2f}` → "
                f"`{row['unified_mj_per_tok_32L']:.2f}` | "
                f"`{row['energy_delta_pct']:+.2f}%` | {verdict} |"
            )
        lines.append("")
        if experiment["attention_only"]:
            lines.append(f"#### {tag} attention only (FP16 SDPA vs INT8-KV kernel)")
            lines.append("")
            lines.append(
                "| `M` | Attention kernel | SDPA FP16 ms | INT8-KV ms | Raw × | "
                "Clock-adj × (receipt) | SM MHz SDPA → ours | "
                "Logical KV GB/s | % of measured copy BW | Verdict |"
            )
            lines.append("|---:|---|---:|---:|---:|---:|---|---:|---:|---|")
            for row in experiment["attention_only"]:
                verdict = "faster"
                if row["is_regression"]:
                    verdict = "**REGRESSION (slower than SDPA)**"
                lines.append(
                    f"| `{row['M']}` | `{row['attn_kernel']}` | "
                    f"`{row['sdpa_fp16_ms']:.4f}` | `{row['ours_int8kv_ms']:.4f}` | "
                    f"`{row['raw_speedup_x']:.4f}` | "
                    f"`{row['clock_adj_speedup_x']:.4f}` | "
                    f"`{row['sdpa_sm_mhz']:.1f}` → `{row['ours_sm_mhz']:.1f}` | "
                    f"`{row['eff_kv_bw_gb_s']:.2f}` | "
                    f"`{row['pct_of_measured_copy_bw']:.1f}%` | {verdict} |"
                )
            lines.append("")
    model = summary["roofline_model"]
    lines.append("#### Roofline model (analytical lower bound, not a measurement)")
    lines.append("")
    lines.append(
        "| `M` | Regime | Streamed MB (unified / eager) | GFLOP | "
        "Memory bound ms (measured BW / spec BW) | Compute bound ms | Binding | "
        "Bound ms | Bound 32L tok/s | Eager FP16 bound ms |"
    )
    lines.append("|---:|---|---|---:|---|---:|---|---:|---:|---:|")
    for point in model["points"]:
        lines.append(
            f"| `{point['M']}` | `{point['regime']}` | "
            f"`{point['unified_streamed_mb']:.3f}` / "
            f"`{point['eager_streamed_mb']:.3f}` | `{point['gflops']:.4f}` | "
            f"`{point['unified_memory_bound_ms']:.4f}` / "
            f"`{point['unified_spec_memory_bound_ms']:.4f}` | "
            f"`{point['unified_compute_bound_ms']:.4f}` | "
            f"{point['unified_binding']} | `{point['unified_bound_ms']:.4f}` | "
            f"`{point['unified_bound_32L_tok_s']:.2f}` | "
            f"`{point['eager_bound_ms']:.4f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def default_receipt_dir() -> pathlib.Path:
    """`<repo>/07_colab_t4_all_cuda_32k_dual_regime/receipts` next to `src/`."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    return repo_root / DEFAULT_BUNDLE_DIR / "receipts"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze Tesla T4 (sm_75) 32K E31-E34 receipts and evaluate "
        "the dual-regime roofline model."
    )
    parser.add_argument(
        "--receipts",
        type=pathlib.Path,
        default=None,
        help="directory holding receipt_*.json (default: the bundled receipts)",
    )
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)
    directory = args.receipts if args.receipts is not None else default_receipt_dir()
    try:
        summary = summarize(load_receipts(directory))
    except ReceiptError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        print(render_markdown(summary))
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if summary["discrepancies"] else 0


if __name__ == "__main__":
    sys.exit(main())
