"""Tests for the Bundle 07 E31-E34 receipts and the SM75 32K roofline analyzer.

Pure standard library plus pytest. Runs with or without `python3 -O`: the
analyzer validates with explicit exceptions, never with `assert`.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import importlib
import json
import pathlib
import re
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _extra in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

opsec = importlib.import_module("test_opsec_and_integrity")
roof = importlib.import_module("silicon_research.sm75_32k_roofline")

BUNDLE = "07_colab_t4_all_cuda_32k_dual_regime"
BUNDLE_DIR = REPO_ROOT / BUNDLE
RECEIPT_DIR = BUNDLE_DIR / "receipts"
ANALYZER_PATH = REPO_ROOT / "src" / "silicon_research" / "sm75_32k_roofline.py"

# filename -> (file bytes, file SHA-256, embedded receipt_sha256)
RECEIPTS = {
    "receipt_colab_t4_e31_32k_fused_epilogue_pareto.json": (
        3716,
        "485550f482cbf8f755d3698c068fb46ac9b6b8379933bdac61401df20cce5fcf",
        "7d60011d45cfae971d3402f1e1619dd0869d4075b5da5c62a1c909277050cf3c",
    ),
    "receipt_colab_t4_e32_mshared_gqa_32k_pareto.json": (
        3898,
        "0245906e8faed127187d62d15f5ad785f8ec320a0d9f0cc6d259b4dfab7fa5cb",
        "11819633c83ffc203bec086e6acb31262b9399a91b9431ed8224bbf35b616d4d",
    ),
    "receipt_colab_t4_e33_all_cuda_wmma_int8kv_32k.json": (
        4368,
        "62d663982d64a8f9cc72fab66bade02c2b7cf9e5ea6026ceaf1796e2652697b8",
        "2e13a8f4c8336f102bd0e4de437797d5e48511dc6d5e181af40bc6fd492da02a",
    ),
    "receipt_colab_t4_e34_clock_normalized_hybrid_32k.json": (
        5864,
        "4e3feb408f0349effc3957ad04912ca64fa872f6e94774fd5ee2da9ddf3c6919",
        "a6736e0906af32026588650fe49d936a2ffa569b37aa9d243bf5378f14ec6083",
    ),
}

DRAFT_TOKENS = [1, 2, 4, 8, 16]


@pytest.fixture(scope="module")
def receipts() -> list[dict]:
    return roof.load_receipts(RECEIPT_DIR)


@pytest.fixture(scope="module")
def by_tag(receipts: list[dict]) -> dict[str, dict]:
    return {roof.experiment_tag(receipt): receipt for receipt in receipts}


@pytest.fixture(scope="module")
def summary(receipts: list[dict]) -> dict:
    return roof.summarize(receipts)


def _layer(by_tag: dict[str, dict], tag: str, m: int) -> roof.LayerRow:
    return next(row for row in roof.layer_rows(by_tag[tag]) if row.m == m)


def _write_receipt(directory: pathlib.Path, name: str, payload: dict) -> pathlib.Path:
    """Write `payload` with a freshly computed (valid) embedded digest."""
    body = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    body["receipt_sha256"] = roof.canonical_digest(
        {key: value for key, value in body.items() if key != "receipt_sha256"}
    )
    path = directory / name
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Receipt integrity and provenance
# --------------------------------------------------------------------------- #


def test_receipt_files_are_byte_identical_to_pinned_archive_digests() -> None:
    found = sorted(path.name for path in RECEIPT_DIR.iterdir())
    assert found == sorted(RECEIPTS)
    for name, (size, file_sha, embedded) in RECEIPTS.items():
        raw = (RECEIPT_DIR / name).read_bytes()
        assert len(raw) == size, name
        assert hashlib.sha256(raw).hexdigest() == file_sha, name
        receipt = json.loads(raw.decode("utf-8"))
        assert roof.verify_receipt_digest(receipt) == embedded, name


def test_receipts_record_measured_t4_hardware_and_software(receipts) -> None:
    assert [roof.experiment_tag(r) for r in receipts] == ["E31", "E32", "E33", "E34"]
    for receipt in receipts:
        assert receipt["simulation_only"] is False
        assert receipt["hardware"] == {
            "gpu_name": "Tesla T4",
            "compute_capability": [7, 5],
            "torch_version": "2.14.1+cu130",
            "triton_version": "3.8.0",
            "cuda_version": "13.0",
        }
        assert roof.LayerConfig.from_receipt(receipt) == roof.LayerConfig()
        assert [row.m for row in roof.layer_rows(receipt)] == DRAFT_TOKENS
    assert [r["executed_utc"] for r in receipts] == [
        "2026-12-25T09:15:37Z",
        "2026-12-25T09:18:42Z",
        "2026-12-25T09:21:20Z",
        "2026-12-25T09:23:57Z",
    ]


def test_receipts_carry_no_identifying_keys(receipts) -> None:
    banned = re.compile(
        r"host|user|serial|uuid|account|email|path|addr|balance|secret|passw",
        re.IGNORECASE,
    )

    def walk(node: object) -> list[str]:
        if isinstance(node, dict):
            keys = list(node)
            for value in node.values():
                keys.extend(walk(value))
            return keys
        if isinstance(node, list):
            return [key for item in node for key in walk(item)]
        return []

    for receipt in receipts:
        assert [key for key in walk(receipt) if banned.search(key)] == []


def test_positive_controls_are_pinned(by_tag) -> None:
    assert by_tag["E31"]["positive_controls"] == {
        "w4_m1_cos": 0.993213,
        "w4_m4_wmma_cos": 0.993329,
        "fused_swiglu_max_abs_err": 0.007812,
        "fused_splitk_attn_reduce_max_abs_err": 0.000244,
    }
    assert by_tag["E32"]["positive_controls"] == {
        "mshared_gqa_attn_m4_cos": 1.0,
        "mshared_gqa_attn_m4_max_abs_err": 2.7e-05,
    }
    for tag in ("E33", "E34"):
        assert by_tag[tag]["positive_controls"] == {
            "cuda_mshared_attn_m1_cos": 1.0,
            "cuda_mshared_attn_m1_max_abs_err": 2.3e-05,
            "cuda_mshared_attn_m4_cos": 1.0,
            "cuda_mshared_attn_m4_max_abs_err": 2.4e-05,
            "cuda_mshared_attn_m16_cos": 1.0,
            "cuda_mshared_attn_m16_max_abs_err": 2.7e-05,
        }


# --------------------------------------------------------------------------- #
# Measured numbers: headlines AND regressions, nothing omitted
# --------------------------------------------------------------------------- #


def test_e34_clock_adjusted_headline_numbers(by_tag) -> None:
    m1 = _layer(by_tag, "E34", 1)
    assert (m1.raw_speedup_x, m1.receipt_clock_adj_speedup_x) == (7.7796, 6.5682)
    assert (m1.eager_mhz, m1.unified_mhz) == (1098.0, 1300.5)
    assert (m1.unified_tok_s, m1.unified_mj_per_tok) == (24.38, 1927.38)
    m16 = _layer(by_tag, "E34", 16)
    assert (m16.raw_speedup_x, m16.receipt_clock_adj_speedup_x) == (1.7488, 1.5995)
    assert (m16.unified_tok_s, m16.unified_mj_per_tok) == (85.42, 722.5)
    assert m16.energy_delta_pct == -45.86
    adjusted = [
        row.receipt_clock_adj_speedup_x for row in roof.layer_rows(by_tag["E34"])
    ]
    assert adjusted == [6.5682, 3.8727, 3.8303, 2.5189, 1.5995]


def test_e33_all_cuda_numbers_and_cross_receipt_extremes(by_tag, summary) -> None:
    rows = roof.layer_rows(by_tag["E33"])
    assert [row.raw_speedup_x for row in rows] == [
        5.0368,
        4.2159,
        4.1905,
        2.7184,
        1.6735,
    ]
    assert [row.unified_tok_s for row in rows] == [16.86, 27.9, 55.2, 71.13, 86.47]
    assert all(row.receipt_clock_adj_speedup_x is None for row in rows)
    assert not any(row.clock_conservative for row in rows)
    # Derived (not recorded) clock adjustment lowers every E33 speedup.
    assert [round(row.clock_adjusted(), 4) for row in rows] == [
        4.7589,
        3.9694,
        3.8032,
        2.4338,
        1.5338,
    ]
    extremes = summary["extremes_across_all_receipts"]
    # Peak throughput is E33 M=16; lowest energy is E33 M=8 - neither is E34.
    assert extremes["peak_unified_32L_tok_s"] == {
        "experiment": "E33",
        "M": 16,
        "value": 86.47,
    }
    assert extremes["min_unified_mj_per_tok_32L"] == {
        "experiment": "E33",
        "M": 8,
        "value": 720.3,
    }
    assert extremes["eager_m1_layer_ms_range_same_workload"] == [9.3364, 11.2568]


def test_e31_and_e32_m16_regressions_are_reported(by_tag) -> None:
    e31 = _layer(by_tag, "E31", 16)
    assert e31.raw_speedup_x == 0.6077
    assert (e31.eager_ms, e31.unified_ms) == (9.3837, 15.4419)
    assert (e31.eager_tok_s, e31.unified_tok_s) == (53.28, 32.38)
    assert e31.energy_delta_pct == 89.75
    assert e31.is_regression and e31.is_energy_regression
    # Symmetric adjustment would flatter E31 (lower unified clock); the
    # conservative view never raises a speedup.
    assert round(e31.clock_adjusted("symmetric"), 4) == 0.6635
    assert e31.clock_adjusted("conservative") == 0.6077

    e32 = _layer(by_tag, "E32", 16)
    assert e32.raw_speedup_x == 0.1483
    assert (e32.unified_ms, e32.unified_tok_s) == (64.0643, 7.8)
    assert e32.energy_delta_pct == 662.29
    assert e32.attn_kernel == "E32_MSHARED_GQA_TC_BMG64"
    assert e32.is_regression and e32.is_energy_regression

    # E32 throughput is non-monotonic: M=2 is slower per token than M=1.
    assert _layer(by_tag, "E32", 2).unified_tok_s == 15.5
    assert _layer(by_tag, "E32", 1).unified_tok_s == 23.43


def test_e34_attention_only_ceiling_and_regressions(by_tag) -> None:
    rows = roof.attention_rows(by_tag["E34"])
    assert [row.m for row in rows] == DRAFT_TOKENS
    assert [row.receipt_clock_adj_speedup_x for row in rows] == [
        3.5862,
        1.5575,
        1.5031,
        0.805,
        0.459,
    ]
    assert [row.eff_kv_bw_gb_s for row in rows] == [216.25, 25.44, 29.02, 33.74, 57.6]
    assert [row.is_regression for row in rows] == [False, False, False, True, True]
    assert rows[0].attn_kernel == "E17_SPLITK_SIMT_M1"
    assert {row.attn_kernel for row in rows[1:]} == {"E33_CUDA_LDG128_WMMA_INT8KV"}
    for tag in ("E31", "E32", "E33"):
        assert roof.attention_rows(by_tag[tag]) == []


def test_summary_lists_exactly_the_four_regressions(summary) -> None:
    found = [(r["experiment"], r["scope"], r["M"]) for r in summary["regressions"]]
    assert found == [
        ("E31", "full_layer", 16),
        ("E32", "full_layer", 16),
        ("E34", "attention_only", 8),
        ("E34", "attention_only", 16),
    ]
    flagged = [
        (experiment["experiment"], row["M"])
        for experiment in summary["experiments"]
        for row in experiment["full_layer"]
        if row["is_regression"] or row["is_energy_regression"]
    ]
    assert flagged == [("E31", 16), ("E32", 16)]


def test_every_recorded_field_rederives_from_primary_measurements(
    receipts, summary
) -> None:
    assert summary["discrepancies"] == []
    layer_count = sum(len(roof.layer_rows(receipt)) for receipt in receipts)
    attention_count = sum(len(roof.attention_rows(receipt)) for receipt in receipts)
    assert (layer_count, attention_count) == (20, 5)
    assert sum(len(e["full_layer"]) for e in summary["experiments"]) == 20
    assert sum(len(e["attention_only"]) for e in summary["experiments"]) == 5
    assert summary["projected_layers"] == 32
    assert summary["model_config"] == dataclasses.asdict(roof.LayerConfig())
    for receipt in receipts:
        for row in roof.layer_rows(receipt):
            assert row.clock_conservative == roof.is_clock_conservative(
                row.eager_mhz, row.unified_mhz
            )


# --------------------------------------------------------------------------- #
# Consistency checker: positive controls (it can say NO)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("field", "value", "needle"),
    [
        ("raw_speedup_x", 9.0, "speedup_x"),
        ("eager_tok_s", 9.99, "eager_32L_tok_s"),
        ("unified_tok_s", 99.0, "unified_32L_tok_s"),
        ("eager_mj_per_tok", 1.0, "eager_mj_per_tok_32L"),
        ("unified_mj_per_tok", 1.0, "unified_mj_per_tok_32L"),
        ("energy_delta_pct", 5.0, "energy_delta_pct"),
        ("receipt_clock_adj_speedup_x", 7.7796, "clock_adj_speedup_x"),
        ("clock_conservative", True, "clock_conservative"),
    ],
)
def test_layer_discrepancy_detector_catches_tampering(
    by_tag, field: str, value: object, needle: str
) -> None:
    row = _layer(by_tag, "E34", 1)
    assert roof.layer_row_discrepancies(row) == []
    tampered = dataclasses.replace(row, **{field: value})
    problems = roof.layer_row_discrepancies(tampered)
    assert problems, field
    assert any(needle in problem for problem in problems)
    assert all(problem.startswith("E34 M=1 ") for problem in problems)


@pytest.mark.parametrize(
    ("field", "value", "needle"),
    [
        ("raw_speedup_x", 2.0, "raw_speedup_x"),
        ("receipt_clock_adj_speedup_x", 1.0, "clock_adj_speedup_x"),
        ("eff_kv_bw_gb_s", 216.25, "eff_kv_bw_gb_s"),
    ],
)
def test_attention_discrepancy_detector_catches_tampering(
    by_tag, field: str, value: float, needle: str
) -> None:
    config = roof.LayerConfig()
    row = roof.attention_rows(by_tag["E34"])[4]
    assert roof.attention_row_discrepancies(row, config) == []
    tampered = dataclasses.replace(row, **{field: value})
    problems = roof.attention_row_discrepancies(tampered, config)
    assert any(needle in problem for problem in problems)
    assert all(p.startswith("E34 attention-only M=16 ") for p in problems)


def test_embedded_digest_detects_a_single_edited_number(by_tag) -> None:
    tampered = copy.deepcopy(by_tag["E34"])
    tampered["full_layer_results"][4]["clock_adj_speedup_x"] = 1.9995
    with pytest.raises(roof.ReceiptError, match="mismatch"):
        roof.verify_receipt_digest(tampered)
    with pytest.raises(roof.ReceiptError, match="no receipt_sha256"):
        roof.verify_receipt_digest({"experiment_id": "x"})
    with pytest.raises(roof.ReceiptError, match="JSON object"):
        roof.verify_receipt_digest([])  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Receipt loading and normalization error paths
# --------------------------------------------------------------------------- #


def test_load_receipt_rejects_bad_inputs(tmp_path, by_tag) -> None:
    missing = tmp_path / "receipt_missing.json"
    with pytest.raises(roof.ReceiptError, match="cannot read receipt"):
        roof.load_receipt(missing)

    broken = tmp_path / "receipt_broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(roof.ReceiptError, match="cannot read receipt"):
        roof.load_receipt(broken)

    edited = copy.deepcopy(by_tag["E31"])
    edited["results"][0]["speedup_x"] = 60.0
    stale = tmp_path / "receipt_stale.json"
    stale.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(roof.ReceiptError, match="receipt_stale.json"):
        roof.load_receipt(stale)

    simulated = copy.deepcopy(by_tag["E31"])
    simulated["simulation_only"] = True
    path = _write_receipt(tmp_path, "receipt_sim.json", simulated)
    with pytest.raises(roof.ReceiptError, match="not a measured hardware run"):
        roof.load_receipt(path)


def test_load_receipts_orders_by_experiment_and_rejects_empty_dir(
    tmp_path, by_tag
) -> None:
    with pytest.raises(roof.ReceiptError, match="no receipt_"):
        roof.load_receipts(tmp_path)
    # File names sort opposite to experiment numbers on purpose.
    _write_receipt(tmp_path, "receipt_a.json", by_tag["E34"])
    _write_receipt(tmp_path, "receipt_b.json", by_tag["E31"])
    loaded = roof.load_receipts(tmp_path)
    assert [roof.experiment_tag(r) for r in loaded] == ["E31", "E34"]


def test_experiment_tag_and_model_config_errors(by_tag) -> None:
    with pytest.raises(roof.ReceiptError, match="SILICON-E"):
        roof.experiment_tag({"experiment_id": "UNRELATED"})
    with pytest.raises(roof.ReceiptError, match="SILICON-E"):
        roof.experiment_tag({})
    with pytest.raises(roof.ReceiptError, match="no model_config"):
        roof.LayerConfig.from_receipt({})
    with pytest.raises(roof.ReceiptError, match="missing fields"):
        roof.LayerConfig.from_receipt({"model_config": {"d_model": 4096}})
    bad = copy.deepcopy(by_tag["E31"]["model_config"])
    bad["h_kv"] = 5
    with pytest.raises(roof.ReceiptError, match="invalid model_config"):
        roof.LayerConfig.from_receipt({"model_config": bad})


def test_row_normalization_rejects_malformed_rows(by_tag) -> None:
    base = by_tag["E34"]
    tag_only = {"experiment_id": base["experiment_id"]}
    with pytest.raises(roof.ReceiptError, match="no full-layer result rows"):
        roof.layer_rows(tag_only)
    with pytest.raises(roof.ReceiptError, match="no full-layer result rows"):
        roof.layer_rows({**tag_only, "results": []})
    with pytest.raises(roof.ReceiptError, match="row is not an object"):
        roof.layer_rows({**tag_only, "results": [7]})

    row = copy.deepcopy(base["full_layer_results"][0])
    del row["raw_speedup_x"]
    del row["unified_avg_w"]
    with pytest.raises(roof.ReceiptError) as excinfo:
        roof.layer_rows({**tag_only, "full_layer_results": [row]})
    assert "unified_avg_w" in str(excinfo.value)
    assert "speedup_x" in str(excinfo.value)

    with pytest.raises(roof.ReceiptError, match="not a list"):
        roof.attention_rows({**tag_only, "attn_only_ablation": {}})
    with pytest.raises(roof.ReceiptError, match="row is not an object"):
        roof.attention_rows({**tag_only, "attn_only_ablation": ["x"]})
    attention = copy.deepcopy(base["attn_only_ablation"][0])
    del attention["eff_kv_bw_gb_s"]
    with pytest.raises(roof.ReceiptError, match="eff_kv_bw_gb_s"):
        roof.attention_rows({**tag_only, "attn_only_ablation": [attention]})


def test_summarize_rejects_empty_and_mixed_model_configs(by_tag) -> None:
    with pytest.raises(roof.ReceiptError, match="no receipts supplied"):
        roof.summarize([])
    other = copy.deepcopy(by_tag["E32"])
    other["model_config"]["seq_len"] = 16384
    with pytest.raises(roof.ReceiptError, match="do not share one model_config"):
        roof.summarize([by_tag["E31"], other])


# --------------------------------------------------------------------------- #
# Clock normalization
# --------------------------------------------------------------------------- #


def test_clock_adjustment_modes_and_validation() -> None:
    assert roof.clock_adjusted_speedup(2.0, 1000.0, 1250.0) == pytest.approx(1.6)
    assert roof.clock_adjusted_speedup(
        2.0, 1000.0, 1250.0, "conservative"
    ) == pytest.approx(1.6)
    assert roof.clock_adjusted_speedup(2.0, 1250.0, 1000.0) == pytest.approx(2.5)
    assert roof.clock_adjusted_speedup(2.0, 1250.0, 1000.0, "conservative") == 2.0
    assert roof.clock_adjusted_speedup(3.0, 585.0, 585.0) == 3.0

    assert roof.is_clock_conservative(1426.5, 1420.5)
    assert roof.is_clock_conservative(1000.0, 1005.0)
    assert not roof.is_clock_conservative(1000.0, 1005.5)

    with pytest.raises(ValueError, match="mode must be one of"):
        roof.clock_adjusted_speedup(2.0, 1000.0, 1000.0, "optimistic")
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "7"):
        with pytest.raises(ValueError, match="must be > 0"):
            roof.clock_adjusted_speedup(bad, 1000.0, 1000.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must be > 0"):
            roof.clock_adjusted_speedup(2.0, bad, 1000.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must be > 0"):
            roof.clock_adjusted_speedup(2.0, 1000.0, bad)  # type: ignore[arg-type]


def test_e34_receipt_clock_adjustment_matches_the_documented_formula(by_tag) -> None:
    for row in roof.layer_rows(by_tag["E34"]):
        derived = row.raw_speedup_x * row.eager_mhz / row.unified_mhz
        assert row.receipt_clock_adj_speedup_x == pytest.approx(derived, abs=2e-4)
        assert row.unified_mhz > row.eager_mhz
        assert row.receipt_clock_adj_speedup_x < row.raw_speedup_x
    for row in roof.attention_rows(by_tag["E34"]):
        derived = row.raw_speedup_x * row.sdpa_mhz / row.ours_mhz
        assert row.receipt_clock_adj_speedup_x == pytest.approx(derived, abs=2e-4)


# --------------------------------------------------------------------------- #
# Roofline model
# --------------------------------------------------------------------------- #


def test_layer_config_shape_arithmetic_and_validation() -> None:
    config = roof.LayerConfig()
    assert config.gqa_group == 4
    assert config.linear_shapes() == {
        "qkv_proj": (6144, 4096),
        "o_proj": (4096, 4096),
        "gate_up_proj": (28672, 4096),
        "down_proj": (4096, 14336),
    }
    assert config.linear_param_count() == 218_103_808
    with pytest.raises(ValueError, match="positive integer"):
        roof.LayerConfig(seq_len=0)
    with pytest.raises(ValueError, match="positive integer"):
        roof.LayerConfig(d_ff=14336.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive integer"):
        roof.LayerConfig(h_kv=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiple of h_kv"):
        roof.LayerConfig(h_kv=5)
    with pytest.raises(ValueError, match="must equal d_model"):
        roof.LayerConfig(head_dim=64)


def test_hardware_defaults_are_the_bundle05_measured_values() -> None:
    receipt = json.loads(
        (
            REPO_ROOT
            / "05_colab_t4_sm75_roofline_kv_specdec"
            / "receipts"
            / "receipt_colab_t4_sm75.json"
        ).read_text(encoding="utf-8")
    )
    hardware = roof.Sm75Hardware()
    assert hardware.mem_bw_gb_s == max(
        row["effective_gbps"] for row in receipt["memory_bandwidth"]
    )
    gemm = receipt["gemm_roofline"]
    assert hardware.simt_peak_tflops == max(
        row["tflops"] for row in gemm if row["dtype"] == "float32"
    )
    assert hardware.tensor_core_peak_tflops == max(
        row["tflops"] for row in gemm if row["dtype"] == "float16"
    )
    sustained = [
        row["tflops"]
        for row in gemm
        if row["dtype"] == "float16" and row["shape"] == [4096, 4096, 4096]
    ]
    assert sustained == [hardware.tensor_core_sustained_tflops]
    assert hardware.sm_count == receipt["environment"]["sm_count"] == 40
    assert hardware.spec_mem_bw_gb_s == 320.0

    with pytest.raises(ValueError, match="mem_bw_gb_s"):
        roof.Sm75Hardware(mem_bw_gb_s=0.0)
    with pytest.raises(ValueError, match="simt_peak_tflops"):
        roof.Sm75Hardware(simt_peak_tflops=float("nan"))
    with pytest.raises(ValueError, match="sm_count"):
        roof.Sm75Hardware(sm_count=0)


def test_streamed_bytes_and_flops_are_exact() -> None:
    config = roof.LayerConfig()
    assert roof.weight_bytes(config, "fp16") == 436_207_616
    assert roof.weight_bytes(config, "w4a16") == 109_051_904 + 3_407_872
    assert roof.weight_bytes(config, "w4a16", group_size=32) == (
        109_051_904 + 4 * 3_407_872
    )
    assert roof.kv_cache_bytes(config, "fp16") == 134_217_728
    assert roof.kv_cache_bytes(config, "int8") == 67_108_864 + 1_048_576
    assert roof.layer_flops(config, 1) == 973_078_528
    assert roof.layer_flops(config, 16) == 16 * 973_078_528

    # Odd shapes exercise nibble and scale-group round-up.
    odd = roof.LayerConfig(d_model=9, h_q=3, h_kv=1, head_dim=3, d_ff=5, seq_len=7)
    # Weights 135 + 81 + 90 + 45 = 351 -> packed bytes 68 + 41 + 45 + 23 = 177.
    # One FP16 scale per 4 inputs per row: 2 * (15*3 + 9*3 + 10*3 + 9*2) = 240.
    assert odd.linear_param_count() == 351
    assert roof.weight_bytes(odd, "w4a16", group_size=4) == 177 + 240
    assert roof.weight_bytes(odd, "fp16") == 702

    with pytest.raises(ValueError, match="weight_format"):
        roof.weight_bytes(config, "int4")
    with pytest.raises(ValueError, match="group_size"):
        roof.weight_bytes(config, "w4a16", group_size=0)
    with pytest.raises(ValueError, match="kv_format"):
        roof.kv_cache_bytes(config, "int4")
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="M must be a positive integer"):
            roof.layer_flops(config, bad)  # type: ignore[arg-type]


def test_logical_kv_bytes_reproduce_the_receipt_bandwidth_accounting() -> None:
    config = roof.LayerConfig()
    one_pass = 67_108_864
    assert roof.logical_kv_bytes(config, 1) == 4 * one_pass
    assert roof.logical_kv_bytes(config, 2) == one_pass
    assert roof.logical_kv_bytes(config, 4) == one_pass
    assert roof.logical_kv_bytes(config, 8) == 2 * one_pass
    assert roof.logical_kv_bytes(config, 16) == 4 * one_pass
    with pytest.raises(ValueError, match="M must be a positive integer"):
        roof.logical_kv_bytes(config, 0)


def test_roofline_points_are_memory_bound_through_m16() -> None:
    hardware, config = roof.Sm75Hardware(), roof.LayerConfig()
    assert roof.dispatch_regime(1) == "simt"
    assert [roof.dispatch_regime(m) for m in (2, 4, 8, 16)] == ["tensor_core"] * 4

    m1 = roof.roofline_point(hardware, config, 1)
    assert (m1.regime, m1.binding) == ("simt", "memory")
    assert m1.streamed_bytes == 180_617_216
    assert m1.memory_bound_ms == pytest.approx(0.747773, abs=1e-6)
    assert m1.spec_memory_bound_ms == pytest.approx(0.564429, abs=1e-6)
    assert m1.compute_bound_ms == pytest.approx(0.155072, abs=1e-6)
    assert m1.bound_ms == m1.memory_bound_ms
    assert m1.spec_bound_ms == m1.spec_memory_bound_ms
    assert m1.arithmetic_intensity_flops_per_byte == pytest.approx(5.3875, abs=1e-4)
    assert m1.bound_tokens_per_s() == pytest.approx(41.79, abs=0.01)
    assert m1.bound_tokens_per_s(layers=1) == pytest.approx(1337.3, abs=0.1)
    with pytest.raises(ValueError, match="layers must be positive"):
        m1.bound_tokens_per_s(layers=0)

    for m in (2, 4, 8, 16):
        point = roof.roofline_point(hardware, config, m)
        assert (point.regime, point.binding) == ("tensor_core", "memory")
        assert point.bound_ms == m1.memory_bound_ms
        assert point.compute_bound_ms == pytest.approx(m * 0.0264144, rel=1e-4)

    eager = roof.roofline_point(
        hardware, config, 1, weight_format="fp16", kv_format="fp16"
    )
    assert eager.streamed_bytes == 570_425_344
    assert eager.bound_ms == pytest.approx(2.36162, abs=1e-5)


def test_roofline_becomes_compute_bound_past_the_crossover() -> None:
    hardware, config = roof.Sm75Hardware(), roof.LayerConfig()
    simt = roof.crossover_m(hardware, config, "simt")
    peak = roof.crossover_m(hardware, config, "tensor_core")
    sustained = roof.crossover_m(hardware, config, "tensor_core", sustained=True)
    assert simt == pytest.approx(4.82, abs=0.01)
    assert peak == pytest.approx(28.31, abs=0.01)
    assert sustained == pytest.approx(18.36, abs=0.01)

    # SIMT ceiling: memory-bound at M=4, compute-bound at M=5.
    assert roof.roofline_point(hardware, config, 4, regime="simt").binding == "memory"
    forced = roof.roofline_point(hardware, config, 5, regime="simt")
    assert forced.binding == "compute"
    assert forced.bound_ms == forced.compute_bound_ms > forced.memory_bound_ms
    assert forced.spec_bound_ms == forced.compute_bound_ms

    # Tensor-core ceiling: crossover sits between M=28 and M=29 (peak) and
    # between M=18 and M=19 (sustained).
    assert roof.roofline_point(hardware, config, 28).binding == "memory"
    assert roof.roofline_point(hardware, config, 29).binding == "compute"
    assert roof.roofline_point(hardware, config, 18, sustained=True).binding == (
        "memory"
    )
    assert roof.roofline_point(hardware, config, 19, sustained=True).binding == (
        "compute"
    )
    # `sustained` only affects the tensor-core regime.
    assert roof.crossover_m(hardware, config, "simt", sustained=True) == simt

    with pytest.raises(ValueError, match="regime must be"):
        roof.roofline_point(hardware, config, 2, regime="npu")
    with pytest.raises(ValueError, match="regime must be"):
        roof.crossover_m(hardware, config, "npu")


def test_roofline_fraction_and_measured_headroom(summary) -> None:
    assert roof.roofline_fraction(2.0, 1.0) == 0.5
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="measured_ms must be > 0"):
            roof.roofline_fraction(bad, 1.0)
        with pytest.raises(ValueError, match="bound_ms must be > 0"):
            roof.roofline_fraction(1.0, bad)

    e34 = next(e for e in summary["experiments"] if e["experiment"] == "E34")
    fractions = [row["model_unified_roofline_fraction"] for row in e34["full_layer"]]
    assert fractions == [0.5835, 0.3307, 0.3254, 0.2097, 0.1277]
    spec = [row["model_unified_spec_roofline_fraction"] for row in e34["full_layer"]]
    assert spec == [0.4404, 0.2496, 0.2456, 0.1583, 0.0964]
    # No measurement beats the model's lower bound (strict or practical).
    for experiment in summary["experiments"]:
        for row in experiment["full_layer"]:
            assert 0.0 < row["model_unified_spec_roofline_fraction"] < 1.0
            assert 0.0 < row["model_unified_roofline_fraction"] < 1.0
            assert 0.0 < row["model_eager_roofline_fraction"] < 1.0

    model = summary["roofline_model"]
    assert model["status"] == "ANALYTICAL_MODEL_NOT_A_MEASUREMENT"
    assert model["crossover_m"] == {
        "simt_peak": 4.82,
        "tensor_core_peak": 28.31,
        "tensor_core_sustained": 18.36,
    }
    assert [point["M"] for point in model["points"]] == DRAFT_TOKENS
    assert {point["unified_binding"] for point in model["points"]} == {"memory"}


def test_custom_hardware_ceilings_flow_through_summarize(receipts) -> None:
    slow = roof.Sm75Hardware(mem_bw_gb_s=120.77)
    summary = roof.summarize(receipts, slow)
    assert summary["roofline_model"]["hardware_ceilings"]["mem_bw_gb_s"] == 120.77
    assert summary["roofline_model"]["points"][0]["unified_memory_bound_ms"] == (
        pytest.approx(2 * 0.7478, abs=1e-3)
    )


# --------------------------------------------------------------------------- #
# CLI and rendering
# --------------------------------------------------------------------------- #


def test_cli_json_and_markdown_outputs(capsys, summary) -> None:
    assert roof.default_receipt_dir() == RECEIPT_DIR
    assert roof.main([]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(json.dumps(summary))

    assert roof.main(["--receipts", str(RECEIPT_DIR), "--format", "markdown"]) == 0
    markdown = capsys.readouterr().out
    assert markdown == roof.render_markdown(summary) + "\n"
    assert markdown.count("**REGRESSION (slower than eager)**") == 2
    assert markdown.count("**REGRESSION (slower than SDPA)**") == 2
    assert "| `n/a` |" in markdown


def test_cli_exit_codes_for_missing_receipts_and_discrepancies(
    tmp_path, capsys, by_tag
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert roof.main(["--receipts", str(empty)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: no receipt_")

    # A re-signed receipt with an inconsistent number passes the digest check
    # but must still be caught by the re-derivation check (exit code 1).
    forged = copy.deepcopy(by_tag["E34"])
    forged["full_layer_results"][0]["clock_adj_speedup_x"] = 7.7796
    forged["attn_only_ablation"][4]["raw_speedup_x"] = 1.4635
    forged_dir = tmp_path / "forged"
    forged_dir.mkdir()
    _write_receipt(forged_dir, "receipt_forged.json", forged)
    assert roof.main(["--receipts", str(forged_dir)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert len(report["discrepancies"]) >= 2
    assert any("E34 M=1 clock_adj" in d for d in report["discrepancies"])
    assert any("attention-only M=16" in d for d in report["discrepancies"])


def test_missing_e34_fails_closed(tmp_path, capsys, by_tag) -> None:
    no_e34 = tmp_path / "no_e34"
    no_e34.mkdir()
    for tag in ("E31", "E32", "E33"):
        _write_receipt(no_e34, f"receipt_{tag.lower()}.json", by_tag[tag])
    with pytest.raises(roof.ReceiptError, match="missing required receipt.*E34"):
        roof.load_receipts(no_e34)
    with pytest.raises(roof.ReceiptError, match="missing required receipt.*E34"):
        roof.summarize([by_tag["E31"], by_tag["E32"], by_tag["E33"]])
    assert roof.main(["--receipts", str(no_e34)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "E34" in captured.err


@pytest.mark.parametrize(
    "mutation",
    [
        "delete_full_layer",
        "null_full_layer",
        "bool_full_layer",
        "delete_attn",
        "null_attn",
    ],
)
def test_e34_missing_clock_adjusted_field_fails_closed(
    tmp_path, capsys, by_tag, mutation: str
) -> None:
    tampered = copy.deepcopy(by_tag["E34"])
    if mutation == "delete_full_layer":
        del tampered["full_layer_results"][4]["clock_adj_speedup_x"]
    elif mutation == "null_full_layer":
        tampered["full_layer_results"][4]["clock_adj_speedup_x"] = None
    elif mutation == "bool_full_layer":
        tampered["full_layer_results"][4]["clock_adj_speedup_x"] = True
    elif mutation == "delete_attn":
        del tampered["attn_only_ablation"][4]["clock_adj_speedup_x"]
    else:
        tampered["attn_only_ablation"][4]["clock_adj_speedup_x"] = None

    case_dir = tmp_path / mutation
    case_dir.mkdir()
    path = _write_receipt(case_dir, "receipt_e34.json", tampered)
    # The recomputed embedded digest is valid; schema validation must reject it.
    assert roof.verify_receipt_digest(json.loads(path.read_text(encoding="utf-8")))
    with pytest.raises(roof.ReceiptError, match="clock_adj_speedup_x"):
        roof.load_receipt(path)
    with pytest.raises(roof.ReceiptError, match="clock_adj_speedup_x"):
        roof.load_receipts(case_dir)
    assert roof.main(["--receipts", str(case_dir)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "clock_adj_speedup_x" in captured.err

    if mutation in ("delete_full_layer", "null_full_layer", "bool_full_layer"):
        with pytest.raises(roof.ReceiptError, match="clock_adj_speedup_x"):
            roof.layer_rows(tampered)
    else:
        with pytest.raises(roof.ReceiptError, match="clock_adj_speedup_x"):
            roof.attention_rows(tampered)

    none_row = dataclasses.replace(
        _layer(by_tag, "E34", 1), receipt_clock_adj_speedup_x=None
    )
    problems = roof.layer_row_discrepancies(none_row)
    assert any("clock_adj_speedup_x" in problem for problem in problems)


@pytest.mark.parametrize("mutation", ["delete", "empty", "wrong_type"])
def test_e34_missing_attention_ablation_fails_closed(
    tmp_path, capsys, by_tag, mutation: str
) -> None:
    tampered = copy.deepcopy(by_tag["E34"])
    if mutation == "delete":
        del tampered["attn_only_ablation"]
    elif mutation == "empty":
        tampered["attn_only_ablation"] = []
    else:
        tampered["attn_only_ablation"] = {}

    case_dir = tmp_path / f"attn_{mutation}"
    case_dir.mkdir()
    path = _write_receipt(case_dir, "receipt_e34.json", tampered)
    assert roof.verify_receipt_digest(json.loads(path.read_text(encoding="utf-8")))
    with pytest.raises(roof.ReceiptError, match="attn_only_ablation"):
        roof.attention_rows(tampered)
    with pytest.raises(roof.ReceiptError, match="attn_only_ablation"):
        roof.load_receipt(path)
    with pytest.raises(roof.ReceiptError, match="attn_only_ablation"):
        roof.load_receipts(case_dir)
    assert roof.main(["--receipts", str(case_dir)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "attn_only_ablation" in captured.err


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ("drop_m16", "coverage mismatch.*missing=\\[16\\]"),
        ("duplicate_m8_replaces_m16", "duplicate M_draft_tokens.*\\[8\\]"),
        ("append_duplicate_m1", "duplicate M_draft_tokens.*\\[1\\]"),
        (
            "extra_m32_replaces_m16",
            "coverage mismatch.*missing=\\[16\\].*extra=\\[32\\]",
        ),
        ("bool_m1", "M_draft_tokens must be a positive integer"),
        ("float_m2", "M_draft_tokens must be a positive integer"),
    ],
)
def test_e34_attention_row_coverage_rejects_omission_duplication_and_invalid_m(
    tmp_path, capsys, by_tag, mutation: str, needle: str
) -> None:
    tampered = copy.deepcopy(by_tag["E34"])
    rows = tampered["attn_only_ablation"]
    if mutation == "drop_m16":
        tampered["attn_only_ablation"] = rows[:4]
    elif mutation == "duplicate_m8_replaces_m16":
        tampered["attn_only_ablation"] = [*rows[:4], copy.deepcopy(rows[3])]
    elif mutation == "append_duplicate_m1":
        tampered["attn_only_ablation"] = [*rows, copy.deepcopy(rows[0])]
    elif mutation == "extra_m32_replaces_m16":
        rows[4]["M_draft_tokens"] = 32
    elif mutation == "bool_m1":
        rows[0]["M_draft_tokens"] = True
    else:
        rows[1]["M_draft_tokens"] = 2.0

    case_dir = tmp_path / f"e34_attn_{mutation}"
    case_dir.mkdir()
    path = _write_receipt(case_dir, "receipt_e34.json", tampered)
    # Re-digested receipt passes self-hash; coverage validation must fail closed.
    assert roof.verify_receipt_digest(json.loads(path.read_text(encoding="utf-8")))
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.attention_rows(tampered)
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.load_receipt(path)
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.load_receipts(case_dir)
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.summarize([tampered])
    assert roof.main(["--receipts", str(case_dir)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert re.search(needle, captured.err), captured.err


@pytest.mark.parametrize("tag", ["E31", "E32", "E33", "E34"])
@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ("drop_m16", "coverage mismatch.*missing=\\[16\\]"),
        ("duplicate_m8_replaces_m16", "duplicate M_draft_tokens.*\\[8\\]"),
    ],
)
def test_layer_row_coverage_rejects_omission_and_duplication(
    tmp_path, capsys, by_tag, tag: str, mutation: str, needle: str
) -> None:
    tampered = copy.deepcopy(by_tag[tag])
    key = "full_layer_results" if tag == "E34" else "results"
    rows = tampered[key]
    if mutation == "drop_m16":
        tampered[key] = rows[:4]
    else:
        tampered[key] = [*rows[:4], copy.deepcopy(rows[3])]

    case_dir = tmp_path / f"{tag}_{mutation}"
    case_dir.mkdir()
    path = _write_receipt(case_dir, f"receipt_{tag.lower()}.json", tampered)
    assert roof.verify_receipt_digest(json.loads(path.read_text(encoding="utf-8")))
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.layer_rows(tampered)
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.load_receipt(path)
    receipt_list = [tampered] if tag == "E34" else [tampered, by_tag["E34"]]
    if tag != "E34":
        _write_receipt(case_dir, "receipt_e34.json", by_tag["E34"])
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.load_receipts(case_dir)
    with pytest.raises(roof.ReceiptError, match=needle):
        roof.summarize(receipt_list)
    assert roof.main(["--receipts", str(case_dir)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert re.search(needle, captured.err), captured.err


def test_analyzer_runs_as_a_standalone_script() -> None:
    for flags in ([], ["-O"]):
        done = subprocess.run(
            [sys.executable, "-B", *flags, str(ANALYZER_PATH)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout)["discrepancies"] == []


def test_analyzer_has_no_assert_statements_and_only_stdlib_imports() -> None:
    tree = ast.parse(ANALYZER_PATH.read_text(encoding="utf-8"))
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names)


# --------------------------------------------------------------------------- #
# Bundle documents, manifest, README catalog and OPSEC
# --------------------------------------------------------------------------- #


def test_reproducibility_doc_contains_every_generated_table_row(summary) -> None:
    doc = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    lines = [line for line in roof.render_markdown(summary).splitlines() if line]
    assert len(lines) == 48
    missing = [line for line in lines if line not in doc]
    assert not missing, f"REPRODUCIBILITY.md is missing generated rows: {missing[:3]}"
    for phrase in (
        "PyTorch `2.14.1+cu130`",
        "Triton `3.8.0`",
        "CUDA `13.0`",
        "`raw_speedup_x × (baseline_sm_mhz / candidate_sm_mhz)`",
        "UNTESTED",
        "ANALYTICAL MODEL",
    ):
        assert phrase in doc, phrase


def _extract_reproducibility_manifest_snippet() -> str:
    doc = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    match = re.search(r"python3 - <<'EOF'\n(.*?)\nEOF", doc, re.DOTALL)
    assert match is not None, "REPRODUCIBILITY.md manifest snippet not found"
    return match.group(1)


def test_reproducibility_manifest_snippet_has_no_asserts_and_rejects_tampering(
    tmp_path,
) -> None:
    snippet = _extract_reproducibility_manifest_snippet()
    tree = ast.parse(snippet)
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]

    # Positive control under both ordinary and optimized Python.
    for flags in ([], ["-O"]):
        ok = subprocess.run(
            [sys.executable, "-B", *flags, "-c", snippet],
            cwd=BUNDLE_DIR,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert ok.returncode == 0, ok.stderr
        assert ok.stdout.startswith("OK: Bundle 07")

    # Copy bundle + analyzer into tmp_path and corrupt a checksum in manifest.
    fake_bundle = tmp_path / BUNDLE
    fake_receipts = fake_bundle / "receipts"
    fake_receipts.mkdir(parents=True)
    for name in RECEIPTS:
        (fake_receipts / name).write_bytes((RECEIPT_DIR / name).read_bytes())
    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    analyzer_rel = pathlib.Path(manifest["companion_analyzer"]["repo_relative_path"])
    fake_analyzer = tmp_path / analyzer_rel
    fake_analyzer.parent.mkdir(parents=True)
    fake_analyzer.write_bytes((REPO_ROOT / analyzer_rel).read_bytes())

    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["raw_receipts"][0]["sha256"] = "0" * 64
    (fake_bundle / "BUNDLE_MANIFEST.json").write_text(
        json.dumps(bad_manifest, indent=2) + "\n", encoding="utf-8"
    )
    for flags in ([], ["-O"]):
        bad = subprocess.run(
            [sys.executable, "-B", *flags, "-c", snippet],
            cwd=fake_bundle,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert bad.returncode != 0, f"tampered checksum passed under flags={flags}"
        assert "OK:" not in bad.stdout
        assert "sha256 mismatch" in bad.stderr

    # Also verify analyzer checksum tampering fails closed under python3 -O.
    bad_analyzer_manifest = copy.deepcopy(manifest)
    bad_analyzer_manifest["companion_analyzer"]["sha256"] = "f" * 64
    (fake_bundle / "BUNDLE_MANIFEST.json").write_text(
        json.dumps(bad_analyzer_manifest, indent=2) + "\n", encoding="utf-8"
    )
    bad_analyzer = subprocess.run(
        [sys.executable, "-B", "-O", "-c", snippet],
        cwd=fake_bundle,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert bad_analyzer.returncode != 0
    assert "OK:" not in bad_analyzer.stdout
    assert "analyzer mismatch" in bad_analyzer.stderr


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ("missing_e34", "receipt inventory mismatch"),
        ("empty_receipts", "receipt inventory mismatch"),
        ("duplicate_e31_replaces_e34", "duplicate receipt entries"),
        ("extra_receipt", "receipt inventory mismatch"),
        ("aliased_bundled_path", "unexpected bundled_path"),
        ("non_list_receipts", "must be a list"),
    ],
)
def test_reproducibility_manifest_snippet_rejects_bad_receipt_inventory(
    tmp_path, mutation: str, needle: str
) -> None:
    snippet = _extract_reproducibility_manifest_snippet()
    fake_bundle = tmp_path / BUNDLE
    fake_receipts = fake_bundle / "receipts"
    fake_receipts.mkdir(parents=True)
    for name in RECEIPTS:
        (fake_receipts / name).write_bytes((RECEIPT_DIR / name).read_bytes())
    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    analyzer_rel = pathlib.Path(manifest["companion_analyzer"]["repo_relative_path"])
    fake_analyzer = tmp_path / analyzer_rel
    fake_analyzer.parent.mkdir(parents=True)
    fake_analyzer.write_bytes((REPO_ROOT / analyzer_rel).read_bytes())

    bad_manifest = copy.deepcopy(manifest)
    if mutation == "missing_e34":
        bad_manifest["raw_receipts"] = [
            rec
            for rec in bad_manifest["raw_receipts"]
            if "_e34_" not in rec["filename"]
        ]
        assert len(bad_manifest["raw_receipts"]) == 3
    elif mutation == "empty_receipts":
        bad_manifest["raw_receipts"] = []
    elif mutation == "duplicate_e31_replaces_e34":
        e31 = copy.deepcopy(bad_manifest["raw_receipts"][0])
        bad_manifest["raw_receipts"] = [
            rec
            for rec in bad_manifest["raw_receipts"]
            if "_e34_" not in rec["filename"]
        ] + [e31]
        assert len(bad_manifest["raw_receipts"]) == 4
    elif mutation == "extra_receipt":
        extra = copy.deepcopy(bad_manifest["raw_receipts"][0])
        extra["filename"] = "receipt_colab_t4_e35_extra.json"
        extra["bundled_path"] = "receipts/receipt_colab_t4_e35_extra.json"
        bad_manifest["raw_receipts"].append(extra)
    elif mutation == "aliased_bundled_path":
        e31_path = bad_manifest["raw_receipts"][0]["bundled_path"]
        bad_manifest["raw_receipts"][3]["bundled_path"] = e31_path
    else:
        bad_manifest["raw_receipts"] = {}

    (fake_bundle / "BUNDLE_MANIFEST.json").write_text(
        json.dumps(bad_manifest, indent=2) + "\n", encoding="utf-8"
    )
    for flags in ([], ["-O"]):
        bad = subprocess.run(
            [sys.executable, "-B", *flags, "-c", snippet],
            cwd=fake_bundle,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert bad.returncode != 0, f"{mutation} passed under flags={flags}"
        assert "OK:" not in bad.stdout
        assert needle in bad.stderr, bad.stderr


def test_manifest_matches_receipts_and_analyzer(by_tag) -> None:
    manifest = json.loads(
        (BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["bundle_id"] == "BUNDLE-07-CLOUD-T4-ALL-CUDA-32K-DUAL-REGIME"
    assert manifest["policy"]["classification"] == "PUBLIC_REPRODUCIBILITY_BUNDLE"
    assert manifest["policy"]["license"] == "Apache-2.0"

    entries = {entry["filename"]: entry for entry in manifest["raw_receipts"]}
    assert sorted(entries) == sorted(RECEIPTS)
    for name, (size, file_sha, embedded) in RECEIPTS.items():
        entry = entries[name]
        assert entry["bundled_path"] == f"receipts/{name}"
        assert (entry["bytes"], entry["sha256"]) == (size, file_sha)
        assert entry["original_private_archive_sha256"] == file_sha
        assert entry["embedded_receipt_sha256"] == embedded
        assert entry["embedded_digest_mode"] == "canonical_compact_json"
        assert entry["redacted_fields"] == []

    analyzer = manifest["companion_analyzer"]
    raw = (REPO_ROOT / analyzer["repo_relative_path"]).read_bytes()
    assert analyzer["repo_relative_path"] == "src/silicon_research/sm75_32k_roofline.py"
    assert analyzer["bytes"] == len(raw)
    assert analyzer["sha256"] == hashlib.sha256(raw).hexdigest()

    headline = manifest["headline_verified_metrics"]
    e34 = {row.m: row for row in roof.layer_rows(by_tag["E34"])}
    e34_block = headline["e34_clock_normalized_hybrid_full_layer"]
    assert e34_block["clock_adj_speedup_x_by_m"] == {
        str(m): e34[m].receipt_clock_adj_speedup_x for m in DRAFT_TOKENS
    }
    assert e34_block["raw_speedup_x_by_m"] == {
        str(m): e34[m].raw_speedup_x for m in DRAFT_TOKENS
    }
    assert e34_block["m16_unified_32L_tok_s"] == e34[16].unified_tok_s == 85.42
    assert e34_block["m16_unified_mj_per_tok_32L"] == e34[16].unified_mj_per_tok

    e33 = {row.m: row for row in roof.layer_rows(by_tag["E33"])}
    e33_block = headline["e33_all_cuda_full_layer"]
    assert e33_block["raw_speedup_x_by_m"] == {
        str(m): e33[m].raw_speedup_x for m in DRAFT_TOKENS
    }
    assert e33_block["m16_unified_32L_tok_s"] == e33[16].unified_tok_s == 86.47
    assert e33_block["m8_unified_mj_per_tok_32L"] == e33[8].unified_mj_per_tok

    negatives = headline["disclosed_regressions_and_negative_controls"]
    assert negatives["e31_m16_full_layer_speedup_x"] == 0.6077
    assert negatives["e31_m16_energy_delta_pct"] == 89.75
    assert negatives["e32_m16_full_layer_speedup_x"] == 0.1483
    assert negatives["e32_m16_energy_delta_pct"] == 662.29
    attention = {row.m: row for row in roof.attention_rows(by_tag["E34"])}
    assert negatives["e34_attention_only_clock_adj_speedup_x_by_m"] == {
        str(m): attention[m].receipt_clock_adj_speedup_x for m in DRAFT_TOKENS
    }
    assert negatives["e34_attention_only_eff_kv_bw_gb_s_by_m"] == {
        str(m): attention[m].eff_kv_bw_gb_s for m in DRAFT_TOKENS
    }
    for doc in manifest["bundle_documents"]:
        assert (BUNDLE_DIR / doc).is_file()


def test_readme_catalogs_bundle07_without_dropping_earlier_bundles() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert opsec.BUNDLES[-1] == BUNDLE
    assert len(opsec.BUNDLES) == 7
    for name in opsec.BUNDLES:
        assert f"](./{name}/)" in readme, name
    row = next(line for line in readme.splitlines() if line.startswith("| **07** |"))
    for needle in (
        "6.57×",
        "1.60×",
        "85.42 tok/s",
        "722.50 mJ/tok",
        "86.47 tok/s",
        "0.61×",
        "0.15×",
        "0.81×",
        "0.46×",
        "untested",
    ):
        assert needle in row, needle


def test_bundle07_and_analyzer_pass_every_opsec_pattern() -> None:
    patterns = [
        *opsec.SECRET_PATTERNS,
        opsec.RFC1918_PATTERN,
        opsec.PARTIAL_OCTET_PATTERN,
        *opsec.HOME_AND_CRED_PATH_PATTERNS,
        opsec.UUID_PATTERN,
        opsec.REAL_EMAIL_PATTERN,
        *opsec.SERIAL_AND_MAC_PATTERNS,
        *opsec.INTERNAL_ALIAS_AND_HOLD_PATTERNS,
    ]
    targets = [path for path in sorted(BUNDLE_DIR.rglob("*")) if path.is_file()]
    targets += sorted((REPO_ROOT / "src").rglob("*.py"))
    targets.append(pathlib.Path(__file__).resolve())
    assert len(targets) >= 9
    hits = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for pattern in patterns:
            hits.extend(
                f"{path.relative_to(REPO_ROOT).as_posix()}: {match.group(0)!r}"
                for match in pattern.finditer(text)
            )
    assert not hits, f"OPSEC pattern hits in Bundle 07 / analyzer: {hits[:10]}"


def test_opsec_patterns_can_fire_on_synthetic_leaks() -> None:
    """Positive control: prove the scanner can say YES before trusting its NO."""
    octets = ["192", "168", "7", "44"]
    samples = {
        "rfc1918": (opsec.RFC1918_PATTERN, ".".join(octets)),
        "home": (opsec.HOME_AND_CRED_PATH_PATTERNS[0], "/" + "home" + "/someone"),
        "email": (opsec.REAL_EMAIL_PATTERN, "person" + "@" + "corp-mail.io"),
        "alias": (opsec.INTERNAL_ALIAS_AND_HOLD_PATTERNS[0], "hub" + "-" + "core07"),
        "mac": (opsec.SERIAL_AND_MAC_PATTERNS[1], ":".join(["0a"] * 6)),
        "octet": (opsec.PARTIAL_OCTET_PATTERN, "host " + "." + "77 "),
    }
    for label, (pattern, sample) in samples.items():
        assert pattern.search(sample), label
