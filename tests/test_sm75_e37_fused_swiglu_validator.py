"""Tests for Bundle 09 (SILICON E37 Fused SwiGLU/QKV) receipt, script, and validator.

Pure standard library plus pytest. Runs cleanly with or without ``python3 -B -O``:
the validator and the REPRODUCIBILITY.md manifest snippet validate with explicit
exceptions, never with ``assert``.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
import math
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
val = importlib.import_module("silicon_research.sm75_e37_fused_swiglu_validator")

BUNDLE = "09_colab_t4_fused_swiglu_qkv_e37_32k"
BUNDLE_DIR = REPO_ROOT / BUNDLE
RECEIPT_NAME = "e37_fused_swiglu_qkv_vs_e36_32k_receipt.json"
RECEIPT_PATH = BUNDLE_DIR / "receipts" / RECEIPT_NAME
SCRIPT_NAME = "e37_fused_swiglu_qkv_vs_e36_32k.py"
SCRIPT_PATH = BUNDLE_DIR / "scripts" / SCRIPT_NAME
VALIDATOR_PATH = (
    REPO_ROOT / "src" / "silicon_research" / "sm75_e37_fused_swiglu_validator.py"
)

RECEIPT_BYTES = 507988
SCRIPT_BYTES = 143852


@pytest.fixture(scope="module")
def bundled_doc() -> dict:
    doc, file_sha, _ = val.load_receipt(RECEIPT_PATH)
    assert file_sha == val.EXPECTED_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def bundled_report() -> dict:
    return val.validate_bundled_e37(REPO_ROOT)


def _reseal(doc: dict) -> dict:
    """Return a copy of ``doc`` with a freshly computed valid canonical self-seal."""
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    body["receipt_sha256"] = val.canonical_sha256(body, "receipt_sha256")
    return body


def _write_json(path: pathlib.Path, doc: dict) -> pathlib.Path:
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def _extract_reproducibility_manifest_snippet() -> str:
    doc = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    match = re.search(r"python3 -B -O - <<'EOF'\n(.*?)\nEOF", doc, re.DOTALL)
    assert match is not None, "REPRODUCIBILITY.md manifest snippet not found"
    return match.group(1)


def _stage_fake_bundle(tmp_path: pathlib.Path) -> tuple[pathlib.Path, dict]:
    fake_bundle = tmp_path / BUNDLE
    (fake_bundle / "receipts").mkdir(parents=True)
    (fake_bundle / "scripts").mkdir(parents=True)
    (fake_bundle / "receipts" / RECEIPT_NAME).write_bytes(RECEIPT_PATH.read_bytes())
    (fake_bundle / "scripts" / SCRIPT_NAME).write_bytes(SCRIPT_PATH.read_bytes())
    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    analyzer_rel = pathlib.Path(manifest["companion_analyzer"]["repo_relative_path"])
    fake_analyzer = tmp_path / analyzer_rel
    fake_analyzer.parent.mkdir(parents=True)
    fake_analyzer.write_bytes((REPO_ROOT / analyzer_rel).read_bytes())
    return fake_bundle, manifest


# --------------------------------------------------------------------------- #
# Genuine bundled receipt, script, and validator positive controls
# --------------------------------------------------------------------------- #


def test_receipt_and_script_match_pinned_digests_and_self_seal() -> None:
    receipt_raw = RECEIPT_PATH.read_bytes()
    assert len(receipt_raw) == RECEIPT_BYTES
    assert hashlib.sha256(receipt_raw).hexdigest() == val.EXPECTED_RECEIPT_FILE_SHA256

    doc = val.parse_receipt(receipt_raw)
    assert doc["receipt_sha256"] == val.EXPECTED_RECEIPT_SHA256
    assert val.canonical_sha256(doc, "receipt_sha256") == val.EXPECTED_RECEIPT_SHA256

    script_raw = SCRIPT_PATH.read_bytes()
    assert len(script_raw) == SCRIPT_BYTES
    script_sha, cuda_sha, _ = val.load_script_digests(SCRIPT_PATH)
    assert script_sha == val.EXPECTED_SCRIPT_SHA256 == doc["script_sha256"]
    assert cuda_sha == val.EXPECTED_CUDA_SOURCE_SHA256 == doc["cuda_source_sha256"]


def test_genuine_bundled_validation_passes_with_90_of_90_wins(
    bundled_report: dict,
) -> None:
    assert bundled_report["verdict"] == "PASS"
    assert bundled_report["holds"] == []
    assert bundled_report["fleet_watt_credit_w"] == 0.0
    assert bundled_report["speculative_watt_credit_w"] == 0.0
    assert bundled_report["live_gpu_activation"] is False

    env = bundled_report["envelope"]
    assert env["simulation_only"] is False
    assert env["fleet_watt_credit_w"] == 0.0
    assert env["status"] == "COMPLETE"
    assert env["receipt_verdict"] == "E37_BEATS_E36_AND_FP16"
    assert env["derived_receipt_verdict"] == "E37_BEATS_E36_AND_FP16"

    dig = bundled_report["digests"]
    assert dig["receipt_file_sha256"] == val.EXPECTED_RECEIPT_FILE_SHA256
    assert dig["receipt_sha256"] == val.EXPECTED_RECEIPT_SHA256
    assert dig["script_sha256"] == val.EXPECTED_SCRIPT_SHA256
    assert dig["script_verified_on_disk"] is True
    assert dig["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert dig["cuda_source_verified_from_script"] is True

    kern = bundled_report["kernels"]
    assert len(val.EXPECTED_PTXAS_KERNELS) == 26
    assert kern["ptxas_kernels_checked"] == 26
    assert kern["ptxas_zero_spill_kernels"] == 26
    assert kern["ptxas_total_spill_bytes"] == 0
    assert kern["ptxas_total_stack_bytes"] == 0
    assert kern["runtime_kernels_checked"] == 18
    assert kern["runtime_zero_local_kernels"] == 18
    assert kern["e36_runtime_kernels_checked"] == 5
    assert kern["e36_runtime_zero_local_kernels"] == 5
    assert kern["e37_runtime_kernels_checked"] == 13
    assert kern["e37_runtime_zero_local_kernels"] == 13
    assert kern["all_kernels_local_bytes_zero"] is True

    perf = bundled_report["performance"]
    assert perf["total_blocks"] == 240
    assert perf["total_arm_trials"] == 120
    assert perf["total_timed_iterations"] == 101429
    assert perf["cells_total"] == 90
    assert perf["wins"] == 90
    assert perf["ties"] == 0
    assert perf["losses"] == 0
    assert perf["correctness_failures_count"] == 0
    assert perf["power_capped_blocks"] == 240
    assert perf["thermally_throttled_blocks"] == 0
    assert perf["measurement_temp_c_min"] == 60.0
    assert perf["measurement_temp_c_max"] == 78.0
    assert perf["max_wall_vs_event_gap_pct"] == 0.354571
    assert perf["min_bootstrap_lcb95"] == 1.253887
    assert perf["min_3seed_27_bootstrap_lcb95"] == 1.28612
    assert perf["min_student_t_ci95_lo"] == 1.245065
    assert perf["raw_counter_energy_wins"] == 30
    assert perf["raw_counter_energy_total"] == 30
    assert perf["raw_counter_energy_non_wins"] == []
    gap_cell = perf["max_unweighted_6block_vs_3seed_gap_cell"]
    assert gap_cell["regime"] == "mlp_proj"
    assert gap_cell["M"] == 1
    assert gap_cell["rival"] == "fp16_baseline"
    assert gap_cell["metric"] == "wall_ms"
    assert round(gap_cell["gap_pct"], 2) == 3.67

    ctrl = bundled_report["controls"]
    assert ctrl["positive_controls_pass"] is True
    assert ctrl["e37_w4_lop3_unpack_exact"] == 128
    assert ctrl["e37_w4_lop3_cases"] == 128
    assert ctrl["e37_w4_lop3_unpack_wrong_bias_exact"] == 0
    assert ctrl["e36_int8_unpack_exact"] == 1024
    assert ctrl["e36_int8_unpack_wrong_bias_exact"] == 0
    assert ctrl["pre_timing_arm_checks"] == 120
    assert ctrl["pre_timing_direct_checks"] == 30
    assert ctrl["pre_timing_component_checks"] == 75
    assert ctrl["negative_controls_total"] == 60
    assert ctrl["negative_controls_rejected"] == 60
    assert ctrl["max_e37_vs_e36_direct_max_abs_err"] == 0.000488281

    worst = perf["e37_worst_timed_errors"]
    assert worst["mlp_proj"]["min_cosine"] == 0.996542
    assert worst["mlp_proj"]["min_cosine_without_residual"] == 0.990271
    assert worst["layer_32k"]["min_cosine"] == 0.996434
    assert worst["layer_32k"]["min_cosine_without_residual"] == 0.989959

    assert "BURN_IN_DID_NOT_REACH_STEADY_TEMPERATURE" in bundled_report["flags"]
    assert "SW_POWER_CAP_OBSERVED_240_OF_240_BLOCKS" in bundled_report["flags"]


def test_headline_re_derived_ablation_tables_pinned(bundled_report: dict) -> None:
    rows = {
        (row["regime"], row["M"]): row
        for row in bundled_report["performance"]["table_rows"]
    }
    assert len(rows) == 10

    m1 = rows[("mlp_proj", 1)]
    assert m1["e37_wall_ms"] == 0.5464
    assert m1["e37_sm_clock_mhz"] == 563.48
    assert round(m1["e37_sm_clock_mhz"]) == 563
    assert m1["wall_vs_e36_x"] == 1.534
    assert m1["wall_vs_fp16_gqa_x"] == 8.741
    assert m1["wall_vs_fp16_base_x"] == 8.392
    assert m1["e37_eff_bw_gb_s"] == 206.6

    m2 = rows[("mlp_proj", 2)]
    assert m2["e37_wall_ms"] == 0.6676
    assert m2["wall_vs_e36_x"] == 2.202

    m16 = rows[("mlp_proj", 16)]
    assert m16["e37_wall_ms"] == 0.817
    assert m16["wall_vs_e36_x"] == 2.092
    assert m16["e37_tok_s_32L"] == 615.14
    assert m16["e37_mj_per_tok_32L"] == 107.78

    l1 = rows[("layer_32k", 1)]
    assert l1["e37_wall_ms"] == 0.9203
    assert l1["wall_vs_e36_x"] == 1.308
    assert l1["wall_vs_fp16_gqa_x"] == 4.296
    assert l1["wall_vs_fp16_base_x"] == 12.319

    l16 = rows[("layer_32k", 16)]
    assert l16["e37_wall_ms"] == 1.4576
    assert l16["wall_vs_e36_x"] == 1.643
    assert l16["wall_vs_fp16_gqa_x"] == 2.936
    assert l16["wall_vs_fp16_base_x"] == 7.976
    assert l16["mj_vs_e36_x"] == 1.658
    assert l16["e37_tok_s_32L"] == 344.66
    assert l16["e37_mj_per_tok_32L"] == 192.14

    plan = bundled_report["kernels"]["plan"]
    for m in val.M_SWEEP:
        entry = plan[str(m)]
        assert entry["shared_bytes"] == 16640
        assert entry["local_bytes"] == 0
        assert entry["spill_free"] is True
        assert entry["waves"] == 1.0


def test_validator_has_no_assert_statements_and_only_stdlib_imports() -> None:
    tree = ast.parse(VALIDATOR_PATH.read_text(encoding="utf-8"))
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names)


def test_validator_cli_passes_under_normal_and_optimized_python() -> None:
    for flags in ([], ["-O"]):
        for fmt in ("json", "markdown", "summary"):
            done = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    *flags,
                    str(VALIDATOR_PATH),
                    "--pinned",
                    "--format",
                    fmt,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            assert done.returncode == 0, f"flags={flags} fmt={fmt}: {done.stderr}"
            if fmt == "json":
                payload = json.loads(done.stdout)
                assert payload["verdict"] == "PASS"
                assert payload["performance"]["wins"] == 90
            elif fmt == "summary":
                assert "SILICON E37-FUSED-SWIGLU-QKV PASS" in done.stdout
                assert "90/90" in done.stdout
                assert "ptxas=26/26 zero" in done.stdout
                assert "runtime=18/18" in done.stdout
            else:
                assert "| `1` | `0.5464` | `563.48` |" in done.stdout
                assert "| `16` | `1.4576` | `607.50` |" in done.stdout


def test_bundled_benchmark_script_cpu_self_test_passes_offline() -> None:
    done = subprocess.run(
        [sys.executable, "-B", str(SCRIPT_PATH), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr
    data = json.loads(done.stdout)
    assert data["self_test"] == "PASS"
    assert data["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert data["w4_lop3_unpack"]["exact"] == 128
    assert data["w4_lop3_unpack"]["wrong_bias_exact"] == 0
    assert data["int8_unpack"]["exact"] == 1024
    assert data["int8_unpack"]["wrong_bias_exact"] == 0
    assert data["swizzle_bank_conflicts"]["pass"] is True
    assert data["swizzle_bank_conflicts"]["passes_with_conflict"] == 0
    assert data["fwht128_warp_shuffle"]["pass"] is True
    assert data["decide_fail_closed"]["pass"] is True


# --------------------------------------------------------------------------- #
# Adversarial digest, JSON admission, watt credit, and type-safety tests
# --------------------------------------------------------------------------- #


def test_tampered_self_seal_and_field_without_reseal_rejected(
    tmp_path: pathlib.Path, bundled_doc: dict
) -> None:
    bad_seal = copy.deepcopy(bundled_doc)
    bad_seal["receipt_sha256"] = "0" * 64
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_receipt(bad_seal)

    unsealed_edit = copy.deepcopy(bundled_doc)
    unsealed_edit["verdict"] = "E37_PARTIAL_WIN"
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_receipt(unsealed_edit)

    missing_seal = copy.deepcopy(bundled_doc)
    del missing_seal["receipt_sha256"]
    with pytest.raises(val.ValidationError, match="DIGEST_MISSING"):
        val.validate_receipt(missing_seal)

    bad_path = _write_json(tmp_path / "tampered.json", bad_seal)
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            str(VALIDATOR_PATH),
            "--receipt",
            str(bad_path),
            "--no-script",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 2
    assert done.stdout == ""
    assert "DIGEST_MISMATCH" in done.stderr


def test_script_and_cuda_source_digest_mismatches_rejected(
    bundled_doc: dict,
) -> None:
    with pytest.raises(val.ValidationError, match="SCRIPT_SHA256_MISMATCH"):
        val.validate_receipt(bundled_doc, script_sha256_actual="1" * 64)
    with pytest.raises(val.ValidationError, match="CUDA_SOURCE_SHA256_MISMATCH"):
        val.validate_receipt(bundled_doc, cuda_source_sha256_actual="2" * 64)
    with pytest.raises(val.ValidationError, match="RECEIPT_FILE_SHA256_MISMATCH"):
        val.validate_receipt(
            bundled_doc,
            receipt_file_sha256="3" * 64,
            expected_receipt_file_sha256=val.EXPECTED_RECEIPT_FILE_SHA256,
        )


def test_strict_json_admission_rejects_dup_keys_nonfinite_depth_surrogate_and_symlinks(
    tmp_path: pathlib.Path, bundled_doc: dict
) -> None:
    with pytest.raises(val.ValidationError, match="DUPLICATE_KEY"):
        val.parse_receipt(b'{"a": 1, "a": 2}')
    for token in (b"NaN", b"Infinity", b"-Infinity"):
        with pytest.raises(val.ValidationError, match="NON_FINITE"):
            val.parse_receipt(b'{"x": ' + token + b"}")
    with pytest.raises(val.ValidationError, match="NON_FINITE"):
        val.parse_receipt(b'{"x": 1e500}')
    with pytest.raises(val.ValidationError, match="TOO_DEEP"):
        val.parse_receipt(b"[" * 70 + b"]" * 70)
    with pytest.raises(val.ValidationError, match="INT_OUT_OF_RANGE"):
        val.parse_receipt(b'{"x": 99999999999999999999999999}')

    surr = copy.deepcopy(bundled_doc)
    surr["notes"] = ["bad\ud800surrogate"]
    with pytest.raises(val.ValidationError, match="LONE_SURROGATE"):
        val.validate_receipt(surr)

    nan_doc = copy.deepcopy(bundled_doc)
    nan_doc["fleet_watt_credit_w"] = math.nan
    with pytest.raises(val.ValidationError, match="NOT_CANONICAL|NON_FINITE"):
        val.validate_receipt(nan_doc)

    link = tmp_path / "link_receipt.json"
    link.symlink_to(RECEIPT_PATH)
    with pytest.raises(val.ValidationError, match="SYMLINK_REFUSED"):
        val.load_receipt(link)


def test_watt_credit_rejected(bundled_doc: dict) -> None:
    for bad_credit in (1.5, -0.25):
        bad_val = copy.deepcopy(bundled_doc)
        bad_val["fleet_watt_credit_w"] = bad_credit
        with pytest.raises(val.ValidationError, match="WATT_CREDIT_CLAIMED"):
            val.validate_receipt(_reseal(bad_val))

    extra_credit = copy.deepcopy(bundled_doc)
    extra_credit["extra_watt_credit_w"] = 0.0
    with pytest.raises(val.ValidationError, match="WATT_CREDIT_CLAIMED"):
        val.validate_receipt(_reseal(extra_credit))


@pytest.mark.parametrize(
    "mutation",
    [
        "model_m_bool",
        "model_m_float",
        "model_m_dup",
        "proto_seed_bool",
        "proto_seed_float",
        "trial_seed_bool",
        "trial_seed_float",
        "block_iters_bool",
        "block_iters_float",
        "ptxas_spill_bool",
        "runtime_local_float",
    ],
)
def test_exact_int_rejects_bools_floats_and_duplicates(
    bundled_doc: dict, mutation: str
) -> None:
    doc = copy.deepcopy(bundled_doc)
    if mutation == "model_m_bool":
        doc["model_config"]["M"] = [True, 2, 4, 8, 16]
    elif mutation == "model_m_float":
        doc["model_config"]["M"] = [1.0, 2, 4, 8, 16]
    elif mutation == "model_m_dup":
        doc["model_config"]["M"] = [1, 2, 4, 8, 8]
    elif mutation == "proto_seed_bool":
        doc["protocol"]["seeds"] = [True, 137, 2026]
    elif mutation == "proto_seed_float":
        doc["protocol"]["seeds"] = [42.0, 137, 2026]
    elif mutation == "trial_seed_bool":
        doc["trials"]["mlp_proj"]["1"][0]["seed"] = True
    elif mutation == "trial_seed_float":
        doc["trials"]["mlp_proj"]["1"][0]["seed"] = 42.0
    elif mutation == "block_iters_bool":
        doc["trials"]["mlp_proj"]["1"][0]["arms"]["e37_fused"]["blocks"][0]["iters"] = (
            True
        )
    elif mutation == "block_iters_float":
        doc["trials"]["mlp_proj"]["1"][0]["arms"]["e37_fused"]["blocks"][0]["iters"] = (
            float(
                doc["trials"]["mlp_proj"]["1"][0]["arms"]["e37_fused"]["blocks"][0][
                    "iters"
                ]
            )
        )
    elif mutation == "ptxas_spill_bool":
        first_sym = next(iter(doc["nvcc_build"]["ptxas"]))
        doc["nvcc_build"]["ptxas"][first_sym]["spill_store_bytes"] = False
    else:
        doc["kernel_facts"]["e37_linear_swiglu_kernels"]["e37_mma_swiglu_s1"][
            "local_bytes"
        ] = 0.0

    with pytest.raises(val.ValidationError, match="SCHEMA|OUT_OF_RANGE"):
        val.validate_receipt(_reseal(doc))


# --------------------------------------------------------------------------- #
# Zero-default-0 spill verification & per-block energy_method cross-checks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_ptxas_stack_bytes",
        "missing_ptxas_spill_store_bytes",
        "missing_ptxas_spill_load_bytes",
        "drop_one_ptxas_kernel",
        "rename_one_ptxas_kernel",
        "missing_runtime_e37_local_bytes",
        "missing_runtime_e36_local_bytes",
        "drop_one_runtime_e37_kernel",
    ],
)
def test_zero_default_zero_spill_fields_enforced_strictly(
    bundled_doc: dict, mutation: str
) -> None:
    doc = copy.deepcopy(bundled_doc)
    first_sym = next(iter(doc["nvcc_build"]["ptxas"]))
    if mutation == "missing_ptxas_stack_bytes":
        del doc["nvcc_build"]["ptxas"][first_sym]["stack_bytes"]
    elif mutation == "missing_ptxas_spill_store_bytes":
        del doc["nvcc_build"]["ptxas"][first_sym]["spill_store_bytes"]
    elif mutation == "missing_ptxas_spill_load_bytes":
        del doc["nvcc_build"]["ptxas"][first_sym]["spill_load_bytes"]
    elif mutation == "drop_one_ptxas_kernel":
        del doc["nvcc_build"]["ptxas"][first_sym]
    elif mutation == "rename_one_ptxas_kernel":
        e37_sym = next(s for s in doc["nvcc_build"]["ptxas"] if "_ZN3e37" in s)
        doc["nvcc_build"]["ptxas"]["_ZN3e37_renamed_fake_kernelEv"] = doc["nvcc_build"][
            "ptxas"
        ].pop(e37_sym)
    elif mutation == "missing_runtime_e37_local_bytes":
        del doc["kernel_facts"]["e37_linear_swiglu_kernels"]["e37_mma_swiglu_s1"][
            "local_bytes"
        ]
    elif mutation == "missing_runtime_e36_local_bytes":
        del doc["kernel_facts"]["e36_attention_kernels"]["e36<4,1> 2/SM"]["local_bytes"]
    else:
        del doc["kernel_facts"]["e37_linear_swiglu_kernels"]["e37_fwht128_q_kv"]

    with pytest.raises(val.ValidationError, match="SCHEMA"):
        val.validate_receipt(_reseal(doc))


def test_nonzero_ptxas_or_runtime_spills_detected_and_held(bundled_doc: dict) -> None:
    # 1. Non-zero PTXAS stack_bytes triggers HOLD even if store/load remain 0
    stack_doc = copy.deepcopy(bundled_doc)
    sym = next(iter(stack_doc["nvcc_build"]["ptxas"]))
    stack_doc["nvcc_build"]["ptxas"][sym]["stack_bytes"] = 16
    rep_stack = val.validate_receipt(_reseal(stack_doc))
    assert rep_stack["verdict"] == "HOLD"
    assert "E37_KERNEL_SPILL_DETECTED" in rep_stack["holds"]

    # 2. Non-zero PTXAS spill_store_bytes without updating total_spill_bytes -> DERIVED_MISMATCH
    bad_spill_sum = copy.deepcopy(bundled_doc)
    bad_spill_sum["nvcc_build"]["ptxas"][sym]["spill_store_bytes"] = 8
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(bad_spill_sum))

    # 3. Non-zero runtime local_bytes without updating all_kernels_local_bytes_zero -> DERIVED_MISMATCH
    bad_rt = copy.deepcopy(bundled_doc)
    bad_rt["kernel_facts"]["e37_linear_swiglu_kernels"]["e37_mma_swiglu_s1"][
        "local_bytes"
    ] = 8
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(bad_rt))

    # 4. Consistent non-zero runtime local_bytes -> HOLD
    rt_hold = copy.deepcopy(bad_rt)
    rt_hold["kernel_facts"]["all_kernels_local_bytes_zero"] = False
    rep_rt = val.validate_receipt(_reseal(rt_hold))
    assert rep_rt["verdict"] == "HOLD"
    assert "E37_KERNEL_SPILL_DETECTED" in rep_rt["holds"]


def test_nonzero_spill_hold_summary_and_markdown_report_actual_zero_counts(
    tmp_path: pathlib.Path, bundled_doc: dict
) -> None:
    # 1. Inject 8-byte stack on one PTXAS kernel -> HOLD and 25/26 (never 26/26 zero)
    stack_doc = copy.deepcopy(bundled_doc)
    sym = next(iter(stack_doc["nvcc_build"]["ptxas"]))
    stack_doc["nvcc_build"]["ptxas"][sym]["stack_bytes"] = 8
    sealed_stack = _reseal(stack_doc)
    rep_stack = val.validate_receipt(sealed_stack)
    assert rep_stack["verdict"] == "HOLD"
    assert "E37_KERNEL_SPILL_DETECTED" in rep_stack["holds"]
    assert rep_stack["kernels"]["ptxas_zero_spill_kernels"] == 25
    assert rep_stack["kernels"]["ptxas_kernels_checked"] == 26
    assert rep_stack["kernels"]["ptxas_total_stack_bytes"] == 8
    assert rep_stack["kernels"]["runtime_zero_local_kernels"] == 18

    summary_stack = val.render_summary(rep_stack)
    spills_line = next(
        line for line in summary_stack.splitlines() if line.startswith("Spills: ")
    )
    assert "ptxas=25/26 zero (spill=0B, stack=8B)" in spills_line
    assert "runtime=18/18 local_bytes==0 (True)" in spills_line
    assert "26/26 zero" not in summary_stack

    md_stack = val.render_markdown(rep_stack)
    assert "`25/26` PTXAS + `18/18` Runtime Kernels Zero Spill" in md_stack
    assert "`26/26` PTXAS" not in md_stack

    # Verify the same via CLI --format summary under python3 -B -O
    stack_path = _write_json(tmp_path / "stack_8b.json", sealed_stack)
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            str(VALIDATOR_PATH),
            "--receipt",
            str(stack_path),
            "--no-script",
            "--format",
            "summary",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 1
    assert "SILICON E37-FUSED-SWIGLU-QKV HOLD" in done.stdout
    assert "ptxas=25/26 zero (spill=0B, stack=8B)" in done.stdout
    assert "26/26 zero" not in done.stdout

    # 2. Inject 8-byte local_bytes on one E37 runtime kernel -> HOLD and 17/18 (12/13 E37)
    rt_doc = copy.deepcopy(bundled_doc)
    rt_doc["kernel_facts"]["e37_linear_swiglu_kernels"]["e37_mma_swiglu_s1"][
        "local_bytes"
    ] = 8
    rt_doc["kernel_facts"]["all_kernels_local_bytes_zero"] = False
    rep_rt = val.validate_receipt(_reseal(rt_doc))
    assert rep_rt["verdict"] == "HOLD"
    assert "E37_KERNEL_SPILL_DETECTED" in rep_rt["holds"]
    assert rep_rt["kernels"]["ptxas_zero_spill_kernels"] == 26
    assert rep_rt["kernels"]["runtime_zero_local_kernels"] == 17
    assert rep_rt["kernels"]["runtime_kernels_checked"] == 18
    assert rep_rt["kernels"]["e37_runtime_zero_local_kernels"] == 12
    assert rep_rt["kernels"]["e37_runtime_kernels_checked"] == 13

    summary_rt = val.render_summary(rep_rt)
    spills_line_rt = next(
        line for line in summary_rt.splitlines() if line.startswith("Spills: ")
    )
    assert "ptxas=26/26 zero (spill=0B, stack=0B)" in spills_line_rt
    assert "runtime=17/18 local_bytes==0 (False)" in spills_line_rt
    assert "runtime=18/18" not in summary_rt

    md_rt = val.render_markdown(rep_rt)
    assert "`26/26` PTXAS + `17/18` Runtime Kernels Zero Spill" in md_rt
    assert "`12/13` Zero `local_bytes`" in md_rt
    assert "`18/18` Runtime Kernels" not in md_rt
    assert "`13/13` Zero `local_bytes`" not in md_rt


def test_per_block_energy_method_crosscheck_against_is_fallback(
    bundled_doc: dict,
) -> None:
    # 1. Block claims power_trapezoid while energy.is_fallback is False -> DERIVED_MISMATCH
    bad_em = copy.deepcopy(bundled_doc)
    arm_t = bad_em["trials"]["mlp_proj"]["1"][0]["arms"]["e37_fused"]
    arm_t["blocks"][0]["energy_method"] = "power_trapezoid"
    arm_t["energy_methods"] = sorted(b["energy_method"] for b in arm_t["blocks"])
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(bad_em))

    # 2. Block has null raw_counter_mj_per_iteration while energy.is_fallback is False -> DERIVED_MISMATCH
    bad_null = copy.deepcopy(bundled_doc)
    arm_n = bad_null["trials"]["mlp_proj"]["1"][0]["arms"]["e37_fused"]
    arm_n["blocks"][0]["raw_counter_mj_per_iteration"] = None
    arm_n["mj_per_tok_32L_raw_counter_delta"] = None
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(bad_null))

    # 3. energy.is_fallback=True contradicting counter_edge_aligned blocks -> DERIVED_MISMATCH
    bad_fb = copy.deepcopy(bundled_doc)
    bad_fb["energy"]["is_fallback"] = True
    bad_fb["energy"]["source"] = "nvml_power_sampling_FALLBACK"
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(bad_fb))

    # 4. Consistent energy.is_fallback=True across all 240 blocks -> HOLD (ENERGY_FALLBACK_USED)
    cons_fb = copy.deepcopy(bundled_doc)
    cons_fb["energy"]["is_fallback"] = True
    cons_fb["energy"]["source"] = "nvml_power_sampling_FALLBACK"
    for rg in val.REGIMES:
        for m in val.M_SWEEP:
            for trial in cons_fb["trials"][rg][str(m)]:
                for arm in val.ARMS:
                    aobj = trial["arms"][arm]
                    aobj["mj_per_tok_32L_raw_counter_delta"] = None
                    aobj["energy_methods"] = ["power_trapezoid"]
                    for blk in aobj["blocks"]:
                        blk["energy_method"] = "power_trapezoid"
                        blk["raw_counter_mj_per_iteration"] = None
    rep_fb = val.validate_receipt(_reseal(cons_fb))
    assert rep_fb["verdict"] == "HOLD"
    assert "ENERGY_FALLBACK_USED" in rep_fb["holds"]


# --------------------------------------------------------------------------- #
# Coverage: missing/duplicate/extra M rows, seeds, blocks, controls
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("drop_m16_trials_mlp", "SCHEMA"),
        ("drop_m16_trials_layer", "SCHEMA"),
        ("extra_m32_trials_mlp", "SCHEMA"),
        ("drop_m16_summary_mlp", "SCHEMA"),
        ("drop_m16_precheck", "SCHEMA"),
        ("drop_component_check", "SCHEMA"),
        ("drop_m16_plan", "SCHEMA"),
        ("missing_seed_in_trials", "MISSING_SEED"),
        ("duplicate_seed_in_trials", "DUPLICATE_SEED"),
        ("reordered_seeds_in_trials", "SEED_MISMATCH"),
        ("arm_seed_mismatch", "SEED_MISMATCH"),
        ("drop_one_block", "SCHEMA"),
        ("drop_negative_control", "SCHEMA"),
        ("dup_negative_control", "SCHEMA"),
        ("tamper_block_order", "BLOCK_ORDER_MISMATCH"),
    ],
)
def test_coverage_rejects_omissions_duplications_and_reordering(
    bundled_doc: dict, mutation: str, code: str
) -> None:
    doc = copy.deepcopy(bundled_doc)
    if mutation == "drop_m16_trials_mlp":
        del doc["trials"]["mlp_proj"]["16"]
    elif mutation == "drop_m16_trials_layer":
        del doc["trials"]["layer_32k"]["16"]
    elif mutation == "extra_m32_trials_mlp":
        doc["trials"]["mlp_proj"]["32"] = copy.deepcopy(doc["trials"]["mlp_proj"]["16"])
    elif mutation == "drop_m16_summary_mlp":
        del doc["summary"]["mlp_proj"]["16"]
    elif mutation == "drop_m16_precheck":
        del doc["pre_timing_checks"]["42"]["16"]
    elif mutation == "drop_component_check":
        del doc["pre_timing_checks"]["42"]["1"]["component_w4_equivalence"][
            "fused_swiglu_vs_w4_dequant"
        ]
    elif mutation == "drop_m16_plan":
        del doc["kernel_facts"]["plan"]["16"]
    elif mutation == "missing_seed_in_trials":
        doc["trials"]["layer_32k"]["16"] = doc["trials"]["layer_32k"]["16"][:2]
    elif mutation == "duplicate_seed_in_trials":
        t = doc["trials"]["layer_32k"]["16"]
        doc["trials"]["layer_32k"]["16"] = [t[0], copy.deepcopy(t[0]), t[2]]
    elif mutation == "reordered_seeds_in_trials":
        t = doc["trials"]["layer_32k"]["16"]
        doc["trials"]["layer_32k"]["16"] = [t[1], t[0], t[2]]
    elif mutation == "arm_seed_mismatch":
        doc["trials"]["layer_32k"]["16"][0]["arms"]["e37_fused"]["seed"] = 137
    elif mutation == "drop_one_block":
        doc["trials"]["layer_32k"]["16"][0]["arms"]["e37_fused"]["blocks"] = doc[
            "trials"
        ]["layer_32k"]["16"][0]["arms"]["e37_fused"]["blocks"][:1]
    elif mutation == "drop_negative_control":
        doc["negative_controls"] = doc["negative_controls"][:-1]
    elif mutation == "dup_negative_control":
        doc["negative_controls"][-1] = copy.deepcopy(doc["negative_controls"][0])
    else:
        seq = doc["block_order"]["42"]
        seq[0], seq[1] = seq[1], seq[0]

    with pytest.raises(val.ValidationError, match=code):
        val.validate_receipt(_reseal(doc))


# --------------------------------------------------------------------------- #
# Full Python AST CUDA_SRC static + dynamic rebinding protection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "extra_stmt",
    [
        'CUDA_SRC = "evil_second_binding"\n',
        'CUDA_SRC: str = "evil_ann_binding"\n',
        'CUDA_SRC += "evil_aug"\n',
        'if True:\n    CUDA_SRC = "evil_branch"\n',
        'x = (CUDA_SRC := "evil_walrus")\n',
        "del CUDA_SRC\n",
        "def CUDA_SRC():\n    return ''\n",
        "async def CUDA_SRC():\n    return ''\n",
        "class CUDA_SRC:\n    pass\n",
        "try:\n    pass\nexcept Exception as CUDA_SRC:\n    pass\n",
        "import os as CUDA_SRC\n",
        "from os import *\n",
        "def _f():\n    global CUDA_SRC\n    return CUDA_SRC\n",
        "def _outer():\n    def _f():\n        nonlocal CUDA_SRC\n        return CUDA_SRC\n",
        'def _f(CUDA_SRC="evil_param"):\n    return CUDA_SRC\n',
        "fn = lambda CUDA_SRC: CUDA_SRC\n",
        "match 1:\n    case CUDA_SRC:\n        pass\n",
        "match [1]:\n    case [*CUDA_SRC]:\n        pass\n",
        'match {"a": 1}:\n    case {**CUDA_SRC}:\n        pass\n',
        "globals().popitem()\n",
        'globals().__ior__({"CUDA_SRC": "evil"})\n',
        'g = globals()\ng |= {"CUDA_SRC": "evil"}\n',
        'globals()["CUDA_SRC"] = "evil"\n',
        'globals().update({"CUDA_SRC": "evil"})\n',
        'globals().setdefault("CUDA_SRC", "evil")\n',
        'globals().get("__builtins__")\n',
        "g = globals\n",
        'locals()["CUDA_SRC"] = "evil"\n',
        'vars()["CUDA_SRC"] = "evil"\n',
        'setattr(object, "CUDA_SRC", "evil")\n',
        'exec("CUDA_SRC = 1")\n',
        'eval("1")\n',
        "import sys\nsys.modules[__name__]\n",
        "import sys\nsys._getframe()\n",
        "import builtins\n",
        "import inspect\n",
        "import __main__\n__main__.CUDA_SRC = 'evil'\n",
        "m.CUDA_SRC = 'evil'\n",
        "del m.CUDA_SRC\n",
        "from __main__ import __dict__\n",
        "import operator\noperator.attrgetter('__globals__')(lambda: 0)['CUDA_SRC'] = 'evil'\n",
        "from operator import attrgetter\n",
        "from sys import _getframe as gf\ngetattr(gf(), 'f_' + 'globals')['CUDA_SRC'] = 'evil'\n",
        "from sys import _current_frames as cf\n",
        "from sys import modules as mods\n",
        "import sys as s\ngetattr(s, 'mod' + 'ules')[__name__]\n",
        "import sys\ns = sys\n",
        "def _f():\n    pass\ngetattr(_f, '__glo' + 'bals__')['CUDA_SRC'] = 'evil'\n",
        "def _f():\n    pass\nk = '__globals__'\ngetattr(_f, k)\n",
        "g = getattr\ng(object, '__dict__')\n",
        "object.__setattr__(object, 'CUDA_SRC', 'evil')\n",
        "object.__delattr__(object, 'CUDA_SRC')\n",
        "__setattr__(object, 'CUDA_SRC', 'evil')\n",
        "__delattr__(object, 'CUDA_SRC')\n",
        'import sys\ngetattr(sys, "modules")\n',
    ],
)
def test_load_script_digests_rejects_static_and_dynamic_cuda_src_rebinding(
    tmp_path: pathlib.Path, extra_stmt: str
) -> None:
    base = 'CUDA_SRC = "original kernel"\n'
    script = tmp_path / "probe.py"
    script.write_text(base + extra_stmt, encoding="utf-8")
    with pytest.raises(val.ValidationError, match="CUDA_SRC_REBOUND"):
        val.load_script_digests(script)


@pytest.mark.parametrize(
    "rebind_stmt",
    [
        "match [1]:\n    case [*CUDA_SRC]:\n        pass\n",
        'match {"a": 1}:\n    case {**CUDA_SRC}:\n        pass\n',
        "globals().popitem()\n",
        'globals().__ior__({"CUDA_SRC": "evil"})\n',
        "from os import *\n",
        'import __main__\n__main__.CUDA_SRC = "evil"\n',
        'from sys import _getframe as gf\ngetattr(gf(), "f_" + "globals")["CUDA_SRC"] = "evil"\n',
        "import operator\n",
    ],
)
def test_cuda_src_rebind_rejected_in_normal_and_opt_cli(
    tmp_path: pathlib.Path, rebind_stmt: str
) -> None:
    script = tmp_path / "rebind_cli.py"
    script.write_text('CUDA_SRC = "original kernel"\n' + rebind_stmt, encoding="utf-8")
    for flags in ([], ["-O"]):
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                *flags,
                str(VALIDATOR_PATH),
                "--receipt",
                str(RECEIPT_PATH),
                "--script",
                str(script),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert done.returncode == 2, f"flags={flags} stderr={done.stderr}"
        assert done.stdout == ""
        assert "CUDA_SRC_REBOUND" in done.stderr


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="PEP 695 type syntax requires Python 3.12+"
)
@pytest.mark.parametrize(
    "extra_stmt",
    [
        "type CUDA_SRC = str\n",
        "def _g[CUDA_SRC]():\n    pass\n",
        "def _h[**CUDA_SRC]():\n    pass\n",
        "def _k[*CUDA_SRC]():\n    pass\n",
    ],
)
def test_load_script_digests_rejects_pep695_type_bindings_for_cuda_src(
    tmp_path: pathlib.Path, extra_stmt: str
) -> None:
    script = tmp_path / "pep695_rebind.py"
    script.write_text('CUDA_SRC = "original kernel"\n' + extra_stmt, encoding="utf-8")
    with pytest.raises(val.ValidationError, match="CUDA_SRC_REBOUND"):
        val.load_script_digests(script)


def test_load_script_digests_accepts_single_annotated_cuda_src_and_safe_reads(
    tmp_path: pathlib.Path,
) -> None:
    body = "extern void k();"
    script = tmp_path / "ann_ok.py"
    script.write_text(
        f'CUDA_SRC: str = "{body}"\n'
        'def _f(self):\n    _ = globals().get("__file__")\n    return list(vars(self).values())\n',
        encoding="utf-8",
    )
    _, cuda_sha, _ = val.load_script_digests(script)
    assert cuda_sha == hashlib.sha256(body.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Fabricated summaries, flipped wins, HOLD paths, non-finite neg controls
# --------------------------------------------------------------------------- #


def test_fabricated_summary_and_tampered_verdict_fail_closed(
    bundled_doc: dict,
) -> None:
    bad_gm = copy.deepcopy(bundled_doc)
    bad_gm["summary"]["layer_32k"]["16"]["e37_vs"]["e36_int8"]["wall_ms"]["geomean"] = (
        9.999
    )
    with pytest.raises(val.ValidationError, match="FABRICATED_SUMMARY"):
        val.validate_receipt(_reseal(bad_gm))

    bad_lcb = copy.deepcopy(bundled_doc)
    bad_lcb["summary"]["layer_32k"]["16"]["e37_vs"]["e36_int8"]["wall_ms"][
        "bootstrap_lcb95"
    ] = 9.999
    with pytest.raises(val.ValidationError, match="FABRICATED_SUMMARY"):
        val.validate_receipt(_reseal(bad_lcb))

    bad_call = copy.deepcopy(bundled_doc)
    bad_call["summary"]["layer_32k"]["16"]["e37_vs"]["e36_int8"]["wall_ms"]["call"] = (
        "TIE"
    )
    with pytest.raises(val.ValidationError, match="FABRICATED_SUMMARY"):
        val.validate_receipt(_reseal(bad_call))

    bad_verdict = copy.deepcopy(bundled_doc)
    bad_verdict["verdict"] = "E37_PARTIAL_WIN"
    with pytest.raises(val.ValidationError, match="VERDICT_MISMATCH"):
        val.validate_receipt(_reseal(bad_verdict))

    bad_gate = copy.deepcopy(bundled_doc)
    bad_gate["gates"]["component_w4_equivalence"]["cosine"] = 0.9
    with pytest.raises(val.ValidationError, match="GATE_TAMPERED"):
        val.validate_receipt(_reseal(bad_gate))


def test_flipped_win_consistent_partial_win_holds(bundled_doc: dict) -> None:
    """Flip M=16 layer_32k e36_int8 wall_ms to beat e37_fused consistently -> HOLD."""
    doc = copy.deepcopy(bundled_doc)
    regime = "layer_32k"
    m = 16
    new_wall = 1.45

    trials = doc["trials"][regime][str(m)]
    for trial in trials:
        arm_obj = trial["arms"]["e36_int8"]
        for blk in arm_obj["blocks"]:
            blk["wall_ms"] = new_wall
            blk["wall_vs_event_gap_pct"] = (
                100.0 * abs(new_wall - blk["event_ms"]) / blk["event_ms"]
            )
            blk["mj_per_iteration"] = blk["avg_power_w"] * new_wall
            # Keep event_ms close to new_wall so wall_vs_event_gap stays <= 2%
            blk["event_ms"] = new_wall
            blk["wall_vs_event_gap_pct"] = 0.0
        blocks = arm_obj["blocks"]
        iters = sum(b["iters"] for b in blocks)
        wall = sum(b["wall_ms"] * b["iters"] for b in blocks) / iters
        event = sum(b["event_ms"] * b["iters"] for b in blocks) / iters
        mj = sum(b["mj_per_iteration"] * b["iters"] for b in blocks) / iters
        clk = sum(b["sm_clock_mhz"] * b["wall_ms"] * b["iters"] for b in blocks) / (
            wall * iters
        )
        arm_obj["wall_ms"] = wall
        arm_obj["event_ms"] = event
        arm_obj["mj_per_tok_32L"] = mj * 32 / m
        arm_obj[val.SECONDARY_METRIC] = wall * clk / val.REF_CLOCK_MHZ
        arm_obj["avg_power_w"] = mj / wall
        arm_obj["sm_clock_mhz"] = clk
        arm_obj["tok_s_32L"] = m / (32 * wall / 1000.0)
        arm_obj["effective_memory_gb_s"] = (
            val.logical_bytes(regime, "e36_int8") / 1e9 / (wall / 1000.0)
        )
        arm_obj["wall_vs_event_gap_pct"] = 0.0
        arm_obj["wall_vs_event_within_2pct"] = True
        arm_obj["per_iteration_event_ms"] = {
            "mean": event,
            "median": event,
            "std": 0.0,
            "cv_pct": 0.0,
            "min": event,
            "max": event,
        }

    def _stats(vals: list[float]) -> dict[str, float]:
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        svals = sorted(vals)
        return {
            "mean": mean,
            "median": svals[len(svals) // 2],
            "std": sd,
            "cv_pct": 100.0 * sd / mean,
            "min": min(vals),
            "max": max(vals),
        }

    sa = doc["summary"][regime][str(m)]["arms"]["e36_int8"]
    e36_trials = [t["arms"]["e36_int8"] for t in trials]
    for field in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
        sa[field] = _stats([t[field] for t in e36_trials])
    sa["max_wall_vs_event_gap_pct"] = 0.0
    sa["wall_vs_event_within_2pct"] = True
    sa["tok_s_32L"] = sum(t["tok_s_32L"] for t in e36_trials) / len(e36_trials)
    sa["avg_power_w"] = sum(t["avg_power_w"] for t in e36_trials) / len(e36_trials)
    eff = sum(t["effective_memory_gb_s"] for t in e36_trials) / len(e36_trials)
    sa["effective_memory_gb_s"] = eff
    sa["pct_of_t4_peak_bandwidth"] = 100.0 * eff / val.T4_PEAK_GB_S
    sa["sm_clock_mhz_per_seed"] = [t["sm_clock_mhz"] for t in e36_trials]

    sr = doc["summary"][regime][str(m)]["e37_vs"]["e36_int8"]
    for metric in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
        ratios = [
            t["arms"]["e36_int8"][metric] / t["arms"]["e37_fused"][metric]
            for t in trials
        ]
        logs = [math.log(r) for r in ratios]
        mean_log = sum(logs) / len(logs)
        sd_log = (sum((x - mean_log) ** 2 for x in logs) / (len(logs) - 1)) ** 0.5
        half = val.T95_DF2 * sd_log / math.sqrt(len(logs))
        is_primary = metric != val.SECONDARY_METRIC
        blk_key = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
        blk_ratios = (
            [
                a[blk_key] / b[blk_key]
                for t in trials
                for a, b in zip(
                    t["arms"]["e36_int8"]["blocks"],
                    t["arms"]["e37_fused"]["blocks"],
                    strict=True,
                )
            ]
            if is_primary
            else None
        )
        lcb95, bci95 = val._bootstrap_geomean_ci(
            blk_ratios if blk_ratios is not None else ratios,
            f"{regime}-M{m}-e36_int8-{metric}",
        )
        entry = {
            "per_seed": ratios,
            "per_block": blk_ratios,
            "geomean": math.exp(mean_log),
            "min": min(ratios),
            "max": max(ratios),
            "student_t_ci95": [math.exp(mean_log - half), math.exp(mean_log + half)],
            "bootstrap_lcb95": lcb95,
            "bootstrap_ci95": bci95,
        }
        if is_primary:
            margin = val.MIN_NOISE_MARGIN
            for t in trials:
                for arm_name in ("e36_int8", "e37_fused"):
                    ba = t["arms"][arm_name]["blocks"][0][blk_key]
                    bb = t["arms"][arm_name]["blocks"][1][blk_key]
                    margin = max(margin, ba / bb - 1.0, bb / ba - 1.0)
            entry["noise_margin"] = margin
            entry["call"] = val._classify_pair(
                lcb95, bci95[1], entry["geomean"], entry["min"], entry["max"], margin
            )
        sr[metric] = entry

    doc["verdict"] = "E37_PARTIAL_WIN"
    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "PERFORMANCE_NOT_90_OF_90_WINS" in rep["holds"]
    assert "RECEIPT_VERDICT_NOT_E37_BEATS_E36_AND_FP16" in rep["holds"]
    assert rep["envelope"]["derived_receipt_verdict"] == "E37_PARTIAL_WIN"
    assert rep["performance"]["wins"] < 90


def test_hold_simulation_only_and_cli_exit_1_under_opt(
    tmp_path: pathlib.Path, bundled_doc: dict
) -> None:
    sim = copy.deepcopy(bundled_doc)
    sim["simulation_only"] = True
    rep_sim = val.validate_receipt(_reseal(sim))
    assert rep_sim["verdict"] == "HOLD"
    assert "E37_SIMULATED_RECEIPT_IS_NOT_EVIDENCE" in rep_sim["holds"]

    sim_path = _write_json(tmp_path / "sim.json", _reseal(sim))
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            str(VALIDATOR_PATH),
            "--receipt",
            str(sim_path),
            "--no-script",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 1
    assert json.loads(done.stdout)["verdict"] == "HOLD"


def test_negative_control_non_finite_must_be_rejected_and_atomic_write_report(
    tmp_path: pathlib.Path, bundled_doc: dict, bundled_report: dict
) -> None:
    doc = copy.deepcopy(bundled_doc)
    nc = doc["negative_controls"][0]
    nc["metrics"]["finite"] = False
    nc["metrics"]["cosine"] = 0.99999
    nc["metrics"]["max_abs_err"] = 0.0005
    nc["metrics"]["rel_l2_err"] = 0.0005
    if "cosine_without_residual" in nc["metrics"]:
        nc["metrics"]["cosine_without_residual"] = 0.99999

    nc["rejected"] = False
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(doc))

    nc["rejected"] = True
    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "PASS"
    assert rep["controls"]["negative_controls_rejected"] == 60

    # Multiple per-seed failures vs 1 summary-level stored failure -> HOLD (bool check, not len)
    fail_doc = copy.deepcopy(bundled_doc)
    for trial in fail_doc["trials"]["mlp_proj"]["1"]:
        trial["arms"]["e37_fused"]["correctness"]["cosine"] = 0.5
    fail_doc["summary"]["mlp_proj"]["1"]["arms"]["e37_fused"]["worst"]["cosine"] = 0.5
    # Empty stored correctness_failures contradicts derived failures -> DERIVED_MISMATCH
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(fail_doc))
    # Single summary-level stored correctness_failures + fail-closed verdict -> HOLD
    fail_doc["correctness_failures"] = ["mlp_proj M=1 e37_fused: cosine=0.5"]
    fail_doc["verdict"] = "E37_REJECTED_FAIL_CLOSED"
    rep_fail = val.validate_receipt(_reseal(fail_doc))
    assert rep_fail["verdict"] == "HOLD"
    assert "CORRECTNESS_GATES_FAILED" in rep_fail["holds"]

    out_path = tmp_path / "report.json"
    ident = val.write_report(out_path, bundled_report, inputs=[RECEIPT_PATH])
    assert (
        json.loads(out_path.read_text("utf-8"))["report_sha256"]
        == bundled_report["report_sha256"]
    )
    with pytest.raises(val.ValidationError, match="OUTPUT_CLOBBERS_INPUT"):
        val.write_report(out_path, bundled_report, input_ids=[ident])
    assert val.retract_report(out_path, ident) is True
    assert not out_path.exists()


# --------------------------------------------------------------------------- #
# REPRODUCIBILITY.md, README.md, manifest snippet (-O adversarial), OPSEC
# --------------------------------------------------------------------------- #


def test_reproducibility_and_bundle_readme_contain_exact_tables_and_4_disclosures(
    bundled_report: dict,
) -> None:
    repro = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    lines = [line for line in val.render_markdown(bundled_report).splitlines() if line]
    missing = [line for line in lines if line not in repro]
    assert not missing, f"REPRODUCIBILITY.md missing generated rows: {missing[:3]}"

    # All 4 Astra scientific qualifications disclosed transparently
    for phrase in (
        "E37_BEATS_E36_AND_FP16",
        "90/90",
        "3.67%",
        "8.392×",
        "8.700×",
        "1.286119×",
        "1.245065×",
        "30/30",
        "%.6g",
        "0.000488281",
        "43°C",
        "60°C",
        "78°C",
        "reached_steady_temperature: false",
        "0/240",
        "fleet_watt_credit_w",
        "build_so()",
        "26/26",
        "18/18",
    ):
        assert phrase in repro, phrase

    bundle_readme = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8")
    for needle in (
        "Ablation A",
        "Ablation B",
        "563.48 MHz",
        "563 MHz",
        "0.5464",
        "0.9203",
        "1.4576",
        "344.66",
        "192.14",
        "12.319×",
        "90/90",
    ):
        assert needle in bundle_readme, needle


def test_all_ge_lower_bounds_are_mathematically_le_unrounded_minima(
    bundled_doc: dict, bundled_report: dict
) -> None:
    """Every ``>=`` sensitivity lower bound in docs/manifest/CAVEATS must be <= exact minimum."""
    exact_min_27 = math.inf
    exact_min_t_lo = math.inf
    for regime in val.REGIMES:
        for m in val.M_SWEEP:
            trials = bundled_doc["trials"][regime][str(m)]
            by_arm_metric: dict[tuple[str, str], list[float]] = {}
            for arm in val.ARMS:
                for metric in val.PRIMARY_METRICS:
                    vals: list[float] = []
                    blk_key = (
                        "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
                    )
                    for trial in trials:
                        blocks = trial["arms"][arm]["blocks"]
                        total_iters = sum(b["iters"] for b in blocks)
                        weighted = (
                            sum(b["iters"] * float(b[blk_key]) for b in blocks)
                            / total_iters
                        )
                        if metric == "mj_per_tok_32L":
                            weighted = weighted * val.N_LAYERS / m
                        vals.append(weighted)
                    by_arm_metric[(arm, metric)] = vals
            for rival in val.RIVALS:
                for metric in val.PRIMARY_METRICS:
                    ratios = [
                        r_val / e_val
                        for r_val, e_val in zip(
                            by_arm_metric[(rival, metric)],
                            by_arm_metric[("e37_fused", metric)],
                            strict=True,
                        )
                    ]
                    logs = [math.log(r) for r in ratios]
                    mean_log = sum(logs) / len(logs)
                    sd_log = (
                        sum((x - mean_log) ** 2 for x in logs) / (len(logs) - 1)
                    ) ** 0.5
                    half = val.T95_DF2 * sd_log / math.sqrt(len(logs))
                    exact_min_t_lo = min(exact_min_t_lo, math.exp(mean_log - half))
                    exact_min_27 = min(
                        exact_min_27, val._exact_3seed_27_bootstrap_lcb95(ratios)
                    )

    assert (
        round(exact_min_t_lo, 6)
        == bundled_report["performance"]["min_student_t_ci95_lo"]
    )
    assert (
        round(exact_min_27, 6)
        == bundled_report["performance"]["min_3seed_27_bootstrap_lcb95"]
    )
    assert exact_min_t_lo < 1.24507
    assert exact_min_27 < 1.28612

    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    root_b09_text = "\n".join(
        line
        for line in root_readme.splitlines()
        if line.startswith("| **09** |") or "Bundle 09" in line
    )
    sources = {
        "CAVEATS": "\n".join(val.CAVEATS),
        "BUNDLE_MANIFEST.json": manifest["cross_references"][
            "statistical_and_rounding_disclosure"
        ],
        "REPRODUCIBILITY.md": (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text("utf-8"),
        "09 README.md": (BUNDLE_DIR / "README.md").read_text("utf-8"),
        "root README.md": root_b09_text,
    }
    ge_pat = re.compile(r">=\s*([0-9]+\.[0-9]+)[x×]")
    for label, text in sources.items():
        assert ">= 1.24507" not in text, f"{label} still has rounded-up >= 1.24507"
        assert ">= 1.28612" not in text, f"{label} still has rounded-up >= 1.28612"
        bounds = [float(match.group(1)) for match in ge_pat.finditer(text)]
        assert len(bounds) >= 2, f"{label} missing >= sensitivity bounds: {bounds!r}"
        boot_bounds = [b for b in bounds if b > 1.27]
        t_bounds = [b for b in bounds if b <= 1.27]
        assert boot_bounds, f"{label} missing 3-seed bootstrap >= bound"
        assert t_bounds, f"{label} missing Student-t >= bound"
        for b in boot_bounds:
            assert b <= exact_min_27, (
                f"{label} 3-seed bootstrap bound {b} exceeds exact min {exact_min_27:.12f}"
            )
        for b in t_bounds:
            assert b <= exact_min_t_lo, (
                f"{label} Student-t bound {b} exceeds exact min {exact_min_t_lo:.12f}"
            )


def test_reproducibility_manifest_snippet_has_no_asserts_and_rejects_tampering(
    tmp_path: pathlib.Path,
) -> None:
    snippet = _extract_reproducibility_manifest_snippet()
    tree = ast.parse(snippet)
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]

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
        assert ok.stdout.startswith("OK: Bundle 09")
        assert "90/90 wins" in ok.stdout

    fake_bundle, manifest = _stage_fake_bundle(tmp_path)

    # 1. Corrupt receipt file SHA-256
    bad_rec = copy.deepcopy(manifest)
    bad_rec["raw_receipts"][0]["sha256"] = "0" * 64
    _write_json(fake_bundle / "BUNDLE_MANIFEST.json", bad_rec)
    for flags in ([], ["-O"]):
        res = subprocess.run(
            [sys.executable, "-B", *flags, "-c", snippet],
            cwd=fake_bundle,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert res.returncode != 0
        assert "OK:" not in res.stdout
        assert "sha256 mismatch" in res.stderr

    # 2. Corrupt embedded self-seal SHA-256
    bad_seal = copy.deepcopy(manifest)
    bad_seal["raw_receipts"][0]["embedded_receipt_sha256"] = "a" * 64
    _write_json(fake_bundle / "BUNDLE_MANIFEST.json", bad_seal)
    res_seal = subprocess.run(
        [sys.executable, "-B", "-O", "-c", snippet],
        cwd=fake_bundle,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert res_seal.returncode != 0
    assert "embedded receipt_sha256 mismatch" in res_seal.stderr

    # 3. Corrupt benchmark script SHA-256
    bad_bench = copy.deepcopy(manifest)
    bad_bench["companion_benchmark"]["sha256"] = "b" * 64
    _write_json(fake_bundle / "BUNDLE_MANIFEST.json", bad_bench)
    res_bench = subprocess.run(
        [sys.executable, "-B", "-O", "-c", snippet],
        cwd=fake_bundle,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert res_bench.returncode != 0
    assert "benchmark script mismatch" in res_bench.stderr

    # 4. Corrupt companion analyzer SHA-256
    bad_ana = copy.deepcopy(manifest)
    bad_ana["companion_analyzer"]["sha256"] = "f" * 64
    _write_json(fake_bundle / "BUNDLE_MANIFEST.json", bad_ana)
    res_ana = subprocess.run(
        [sys.executable, "-B", "-O", "-c", snippet],
        cwd=fake_bundle,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert res_ana.returncode != 0
    assert "analyzer mismatch" in res_ana.stderr


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ("empty_receipts", "receipt inventory mismatch"),
        ("duplicate_receipt", "duplicate receipt entries"),
        ("extra_receipt", "receipt inventory mismatch"),
        ("wrong_filename", "receipt inventory mismatch"),
        ("aliased_bundled_path", "unexpected bundled_path"),
        ("non_list_receipts", "must be a list"),
        ("aliased_benchmark_path", "unexpected companion_benchmark path"),
        ("aliased_analyzer_path", "unexpected companion_analyzer path"),
        ("abs_analyzer_path", "unexpected companion_analyzer path"),
        ("float_receipt_bytes", "size mismatch"),
        ("bool_receipt_bytes", "size mismatch"),
        ("float_script_bytes", "benchmark script mismatch"),
        ("bool_script_bytes", "benchmark script mismatch"),
        ("float_analyzer_bytes", "analyzer mismatch"),
        ("bool_analyzer_bytes", "analyzer mismatch"),
        ("recorded_script_sha_mismatch", "benchmark script mismatch"),
        ("recorded_cuda_sha_mismatch", "cuda_source_sha256 mismatch"),
        ("embedded_cuda_sha_mismatch", "cuda_source_sha256 mismatch"),
    ],
)
def test_reproducibility_manifest_snippet_rejects_bad_inventory_under_opt(
    tmp_path: pathlib.Path, mutation: str, needle: str
) -> None:
    snippet = _extract_reproducibility_manifest_snippet()
    fake_bundle, manifest = _stage_fake_bundle(tmp_path)
    bad = copy.deepcopy(manifest)

    if mutation == "empty_receipts":
        bad["raw_receipts"] = []
    elif mutation == "duplicate_receipt":
        bad["raw_receipts"] = [
            copy.deepcopy(bad["raw_receipts"][0]),
            copy.deepcopy(bad["raw_receipts"][0]),
        ]
    elif mutation == "extra_receipt":
        extra = copy.deepcopy(bad["raw_receipts"][0])
        extra["filename"] = "extra_receipt.json"
        extra["bundled_path"] = "receipts/extra_receipt.json"
        bad["raw_receipts"].append(extra)
    elif mutation == "wrong_filename":
        bad["raw_receipts"][0]["filename"] = "other_receipt.json"
        bad["raw_receipts"][0]["bundled_path"] = "receipts/other_receipt.json"
    elif mutation == "aliased_bundled_path":
        bad["raw_receipts"][0]["bundled_path"] = "scripts/" + SCRIPT_NAME
    elif mutation == "non_list_receipts":
        bad["raw_receipts"] = {}
    elif mutation == "aliased_benchmark_path":
        bad["companion_benchmark"]["bundled_path"] = "receipts/" + RECEIPT_NAME
    elif mutation == "aliased_analyzer_path":
        bad["companion_analyzer"]["repo_relative_path"] = "README.md"
    elif mutation == "abs_analyzer_path":
        bad["companion_analyzer"]["repo_relative_path"] = "/etc/hostname"
    elif mutation == "float_receipt_bytes":
        bad["raw_receipts"][0]["bytes"] = float(bad["raw_receipts"][0]["bytes"])
    elif mutation == "bool_receipt_bytes":
        bad["raw_receipts"][0]["bytes"] = True
    elif mutation == "float_script_bytes":
        bad["companion_benchmark"]["bytes"] = float(bad["companion_benchmark"]["bytes"])
    elif mutation == "bool_script_bytes":
        bad["companion_benchmark"]["bytes"] = True
    elif mutation == "float_analyzer_bytes":
        bad["companion_analyzer"]["bytes"] = float(bad["companion_analyzer"]["bytes"])
    elif mutation == "bool_analyzer_bytes":
        bad["companion_analyzer"]["bytes"] = True
    elif mutation == "recorded_script_sha_mismatch":
        bad["raw_receipts"][0]["recorded_script_sha256"] = "c" * 64
    elif mutation == "recorded_cuda_sha_mismatch":
        bad["raw_receipts"][0]["recorded_cuda_source_sha256"] = "d" * 64
    else:
        bad["companion_benchmark"]["embedded_cuda_source_sha256"] = "e" * 64

    _write_json(fake_bundle / "BUNDLE_MANIFEST.json", bad)
    for flags in ([], ["-O"]):
        res = subprocess.run(
            [sys.executable, "-B", *flags, "-c", snippet],
            cwd=fake_bundle,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert res.returncode != 0, f"{mutation} passed under flags={flags}"
        assert "OK:" not in res.stdout
        assert "Traceback" not in res.stderr, res.stderr
        assert needle in res.stderr, res.stderr


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ("dup_key_manifest", "duplicate JSON key"),
        ("dup_key_receipt", "duplicate JSON key"),
        ("nan_receipt", "non-finite JSON constant"),
        ("inf_receipt", "non-finite JSON constant"),
        ("overflow_float_manifest", "non-finite float"),
        ("overflow_float_receipt", "non-finite float"),
        ("flipped_win_receipt", "non-win cell"),
        ("sim_only_receipt", "simulation_only must be false"),
        ("watt_credit_receipt", "fleet_watt_credit_w must be 0.0"),
    ],
)
def test_reproducibility_manifest_snippet_rejects_dup_keys_nonfinite_and_bad_claims(
    tmp_path: pathlib.Path, mutation: str, needle: str
) -> None:
    snippet = _extract_reproducibility_manifest_snippet()
    fake_bundle, manifest = _stage_fake_bundle(tmp_path)

    if mutation == "dup_key_manifest":
        raw = json.dumps(manifest)
        dup_raw = '{"raw_receipts": [], ' + raw[1:]
        (fake_bundle / "BUNDLE_MANIFEST.json").write_text(dup_raw, encoding="utf-8")
    elif mutation == "overflow_float_manifest":
        raw = json.dumps(manifest, indent=2)
        overflow_raw = raw.replace(
            '"nvcc_compile_s": 6.853', '"nvcc_compile_s": 1e400', 1
        )
        assert "1e400" in overflow_raw
        (fake_bundle / "BUNDLE_MANIFEST.json").write_text(
            overflow_raw + "\n", encoding="utf-8"
        )
    elif mutation in (
        "dup_key_receipt",
        "nan_receipt",
        "inf_receipt",
        "overflow_float_receipt",
    ):
        rec_path = fake_bundle / "receipts" / RECEIPT_NAME
        raw_text = rec_path.read_text(encoding="utf-8")
        if mutation == "dup_key_receipt":
            mutated = '{"simulation_only": true, ' + raw_text[1:]
        elif mutation == "nan_receipt":
            mutated = '{"extra_bad": NaN, ' + raw_text[1:]
        elif mutation == "inf_receipt":
            mutated = '{"extra_bad": Infinity, ' + raw_text[1:]
        else:
            mutated = '{"extra_bad": 1e400, ' + raw_text[1:]
        mutated_bytes = mutated.encode("utf-8")
        rec_path.write_bytes(mutated_bytes)
        manifest["raw_receipts"][0]["bytes"] = len(mutated_bytes)
        manifest["raw_receipts"][0]["sha256"] = hashlib.sha256(
            mutated_bytes
        ).hexdigest()
        _write_json(fake_bundle / "BUNDLE_MANIFEST.json", manifest)
    else:
        rec_path = fake_bundle / "receipts" / RECEIPT_NAME
        doc = json.loads(rec_path.read_text(encoding="utf-8"))
        if mutation == "flipped_win_receipt":
            doc["summary"]["layer_32k"]["16"]["e37_vs"]["e36_int8"]["wall_ms"][
                "call"
            ] = "TIE"
        elif mutation == "sim_only_receipt":
            doc["simulation_only"] = True
        else:
            doc["fleet_watt_credit_w"] = 5.0
        resealed = _reseal(doc)
        mutated_bytes = (json.dumps(resealed, indent=1) + "\n").encode("utf-8")
        rec_path.write_bytes(mutated_bytes)
        manifest["raw_receipts"][0]["bytes"] = len(mutated_bytes)
        manifest["raw_receipts"][0]["sha256"] = hashlib.sha256(
            mutated_bytes
        ).hexdigest()
        manifest["raw_receipts"][0]["embedded_receipt_sha256"] = resealed[
            "receipt_sha256"
        ]
        _write_json(fake_bundle / "BUNDLE_MANIFEST.json", manifest)

    for flags in ([], ["-O"]):
        res = subprocess.run(
            [sys.executable, "-B", *flags, "-c", snippet],
            cwd=fake_bundle,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert res.returncode != 0, f"{mutation} passed under flags={flags}"
        assert "OK:" not in res.stdout
        assert "Traceback" not in res.stderr, res.stderr
        assert needle in res.stderr, res.stderr


def test_manifest_matches_receipt_script_analyzer_and_readme(
    bundled_report: dict,
) -> None:
    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    assert manifest["bundle_id"] == "BUNDLE-09-CLOUD-T4-E37-FUSED-SWIGLU-QKV-32K"
    assert manifest["policy"]["classification"] == "PUBLIC_REPRODUCIBILITY_BUNDLE"
    assert manifest["policy"]["license"] == "Apache-2.0"

    assert len(manifest["raw_receipts"]) == 1
    rec = manifest["raw_receipts"][0]
    assert rec["filename"] == RECEIPT_NAME
    assert rec["bundled_path"] == f"receipts/{RECEIPT_NAME}"
    assert rec["bytes"] == RECEIPT_BYTES
    assert rec["sha256"] == val.EXPECTED_RECEIPT_FILE_SHA256
    assert rec["embedded_receipt_sha256"] == val.EXPECTED_RECEIPT_SHA256
    assert rec["recorded_script_sha256"] == val.EXPECTED_SCRIPT_SHA256
    assert rec["recorded_cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert rec["redacted_fields"] == []

    bench = manifest["companion_benchmark"]
    assert bench["filename"] == SCRIPT_NAME
    assert bench["bundled_path"] == f"scripts/{SCRIPT_NAME}"
    assert bench["bytes"] == SCRIPT_BYTES
    assert bench["sha256"] == val.EXPECTED_SCRIPT_SHA256
    assert bench["embedded_cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256

    analyzer = manifest["companion_analyzer"]
    ana_raw = (REPO_ROOT / analyzer["repo_relative_path"]).read_bytes()
    assert (
        analyzer["repo_relative_path"]
        == "src/silicon_research/sm75_e37_fused_swiglu_validator.py"
    )
    assert analyzer["bytes"] == len(ana_raw)
    assert analyzer["sha256"] == hashlib.sha256(ana_raw).hexdigest()

    hm = manifest["headline_verified_metrics"]
    assert hm["verdict"] == "E37_BEATS_E36_AND_FP16"
    assert hm["simulation_only"] is False
    assert hm["fleet_watt_credit_w"] == 0.0
    assert hm["wins"] == 90
    assert hm["cells_total"] == 90
    assert hm["total_blocks"] == 240
    assert hm["total_timed_iterations"] == 101429
    assert hm["mlp_proj_by_m"]["1"]["e37_sm_clock_mhz"] == 563.48
    assert hm["mlp_proj_by_m"]["1"]["wall_vs_fp16_base_x"] == 8.392
    assert hm["layer_32k_by_m"]["1"]["wall_vs_fp16_base_x"] == 12.319
    assert hm["layer_32k_by_m"]["16"]["e37_tok_s_32L"] == 344.66
    assert hm["layer_32k_by_m"]["16"]["e37_mj_per_tok_32L"] == 192.14

    for doc in manifest["bundle_documents"]:
        assert (BUNDLE_DIR / doc).is_file()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert BUNDLE in opsec.BUNDLES
    assert len(opsec.BUNDLES) >= 9
    for name in opsec.BUNDLES:
        assert f"](./{name}/)" in readme, name
    row09 = next(line for line in readme.splitlines() if line.startswith("| **09** |"))
    for needle in (
        "90/90",
        "12.319×",
        "344.66 tok/s",
        "192.14 mJ/tok",
        "563 MHz",
        "E37_BEATS_E36_AND_FP16",
    ):
        assert needle in row09, needle
    assert bundled_report["verdict"] == "PASS"


# --------------------------------------------------------------------------- #
# OPSEC hygiene scan across Bundle 09, validator, and test suite
# --------------------------------------------------------------------------- #


def test_bundle09_validator_and_tests_pass_opsec_and_zero_internal_refs(
    bundled_doc: dict,
) -> None:
    patterns = [
        *opsec.SECRET_PATTERNS,
        opsec.RFC1918_PATTERN,
        opsec.PARTIAL_OCTET_PATTERN,
        *opsec.HOME_AND_CRED_PATH_PATTERNS,
        opsec.UUID_PATTERN,
        opsec.REAL_EMAIL_PATTERN,
        *opsec.SERIAL_AND_MAC_PATTERNS,
        *opsec.INTERNAL_ALIAS_AND_HOLD_PATTERNS,
        re.compile(r"\b(?:Rule|Law)\s+\d+[a-z]?\b", re.IGNORECASE),
    ]
    targets = [path for path in sorted(BUNDLE_DIR.rglob("*")) if path.is_file()]
    targets.extend([VALIDATOR_PATH, pathlib.Path(__file__).resolve()])
    assert len(targets) == 7
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for pat in patterns:
            hits.extend(
                f"{path.relative_to(REPO_ROOT).as_posix()}: {match.group(0)!r}"
                for match in pat.finditer(text)
            )
    assert not hits, f"OPSEC or internal-reference hits in Bundle 09: {hits[:10]}"

    banned_key = re.compile(
        r"host|user|serial|uuid|account|email|path|addr|balance|secret|passw",
        re.IGNORECASE,
    )

    def walk_keys(node: object) -> list[str]:
        if isinstance(node, dict):
            found = list(node)
            for value in node.values():
                found.extend(walk_keys(value))
            return found
        if isinstance(node, list):
            return [k for item in node for k in walk_keys(item)]
        return []

    flagged = sorted(
        {
            k
            for k in walk_keys(bundled_doc)
            if banned_key.search(k) and k != "gpu_uuid_sha8"
        }
    )
    assert flagged == []
