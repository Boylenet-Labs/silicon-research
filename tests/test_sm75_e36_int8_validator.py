"""Tests for Bundle 08 (SILICON E36-INT8) receipt, benchmark script, and validator.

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
val = importlib.import_module("silicon_research.sm75_e36_int8_validator")

BUNDLE = "08_colab_t4_e36_int8_unified_ptx_32k"
BUNDLE_DIR = REPO_ROOT / BUNDLE
RECEIPT_NAME = "e36_validated_vs_e35_and_fp16_32k_receipt.json"
RECEIPT_PATH = BUNDLE_DIR / "receipts" / RECEIPT_NAME
SCRIPT_NAME = "e36_validated_vs_e35_and_fp16_32k.py"
SCRIPT_PATH = BUNDLE_DIR / "scripts" / SCRIPT_NAME
VALIDATOR_PATH = REPO_ROOT / "src" / "silicon_research" / "sm75_e36_int8_validator.py"

RECEIPT_BYTES = 552906
SCRIPT_BYTES = 118543


@pytest.fixture(scope="module")
def bundled_doc() -> dict:
    doc, file_sha, _ = val.load_receipt(RECEIPT_PATH)
    assert file_sha == val.EXPECTED_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def bundled_report() -> dict:
    return val.validate_bundled_e36(REPO_ROOT)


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


def test_genuine_bundled_validation_passes_with_60_of_60_wins(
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
    assert env["receipt_verdict"] == "E36_BEATS_E35_AND_FP16"
    assert env["derived_receipt_verdict"] == "E36_BEATS_E35_AND_FP16"

    dig = bundled_report["digests"]
    assert dig["receipt_file_sha256"] == val.EXPECTED_RECEIPT_FILE_SHA256
    assert dig["receipt_sha256"] == val.EXPECTED_RECEIPT_SHA256
    assert dig["script_sha256"] == val.EXPECTED_SCRIPT_SHA256
    assert dig["script_verified_on_disk"] is True
    assert dig["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert dig["cuda_source_verified_from_script"] is True

    perf = bundled_report["performance"]
    assert perf["total_blocks"] == 240
    assert perf["total_arm_trials"] == 120
    assert perf["total_timed_iterations"] == 119199
    assert perf["primary_cells_total"] == 60
    assert perf["primary_wins"] == 60
    assert perf["primary_ties"] == 0
    assert perf["primary_losses"] == 0
    assert perf["secondary_fp16_baseline_total"] == 30
    assert perf["secondary_fp16_baseline_wins"] == 30
    assert perf["correctness_failures_count"] == 0
    assert perf["power_capped_blocks"] == 237
    assert perf["thermally_throttled_blocks"] == 0
    assert perf["min_primary_ci95_lo"] > 1.18

    ctrl = bundled_report["controls"]
    assert ctrl["positive_controls_pass"] is True
    assert ctrl["int8_unpack_exact"] == 1024
    assert ctrl["int8_unpack_cases"] == 1024
    assert ctrl["int8_unpack_exact_with_wrong_bias"] == 0
    assert ctrl["pre_timing_arm_checks"] == 120
    assert ctrl["pre_timing_direct_checks"] == 15
    assert ctrl["short_context_checks"] == 10
    assert ctrl["negative_controls_total"] == 45
    assert ctrl["negative_controls_rejected"] == 45

    worst = perf["e36_worst_timed_errors"]
    assert worst["attention_min_cosine"] == 0.999974
    assert worst["layer_min_cosine"] == 0.996151
    assert worst["layer_min_cosine_without_residual"] == 0.98922

    # Disclosed flags & raw-counter sensitivity must remain visible.
    assert "BURN_IN_DID_NOT_REACH_STEADY_TEMPERATURE" in bundled_report["flags"]
    assert "SW_POWER_CAP_OBSERVED_237_OF_240_BLOCKS" in bundled_report["flags"]
    assert "RAW_COUNTER_ENERGY_SENSITIVITY_NON_WIN_CELLS" in bundled_report["flags"]
    sens = perf["raw_counter_energy_sensitivity_non_wins"]
    assert len(sens) == 1
    assert sens[0]["regime"] == "layer"
    assert sens[0]["M"] == 4
    assert sens[0]["rival"] == "e35_hybrid"
    assert sens[0]["call"] == "TIE"


def test_headline_re_derived_table_numbers_pinned(bundled_report: dict) -> None:
    rows = {
        (row["regime"], row["M"]): row
        for row in bundled_report["performance"]["table_rows"]
    }
    assert len(rows) == 10

    a1 = rows[("attention", 1)]
    assert a1["e36_wall_ms"] == 0.3762
    assert a1["wall_vs_fp16_gqa_x"] == 4.878
    assert a1["wall_vs_e35_x"] == 3.41
    assert a1["e36_eff_bw_gb_s"] == 181.31

    a16 = rows[("attention", 16)]
    assert a16["e36_wall_ms"] == 0.6644
    assert a16["e35_wall_ms"] == 3.9585
    assert a16["fp16_gqa_shared_wall_ms"] == 2.0167
    assert a16["wall_vs_e35_x"] == 5.96
    assert a16["wall_vs_fp16_gqa_x"] == 3.037
    assert a16["mj_vs_e35_x"] == 6.029
    assert a16["e36_mj_per_tok_32L"] == 88.21

    l1 = rows[("layer", 1)]
    assert l1["e36_wall_ms"] == 1.2171
    assert l1["wall_vs_fp16_base_x"] == 9.381
    assert l1["wall_vs_fp16_gqa_x"] == 3.247

    l16 = rows[("layer", 16)]
    assert l16["e36_wall_ms"] == 2.4636
    assert l16["wall_vs_e35_x"] == 2.278
    assert l16["wall_vs_fp16_gqa_x"] == 1.768
    assert l16["e36_tok_s_32L"] == 203.11
    assert l16["e36_mj_per_tok_32L"] == 324.56

    plan = bundled_report["kernels"]["e36_plan"]
    for m in val.M_SWEEP:
        entry = plan[str(m)]
        assert entry["shared_bytes"] == 16640
        assert entry["local_bytes"] == 0
        assert entry["spill_free"] is True
        assert entry["kv_passes"] == 1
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
                assert payload["performance"]["primary_wins"] == 60
            elif fmt == "summary":
                assert "SILICON E36-INT8 PASS" in done.stdout
                assert "60/60" in done.stdout
            else:
                assert "| Attention | `16` | `0.6644` |" in done.stdout
                assert "| Layer | `16` | `2.4636` |" in done.stdout


def test_bundled_benchmark_script_cpu_self_test_passes_offline() -> None:
    done = subprocess.run(
        [sys.executable, "-B", str(SCRIPT_PATH), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    data = json.loads(done.stdout)
    assert data["self_test"] == "PASS"
    assert data["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert data["decide_fail_closed"]["pass"] is True
    assert data["swizzle_bank_conflicts"]["pass"] is True
    assert data["swizzle_bank_conflicts"]["passes_with_conflict"] == 0
    assert data["int8_unpack"]["exact"] == 1024
    assert data["int8_unpack"]["exact_with_wrong_bias"] == 0
    assert data["hadamard_folding"]["pass"] is True
    assert data["tile_partition"]["pass"] is True


# --------------------------------------------------------------------------- #
# Adversarial digest, JSON admission, and type-safety tests
# --------------------------------------------------------------------------- #


def test_tampered_self_seal_and_field_without_reseal_rejected(
    tmp_path: pathlib.Path, bundled_doc: dict
) -> None:
    bad_seal = copy.deepcopy(bundled_doc)
    bad_seal["receipt_sha256"] = "0" * 64
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_receipt(bad_seal)

    unsealed_edit = copy.deepcopy(bundled_doc)
    unsealed_edit["verdict"] = "E36_MIXED"
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_receipt(unsealed_edit)

    missing_seal = copy.deepcopy(bundled_doc)
    del missing_seal["receipt_sha256"]
    with pytest.raises(val.ValidationError, match="DIGEST_MISSING"):
        val.validate_receipt(missing_seal)

    # CLI returns exit 2 with empty stdout under python3 -B -O.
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

    # Unpaired surrogate rejected.
    surr = copy.deepcopy(bundled_doc)
    surr["notes"] = ["bad\ud800surrogate"]
    with pytest.raises(val.ValidationError, match="LONE_SURROGATE"):
        val.validate_receipt(surr)

    # In-memory NaN rejected before sealing.
    nan_doc = copy.deepcopy(bundled_doc)
    nan_doc["fleet_watt_credit_w"] = math.nan
    with pytest.raises(val.ValidationError, match="NOT_CANONICAL|NON_FINITE"):
        val.validate_receipt(nan_doc)

    # Symlink refused.
    link = tmp_path / "link_receipt.json"
    link.symlink_to(RECEIPT_PATH)
    with pytest.raises(val.ValidationError, match="SYMLINK_REFUSED"):
        val.load_receipt(link)


def test_watt_credit_rejected(bundled_doc: dict) -> None:
    bad_val = copy.deepcopy(bundled_doc)
    bad_val["fleet_watt_credit_w"] = 1.5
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
        doc["protocol"]["seeds"] = [True, 7717, 90210]
    elif mutation == "proto_seed_float":
        doc["protocol"]["seeds"] = [3601.0, 7717, 90210]
    elif mutation == "trial_seed_bool":
        doc["trials"]["attention"]["1"][0]["seed"] = True
    elif mutation == "trial_seed_float":
        doc["trials"]["attention"]["1"][0]["seed"] = 3601.0
    elif mutation == "block_iters_bool":
        doc["trials"]["attention"]["1"][0]["arms"]["e36_int8"]["blocks"][0]["iters"] = (
            True
        )
    else:
        doc["trials"]["attention"]["1"][0]["arms"]["e36_int8"]["blocks"][0]["iters"] = (
            float(
                doc["trials"]["attention"]["1"][0]["arms"]["e36_int8"]["blocks"][0][
                    "iters"
                ]
            )
        )

    with pytest.raises(val.ValidationError, match="SCHEMA|OUT_OF_RANGE"):
        val.validate_receipt(_reseal(doc))


# --------------------------------------------------------------------------- #
# Coverage: missing/duplicate/extra M rows, seeds, blocks, controls
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("drop_m16_trials_attn", "SCHEMA"),
        ("drop_m16_trials_layer", "SCHEMA"),
        ("extra_m32_trials_attn", "SCHEMA"),
        ("drop_m16_summary_attn", "SCHEMA"),
        ("drop_m16_precheck", "SCHEMA"),
        ("drop_m16_plan", "SCHEMA"),
        ("missing_seed_in_trials", "MISSING_SEED"),
        ("duplicate_seed_in_trials", "DUPLICATE_SEED"),
        ("reordered_seeds_in_trials", "SEED_MISMATCH"),
        ("arm_seed_mismatch", "SEED_MISMATCH"),
        ("drop_one_block", "SCHEMA"),
        ("drop_short_context", "SCHEMA"),
        ("dup_short_context", "SCHEMA"),
        ("drop_negative_control", "SCHEMA"),
        ("dup_negative_control", "SCHEMA"),
        ("tamper_block_order", "BLOCK_ORDER_MISMATCH"),
    ],
)
def test_coverage_rejects_omissions_duplications_and_reordering(
    bundled_doc: dict, mutation: str, code: str
) -> None:
    doc = copy.deepcopy(bundled_doc)
    if mutation == "drop_m16_trials_attn":
        del doc["trials"]["attention"]["16"]
    elif mutation == "drop_m16_trials_layer":
        del doc["trials"]["layer"]["16"]
    elif mutation == "extra_m32_trials_attn":
        doc["trials"]["attention"]["32"] = copy.deepcopy(
            doc["trials"]["attention"]["16"]
        )
    elif mutation == "drop_m16_summary_attn":
        del doc["summary"]["attention"]["16"]
    elif mutation == "drop_m16_precheck":
        del doc["pre_timing_checks"]["3601"]["16"]
    elif mutation == "drop_m16_plan":
        del doc["kernel_facts"]["e36_plan"]["16"]
    elif mutation == "missing_seed_in_trials":
        doc["trials"]["attention"]["16"] = doc["trials"]["attention"]["16"][:2]
    elif mutation == "duplicate_seed_in_trials":
        t = doc["trials"]["attention"]["16"]
        doc["trials"]["attention"]["16"] = [t[0], copy.deepcopy(t[0]), t[2]]
    elif mutation == "reordered_seeds_in_trials":
        t = doc["trials"]["attention"]["16"]
        doc["trials"]["attention"]["16"] = [t[1], t[0], t[2]]
    elif mutation == "arm_seed_mismatch":
        doc["trials"]["attention"]["16"][0]["arms"]["e36_int8"]["seed"] = 7717
    elif mutation == "drop_one_block":
        doc["trials"]["attention"]["16"][0]["arms"]["e36_int8"]["blocks"] = doc[
            "trials"
        ]["attention"]["16"][0]["arms"]["e36_int8"]["blocks"][:1]
    elif mutation == "drop_short_context":
        doc["short_context_checks"] = doc["short_context_checks"][:-1]
    elif mutation == "dup_short_context":
        doc["short_context_checks"][-1] = copy.deepcopy(doc["short_context_checks"][0])
    elif mutation == "drop_negative_control":
        doc["negative_controls"] = doc["negative_controls"][:-1]
    elif mutation == "dup_negative_control":
        doc["negative_controls"][-1] = copy.deepcopy(doc["negative_controls"][0])
    else:
        # block_order is a palindrome (forward + reverse); swapping two blocks breaks it.
        seq = doc["block_order"]["3601"]
        seq[0], seq[1] = seq[1], seq[0]

    with pytest.raises(val.ValidationError, match=code):
        val.validate_receipt(_reseal(doc))


# --------------------------------------------------------------------------- #
# Fabricated summaries, tampered verdicts, HOLD paths, atomic write_report
# --------------------------------------------------------------------------- #


def test_fabricated_summary_and_tampered_verdict_fail_closed(
    bundled_doc: dict,
) -> None:
    bad_gm = copy.deepcopy(bundled_doc)
    bad_gm["summary"]["attention"]["16"]["e36_vs"]["e35_hybrid"]["wall_ms"][
        "geomean"
    ] = 9.999
    with pytest.raises(val.ValidationError, match="FABRICATED_SUMMARY"):
        val.validate_receipt(_reseal(bad_gm))

    bad_call = copy.deepcopy(bundled_doc)
    bad_call["summary"]["attention"]["16"]["e36_vs"]["e35_hybrid"]["wall_ms"][
        "call"
    ] = "TIE"
    with pytest.raises(val.ValidationError, match="FABRICATED_SUMMARY"):
        val.validate_receipt(_reseal(bad_call))

    bad_verdict = copy.deepcopy(bundled_doc)
    bad_verdict["verdict"] = "E36_MIXED"
    with pytest.raises(val.ValidationError, match="VERDICT_MISMATCH"):
        val.validate_receipt(_reseal(bad_verdict))

    bad_gate = copy.deepcopy(bundled_doc)
    bad_gate["gates"]["attention/quant"]["cosine"] = 0.9
    with pytest.raises(val.ValidationError, match="GATE_TAMPERED"):
        val.validate_receipt(_reseal(bad_gate))


def test_hold_conditions_simulation_spill_and_kv_passes(
    tmp_path: pathlib.Path, bundled_doc: dict
) -> None:
    sim = copy.deepcopy(bundled_doc)
    sim["simulation_only"] = True
    rep_sim = val.validate_receipt(_reseal(sim))
    assert rep_sim["verdict"] == "HOLD"
    assert "E36_SIMULATED_RECEIPT_IS_NOT_EVIDENCE" in rep_sim["holds"]

    # CLI exits 1 on HOLD under python3 -B -O.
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

    spill = copy.deepcopy(bundled_doc)
    spill["kernel_facts"]["kernels"]["e36<4,1> 2/SM"]["local_bytes"] = 8
    rep_spill = val.validate_receipt(_reseal(spill))
    assert rep_spill["verdict"] == "HOLD"
    assert "E36_KERNEL_SPILL_DETECTED" in rep_spill["holds"]

    two_pass = copy.deepcopy(bundled_doc)
    two_pass["kernel_facts"]["e36_plan"]["16"]["kv_passes"] = 2
    rep_2p = val.validate_receipt(_reseal(two_pass))
    assert rep_2p["verdict"] == "HOLD"
    assert "E36_KV_PASSES_NOT_ONE" in rep_2p["holds"]


def test_positive_control_tamper_rejected_and_atomic_write_report(
    tmp_path: pathlib.Path, bundled_doc: dict, bundled_report: dict
) -> None:
    pc_bad = copy.deepcopy(bundled_doc)
    pc_bad["positive_controls"]["int8_unpack_exact"] = 1023
    with pytest.raises(val.ValidationError, match="DERIVED_MISMATCH"):
        val.validate_receipt(_reseal(pc_bad))

    pc_fail = copy.deepcopy(pc_bad)
    pc_fail["positive_controls"]["pass"] = False
    rep_pc = val.validate_receipt(_reseal(pc_fail))
    assert rep_pc["verdict"] == "HOLD"
    assert "POSITIVE_CONTROLS_FAILED" in rep_pc["holds"]

    out_path = tmp_path / "report.json"
    ident = val.write_report(out_path, bundled_report, inputs=[RECEIPT_PATH])
    assert (
        json.loads(out_path.read_text("utf-8"))["report_sha256"]
        == (bundled_report["report_sha256"])
    )
    with pytest.raises(val.ValidationError, match="OUTPUT_CLOBBERS_INPUT"):
        val.write_report(out_path, bundled_report, input_ids=[ident])
    assert val.retract_report(out_path, ident) is True
    assert not out_path.exists()


# --------------------------------------------------------------------------- #
# REPRODUCIBILITY.md tables, -O manifest snippet adversarial suite, manifest, README
# --------------------------------------------------------------------------- #


def test_reproducibility_doc_contains_every_generated_table_row(
    bundled_report: dict,
) -> None:
    doc = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    lines = [line for line in val.render_markdown(bundled_report).splitlines() if line]
    assert len(lines) == 21
    missing = [line for line in lines if line not in doc]
    assert not missing, f"REPRODUCIBILITY.md is missing generated rows: {missing[:3]}"
    for phrase in (
        "E36_BEATS_E35_AND_FP16",
        "60/60",
        "16,640 B",
        "reached_steady_temperature: false",
        "237/240",
        "27.23%",
    ):
        assert phrase in doc, phrase


def test_reproducibility_manifest_snippet_has_no_asserts_and_rejects_tampering(
    tmp_path: pathlib.Path,
) -> None:
    snippet = _extract_reproducibility_manifest_snippet()
    tree = ast.parse(snippet)
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]

    # Positive control under both normal and -O Python.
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
        assert ok.stdout.startswith("OK: Bundle 08")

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
    assert "OK:" not in res_seal.stdout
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
    assert "OK:" not in res_bench.stdout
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
    assert "OK:" not in res_ana.stdout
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
        assert needle in res.stderr, res.stderr


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ("dup_key_manifest", "duplicate JSON key"),
        ("dup_key_receipt", "duplicate JSON key"),
        ("nan_receipt", "non-finite JSON constant"),
        ("inf_receipt", "non-finite JSON constant"),
    ],
)
def test_reproducibility_manifest_snippet_rejects_dup_keys_and_nonfinite(
    tmp_path: pathlib.Path, mutation: str, needle: str
) -> None:
    snippet = _extract_reproducibility_manifest_snippet()
    fake_bundle, manifest = _stage_fake_bundle(tmp_path)

    if mutation == "dup_key_manifest":
        raw = json.dumps(manifest)
        dup_raw = '{"raw_receipts": [], ' + raw[1:]
        (fake_bundle / "BUNDLE_MANIFEST.json").write_text(dup_raw, encoding="utf-8")
    else:
        rec_path = fake_bundle / "receipts" / RECEIPT_NAME
        raw_text = rec_path.read_text(encoding="utf-8")
        if mutation == "dup_key_receipt":
            mutated = '{"simulation_only": true, ' + raw_text[1:]
        elif mutation == "nan_receipt":
            mutated = '{"extra_bad": NaN, ' + raw_text[1:]
        else:
            mutated = '{"extra_bad": Infinity, ' + raw_text[1:]
        mutated_bytes = mutated.encode("utf-8")
        rec_path.write_bytes(mutated_bytes)
        manifest["raw_receipts"][0]["bytes"] = len(mutated_bytes)
        manifest["raw_receipts"][0]["sha256"] = hashlib.sha256(
            mutated_bytes
        ).hexdigest()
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
        assert needle in res.stderr, res.stderr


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
        "import os as CUDA_SRC\n",
        "def _f():\n    global CUDA_SRC\n    return CUDA_SRC\n",
        "def _f():\n    nonlocal CUDA_SRC\n    return CUDA_SRC\n",
        'def _f(CUDA_SRC="evil_param"):\n    return CUDA_SRC\n',
        "match 1:\n    case CUDA_SRC:\n        pass\n",
        "match [1]:\n    case [*CUDA_SRC]:\n        pass\n",
        'match {"a": 1}:\n    case {**CUDA_SRC}:\n        pass\n',
    ],
)
def test_load_script_digests_rejects_rebound_or_dynamic_cuda_src(
    tmp_path: pathlib.Path, extra_stmt: str
) -> None:
    base = 'CUDA_SRC = "original kernel"\n'
    script = tmp_path / "probe.py"
    script.write_text(base + extra_stmt, encoding="utf-8")
    with pytest.raises(val.ValidationError, match="CUDA_SRC_REBOUND"):
        val.load_script_digests(script)


@pytest.mark.parametrize(
    "match_stmt",
    [
        "match [1]:\n    case [*CUDA_SRC]:\n        pass\n",
        'match {"a": 1}:\n    case {**CUDA_SRC}:\n        pass\n',
    ],
)
def test_match_star_and_mapping_cuda_src_rebind_rejected_in_normal_and_opt_cli(
    tmp_path: pathlib.Path, match_stmt: str
) -> None:
    script = tmp_path / "match_rebind.py"
    script.write_text('CUDA_SRC = "original kernel"\n' + match_stmt, encoding="utf-8")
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


def test_load_script_digests_accepts_single_annotated_cuda_src(
    tmp_path: pathlib.Path,
) -> None:
    body = "extern void k();"
    script = tmp_path / "ann_ok.py"
    script.write_text(f'CUDA_SRC: str = "{body}"\n', encoding="utf-8")
    _, cuda_sha, _ = val.load_script_digests(script)
    assert cuda_sha == hashlib.sha256(body.encode("utf-8")).hexdigest()


def test_e36_plan_rejects_non_e36_kernel_and_holds_smem_mismatch(
    bundled_doc: dict,
) -> None:
    e35_plan = copy.deepcopy(bundled_doc)
    e35_name = "e35 (default carveout)"
    num_sm = e35_plan["kernel_facts"]["num_sm"]
    e35_max_blk = e35_plan["kernel_facts"]["kernels"][e35_name]["max_blocks_per_sm"]
    e35_plan["kernel_facts"]["e36_plan"]["16"]["kernel"] = e35_name
    e35_plan["kernel_facts"]["e36_plan"]["16"]["waves"] = e35_plan["kernel_facts"][
        "e36_plan"
    ]["16"]["ctas"] / (num_sm * e35_max_blk)
    with pytest.raises(val.ValidationError, match=r"e36\*"):
        val.validate_receipt(_reseal(e35_plan))

    bad_smem = copy.deepcopy(bundled_doc)
    bad_smem["kernel_facts"]["kernels"]["e36<4,1> 2/SM"]["shared_bytes"] = 30016
    rep_smem = val.validate_receipt(_reseal(bad_smem))
    assert rep_smem["verdict"] == "HOLD"
    assert "E36_KERNEL_SMEM_MISMATCH" in rep_smem["holds"]


def test_secondary_fp16_baseline_28_of_30_holds(bundled_doc: dict) -> None:
    doc = copy.deepcopy(bundled_doc)
    regime = "attention"
    m = 16
    new_wall = 0.50

    trials = doc["trials"][regime][str(m)]
    for trial in trials:
        arm_obj = trial["arms"]["fp16_baseline"]
        for blk in arm_obj["blocks"]:
            blk["wall_ms"] = new_wall
            blk["mj_per_iteration"] = blk["avg_power_w"] * new_wall
        blocks = arm_obj["blocks"]
        iters = sum(b["iters"] for b in blocks)
        wall = sum(b["wall_ms"] * b["iters"] for b in blocks) / iters
        event = sum(b["event_ms"] * b["iters"] for b in blocks) / iters
        mj = sum(b["mj_per_iteration"] * b["iters"] for b in blocks) / iters
        clk = sum(b["sm_clock_mhz"] * b["wall_ms"] * b["iters"] for b in blocks) / (
            wall * iters
        )
        arm_obj["wall_ms"] = wall
        arm_obj["mj_per_tok_32L"] = mj * 32 / m
        arm_obj[val.SECONDARY_METRIC] = wall * clk / val.REF_CLOCK_MHZ
        arm_obj["avg_power_w"] = mj / wall
        arm_obj["sm_clock_mhz"] = clk
        arm_obj["tok_s_32L"] = m / (32 * wall / 1000.0)
        arm_obj["effective_memory_gb_s"] = (
            val.logical_bytes(regime, "fp16_baseline", m) / 1e9 / (wall / 1000.0)
        )
        arm_obj["wall_vs_event_gap_pct"] = 100.0 * (wall / event - 1.0)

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

    sa = doc["summary"][regime][str(m)]["arms"]["fp16_baseline"]
    base_trials = [t["arms"]["fp16_baseline"] for t in trials]
    for field in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
        sa[field] = _stats([t[field] for t in base_trials])
    sa["tok_s_32L"] = sum(t["tok_s_32L"] for t in base_trials) / len(base_trials)
    sa["avg_power_w"] = sum(t["avg_power_w"] for t in base_trials) / len(base_trials)
    eff = sum(t["effective_memory_gb_s"] for t in base_trials) / len(base_trials)
    sa["effective_memory_gb_s"] = eff
    sa["pct_of_t4_peak_bandwidth"] = 100.0 * eff / val.T4_PEAK_GB_S
    sa["sm_clock_mhz_per_seed"] = [t["sm_clock_mhz"] for t in base_trials]

    sr = doc["summary"][regime][str(m)]["e36_vs"]["fp16_baseline"]
    for metric in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
        ratios = [
            t["arms"]["fp16_baseline"][metric] / t["arms"]["e36_int8"][metric]
            for t in trials
        ]
        logs = [math.log(r) for r in ratios]
        mean_log = sum(logs) / len(logs)
        sd_log = (sum((x - mean_log) ** 2 for x in logs) / (len(logs) - 1)) ** 0.5
        half = val.T95_DF2 * sd_log / math.sqrt(len(logs))
        entry = {
            "per_seed": ratios,
            "geomean": math.exp(mean_log),
            "min": min(ratios),
            "max": max(ratios),
            "ci95": [math.exp(mean_log - half), math.exp(mean_log + half)],
        }
        if metric != val.SECONDARY_METRIC:
            blk_key = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
            margin = val.MIN_NOISE_MARGIN
            for t in trials:
                for arm_name in ("fp16_baseline", "e36_int8"):
                    ba = t["arms"][arm_name]["blocks"][0][blk_key]
                    bb = t["arms"][arm_name]["blocks"][1][blk_key]
                    margin = max(margin, ba / bb - 1.0, bb / ba - 1.0)
            entry["noise_margin"] = margin
            entry["call"] = val._classify_pair(
                entry["geomean"], entry["min"], entry["max"], margin
            )
        sr[metric] = entry

    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "SECONDARY_FP16_BASELINE_NOT_30_OF_30_WINS" in rep["holds"]
    assert rep["envelope"]["derived_receipt_verdict"] == "E36_BEATS_E35_AND_FP16"
    assert rep["performance"]["primary_wins"] == 60
    assert rep["performance"]["secondary_fp16_baseline_total"] == 30
    assert rep["performance"]["secondary_fp16_baseline_wins"] == 28


def test_negative_control_non_finite_must_be_rejected(bundled_doc: dict) -> None:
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
    assert rep["controls"]["negative_controls_rejected"] == 45


def test_manifest_matches_receipt_script_analyzer_and_readme(
    bundled_report: dict,
) -> None:
    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    assert manifest["bundle_id"] == "BUNDLE-08-CLOUD-T4-E36-INT8-UNIFIED-PTX-32K"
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
        == "src/silicon_research/sm75_e36_int8_validator.py"
    )
    assert analyzer["bytes"] == len(ana_raw)
    assert analyzer["sha256"] == hashlib.sha256(ana_raw).hexdigest()

    hm = manifest["headline_verified_metrics"]
    assert hm["verdict"] == "E36_BEATS_E35_AND_FP16"
    assert hm["primary_wins"] == 60
    assert hm["secondary_fp16_baseline_wins"] == 30
    assert hm["total_blocks"] == 240
    assert hm["total_timed_iterations"] == 119199
    assert hm["attention_by_m"]["16"]["wall_vs_e35_x"] == 5.96
    assert hm["attention_by_m"]["1"]["wall_vs_fp16_gqa_x"] == 4.878
    assert hm["layer_by_m"]["1"]["wall_vs_fp16_base_x"] == 9.381
    assert hm["layer_by_m"]["16"]["e36_tok_s_32L"] == 203.11

    for doc in manifest["bundle_documents"]:
        assert (BUNDLE_DIR / doc).is_file()

    # README catalogs Bundle 08 and preserves Bundles 01-07.
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert opsec.BUNDLES[-1] == BUNDLE
    assert len(opsec.BUNDLES) == 8
    for name in opsec.BUNDLES:
        assert f"](./{name}/)" in readme, name
    row08 = next(line for line in readme.splitlines() if line.startswith("| **08** |"))
    for needle in (
        "60/60",
        "5.960×",
        "4.878×",
        "9.381×",
        "0.6644 ms",
        "203.11 tok/s",
        "324.56 mJ/tok",
        "E36_BEATS_E35_AND_FP16",
    ):
        assert needle in row08, needle
    assert bundled_report["verdict"] == "PASS"


# --------------------------------------------------------------------------- #
# OPSEC hygiene scan across Bundle 08, validator, and test suite
# --------------------------------------------------------------------------- #


def test_bundle08_validator_and_tests_pass_opsec_and_zero_internal_refs(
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
    assert len(targets) == 6
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for pat in patterns:
            hits.extend(
                f"{path.relative_to(REPO_ROOT).as_posix()}: {match.group(0)!r}"
                for match in pat.finditer(text)
            )
    assert not hits, f"OPSEC or internal-reference hits in Bundle 08: {hits[:10]}"

    # Receipt JSON keys carry no identifying fields (only the documented 32-bit ephemeral gpu_uuid_sha8).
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
