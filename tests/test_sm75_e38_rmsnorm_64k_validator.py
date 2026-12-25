"""Hermetic offline tests for Bundle 10's SILICON E38 Fused RMSNorm + 64K validator.

Covers:
  * Zero-assert hygiene on the validator module (python3 -B -O safety).
  * Bundled verbatim benchmark script offline CPU --self-test.
  * Positive control against the bundled live Tesla T4 receipt + script (all 4 pinned
    SHA-256 digests, 70.0 W power limit, 39/39 PTXAS + 31/31 runtime zero-spill kernels,
    positive/pre-timing/component/negative controls, 270 blocks, 135 arm trials, 72,477
    timed iterations, 75/75 E38_WIN vs E36 & FP16 rivals + 0 losses / 30 ties vs E37 ->
    honest E38_PARTIAL_OR_PARITY PASS, 64K 7.41 GiB footprint & 70.1%-75.7% retention).
  * Adversarial digest, JSON, non-finite (NaN/Infinity/1e400/1e999), duplicate-key,
    bool-as-int, coverage, block_order, gate, summary/scaling/footprint/verdict tamper,
    and exhaustive static/dynamic AST CUDA_SRC rebinding tests.
  * Zero-default-0 spill verification and dynamic {zero}/{total} spill/runtime counts
    in both render_summary() and render_markdown().
  * 70.0 W +- 0.5 W power-limit pin and non-70 W HOLD enforcement.
  * Per-block energy_method cross-checks, correctness_failures presence parity
    (including honest 2-seed and 3-seed HOLD), genuine loss vs E37 (HOLD), genuine
    non-win vs E36 rival (HOLD), genuine E38_BEATS_E37 (PASS), simulation_only (HOLD).
  * Strict CLI I/O tests including _write_all_bytes short/None/0/flush handling and
    end-to-end O_NONBLOCK full/partial/working pipe tests under python3 -B -u and
    python3 -B -O -u with atomic --out retraction.
  * Public Bundle 10 synchronization: REPRODUCIBILITY.md generated markdown tables,
    mathematical <= verification of every >= sensitivity bound against exact unrounded
    minima, zero-assert REPRODUCIBILITY.md manifest snippet adversarial suite (including
    1e400 overflow floats under -B and -B -O), BUNDLE_MANIFEST.json / README.md catalog
    integrity, and OPSEC/zero-internal-reference hygiene.
"""

from __future__ import annotations

import ast
import copy
import errno
import hashlib
import io
import json
import math
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import threading
from typing import Any

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
TESTS_DIR = REPO_ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import test_opsec_and_integrity as opsec

from silicon_research import sm75_e38_rmsnorm_64k_validator as val

BUNDLE = "10_colab_t4_fused_rmsnorm_64k_e38"
BUNDLE_DIR = REPO_ROOT / BUNDLE
RECEIPT_NAME = "e38_fused_rmsnorm_e37_and_64k_receipt.json"
SCRIPT_NAME = "e38_fused_rmsnorm_e37_and_64k.py"
RECEIPT_PATH = BUNDLE_DIR / "receipts" / RECEIPT_NAME
SCRIPT_PATH = BUNDLE_DIR / "scripts" / SCRIPT_NAME
VALIDATOR_PATH = SRC_DIR / "silicon_research" / "sm75_e38_rmsnorm_64k_validator.py"
RECEIPT_BYTES = 591292
SCRIPT_BYTES = 196725


@pytest.fixture(scope="module")
def bundled_doc() -> dict[str, Any]:
    doc, file_sha, _ = val.load_receipt(RECEIPT_PATH)
    assert file_sha == val.EXPECTED_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def bundled_report() -> dict[str, Any]:
    return val.validate_bundled_e38(REPO_ROOT)


def _fresh(base: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(base)


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = val.canonical_sha256(out, "receipt_sha256")
    return out


def _write_json(path: pathlib.Path, doc: dict[str, Any]) -> pathlib.Path:
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def _recompute_cell_from_blocks(doc: dict[str, Any], suite: str, m: int) -> None:
    """Consistently recompute trial, summary, scaling, bootstrap, and verdict fields after editing blocks."""
    trials = doc["trials"][suite][str(m)]
    suite_arms = val.SUITE_ARMS[suite]
    suite_rivals = val.SUITE_RIVALS[suite]

    for t in trials:
        for arm_name, a in t["arms"].items():
            blocks = a["blocks"]
            for b in blocks:
                b["mj_per_iteration"] = float(f"{b['avg_power_w'] * b['wall_ms']:.6g}")
                b["wall_vs_event_gap_pct"] = float(
                    f"{100.0 * abs(b['wall_ms'] - b['event_ms']) / b['event_ms']:.6g}"
                )
            iters = sum(b["iters"] for b in blocks)
            wall = sum(b["wall_ms"] * b["iters"] for b in blocks) / iters
            event = sum(b["event_ms"] * b["iters"] for b in blocks) / iters
            mj = sum(b["mj_per_iteration"] * b["iters"] for b in blocks) / iters
            clk = sum(b["sm_clock_mhz"] * b["wall_ms"] * b["iters"] for b in blocks) / (
                wall * iters
            )
            gap = 100.0 * abs(wall - event) / event
            a["timed_iters"] = iters
            a["wall_ms"] = float(f"{wall:.6g}")
            a["event_ms"] = float(f"{event:.6g}")
            a["mj_per_tok_32L"] = float(f"{mj * val.N_LAYERS / m:.6g}")
            a[val.SECONDARY_METRIC] = float(f"{wall * clk / val.REF_CLOCK_MHZ:.6g}")
            a["wall_vs_event_gap_pct"] = float(f"{gap:.6g}")
            a["wall_vs_event_within_2pct"] = gap <= val.MAX_WALL_VS_EVENT_GAP_PCT
            a["per_iteration_event_ms"]["mean"] = float(f"{event:.6g}")
            a["per_iteration_event_ms"]["min"] = min(
                a["per_iteration_event_ms"]["min"],
                a["per_iteration_event_ms"]["mean"],
                a["per_iteration_event_ms"]["median"],
            )
            a["per_iteration_event_ms"]["max"] = max(
                a["per_iteration_event_ms"]["max"],
                a["per_iteration_event_ms"]["mean"],
                a["per_iteration_event_ms"]["median"],
            )
            a["tok_s_32L"] = float(f"{m / (val.N_LAYERS * wall / 1000.0):.6g}")
            a["avg_power_w"] = float(f"{mj / wall:.6g}")
            a["sm_clock_mhz"] = float(f"{clk:.6g}")
            a["effective_memory_gb_s"] = float(
                f"{val.logical_bytes(suite, arm_name) / 1e9 / (wall / 1000.0):.6g}"
            )

    s_cell = doc["summary"][suite][str(m)]
    for arm_name in suite_arms:
        ts = [t["arms"][arm_name] for t in trials]
        sa = s_cell["arms"][arm_name]
        for field in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
            vals = [float(x[field]) for x in ts]
            mean_v = statistics.fmean(vals)
            std_v = statistics.stdev(vals)
            sa[field] = {
                "mean": float(f"{mean_v:.6g}"),
                "median": float(f"{statistics.median(vals):.6g}"),
                "std": float(f"{std_v:.6g}"),
                "cv_pct": float(f"{100.0 * std_v / mean_v:.6g}"),
                "min": float(f"{min(vals):.6g}"),
                "max": float(f"{max(vals):.6g}"),
            }
        max_gap = max(float(x["wall_vs_event_gap_pct"]) for x in ts)
        sa["max_wall_vs_event_gap_pct"] = float(f"{max_gap:.6g}")
        sa["wall_vs_event_within_2pct"] = max_gap <= val.MAX_WALL_VS_EVENT_GAP_PCT
        sa["tok_s_32L"] = float(
            f"{statistics.fmean(float(x['tok_s_32L']) for x in ts):.6g}"
        )
        sa["avg_power_w"] = float(
            f"{statistics.fmean(float(x['avg_power_w']) for x in ts):.6g}"
        )
        eff = statistics.fmean(float(x["effective_memory_gb_s"]) for x in ts)
        sa["effective_memory_gb_s"] = float(f"{eff:.6g}")
        sa["pct_of_t4_peak_bandwidth"] = float(f"{100.0 * eff / val.T4_PEAK_GB_S:.6g}")
        sa["sm_clock_mhz_per_seed"] = [x["sm_clock_mhz"] for x in ts]

    for rival in suite_rivals:
        for metric in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
            ratios = [
                float(t["arms"][rival][metric]) / float(t["arms"]["e38_fused"][metric])
                for t in trials
            ]
            logs = [math.log(r) for r in ratios]
            mean_l = statistics.fmean(logs)
            gm = math.exp(mean_l)
            half = val.T95_DF2 * statistics.stdev(logs) / math.sqrt(len(logs))
            is_primary = metric != val.SECONDARY_METRIC
            bkey = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
            blk_ratios = (
                [
                    float(rb[bkey]) / float(eb[bkey])
                    for t in trials
                    for rb, eb in zip(
                        t["arms"][rival]["blocks"],
                        t["arms"]["e38_fused"]["blocks"],
                        strict=True,
                    )
                ]
                if is_primary
                else []
            )
            boot_src = blk_ratios if blk_ratios else ratios
            lcb95, bci95 = val.bootstrap_geomean_ci(
                boot_src, f"{suite}-M{m}-{rival}-{metric}"
            )
            entry: dict[str, Any] = {
                "per_seed": [float(f"{r:.6g}") for r in ratios],
                "per_block": [float(f"{r:.6g}") for r in blk_ratios]
                if blk_ratios
                else None,
                "geomean": float(f"{gm:.6g}"),
                "min": float(f"{min(ratios):.6g}"),
                "max": float(f"{max(ratios):.6g}"),
                "student_t_ci95": [
                    float(f"{math.exp(mean_l - half):.6g}"),
                    float(f"{math.exp(mean_l + half):.6g}"),
                ],
                "bootstrap_lcb95": float(f"{lcb95:.6g}"),
                "bootstrap_ci95": [
                    float(f"{bci95[0]:.6g}"),
                    float(f"{bci95[1]:.6g}"),
                ],
            }
            if is_primary:
                margin = val.MIN_NOISE_MARGIN
                for t in trials:
                    for name in (rival, "e38_fused"):
                        ba, bb = (float(blk[bkey]) for blk in t["arms"][name]["blocks"])
                        margin = max(margin, ba / bb - 1.0, bb / ba - 1.0)
                call = (
                    "E38_WIN"
                    if (lcb95 > 1.0 and gm >= 1.0 + margin and min(ratios) > 1.0)
                    else (
                        "E38_LOSS"
                        if (
                            bci95[1] < 1.0
                            and gm <= 1.0 / (1.0 + margin)
                            and max(ratios) < 1.0
                        )
                        else "TIE"
                    )
                )
                entry["noise_margin"] = float(f"{margin:.6g}")
                entry["call"] = call
            s_cell["e38_vs"][rival][metric] = entry

    for arm_name in val.SUITE_ARMS["layer_64k"]:
        a32 = doc["summary"]["layer_32k"][str(m)]["arms"][arm_name]
        a64 = doc["summary"]["layer_64k"][str(m)]["arms"][arm_name]
        doc["scaling_64k_vs_32k"][str(m)][arm_name] = {
            "wall_ms_64k_over_32k": float(
                f"{a64['wall_ms']['mean'] / a32['wall_ms']['mean']:.6g}"
            ),
            "event_ms_64k_over_32k": float(
                f"{a64['event_ms']['mean'] / a32['event_ms']['mean']:.6g}"
            ),
            "mj_per_tok_64k_over_32k": float(
                f"{a64['mj_per_tok_32L']['mean'] / a32['mj_per_tok_32L']['mean']:.6g}"
            ),
            "clock_adj_ms_64k_over_32k": float(
                f"{a64[val.SECONDARY_METRIC]['mean'] / a32[val.SECONDARY_METRIC]['mean']:.6g}"
            ),
            "tok_s_retention_64k_over_32k": float(
                f"{a64['tok_s_32L'] / a32['tok_s_32L']:.6g}"
            ),
        }

    calls = [
        (
            s,
            mv,
            riv,
            met,
            doc["summary"][s][str(mv)]["e38_vs"][riv][met]["call"],
        )
        for s in val.SUITES
        for mv in val.M_SWEEP
        for riv in val.SUITE_RIVALS[s]
        for met in val.PRIMARY_METRICS
    ]
    e37_lat = [
        c for c in calls if c[2] == "e37_fused" and c[3] in ("wall_ms", "event_ms")
    ]
    e37_32k = [c for c in e37_lat if c[0] == "layer_32k"]
    e37_64k = [c for c in e37_lat if c[0] == "layer_64k"]
    others = [c for c in calls if c[2] != "e37_fused"]

    w32 = sum(c[-1] == "E38_WIN" for c in e37_32k)
    l32 = sum(c[-1] == "E38_LOSS" for c in e37_32k)
    w64 = sum(c[-1] == "E38_WIN" for c in e37_64k)
    l64 = sum(c[-1] == "E38_LOSS" for c in e37_64k)
    tot_w, tot_l = w32 + w64, l32 + l64
    other_all_win = all(c[-1] == "E38_WIN" for c in others)

    doc["verdict_reasons"] = [
        f"vs e37_fused latency: 32k={w32}/10 win ({l32} loss), 64k={w64}/10 win ({l64} loss)",
        f"vs E36/FP16 rivals: {sum(c[-1] == 'E38_WIN' for c in others)}/{len(others)} win",
    ]
    if doc["correctness_failures"]:
        doc["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    elif tot_l == 0 and w32 == len(e37_32k) and w64 >= 6 and other_all_win:
        doc["verdict"] = "E38_BEATS_E37"
    elif other_all_win and ((tot_l == 0 and tot_w >= 0) or tot_w > tot_l):
        doc["verdict"] = "E38_PARTIAL_OR_PARITY"
    else:
        doc["verdict"] = "E37_REMAINS_CHAMPION"


def _run_cli(
    args: list[str],
    cwd: pathlib.Path,
    *py_flags: str,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.PIPE,
) -> subprocess.CompletedProcess[str]:
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, "-B", *py_flags, str(VALIDATOR_PATH), *args],
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
        text=True,
        check=False,
        timeout=180,
    )


def _extract_reproducibility_manifest_snippet() -> str:
    text = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    match = re.search(
        r"python3 -B -O - <<'EOF'\n(.*?)\nEOF",
        text,
        flags=re.DOTALL,
    )
    assert match is not None, "Manifest snippet missing from REPRODUCIBILITY.md"
    return match.group(1)


def _stage_fake_bundle(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, dict[str, Any]]:
    fake_root = tmp_path / "repo"
    fake_bundle = fake_root / BUNDLE
    (fake_bundle / "receipts").mkdir(parents=True)
    (fake_bundle / "scripts").mkdir(parents=True)
    (fake_root / "src" / "silicon_research").mkdir(parents=True)
    shutil.copy2(RECEIPT_PATH, fake_bundle / "receipts" / RECEIPT_NAME)
    shutil.copy2(SCRIPT_PATH, fake_bundle / "scripts" / SCRIPT_NAME)
    shutil.copy2(
        VALIDATOR_PATH,
        fake_root / "src" / "silicon_research" / VALIDATOR_PATH.name,
    )
    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    _write_json(fake_bundle / "BUNDLE_MANIFEST.json", manifest)
    return fake_bundle, manifest


# ---------------------------------------------------------------- hygiene & self-test
def test_validator_contains_no_assert_statements() -> None:
    """Ensure python3 -O cannot strip any validation or safety check."""
    tree = ast.parse(
        VALIDATOR_PATH.read_text(encoding="utf-8"), filename=str(VALIDATOR_PATH)
    )
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"{VALIDATOR_PATH} has assert statements on lines {asserts}"


def test_bundled_script_cpu_self_test_passes_offline(tmp_path: pathlib.Path) -> None:
    done = subprocess.run(
        [sys.executable, "-B", str(SCRIPT_PATH), "--self-test"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    assert payload["self_test"] == "PASS"
    assert payload["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert payload["w4_lop3_unpack"]["pass"] is True
    assert payload["w4_lop3_unpack"]["exact"] == 128
    assert payload["w4_lop3_unpack"]["wrong_bias_exact"] == 0
    assert payload["int8_unpack"]["pass"] is True
    assert payload["int8_unpack"]["exact"] == 1024
    assert payload["swizzle_bank_conflicts"]["pass"] is True
    assert payload["fwht128_warp_shuffle"]["pass"] is True
    assert payload["rmsnorm_warp_split"]["pass"] is True
    assert payload["decide_fail_closed"]["pass"] is True


# ---------------------------------------------------------------- positive control
def test_positive_control_bundled_e38_passes_honest_partial_or_parity_and_64k(
    bundled_report: dict[str, Any],
) -> None:
    report = bundled_report
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
    assert "E38_VS_E37_PARITY_UNDER_70W_POWER_CAP" in report["flags"]
    assert "BURN_IN_DID_NOT_REACH_STEADY_TEMPERATURE" in report["flags"]
    assert "SW_POWER_CAP_OBSERVED_270_OF_270_BLOCKS" in report["flags"]
    assert report["mode"] == "OFFLINE_RECEIPT_VERIFICATION"
    assert report["live_gpu_activation"] is False
    assert report["fleet_watt_credit_w"] == 0.0
    assert report["speculative_watt_credit_w"] == 0.0

    dig = report["digests"]
    assert dig["receipt_file_sha256"] == val.EXPECTED_RECEIPT_FILE_SHA256
    assert dig["receipt_sha256"] == val.EXPECTED_RECEIPT_SHA256
    assert dig["script_sha256"] == val.EXPECTED_SCRIPT_SHA256
    assert dig["script_verified_on_disk"] is True
    assert dig["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert dig["cuda_source_verified_from_script"] is True

    env = report["envelope"]
    assert env["simulation_only"] is False
    assert env["fleet_watt_credit_w"] == 0.0
    assert env["status"] == "COMPLETE"
    assert env["receipt_verdict"] == "E38_PARTIAL_OR_PARITY"
    assert env["derived_receipt_verdict"] == "E38_PARTIAL_OR_PARITY"

    assert report["hardware"]["power_limit_w"] == 70.0

    kern = report["kernels"]
    assert kern["num_sm"] == 40
    assert kern["ptxas_entries_checked"] == 39
    assert kern["ptxas_zero_spill_entries"] == 39
    assert kern["total_spill_bytes"] == 0
    assert kern["total_stack_bytes"] == 0
    assert kern["all_kernels_local_bytes_zero"] is True
    assert kern["runtime_kernels_checked"] == 31
    assert kern["runtime_zero_local_bytes_kernels"] == 31
    assert kern["e36_runtime_kernels"] == 5
    assert kern["e37_runtime_kernels"] == 14
    assert kern["e38_runtime_kernels"] == 12
    assert kern["e38_runtime_zero_local_bytes_kernels"] == 12

    ctrl = report["controls"]
    assert ctrl["positive_controls_pass"] is True
    assert ctrl["e37_w4_lop3_unpack_exact"] == 128
    assert ctrl["e37_w4_lop3_unpack_wrong_bias_exact"] == 0
    assert ctrl["e36_int8_unpack_exact"] == 1024
    assert ctrl["e36_int8_unpack_wrong_bias_exact"] == 0
    assert ctrl["pre_timing_arm_checks"] == 135
    assert ctrl["pre_timing_direct_checks"] == 30
    assert ctrl["pre_timing_component_checks"] == 90
    assert ctrl["negative_controls_total"] == 75
    assert ctrl["negative_controls_rejected"] == 75
    assert ctrl["min_component_w4_cosine"] >= val.MIN_COMPONENT_COSINE
    assert ctrl["min_fwht128_cosine"] >= val.MIN_COMPONENT_COSINE
    assert ctrl["min_rmsnorm_cosine"] >= val.MIN_RMSNORM_COSINE
    assert ctrl["min_e38_vs_e37_direct_cosine"] >= val.MIN_DIRECT_COSINE

    fp = report["memory_footprint"]
    assert fp["layer_64k"]["e38_fused"]["projected_32L_gib"] == pytest.approx(
        7.4146, abs=0.002
    )
    assert fp["layer_64k"]["e38_fused"]["fits_16gb_t4_32L_est"] is True
    assert fp["layer_64k"]["fp16_gqa_shared"]["fits_16gb_t4_32L_est"] is False
    assert fp["layer_64k"]["fp16_baseline"]["fits_16gb_t4_32L_est"] is False

    perf = report["performance"]
    assert perf["total_blocks"] == 270
    assert perf["total_arm_trials"] == 135
    assert perf["total_timed_iterations"] == 72477
    assert perf["measurement_temp_c_min"] == 75.0
    assert perf["measurement_temp_c_max"] == 81.0
    assert perf["primary_cells_total"] == 105
    assert perf["rival_non_e37_cells_total"] == 75
    assert perf["rival_non_e37_wins"] == 75
    assert perf["rival_non_e37_ties"] == 0
    assert perf["rival_non_e37_losses"] == 0
    assert perf["min_rival_non_e37_bootstrap_lcb95"] >= 1.289865
    assert perf["min_rival_non_e37_3seed_27_bootstrap_lcb95"] >= 1.295302
    assert perf["min_rival_non_e37_student_t_ci95_lo"] >= 1.236386
    assert perf["raw_counter_energy_wins_vs_rivals"] == 25
    assert perf["raw_counter_energy_total_vs_rivals"] == 25
    assert perf["raw_counter_energy_sensitivity_non_wins_vs_rivals"] == []
    assert perf["vs_e37_primary_cells_total"] == 30
    assert perf["vs_e37_primary_losses"] == 0
    assert perf["vs_e37_primary_ties"] == 30
    assert perf["max_trial_wall_vs_event_gap_pct"] < val.MAX_WALL_VS_EVENT_GAP_PCT
    assert perf["max_block_wall_vs_event_gap_pct"] < val.MAX_WALL_VS_EVENT_GAP_PCT

    sc64 = perf["scaling_64k_summary"]
    assert sc64["e38_64k_wall_ms_min"] == pytest.approx(1.3306, abs=0.002)
    assert sc64["e38_64k_wall_ms_max"] == pytest.approx(2.1591, abs=0.002)
    assert sc64["e38_64k_tok_s_32l_min"] == pytest.approx(23.5, abs=0.2)
    assert sc64["e38_64k_tok_s_32l_max"] == pytest.approx(231.6, abs=0.2)
    assert sc64["e38_tok_s_retention_min"] >= 0.70
    assert sc64["e38_tok_s_retention_max"] >= 0.75

    cells = {
        (c["suite"], c["M"], c["rival"], c["metric"]): c for c in perf["primary_cells"]
    }
    assert len(cells) == 105
    assert cells[("layer_64k", 1, "fp16_baseline", "wall_ms")][
        "geomean"
    ] == pytest.approx(15.6849, abs=0.005)
    assert cells[("layer_64k", 16, "fp16_gqa_shared", "wall_ms")][
        "geomean"
    ] == pytest.approx(2.9688, abs=0.005)
    assert cells[("layer_32k", 2, "e36_int8", "wall_ms")]["geomean"] == pytest.approx(
        1.7583, abs=0.005
    )
    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")


# ---------------------------------------------------------------- digest, script & AST tamper
def test_tampered_receipt_self_seal_and_digest_pins_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc = _fresh(bundled_doc)
    doc["notes"].append("tampered")
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(doc)
    assert exc.value.code == "DIGEST_MISMATCH"

    with pytest.raises(val.ValidationError) as exc_file:
        val.validate_receipt(
            bundled_doc,
            receipt_file_sha256="0" * 64,
            expected_receipt_file_sha256=val.EXPECTED_RECEIPT_FILE_SHA256,
        )
    assert exc_file.value.code == "RECEIPT_FILE_SHA256_MISMATCH"

    with pytest.raises(val.ValidationError) as exc_seal:
        val.validate_receipt(bundled_doc, expected_receipt_sha256="f" * 64)
    assert exc_seal.value.code == "EXPECTED_DIGEST_MISMATCH"


def test_tampered_script_and_cuda_source_fail_closed(
    bundled_doc: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    tampered_script = tmp_path / "e38_tampered.py"
    tampered_script.write_text(
        SCRIPT_PATH.read_text(encoding="utf-8") + "\n# tampered\n",
        encoding="utf-8",
    )
    script_sha, cuda_sha, _ = val.load_script_digests(tampered_script)
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(
            bundled_doc,
            script_sha256_actual=script_sha,
            cuda_source_sha256_actual=cuda_sha,
        )
    assert exc.value.code == "SCRIPT_SHA256_MISMATCH"

    original = SCRIPT_PATH.read_text(encoding="utf-8")
    modified = original.replace(
        "// OPERATION SILICON E38 KERNELS:",
        "// OPERATION SILICON E38 TAMPERED:",
        1,
    )
    assert modified != original
    tampered_cuda = tmp_path / "e38_cuda_tampered.py"
    tampered_cuda.write_text(modified, encoding="utf-8")
    script_sha2, cuda_sha2, _ = val.load_script_digests(tampered_cuda)

    doc = _fresh(bundled_doc)
    doc["script_sha256"] = script_sha2
    doc = _reseal(doc)
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_receipt(
            doc,
            script_sha256_actual=script_sha2,
            cuda_source_sha256_actual=cuda_sha2,
        )
    assert exc2.value.code == "CUDA_SOURCE_SHA256_MISMATCH"


def test_script_without_cuda_src_or_non_literal_fails_closed(
    tmp_path: pathlib.Path,
) -> None:
    bad1 = tmp_path / "no_cuda.py"
    bad1.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc1:
        val.load_script_digests(bad1)
    assert exc1.value.code == "CUDA_SRC_MISSING"

    bad2 = tmp_path / "non_literal.py"
    bad2.write_text('CUDA_SRC = "a" + "b"\n', encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc2:
        val.load_script_digests(bad2)
    assert exc2.value.code == "CUDA_SRC_NOT_LITERAL"


@pytest.mark.parametrize(
    ("snippet", "expected_code"),
    [
        ('CUDA_SRC = "good"\nCUDA_SRC = "evil"\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nCUDA_SRC += "evil"\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nCUDA_SRC: str = "evil"\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nif True:\n    CUDA_SRC = "evil"\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nx = (CUDA_SRC := "evil")\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\ndel CUDA_SRC\n', "CUDA_SRC_REBOUND"),
        (
            'CUDA_SRC = "good"\ndef f():\n    global CUDA_SRC\n    return CUDA_SRC\n',
            "CUDA_SRC_REBOUND",
        ),
        (
            'CUDA_SRC = "good"\ndef outer():\n    def inner():\n        nonlocal CUDA_SRC\n',
            "CUDA_SRC_REBOUND",
        ),
        ('CUDA_SRC = "good"\ndef CUDA_SRC():\n    pass\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nclass CUDA_SRC:\n    pass\n', "CUDA_SRC_REBOUND"),
        (
            'CUDA_SRC = "good"\ndef f(CUDA_SRC):\n    return CUDA_SRC\n',
            "CUDA_SRC_REBOUND",
        ),
        ('CUDA_SRC = "good"\nf = lambda CUDA_SRC: CUDA_SRC\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nimport os as CUDA_SRC\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nimport CUDA_SRC.sub\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nfrom os import path as CUDA_SRC\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nfrom os import *\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\ntype CUDA_SRC = str\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\ndef f[CUDA_SRC]():\n    pass\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\ndef f[**CUDA_SRC]():\n    pass\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\ndef f[*CUDA_SRC]():\n    pass\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nclass C[CUDA_SRC]:\n    pass\n', "CUDA_SRC_REBOUND"),
        (
            'CUDA_SRC = "good"\ntype A[CUDA_SRC] = list[CUDA_SRC]\n',
            "CUDA_SRC_REBOUND",
        ),
        ('CUDA_SRC = "good"\nfor CUDA_SRC in [1]:\n    pass\n', "CUDA_SRC_REBOUND"),
        (
            'CUDA_SRC = "good"\nwith open("x") as CUDA_SRC:\n    pass\n',
            "CUDA_SRC_REBOUND",
        ),
        (
            'CUDA_SRC = "good"\ntry:\n    pass\nexcept Exception as CUDA_SRC:\n    pass\n',
            "CUDA_SRC_REBOUND",
        ),
        (
            'CUDA_SRC = "good"\nmatch [1, 2]:\n    case CUDA_SRC:\n        pass\n',
            "CUDA_SRC_REBOUND",
        ),
        (
            'CUDA_SRC = "good"\nmatch [1, 2]:\n    case [*CUDA_SRC]:\n        pass\n',
            "CUDA_SRC_REBOUND",
        ),
        (
            'CUDA_SRC = "good"\nmatch {"a": 1}:\n    case {**CUDA_SRC}:\n        pass\n',
            "CUDA_SRC_REBOUND",
        ),
        ('CUDA_SRC = "good"\nobj.CUDA_SRC = "evil"\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\ndel obj.CUDA_SRC\n', "CUDA_SRC_REBOUND"),
        ('CUDA_SRC = "good"\nTAG = "CUDA_SRC"\n', "CUDA_SRC_DYNAMIC_REF"),
        (
            'CUDA_SRC = "good"\nglobals()["CUDA_SRC"] = "evil"\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nglobals()["CUDA" + "_SRC"] = "evil"\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nglobals().update({"a": "b"})\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nglobals().popitem()\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nglobals().__ior__({"a": "b"})\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ng = globals()\ng["a"] = "b"\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nfn = globals\nfn()["a"] = "b"\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nl = locals()\nl["a"] = "b"\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nv = vars()\nv["a"] = "b"\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ndict.__setitem__(globals(), "a", "b")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ndict.update(globals(), {"a": "b"})\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nimport __main__\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nfrom __main__ import x\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport operator\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nfrom operator import setitem\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nimport builtins\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nfrom importlib import import_module\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nfrom sys import _getframe\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nimport sys\nsys._getframe(0)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport sys\nsys.modules["__main__"]\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nM = "__main__"\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nobj.__setattr__("a", 1)\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nobj.__delattr__("a")\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nsetattr(object, "x", 1)\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ndelattr(object, "x")\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ns = setattr\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nexec("x = 1")\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nfn = getattr(obj, name)\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ng = getattr\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\ngetattr(globals(), "__setitem__")("a", "b")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ngetattr(obj, "__setattr__")("a", 1)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\ndef f():\n    lib = ctypes.CDLL("x")\n    sigs = {"ok": 1}\n    for name, _ in sigs.items():\n        getattr(lib, name)()\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ndef f(not_cdll):\n    sigs = {"ok": 1}\n    for name, _ in sigs.items():\n        fn = getattr(not_cdll, name)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
    ],
)
def test_cuda_src_rebinding_and_mutation_attacks_fail_closed(
    tmp_path: pathlib.Path, snippet: str, expected_code: str
) -> None:
    bad = tmp_path / "rebind.py"
    bad.write_text(snippet, encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc:
        val.load_script_digests(bad)
    assert exc.value.code == expected_code


def test_cuda_src_safe_readonly_lookups_main_guard_and_cdll_loop_permitted(
    tmp_path: pathlib.Path,
) -> None:
    ok = tmp_path / "safe.py"
    ok.write_text(
        "import ctypes\n"
        'CUDA_SRC = "good"\n'
        'PATH = globals().get("__file__")\n'
        "def bind(so):\n"
        "    lib = ctypes.CDLL(so)\n"
        '    sigs = {"e38_init": [ctypes.c_int]}\n'
        "    for name, args in sigs.items():\n"
        "        fn = getattr(lib, name)\n"
        "        fn.argtypes = args\n"
        "class Box:\n"
        "    def items_iter(self):\n"
        "        return list(vars(self).values())\n"
        'if __name__ == "__main__":\n'
        "    pass\n",
        encoding="utf-8",
    )
    _, cuda_sha, _ = val.load_script_digests(ok)
    assert cuda_sha == hashlib.sha256(b"good").hexdigest()


# ---------------------------------------------------------------- NaN / Inf / 1e400 / strict JSON / bool-as-int
@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e400", "1e999"])
def test_non_finite_json_tokens_fail_closed(token: str) -> None:
    raw = f'{{"x": {token}}}'.encode()
    with pytest.raises(val.ValidationError) as exc:
        val.parse_receipt(raw)
    assert exc.value.code == "NON_FINITE"


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_in_memory_non_finite_float_fails_closed(
    bundled_doc: dict[str, Any], bad_val: float
) -> None:
    doc = _fresh(bundled_doc)
    doc["trials"]["layer_64k"]["16"][0]["arms"]["e38_fused"]["wall_ms"] = bad_val
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(doc)
    assert exc.value.code == "NOT_CANONICAL"


def test_duplicate_json_key_utf8_depth_size_surrogate_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    with pytest.raises(val.ValidationError) as exc_dup:
        val.parse_receipt(b'{"a": 1, "a": 2}')
    assert exc_dup.value.code == "DUPLICATE_KEY"

    with pytest.raises(val.ValidationError) as exc_utf8:
        val.parse_receipt(b"\xff\xfe")
    assert exc_utf8.value.code == "BAD_UTF8"

    deep = ("[" * (val.MAX_DEPTH + 2) + "]" * (val.MAX_DEPTH + 2)).encode()
    with pytest.raises(val.ValidationError) as exc_depth:
        val.parse_receipt(deep)
    assert exc_depth.value.code == "TOO_DEEP"

    with pytest.raises(val.ValidationError) as exc_big:
        val.parse_receipt(b" " * (val.MAX_BYTES + 1))
    assert exc_big.value.code == "TOO_LARGE"

    doc = _fresh(bundled_doc)
    doc["notes"].append("bad \ud800 surrogate")
    with pytest.raises(val.ValidationError) as exc_sur:
        val.validate_receipt(doc)
    assert exc_sur.value.code == "LONE_SURROGATE"


@pytest.mark.parametrize(
    ("mutator_name", "expected_code"),
    [
        ("credit_false", "SCHEMA"),
        ("model_m_bool", "SCHEMA"),
        ("seeds_bool", "SEED_MISMATCH"),
        ("cc_bool", "SCHEMA"),
        ("iters_bool", "SCHEMA"),
        ("ptxas_stack_bool", "SCHEMA"),
        ("local_bytes_bool", "SCHEMA"),
        ("unpack_wrong_bool", "SCHEMA"),
        ("cosine_bool", "SCHEMA"),
        ("peak_vram_bool", "SCHEMA"),
    ],
)
def test_bool_as_int_injection_fails_closed(
    bundled_doc: dict[str, Any], mutator_name: str, expected_code: str
) -> None:
    doc = _fresh(bundled_doc)
    if mutator_name == "credit_false":
        doc["fleet_watt_credit_w"] = False
    elif mutator_name == "model_m_bool":
        doc["model_config"]["M"] = [True, 2, 4, 8, 16]
    elif mutator_name == "seeds_bool":
        doc["protocol"]["seeds"] = [True, 137, 2026]
    elif mutator_name == "cc_bool":
        doc["hardware"]["compute_capability"] = [7, True]
    elif mutator_name == "iters_bool":
        doc["trials"]["layer_32k"]["1"][0]["arms"]["e38_fused"]["blocks"][0][
            "iters"
        ] = True
    elif mutator_name == "ptxas_stack_bool":
        sym = next(iter(doc["nvcc_build"]["ptxas"]))
        doc["nvcc_build"]["ptxas"][sym]["stack_bytes"] = False
    elif mutator_name == "local_bytes_bool":
        kname = next(iter(doc["kernel_facts"]["e38_fused_kernels"]))
        doc["kernel_facts"]["e38_fused_kernels"][kname]["local_bytes"] = False
    elif mutator_name == "unpack_wrong_bool":
        doc["positive_controls"]["e37_w4_lop3_unpack_wrong_bias_exact"] = False
    elif mutator_name == "cosine_bool":
        doc["trials"]["layer_64k"]["1"][0]["arms"]["e38_fused"]["correctness"][
            "cosine"
        ] = True
    elif mutator_name == "peak_vram_bool":
        doc["peak_vram_allocated_gib"] = True
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(_reseal(doc))
    assert exc.value.code == expected_code


@pytest.mark.parametrize("credit", [0.1, 15.0, -0.5])
def test_nonzero_fleet_watt_credit_and_extra_credit_field_fail_closed(
    bundled_doc: dict[str, Any], credit: float
) -> None:
    doc = _fresh(bundled_doc)
    doc["fleet_watt_credit_w"] = credit
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(_reseal(doc))
    assert exc.value.code == "WATT_CREDIT_CLAIMED"

    doc2 = _fresh(bundled_doc)
    doc2["speculative_watt_credit_w"] = 0.0
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_receipt(_reseal(doc2))
    assert exc2.value.code == "WATT_CREDIT_CLAIMED"


# ---------------------------------------------------------------- summary, scaling, footprint & verdicts
@pytest.mark.parametrize("forged_call", ["TIE", "E38_LOSS"])
def test_forged_summary_call_fails_closed(
    bundled_doc: dict[str, Any], forged_call: str
) -> None:
    doc = _fresh(bundled_doc)
    doc["summary"]["layer_64k"]["16"]["e38_vs"]["fp16_gqa_shared"]["wall_ms"][
        "call"
    ] = forged_call
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(_reseal(doc))
    assert exc.value.code == "FABRICATED_SUMMARY"


def test_forged_geomean_lcb_scaling_footprint_and_verdict_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc1 = _fresh(bundled_doc)
    doc1["summary"]["layer_32k"]["8"]["e38_vs"]["e36_int8"]["wall_ms"]["geomean"] = 9.9
    with pytest.raises(val.ValidationError) as exc1:
        val.validate_receipt(_reseal(doc1))
    assert exc1.value.code == "FABRICATED_SUMMARY"

    doc2 = _fresh(bundled_doc)
    doc2["summary"]["layer_64k"]["4"]["e38_vs"]["fp16_baseline"]["wall_ms"][
        "bootstrap_lcb95"
    ] = 99.0
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_receipt(_reseal(doc2))
    assert exc2.value.code == "FABRICATED_SUMMARY"

    doc3 = _fresh(bundled_doc)
    doc3["scaling_64k_vs_32k"]["16"]["e38_fused"]["tok_s_retention_64k_over_32k"] = 0.99
    with pytest.raises(val.ValidationError) as exc3:
        val.validate_receipt(_reseal(doc3))
    assert exc3.value.code == "FABRICATED_SUMMARY"

    doc4 = _fresh(bundled_doc)
    doc4["memory_footprint"]["layer_64k"]["e38_fused"]["projected_32L_gib"] = 3.0
    with pytest.raises(val.ValidationError) as exc4:
        val.validate_receipt(_reseal(doc4))
    assert exc4.value.code == "DERIVED_MISMATCH"

    doc5 = _fresh(bundled_doc)
    doc5["verdict"] = "E38_BEATS_E37"
    with pytest.raises(val.ValidationError) as exc5:
        val.validate_receipt(_reseal(doc5))
    assert exc5.value.code == "VERDICT_MISMATCH"


def test_genuine_loss_vs_e37_holds_fail_closed(bundled_doc: dict[str, Any]) -> None:
    doc = _fresh(bundled_doc)
    for t in doc["trials"]["layer_32k"]["1"]:
        for b in t["arms"]["e38_fused"]["blocks"]:
            b["wall_ms"] = 1.10
            b["event_ms"] = 1.10
    _recompute_cell_from_blocks(doc, "layer_32k", 1)
    assert doc["verdict"] == "E37_REMAINS_CHAMPION"

    report = val.validate_receipt(_reseal(doc))
    assert report["verdict"] == "HOLD"
    assert "PERFORMANCE_LOSS_VS_E37" in report["holds"]
    assert "RECEIPT_VERDICT_NOT_QUALIFYING" in report["holds"]


def test_genuine_non_win_vs_e36_rival_holds_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc = _fresh(bundled_doc)
    for b in doc["trials"]["layer_32k"]["1"][0]["arms"]["e38_fused"]["blocks"]:
        b["wall_ms"] = 1.30
        b["event_ms"] = 1.30
    _recompute_cell_from_blocks(doc, "layer_32k", 1)

    report = val.validate_receipt(_reseal(doc))
    assert report["verdict"] == "HOLD"
    assert report["performance"]["rival_non_e37_wins"] < 75
    assert "PERFORMANCE_NOT_75_OF_75_RIVAL_WINS" in report["holds"]


def test_genuine_e38_beats_e37_passes(bundled_doc: dict[str, Any]) -> None:
    doc = _fresh(bundled_doc)
    for suite in val.SUITES:
        for m in val.M_SWEEP:
            for t in doc["trials"][suite][str(m)]:
                for b in t["arms"]["e38_fused"]["blocks"]:
                    b["wall_ms"] = float(f"{b['wall_ms'] * 0.85:.6g}")
                    b["event_ms"] = float(f"{b['event_ms'] * 0.85:.6g}")
            _recompute_cell_from_blocks(doc, suite, m)
    assert doc["verdict"] == "E38_BEATS_E37"

    report = val.validate_receipt(_reseal(doc))
    assert report["verdict"] == "PASS"
    assert report["envelope"]["derived_receipt_verdict"] == "E38_BEATS_E37"
    assert report["performance"]["vs_e37_headline_32k_wins"] == 10
    assert report["performance"]["vs_e37_headline_64k_wins"] == 10
    assert report["performance"]["rival_non_e37_wins"] == 75


def test_omitted_and_duplicated_trial_m_seed_block_order_and_gates_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc_miss = _fresh(bundled_doc)
    doc_miss["trials"]["layer_64k"]["8"].pop()
    with pytest.raises(val.ValidationError) as exc_miss:
        val.validate_receipt(_reseal(doc_miss))
    assert exc_miss.value.code == "MISSING_SEED"

    doc_extra = _fresh(bundled_doc)
    doc_extra["trials"]["layer_64k"]["8"].append(
        copy.deepcopy(doc_extra["trials"]["layer_64k"]["8"][0])
    )
    with pytest.raises(val.ValidationError) as exc_extra:
        val.validate_receipt(_reseal(doc_extra))
    assert exc_extra.value.code == "SEED_MISMATCH"

    doc_dup = _fresh(bundled_doc)
    t1 = doc_dup["trials"]["layer_32k"]["2"][1]
    t1["seed"] = 42
    for a in t1["arms"].values():
        a["seed"] = 42
    with pytest.raises(val.ValidationError) as exc_dup:
        val.validate_receipt(_reseal(doc_dup))
    assert exc_dup.value.code == "SEED_MISMATCH"

    doc_m = _fresh(bundled_doc)
    del doc_m["trials"]["layer_32k"]["16"]
    with pytest.raises(val.ValidationError) as exc_m:
        val.validate_receipt(_reseal(doc_m))
    assert exc_m.value.code == "SCHEMA"

    doc_blk = _fresh(bundled_doc)
    doc_blk["trials"]["layer_32k"]["1"][0]["arms"]["e38_fused"]["blocks"].pop()
    with pytest.raises(val.ValidationError) as exc_blk:
        val.validate_receipt(_reseal(doc_blk))
    assert exc_blk.value.code == "SCHEMA"

    doc_ord = _fresh(bundled_doc)
    order = doc_ord["block_order"]["42"]
    order[0], order[1] = order[1], order[0]
    with pytest.raises(val.ValidationError) as exc_ord:
        val.validate_receipt(_reseal(doc_ord))
    assert exc_ord.value.code == "BLOCK_ORDER_MISMATCH"

    doc_gate = _fresh(bundled_doc)
    doc_gate["gates"]["component_w4_equivalence"]["cosine"] = 0.99
    with pytest.raises(val.ValidationError) as exc_gate:
        val.validate_receipt(_reseal(doc_gate))
    assert exc_gate.value.code == "GATE_TAMPERED"

    doc_spgate = _fresh(bundled_doc)
    doc_spgate["gates"]["zero_register_spills"] = False
    with pytest.raises(val.ValidationError) as exc_spgate:
        val.validate_receipt(_reseal(doc_spgate))
    assert exc_spgate.value.code == "GATE_TAMPERED"


# ---------------------------------------------------------------- spills, gap, cosine, power limit & controls
def test_simulation_only_true_holds_and_non_bool_refuses(
    bundled_doc: dict[str, Any],
) -> None:
    doc = _fresh(bundled_doc)
    doc["simulation_only"] = True
    report = val.validate_receipt(_reseal(doc))
    assert report["verdict"] == "HOLD"
    assert "E38_SIMULATED_RECEIPT_IS_NOT_EVIDENCE" in report["holds"]

    for bad_sim in ("false", 0, None):
        doc_bad = _fresh(bundled_doc)
        doc_bad["simulation_only"] = bad_sim
        with pytest.raises(val.ValidationError) as exc:
            val.validate_receipt(_reseal(doc_bad))
        assert exc.value.code == "SCHEMA"


def test_register_spill_stack_local_bytes_and_zero_default_0_enforcement(
    bundled_doc: dict[str, Any],
) -> None:
    first_e38_sym = next(k for k in bundled_doc["nvcc_build"]["ptxas"] if "e38" in k)

    # Unreconciled spill_store > 0 -> DERIVED_MISMATCH
    doc_lie = _fresh(bundled_doc)
    doc_lie["nvcc_build"]["ptxas"][first_e38_sym]["spill_store_bytes"] = 8
    with pytest.raises(val.ValidationError) as exc_lie:
        val.validate_receipt(_reseal(doc_lie))
    assert exc_lie.value.code == "DERIVED_MISMATCH"

    # Zero default-0 enforcement: missing spill/stack fields, missing or renamed PTXAS symbol, or missing runtime kernel -> SCHEMA
    for missing_field in ("stack_bytes", "spill_store_bytes", "spill_load_bytes"):
        doc_mf = _fresh(bundled_doc)
        del doc_mf["nvcc_build"]["ptxas"][first_e38_sym][missing_field]
        with pytest.raises(val.ValidationError) as exc_mf:
            val.validate_receipt(_reseal(doc_mf))
        assert exc_mf.value.code == "SCHEMA"

    doc_miss_sym = _fresh(bundled_doc)
    del doc_miss_sym["nvcc_build"]["ptxas"][first_e38_sym]
    with pytest.raises(val.ValidationError) as exc_ms:
        val.validate_receipt(_reseal(doc_miss_sym))
    assert exc_ms.value.code == "SCHEMA"

    doc_ren_sym = _fresh(bundled_doc)
    doc_ren_sym["nvcc_build"]["ptxas"]["_ZN3e38_renamed_symbolEv"] = doc_ren_sym[
        "nvcc_build"
    ]["ptxas"].pop(first_e38_sym)
    with pytest.raises(val.ValidationError) as exc_ren:
        val.validate_receipt(_reseal(doc_ren_sym))
    assert exc_ren.value.code == "SCHEMA"

    kname = next(iter(bundled_doc["kernel_facts"]["e38_fused_kernels"]))
    doc_miss_rt = _fresh(bundled_doc)
    del doc_miss_rt["kernel_facts"]["e38_fused_kernels"][kname]
    with pytest.raises(val.ValidationError) as exc_rt:
        val.validate_receipt(_reseal(doc_miss_rt))
    assert exc_rt.value.code == "SCHEMA"

    # Runtime local_bytes > 0 unreconciled -> DERIVED_MISMATCH
    doc_loc_lie = _fresh(bundled_doc)
    doc_loc_lie["kernel_facts"]["e38_fused_kernels"][kname]["local_bytes"] = 16
    with pytest.raises(val.ValidationError) as exc_loc:
        val.validate_receipt(_reseal(doc_loc_lie))
    assert exc_loc.value.code == "DERIVED_MISMATCH"


def test_consistent_4byte_spill_and_runtime_local_bytes_render_exact_zero_spill_counts(
    bundled_doc: dict[str, Any],
) -> None:
    """Consistent 4B spill / 16B stack / runtime local_bytes HOLD receipts must render exact dynamic counts."""
    first_e38_sym = next(k for k in bundled_doc["nvcc_build"]["ptxas"] if "e38" in k)

    # Consistent 4-byte spill_store_bytes receipt -> HOLD with 38/39 (not 39/39)
    doc_spill = _fresh(bundled_doc)
    doc_spill["nvcc_build"]["ptxas"][first_e38_sym]["spill_store_bytes"] = 4
    doc_spill["nvcc_build"]["total_spill_bytes"] = 4
    doc_spill["nvcc_build"]["zero_register_spills"] = False
    doc_spill["correctness_failures"] = ["register spills detected: 4 bytes"]
    doc_spill["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    rep_spill = val.validate_receipt(_reseal(doc_spill))
    assert rep_spill["verdict"] == "HOLD"
    assert "KERNEL_REGISTER_SPILL_DETECTED" in rep_spill["holds"]
    assert rep_spill["kernels"]["ptxas_zero_spill_entries"] == 38
    assert rep_spill["kernels"]["ptxas_entries_checked"] == 39
    summary_spill = val.render_summary(rep_spill)
    md_spill = val.render_markdown(rep_spill)
    assert "38/39 PTXAS entries zero-spill (spills=4B, stack=0B)" in summary_spill
    assert "39/39 PTXAS entries zero-spill" not in summary_spill
    assert "`38/39` PTXAS" in md_spill
    assert "`39/39` PTXAS" not in md_spill

    # Consistent 16-byte stack_bytes receipt -> HOLD with 38/39 (not 39/39)
    doc_stack = _fresh(bundled_doc)
    doc_stack["nvcc_build"]["ptxas"][first_e38_sym]["stack_bytes"] = 16
    doc_stack["nvcc_build"]["total_stack_bytes"] = 16
    doc_stack["nvcc_build"]["zero_register_spills"] = False
    doc_stack["correctness_failures"] = ["register spills detected: 16 bytes"]
    doc_stack["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    rep_stack = val.validate_receipt(_reseal(doc_stack))
    assert rep_stack["verdict"] == "HOLD"
    assert "KERNEL_STACK_FRAME_NONZERO" in rep_stack["holds"]
    assert rep_stack["kernels"]["ptxas_zero_spill_entries"] == 38
    summary_stack = val.render_summary(rep_stack)
    assert "38/39 PTXAS entries zero-spill (spills=0B, stack=16B)" in summary_stack
    assert "39/39 PTXAS entries zero-spill" not in summary_stack

    # Consistent runtime local_bytes > 0 receipt -> HOLD with 30/31 and 11/12
    doc_loc = _fresh(bundled_doc)
    kname = next(iter(doc_loc["kernel_facts"]["e38_fused_kernels"]))
    doc_loc["kernel_facts"]["e38_fused_kernels"][kname]["local_bytes"] = 16
    doc_loc["kernel_facts"]["all_kernels_local_bytes_zero"] = False
    rep_loc = val.validate_receipt(_reseal(doc_loc))
    assert rep_loc["verdict"] == "HOLD"
    assert "KERNEL_LOCAL_BYTES_NONZERO" in rep_loc["holds"]
    assert rep_loc["kernels"]["runtime_zero_local_bytes_kernels"] == 30
    assert rep_loc["kernels"]["runtime_kernels_checked"] == 31
    assert rep_loc["kernels"]["e38_runtime_zero_local_bytes_kernels"] == 11
    summary_loc = val.render_summary(rep_loc)
    md_loc = val.render_markdown(rep_loc)
    assert "30/31 queried runtime kernels" in summary_loc
    assert "31/31 queried runtime kernels" not in summary_loc
    assert "`30/31` Runtime Kernels Zero Spill" in md_loc
    assert "`11/12` Zero `local_bytes`" in md_loc


@pytest.mark.parametrize("bad_power_w", [65.0, 60.0, 75.0, 250.0])
def test_non_70w_power_limit_receipt_holds_and_omits_70w_parity_flag(
    bundled_doc: dict[str, Any], bad_power_w: float, tmp_path: pathlib.Path
) -> None:
    """Resealed non-70 W receipts must never PASS or emit the 70W power-cap parity flag."""
    doc = _fresh(bundled_doc)
    doc["hardware"]["power_limit_w"] = bad_power_w
    resealed = _reseal(doc)
    rep = val.validate_receipt(resealed)
    assert rep["verdict"] == "HOLD"
    assert "POWER_LIMIT_NOT_70W" in rep["holds"]
    assert "E38_VS_E37_PARITY_UNDER_70W_POWER_CAP" not in rep["flags"]
    assert rep["hardware"]["power_limit_w"] == bad_power_w

    summary = val.render_summary(rep)
    assert "POWER_LIMIT_NOT_70W" in summary
    assert "E38_VS_E37_PARITY_UNDER_70W_POWER_CAP" not in summary

    if bad_power_w == 65.0:
        receipt_65w = _write_json(tmp_path / "receipt_65w.json", resealed)
        done = _run_cli(
            ["--receipt", str(receipt_65w), "--no-script", "--format", "summary"],
            tmp_path,
        )
        assert done.returncode == 1
        assert "SILICON E38-RMSNORM-64K HOLD" in done.stdout
        assert "POWER_LIMIT_NOT_70W" in done.stdout
        assert "E38_VS_E37_PARITY_UNDER_70W_POWER_CAP" not in done.stdout


def test_wall_vs_event_gap_over_2pct_and_cosine_failures_hold_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc = _fresh(bundled_doc)
    arm = doc["trials"]["layer_64k"]["4"][0]["arms"]["e38_fused"]
    for b in arm["blocks"]:
        b["wall_ms"] = float(f"{b['event_ms'] * 1.03:.6g}")
    doc["correctness_failures"] = ["wall_vs_event_gap_pct > 2.0%"]
    _recompute_cell_from_blocks(doc, "layer_64k", 4)
    assert doc["verdict"] == "E38_REJECTED_FAIL_CLOSED"

    report = val.validate_receipt(_reseal(doc))
    assert report["verdict"] == "HOLD"
    assert "WALL_VS_EVENT_GAP_EXCEEDS_2PCT" in report["holds"]
    assert "BLOCK_WALL_VS_EVENT_GAP_EXCEEDS_2PCT" in report["holds"]

    doc_comp = _fresh(bundled_doc)
    doc_comp["pre_timing_checks"]["42"]["8"]["component_equivalence"][
        "e38_fused_rmsnorm_swiglu_vs_fp32_w4"
    ]["cosine"] = 0.9995
    doc_comp["correctness_failures"] = ["component cosine below 0.9999"]
    doc_comp["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    rep_comp = val.validate_receipt(_reseal(doc_comp))
    assert rep_comp["verdict"] == "HOLD"
    assert "E38_COMPONENT_W4_COSINE_BELOW_0_9999" in rep_comp["holds"]

    doc_rms = _fresh(bundled_doc)
    doc_rms["pre_timing_checks"]["42"]["8"]["component_equivalence"][
        "standalone_rmsnorm_vs_fp32"
    ]["cosine"] = 0.9999
    doc_rms["correctness_failures"] = ["rmsnorm cosine below 0.99999"]
    doc_rms["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    rep_rms = val.validate_receipt(_reseal(doc_rms))
    assert rep_rms["verdict"] == "HOLD"
    assert "E38_RMSNORM_COSINE_BELOW_0_99999" in rep_rms["holds"]


def test_positive_and_negative_control_tamper_and_failure_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc = _fresh(bundled_doc)
    doc["positive_controls"]["e37_w4_lop3_unpack_exact"] = 127
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(_reseal(doc))
    assert exc.value.code == "DERIVED_MISMATCH"

    doc["positive_controls"]["pass"] = False
    rep_pc = val.validate_receipt(_reseal(doc))
    assert rep_pc["verdict"] == "HOLD"
    assert "POSITIVE_CONTROLS_FAILED" in rep_pc["holds"]

    doc_neg = _fresh(bundled_doc)
    doc_neg["negative_controls"][0]["metrics"] = {
        "finite": True,
        "cosine": 0.99999,
        "cosine_without_residual": 0.99999,
        "max_abs_err": 0.0001,
        "rel_l2_err": 0.0001,
    }
    with pytest.raises(val.ValidationError) as exc_neg:
        val.validate_receipt(_reseal(doc_neg))
    assert exc_neg.value.code == "DERIVED_MISMATCH"

    doc_neg["negative_controls"][0]["rejected"] = False
    doc_neg["correctness_failures"] = ["negative control not rejected"]
    doc_neg["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    rep_neg = val.validate_receipt(_reseal(doc_neg))
    assert rep_neg["verdict"] == "HOLD"
    assert "NEGATIVE_CONTROL_NOT_REJECTED" in rep_neg["holds"]


def test_energy_fallback_per_block_method_and_non_t4_gpu_guards(
    bundled_doc: dict[str, Any],
) -> None:
    doc_fb = _fresh(bundled_doc)
    doc_fb["energy"]["is_fallback"] = True
    rep_fb = val.validate_receipt(_reseal(doc_fb))
    assert rep_fb["verdict"] == "HOLD"
    assert "ENERGY_FALLBACK_USED" in rep_fb["holds"]

    doc_src = _fresh(bundled_doc)
    doc_src["energy"]["source"] = "nvml_power_sampling_FALLBACK"
    with pytest.raises(val.ValidationError) as exc_src:
        val.validate_receipt(_reseal(doc_src))
    assert exc_src.value.code == "DERIVED_MISMATCH"

    for bad_method in ("power_trapezoid", "nvml_power_sampling_FALLBACK"):
        doc_bm = _fresh(bundled_doc)
        arm = doc_bm["trials"]["layer_32k"]["1"][0]["arms"]["e38_fused"]
        arm["blocks"][0]["energy_method"] = bad_method
        arm["energy_methods"] = sorted({b["energy_method"] for b in arm["blocks"]})
        with pytest.raises(val.ValidationError) as exc_bm:
            val.validate_receipt(_reseal(doc_bm))
        assert exc_bm.value.code == "DERIVED_MISMATCH"

    doc_ok = _fresh(bundled_doc)
    arm_ok = doc_ok["trials"]["layer_32k"]["1"][0]["arms"]["e38_fused"]
    arm_ok["blocks"][0]["energy_method"] = "counter_start_end_delta"
    arm_ok["energy_methods"] = sorted({b["energy_method"] for b in arm_ok["blocks"]})
    assert val.validate_receipt(_reseal(doc_ok))["verdict"] == "PASS"

    doc_gpu = _fresh(bundled_doc)
    doc_gpu["hardware"]["gpu_name"] = "NVIDIA A100"
    rep_gpu = val.validate_receipt(_reseal(doc_gpu))
    assert rep_gpu["verdict"] == "HOLD"
    assert "NOT_SM75_TESLA_T4" in rep_gpu["holds"]


def test_correctness_failures_presence_parity_and_multi_seed_hold(
    bundled_doc: dict[str, Any],
) -> None:
    doc_extra = _fresh(bundled_doc)
    doc_extra["correctness_failures"] = ["fabricated failure"]
    doc_extra["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    with pytest.raises(val.ValidationError) as exc_ex:
        val.validate_receipt(_reseal(doc_extra))
    assert exc_ex.value.code == "DERIVED_MISMATCH"

    doc_hid = _fresh(bundled_doc)
    doc_hid["negative_controls"][0]["metrics"] = {
        "finite": True,
        "cosine": 0.99999,
        "cosine_without_residual": 0.99999,
        "max_abs_err": 0.0001,
        "rel_l2_err": 0.0001,
    }
    doc_hid["negative_controls"][0]["rejected"] = False
    doc_hid["correctness_failures"] = []
    with pytest.raises(val.ValidationError) as exc_hid:
        val.validate_receipt(_reseal(doc_hid))
    assert exc_hid.value.code == "DERIVED_MISMATCH"


@pytest.mark.parametrize("bad_seed_count", [2, 3])
def test_multi_seed_honest_failure_holds_without_derived_mismatch(
    bundled_doc: dict[str, Any], bad_seed_count: int
) -> None:
    """Honest 2-seed and 3-seed cosine failures must HOLD, never false DERIVED_MISMATCH."""
    doc = _fresh(bundled_doc)
    for seed_idx in range(bad_seed_count):
        arm = doc["trials"]["layer_64k"]["1"][seed_idx]["arms"]["e38_fused"]
        arm["correctness"]["cosine"] = 0.90
    doc["summary"]["layer_64k"]["1"]["arms"]["e38_fused"]["worst"]["cosine"] = 0.90
    doc["correctness_failures"] = [
        "layer_64k M=1 e38_fused: cosine=0.9 (limit >= 0.995)"
    ]
    doc["verdict"] = "E38_REJECTED_FAIL_CLOSED"
    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "CORRECTNESS_GATES_FAILED" in rep["holds"]


# ---------------------------------------------------------------- CLI, atomic I/O & O_NONBLOCK pipe safety
def test_cli_pinned_summary_json_markdown_and_atomic_out(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    bundled_report: dict[str, Any],
) -> None:
    assert val.main(["--pinned", "--format", "summary"]) == 0
    out = capsys.readouterr()
    assert out.out.startswith(
        "SILICON E38-RMSNORM-64K PASS [OFFLINE_RECEIPT_VERIFICATION] "
        "receipt_verdict=E38_PARTIAL_OR_PARITY\n"
    )
    assert "Paired vs E36/FP16: 75/75 E38_WIN" in out.out
    assert "vs E37: 0 win, 30 tie, 0 loss" in out.out
    assert "Watt credit: fleet 0.0 W, speculative 0.0 W" in out.out
    assert out.err == ""

    out_file = tmp_path / "report.json"
    assert val.main(["--pinned", "--format", "json", "--out", str(out_file)]) == 0
    stdout_json = capsys.readouterr().out
    assert out_file.read_text(encoding="utf-8") == stdout_json
    assert json.loads(stdout_json) == bundled_report

    # Refuse input clobber, hardlink clobber, and symlinks
    receipt_copy = tmp_path / RECEIPT_NAME
    script_copy = tmp_path / SCRIPT_NAME
    shutil.copy2(RECEIPT_PATH, receipt_copy)
    shutil.copy2(SCRIPT_PATH, script_copy)

    assert (
        val.main(
            [
                "--receipt",
                str(receipt_copy),
                "--script",
                str(script_copy),
                "--out",
                str(receipt_copy),
            ]
        )
        == 2
    )
    assert capsys.readouterr().err.startswith("ERROR OUTPUT_CLOBBERS_INPUT: ")

    hardlink = tmp_path / "script_link.py"
    os.link(script_copy, hardlink)
    assert (
        val.main(
            [
                "--receipt",
                str(receipt_copy),
                "--script",
                str(script_copy),
                "--out",
                str(hardlink),
            ]
        )
        == 2
    )
    assert capsys.readouterr().err.startswith("ERROR OUTPUT_CLOBBERS_INPUT: ")

    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    symlink_out = tmp_path / "symlink_out.json"
    symlink_out.symlink_to(victim)
    assert (
        val.main(
            [
                "--receipt",
                str(receipt_copy),
                "--no-script",
                "--out",
                str(symlink_out),
            ]
        )
        == 2
    )
    assert capsys.readouterr().err.startswith("ERROR BAD_OUTPUT: ")
    assert victim.read_text(encoding="utf-8") == "keep"

    symlink_in = tmp_path / "symlink_in.json"
    symlink_in.symlink_to(receipt_copy)
    assert val.main(["--receipt", str(symlink_in), "--no-script"]) == 2
    assert capsys.readouterr().err.startswith("ERROR SYMLINK_REFUSED: ")


@pytest.mark.parametrize(
    "args",
    [
        ["--no-script", "--script", "x.py"],
        ["--unknown"],
        ["--format", "xml"],
    ],
)
def test_cli_usage_errors_exit_2(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert val.main(args) == 2
    assert "usage:" in capsys.readouterr().err


def test_cli_help_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    assert val.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "--pinned" in out
    assert "--format" in out
    assert "--out" in out


class _FullStream(io.StringIO):
    def write(self, text: str) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.parametrize("broken", ["full", "missing", "closed"])
def test_cli_undeliverable_stdout_exits_2_and_retracts_report(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    stream: Any = None
    if broken == "full":
        stream = _FullStream()
    elif broken == "closed":
        stream = io.StringIO()
        stream.close()
    target = tmp_path / "report.json"
    monkeypatch.setattr(sys, "stdout", stream)
    code = val.main(["--pinned", "--format", "summary", "--out", str(target)])
    monkeypatch.undo()
    assert code == 2
    assert not target.exists()


def test_cli_broken_stderr_does_not_change_exit_code(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stderr", _FullStream())
    passed = val.main(["--pinned", "--format", "summary"])
    usage = val.main(["--unknown"])
    monkeypatch.undo()
    assert (passed, usage) == (0, 2)
    assert capsys.readouterr().out.startswith("SILICON E38-RMSNORM-64K PASS ")


def test_cli_subprocess_under_optimized_python_covers_pass_refuse_and_hold(
    bundled_doc: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    ok = _run_cli(["--pinned", "--format", "json"], tmp_path, "-O")
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["verdict"] == "PASS"

    tampered = tmp_path / "tampered.json"
    tampered.write_text(
        RECEIPT_PATH.read_text(encoding="utf-8").replace(
            "E38_PARTIAL_OR_PARITY", "E38_TAMPERED", 1
        ),
        encoding="utf-8",
    )
    bad = _run_cli(
        ["--receipt", str(tampered), "--no-script", "--format", "json"],
        tmp_path,
        "-O",
    )
    assert bad.returncode == 2
    assert json.loads(bad.stdout)["error_code"] == "DIGEST_MISMATCH"

    sim_doc = _fresh(bundled_doc)
    sim_doc["simulation_only"] = True
    sim_path = _write_json(tmp_path / "sim.json", _reseal(sim_doc))
    held = _run_cli(
        ["--receipt", str(sim_path), "--no-script", "--format", "summary"],
        tmp_path,
        "-O",
    )
    assert held.returncode == 1
    assert "SILICON E38-RMSNORM-64K HOLD" in held.stdout
    assert "E38_SIMULATED_RECEIPT_IS_NOT_EVIDENCE" in held.stdout


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_cli_dev_full_stdout_exits_2_and_retracts_report(
    tmp_path: pathlib.Path,
) -> None:
    target = tmp_path / "report.json"
    with open("/dev/full", "w", encoding="utf-8") as full:
        done = _run_cli(
            ["--pinned", "--format", "summary", "--out", str(target)],
            tmp_path,
            stdout=full,
            stderr=subprocess.PIPE,
        )
    assert done.returncode == 2
    assert done.stderr.startswith("ERROR STDOUT: ")
    assert not target.exists()


class _ScriptedRawStream:
    """Deterministic raw byte stream simulating short writes, EAGAIN/None, 0, or flush failure."""

    def __init__(self, plan: list[int | None], *, fail_flush: bool = False) -> None:
        self._plan = list(plan)
        self._fail_flush = fail_flush
        self.received = bytearray()
        self.flushed = False

    def write(self, b: memoryview) -> int | None:
        if not self._plan:
            self.received.extend(b)
            return len(b)
        step = self._plan.pop(0)
        if step is None or step <= 0:
            return step
        n = min(step, len(b))
        self.received.extend(b[:n])
        return n

    def flush(self) -> None:
        if self._fail_flush:
            raise BlockingIOError(errno.EAGAIN, "flush would block")
        self.flushed = True


def test_cli_write_all_bytes_handles_short_writes_and_fails_closed_on_none_zero_or_flush() -> (
    None
):
    ok_raw = _ScriptedRawStream([3, 4, 100])
    val._write_all_bytes(ok_raw, b"hello world!")
    assert bytes(ok_raw.received) == b"hello world!"
    assert ok_raw.flushed is True

    for plan, fail_flush in (
        ([None], False),
        ([2, None], False),
        ([0], False),
        ([100], True),
    ):
        bad_raw = _ScriptedRawStream(plan, fail_flush=fail_flush)
        with pytest.raises(OSError, match="stdout write failed or would block"):
            val._write_all_bytes(bad_raw, b"hello")


def _fill_pipe_nonblocking(w_fd: int) -> int:
    """Pre-fill a non-blocking pipe write fd until BlockingIOError and return bytes written."""
    os.set_blocking(w_fd, False)
    total = 0
    chunk = b"x" * 4096
    for payload in (chunk, b"x"):
        while True:
            try:
                total += os.write(w_fd, payload)
            except BlockingIOError:
                break
    return total


@pytest.mark.parametrize("py_flags", [("-u",), ("-O", "-u")])
@pytest.mark.parametrize("fmt", ["summary", "json"])
def test_cli_unbuffered_nonblocking_pipe_exits_2_retracts_out_and_working_pipe_passes(
    tmp_path: pathlib.Path, py_flags: tuple[str, ...], fmt: str
) -> None:
    """End-to-end subprocess regression under python3 -B -u and -B -O -u on O_NONBLOCK pipes."""
    # 1. Completely full O_NONBLOCK pipe: FileIO.write returns None -> exit 2 & retract --out
    target_full = tmp_path / f"full_{fmt}_{'_'.join(py_flags)}.json"
    r_fd, w_fd = os.pipe()
    try:
        prefilled = _fill_pipe_nonblocking(w_fd)
        assert prefilled > 0
        done_full = _run_cli(
            ["--pinned", "--format", fmt, "--out", str(target_full)],
            tmp_path,
            *py_flags,
            stdout=w_fd,
            stderr=subprocess.PIPE,
        )
        os.set_blocking(r_fd, False)
        drained = bytearray()
        while True:
            try:
                data = os.read(r_fd, 65536)
            except BlockingIOError:
                break
            if not data:
                break
            drained.extend(data)
    finally:
        os.close(r_fd)
        os.close(w_fd)

    assert done_full.returncode == 2
    assert done_full.stderr.startswith("ERROR STDOUT: ")
    assert not target_full.exists()
    assert len(drained) == prefilled

    # 2. Partially full O_NONBLOCK pipe (only 256 B free -> short write then None) -> exit 2 & retract --out
    target_partial = tmp_path / f"partial_{fmt}_{'_'.join(py_flags)}.json"
    r_fd2, w_fd2 = os.pipe()
    try:
        _fill_pipe_nonblocking(w_fd2)
        assert len(os.read(r_fd2, 256)) == 256
        done_partial = _run_cli(
            ["--pinned", "--format", fmt, "--out", str(target_partial)],
            tmp_path,
            *py_flags,
            stdout=w_fd2,
            stderr=subprocess.PIPE,
        )
    finally:
        os.close(r_fd2)
        os.close(w_fd2)

    assert done_partial.returncode == 2
    assert done_partial.stderr.startswith("ERROR STDOUT: ")
    assert not target_partial.exists()

    # 3. Positive control: normal working pipe delivers exit 0 & full report bytes
    target_ok = tmp_path / f"ok_{fmt}_{'_'.join(py_flags)}.json"
    r_ok, w_ok = os.pipe()
    received = bytearray()

    def _drain_reader(fd: int) -> None:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            received.extend(chunk)

    reader = threading.Thread(target=_drain_reader, args=(r_ok,), daemon=True)
    reader.start()
    try:
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                *py_flags,
                str(VALIDATOR_PATH),
                "--pinned",
                "--format",
                fmt,
                "--out",
                str(target_ok),
            ],
            cwd=tmp_path,
            env=env,
            stdout=w_ok,
            stderr=subprocess.PIPE,
        )
        os.close(w_ok)
        w_ok = -1
        _, err_bytes = proc.communicate(timeout=180)
        rc = proc.returncode
    finally:
        if w_ok >= 0:
            os.close(w_ok)
        reader.join(timeout=30)
        os.close(r_ok)

    assert rc == 0, err_bytes.decode("utf-8", errors="replace")
    assert err_bytes == b""
    assert target_ok.exists()
    out_bytes = target_ok.read_bytes()
    parsed_out = json.loads(out_bytes.decode("utf-8"))
    assert parsed_out["verdict"] == "PASS"
    if fmt == "json":
        assert bytes(received) == out_bytes
        assert len(received) > 40000
    else:
        expected_summary = (val.render_summary(parsed_out) + "\n").encode("utf-8")
        assert bytes(received) == expected_summary
        assert b"SILICON E38-RMSNORM-64K PASS" in received
        assert b"39/39 PTXAS entries zero-spill" in received


# ---------------------------------------------------------------- docs, bounds & manifest snippet
def test_reproducibility_markdown_tables_and_readme_match_validator(
    bundled_report: dict[str, Any],
) -> None:
    repro = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    generated_md = val.render_markdown(bundled_report)
    for line in generated_md.splitlines():
        if line.strip():
            assert line in repro, (
                f"Missing validator markdown line in REPRODUCIBILITY.md: {line!r}"
            )

    bundle_readme = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8")
    for needle in (
        "E38_PARTIAL_OR_PARITY",
        "75/75",
        "39/39",
        "31/31",
        "0.9512",
        "1.3306",
        "2.1591",
        "23.5–231.6 tok/s",
        "15.6849×",
        "30.769×",
        "7.41 GiB",
        "70.1%–75.7%",
    ):
        assert needle in bundle_readme, needle


def test_all_ge_lower_bounds_are_mathematically_le_unrounded_minima(
    bundled_doc: dict[str, Any], bundled_report: dict[str, Any]
) -> None:
    """Every ``>=`` sensitivity lower bound in docs/manifest/CAVEATS must be <= exact minimum."""
    exact_min_lcb_blk = math.inf
    exact_min_27_blk = math.inf
    exact_min_t_lo_blk = math.inf
    exact_min_27_raw = math.inf
    exact_min_t_lo_raw = math.inf

    for suite in val.SUITES:
        for m in val.M_SWEEP:
            trials = bundled_doc["trials"][suite][str(m)]
            by_arm_metric: dict[tuple[str, str], list[float]] = {}
            for arm in val.SUITE_ARMS[suite]:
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

            for rival in val.SUITE_RIVALS[suite]:
                if rival == "e37_fused":
                    continue
                for metric in val.PRIMARY_METRICS:
                    blk_key = (
                        "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
                    )
                    blk_ratios = [
                        float(rb[blk_key]) / float(eb[blk_key])
                        for trial in trials
                        for rb, eb in zip(
                            trial["arms"][rival]["blocks"],
                            trial["arms"]["e38_fused"]["blocks"],
                            strict=True,
                        )
                    ]
                    lcb6, _ = val.bootstrap_geomean_ci(
                        blk_ratios, f"{suite}-M{m}-{rival}-{metric}"
                    )
                    exact_min_lcb_blk = min(exact_min_lcb_blk, lcb6)

                    for use_raw, ratios in (
                        (
                            False,
                            [
                                r_val / e_val
                                for r_val, e_val in zip(
                                    by_arm_metric[(rival, metric)],
                                    by_arm_metric[("e38_fused", metric)],
                                    strict=True,
                                )
                            ],
                        ),
                        (
                            True,
                            [
                                float(t["arms"][rival][metric])
                                / float(t["arms"]["e38_fused"][metric])
                                for t in trials
                            ],
                        ),
                    ):
                        logs = [math.log(r) for r in ratios]
                        mean_log = sum(logs) / len(logs)
                        sd_log = (
                            sum((x - mean_log) ** 2 for x in logs) / (len(logs) - 1)
                        ) ** 0.5
                        half = val.T95_DF2 * sd_log / math.sqrt(len(logs))
                        t_lo = math.exp(mean_log - half)
                        b27 = val._exact_3seed_27_bootstrap_lcb95(ratios)
                        if use_raw:
                            exact_min_t_lo_raw = min(exact_min_t_lo_raw, t_lo)
                            exact_min_27_raw = min(exact_min_27_raw, b27)
                        else:
                            exact_min_t_lo_blk = min(exact_min_t_lo_blk, t_lo)
                            exact_min_27_blk = min(exact_min_27_blk, b27)

    exact_min_27 = min(exact_min_27_blk, exact_min_27_raw)
    exact_min_t_lo = min(exact_min_t_lo_blk, exact_min_t_lo_raw)

    perf = bundled_report["performance"]
    assert round(exact_min_lcb_blk, 6) == perf["min_rival_non_e37_bootstrap_lcb95"]
    assert (
        round(exact_min_27_blk, 6) == perf["min_rival_non_e37_3seed_27_bootstrap_lcb95"]
    )
    assert round(exact_min_t_lo_blk, 6) == perf["min_rival_non_e37_student_t_ci95_lo"]

    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    root_b10_text = "\n".join(
        line
        for line in root_readme.splitlines()
        if line.startswith("| **10** |") or "Bundle 10" in line
    )
    sources = {
        "CAVEATS": "\n".join(val.CAVEATS),
        "BUNDLE_MANIFEST.json": manifest["cross_references"][
            "statistical_and_rounding_disclosure"
        ],
        "REPRODUCIBILITY.md": (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text("utf-8"),
        "10 README.md": (BUNDLE_DIR / "README.md").read_text("utf-8"),
        "root README.md": root_b10_text,
    }
    ge_pat = re.compile(r">=\s*([0-9]+\.[0-9]+)[x×]")
    for label, text in sources.items():
        bounds = [float(match.group(1)) for match in ge_pat.finditer(text)]
        assert len(bounds) >= 3, f"{label} missing >= sensitivity bounds: {bounds!r}"
        boot27_bounds = [b for b in bounds if b > 1.292]
        boot6_bounds = [b for b in bounds if 1.27 < b <= 1.292]
        t_bounds = [b for b in bounds if b <= 1.27]
        assert boot27_bounds, f"{label} missing 3-seed 27-resample >= bound"
        assert boot6_bounds, f"{label} missing 6-block 10k-boot >= bound"
        assert t_bounds, f"{label} missing Student-t >= bound"
        for b in boot6_bounds:
            assert b <= exact_min_lcb_blk, (
                f"{label} 6-block LCB95 bound {b} exceeds exact min {exact_min_lcb_blk:.12f}"
            )
        for b in boot27_bounds:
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
        assert ok.stdout.startswith("OK: Bundle 10")
        assert "75/75 rival wins" in ok.stdout
        assert "0 E37 losses" in ok.stdout

    fake_bundle, manifest = _stage_fake_bundle(tmp_path)

    for mutation, mut_fn, needle in (
        (
            "bad_receipt_sha",
            lambda m: m["raw_receipts"][0].__setitem__("sha256", "0" * 64),
            "sha256 mismatch",
        ),
        (
            "bad_embedded_seal",
            lambda m: m["raw_receipts"][0].__setitem__(
                "embedded_receipt_sha256", "a" * 64
            ),
            "embedded receipt_sha256 mismatch",
        ),
        (
            "bad_script_sha",
            lambda m: m["companion_benchmark"].__setitem__("sha256", "b" * 64),
            "benchmark script mismatch",
        ),
        (
            "bad_analyzer_sha",
            lambda m: m["companion_analyzer"].__setitem__("sha256", "f" * 64),
            "analyzer mismatch",
        ),
    ):
        bad = copy.deepcopy(manifest)
        mut_fn(bad)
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
            assert res.returncode != 0, f"{mutation} passed under {flags}"
            assert "OK:" not in res.stdout
            assert needle in res.stderr, res.stderr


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
        ("flipped_rival_win_receipt", "non-win cell"),
        ("loss_vs_e37_receipt", "loss vs e37_fused"),
        ("sim_only_receipt", "simulation_only must be false"),
        ("watt_credit_receipt", "fleet_watt_credit_w must be 0.0"),
        ("wrong_verdict_receipt", "unexpected receipt verdict"),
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
            '"nvcc_compile_s": 7.083', '"nvcc_compile_s": 1e400', 1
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
        if mutation == "flipped_rival_win_receipt":
            doc["summary"]["layer_64k"]["16"]["e38_vs"]["fp16_gqa_shared"]["wall_ms"][
                "call"
            ] = "TIE"
        elif mutation == "loss_vs_e37_receipt":
            doc["summary"]["layer_32k"]["1"]["e38_vs"]["e37_fused"]["wall_ms"][
                "call"
            ] = "E38_LOSS"
        elif mutation == "sim_only_receipt":
            doc["simulation_only"] = True
        elif mutation == "watt_credit_receipt":
            doc["fleet_watt_credit_w"] = 5.0
        else:
            doc["verdict"] = "E38_BEATS_E37"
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
    bundled_report: dict[str, Any],
) -> None:
    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("utf-8"))
    assert manifest["bundle_id"] == "BUNDLE-10-CLOUD-T4-E38-FUSED-RMSNORM-64K"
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
        == "src/silicon_research/sm75_e38_rmsnorm_64k_validator.py"
    )
    assert analyzer["bytes"] == len(ana_raw)
    assert analyzer["sha256"] == hashlib.sha256(ana_raw).hexdigest()

    hm = manifest["headline_verified_metrics"]
    assert hm["verdict"] == "E38_PARTIAL_OR_PARITY"
    assert hm["simulation_only"] is False
    assert hm["fleet_watt_credit_w"] == 0.0
    assert hm["rival_non_e37_wins"] == 75
    assert hm["rival_non_e37_cells_total"] == 75
    assert hm["vs_e37_primary_losses"] == 0
    assert hm["total_blocks"] == 270
    assert hm["total_timed_iterations"] == 72477
    assert hm["layer_32k_by_m"]["1"]["e38_wall_ms"] == 0.9512
    assert hm["layer_64k_by_m"]["1"]["e38_wall_ms"] == 1.3306
    assert hm["layer_64k_by_m"]["1"]["wall_vs_fp16_base_x"] == 15.6849
    assert hm["layer_64k_by_m"]["16"]["e38_tok_s_32L"] == 231.6
    assert hm["memory_footprint_32l_gib"]["layer_64k_e38_fused"] == 7.4146

    for doc in manifest["bundle_documents"]:
        assert (BUNDLE_DIR / doc).is_file()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert BUNDLE in opsec.BUNDLES
    assert len(opsec.BUNDLES) >= 10
    for name in opsec.BUNDLES:
        assert f"](./{name}/)" in readme, name
    row10 = next(line for line in readme.splitlines() if line.startswith("| **10** |"))
    for needle in (
        "75/75",
        "E38_PARTIAL_OR_PARITY",
        "15.6849×",
        "23.5–231.6 tok/s",
        "7.41 GiB",
        "39/39",
        "31/31",
    ):
        assert needle in row10, needle
    assert bundled_report["verdict"] == "PASS"


# ---------------------------------------------------------------- OPSEC hygiene
def test_bundle10_validator_and_tests_pass_opsec_and_zero_internal_refs(
    bundled_doc: dict[str, Any],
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
        re.compile(r"\bO1\d{3}\b"),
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
    assert not hits, f"OPSEC or internal-reference hits in Bundle 10: {hits[:10]}"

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
