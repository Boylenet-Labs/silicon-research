"""Hermetic offline adversarial tests for Bundle 11's SILICON E39 validator.

Covers:
  * Zero-assert hygiene and docstring accuracy on the validator module (python3 -B -O safe).
  * Bundled verbatim benchmark script offline CPU --self-test.
  * Positive control against the bundled live Tesla T4 receipt + script (all 4 pinned
    SHA-256 digests, Rademacher mask, 70.0 W power limit, 46/46 PTXAS + 30/30 runtime
    zero-spill kernels, positive/pre-timing/negative controls, 4-dist accuracy + rotation
    ablations + 8/8 dequant equiv with exact max rel_l2 0.00032623 <= 0.000327, exact
    per-length top-8 softmax mass ranges 90.6-94.2% / 83.7-88.7% / 73.2-80.7%, 720 blocks,
    360 trials, 255,784 timed iters, 30/30 full-layer & 28/30 attn WIN vs E38 with 0
    losses, 90/90 WIN vs FP16 for both K4V4 and K8V4 -> E39_K4V4_FULL_WIN PASS, 128K
    7.602 GiB = 50.68% of reported 15,360 MiB / 15.0 GiB T4 VRAM).
  * Exhaustive hardened AST lint guard tests: CUDA_SRC rebinding/shadowing/PEP 695,
    f_globals, f_locals, __traceback__, tb_frame, gi_frame, pickle, ctypes.pythonapi,
    ctypes-shadowing, gc-shadowing/attribute access, MatchClass attribute extraction,
    and docstring/string CUDA_SRC reference & __doc__ mutation checks.
  * Strict JSON, NaN/Inf/1e400/1e999, duplicate-key, bool-as-int, watt-credit, zero-default-0
    spills + dynamic {zero}/{total} HOLD rendering in summary & markdown, 70.0 +- 0.5 W
    power-limit pin, accuracy/ablation/dequant/summary/scaling/footprint/verdict tampering,
    genuine loss vs E38, multi-seed honest HOLD parity, and per-block energy_method checks.
  * CLI contract: immutably locked --archived/--pinned rejecting all --expected-* and path
    overrides (exit 2), atomic --out clobber/symlink refusal, _write_all_bytes short/None/0/
    flush handling, and end-to-end O_NONBLOCK full/partial/working pipe tests under both
    python3 -B -u and python3 -B -O -u with atomic --out retraction.
  * Public Bundle 11 synchronization: verbatim REPRODUCIBILITY.md markdown tables, README
    layer_128k cell parity, scientific precision invariants, mathematical <= verification of
    every >= lower bound against exact unrounded minima, zero-assert -B -O manifest snippet
    adversarial suite (including 1e400), manifest/README/inventory integrity, and strict
    OPSEC/zero-internal-refs scan.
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

from silicon_research import e39_fwht_int4_kv_128k_validator as val

BUNDLE = "11_colab_t4_signfwht_int4_kv_128k_e39"
BUNDLE_DIR = REPO_ROOT / BUNDLE
RECEIPT_NAME = "e39_fwht_int4_kv_and_128k_t4_receipt.json"
SCRIPT_NAME = "e39_fwht_int4_kv_and_128k_t4.py"
RECEIPT_PATH = BUNDLE_DIR / "receipts" / RECEIPT_NAME
SCRIPT_PATH = BUNDLE_DIR / "scripts" / SCRIPT_NAME
VALIDATOR_PATH = SRC_DIR / "silicon_research" / "e39_fwht_int4_kv_128k_validator.py"
RECEIPT_BYTES = 1585400
SCRIPT_BYTES = 210135


@pytest.fixture(scope="module")
def bundled_doc() -> dict[str, Any]:
    doc, file_sha, _ = val.load_receipt(RECEIPT_PATH)
    assert file_sha == val.EXPECTED_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def bundled_report() -> dict[str, Any]:
    return val.validate_bundled_e39(REPO_ROOT)


def _fresh(base: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(base)


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = val.canonical_sha256(out, "receipt_sha256")
    return out


def _write_json(path: pathlib.Path, doc: dict[str, Any]) -> pathlib.Path:
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def _paired_entry(
    trials: list[dict[str, Any]],
    suite: str,
    m: int,
    cand: str,
    rival: str,
    metric: str,
) -> dict[str, Any]:
    ratios = [
        float(t["arms"][rival][metric]) / float(t["arms"][cand][metric]) for t in trials
    ]
    logs = [math.log(r) for r in ratios]
    mean_l = statistics.fmean(logs)
    gm = math.exp(mean_l)
    half = val.T95_DF2 * statistics.stdev(logs) / math.sqrt(len(logs))
    is_primary = metric != val.SECONDARY_METRIC
    bkey = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
    blk_ratios = (
        [
            float(rb[bkey]) / float(cb[bkey])
            for t in trials
            for rb, cb in zip(
                t["arms"][rival]["blocks"],
                t["arms"][cand]["blocks"],
                strict=True,
            )
        ]
        if is_primary
        else []
    )
    boot_src = blk_ratios if blk_ratios else ratios
    lcb95, bci95 = val.bootstrap_geomean_ci(
        boot_src, f"{suite}-M{m}-{cand}-{rival}-{metric}"
    )
    entry: dict[str, Any] = {
        "per_seed": [float(f"{r:.6g}") for r in ratios],
        "per_block": [float(f"{r:.6g}") for r in blk_ratios] if blk_ratios else None,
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
            for name in (rival, cand):
                ba, bb = (float(blk[bkey]) for blk in t["arms"][name]["blocks"])
                margin = max(margin, ba / bb - 1.0, bb / ba - 1.0)
        call = (
            "WIN"
            if (lcb95 > 1.0 and gm >= 1.0 + margin and min(ratios) > 1.0)
            else (
                "LOSS"
                if (bci95[1] < 1.0 and gm <= 1.0 / (1.0 + margin) and max(ratios) < 1.0)
                else "TIE"
            )
        )
        entry["noise_margin"] = float(f"{margin:.6g}")
        entry["call"] = call
    return entry


def _recompute_verdict(doc: dict[str, Any]) -> None:
    calls = [
        (
            s,
            mv,
            cand,
            riv,
            met,
            doc["summary"][s][str(mv)]["comparisons"][cand][riv][met]["call"],
        )
        for s in val.SUITES
        for mv in val.M_SWEEP
        for cand in val.E39_CANDIDATES
        for riv in val.RIVALS_FOR_E39
        for met in val.PRIMARY_METRICS
    ]

    def _tallies(cand: str, rival: str, prefix: str) -> tuple[int, int]:
        sub = [
            c
            for c in calls
            if c[2] == cand
            and c[3] == rival
            and c[0].startswith(prefix)
            and c[4] in ("wall_ms", "event_ms")
        ]
        return sum(c[-1] == "WIN" for c in sub), sum(c[-1] == "LOSS" for c in sub)

    k4_a_w, k4_a_l = _tallies("e39_k4v4_int4", "e38_int8_kv", "attn_")
    k4_l_w, k4_l_l = _tallies("e39_k4v4_int4", "e38_int8_kv", "layer_")
    k8_a_w, k8_a_l = _tallies("e39_k8v4_hybrid", "e38_int8_kv", "attn_")
    k8_l_w, k8_l_l = _tallies("e39_k8v4_hybrid", "e38_int8_kv", "layer_")
    k4_fp16 = all(
        c[-1] == "WIN"
        for c in calls
        if c[2] == "e39_k4v4_int4"
        and c[3] == "fp16_gqa_shared"
        and c[4] in ("wall_ms", "event_ms")
    )
    k8_fp16 = all(
        c[-1] == "WIN"
        for c in calls
        if c[2] == "e39_k8v4_hybrid"
        and c[3] == "fp16_gqa_shared"
        and c[4] in ("wall_ms", "event_ms")
    )
    ts = doc["accuracy_stress_suite"]["tier_summary"]
    k4_acc = bool(ts["e39_k4v4_int4"]["passes_high_fidelity_4bit_0995"]) and bool(
        ts["e39_k4v4_int4"]["passes_stress_competing_0990"]
    )
    k8_acc = bool(ts["e39_k8v4_hybrid"]["passes_high_fidelity_4bit_0995"]) and bool(
        ts["e39_k8v4_hybrid"]["passes_stress_competing_0990"]
    )

    if doc["correctness_failures"]:
        doc["verdict"] = "E39_REJECTED_FAIL_CLOSED"
    elif (
        k4_acc
        and k4_a_l == 0
        and k4_l_l == 0
        and k4_a_w >= 24
        and k4_l_w >= 20
        and k4_fp16
    ):
        doc["verdict"] = "E39_K4V4_FULL_WIN"
    elif (
        (not k4_acc)
        and k8_acc
        and k8_a_l == 0
        and k8_l_l == 0
        and k8_a_w >= 20
        and k8_l_w >= 16
        and k8_fp16
    ):
        doc["verdict"] = "E39_K8V4_HYBRID_CHAMPION_K4V4_ACCURACY_LIMITED"
    elif (k4_a_l == 0 and k4_l_l == 0 and k4_a_w >= 16 and k4_fp16) or (
        k8_a_l == 0 and k8_l_l == 0 and k8_a_w >= 16 and k8_fp16
    ):
        doc["verdict"] = "E39_SPEED_WIN_WITH_4BIT_ACCURACY_TRADEOFF"
    elif (k4_a_w + k4_l_w > k4_a_l + k4_l_l) or (k8_a_w + k8_l_w > k8_a_l + k8_l_l):
        doc["verdict"] = "E39_PARTIAL_OR_PARITY"
    else:
        doc["verdict"] = "E38_REMAINS_CHAMPION"


def _recompute_cell_from_blocks(doc: dict[str, Any], suite: str, m: int) -> None:
    """Consistently recompute trial, summary, scaling, bootstrap, and verdict fields."""
    trials = doc["trials"][suite][str(m)]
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
    for arm_name in val.ALL_ARMS:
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

    for cand in val.E39_CANDIDATES:
        for rival in val.RIVALS_FOR_E39:
            for metric in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
                s_cell["comparisons"][cand][rival][metric] = _paired_entry(
                    trials, suite, m, cand, rival, metric
                )
    for metric in val.PRIMARY_METRICS:
        s_cell["comparisons"]["k4v4_vs_k8v4"][metric] = _paired_entry(
            trials, suite, m, "e39_k4v4_int4", "e39_k8v4_hybrid", metric
        )

    for kind in ("attn", "layer"):
        for arm_name in val.ALL_ARMS:
            w32 = doc["summary"][f"{kind}_32k"][str(m)]["arms"][arm_name]["wall_ms"][
                "mean"
            ]
            w64 = doc["summary"][f"{kind}_64k"][str(m)]["arms"][arm_name]["wall_ms"][
                "mean"
            ]
            w128 = doc["summary"][f"{kind}_128k"][str(m)]["arms"][arm_name]["wall_ms"][
                "mean"
            ]
            row: dict[str, float] = {
                "wall_ms_32k": float(f"{w32:.6g}"),
                "wall_ms_64k": float(f"{w64:.6g}"),
                "wall_ms_128k": float(f"{w128:.6g}"),
                "ratio_64k_over_32k": float(f"{w64 / w32:.6g}"),
                "ratio_128k_over_32k": float(f"{w128 / w32:.6g}"),
                "ratio_128k_over_64k": float(f"{w128 / w64:.6g}"),
            }
            if kind == "layer":
                for tag in ("32k", "64k", "128k"):
                    aw = doc["summary"][f"attn_{tag}"][str(m)]["arms"][arm_name][
                        "wall_ms"
                    ]["mean"]
                    lw = doc["summary"][f"layer_{tag}"][str(m)]["arms"][arm_name][
                        "wall_ms"
                    ]["mean"]
                    row[f"attn_share_pct_{tag}"] = float(f"{100.0 * aw / lw:.6g}")
            doc["context_scaling"][kind][str(m)][arm_name] = row

    _recompute_verdict(doc)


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


# ---------------------------------------------------------------- hygiene, docstring & self-test
def test_validator_contains_no_assert_statements_and_accurate_docstring() -> None:
    """Ensure python3 -O strips nothing and the module docstring is complete and precise."""
    src = VALIDATOR_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(VALIDATOR_PATH))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"{VALIDATOR_PATH} has assert statements on lines {asserts}"

    doc = ast.get_docstring(tree)
    assert doc is not None and len(doc) > 200
    for needle in (
        "f_globals",
        "f_locals",
        "__traceback__",
        "tb_frame",
        "pickle",
        "ctypes.pythonapi",
        "MatchClass",
        "50.68%",
        "15,360 MiB",
        "<= 0.000327",
        "0.00032623",
        "empirically observed",
        "83.7-88.7%",
        "73.2-80.7%",
    ):
        assert needle in doc, f"Validator docstring missing {needle!r}"
    for forbidden in (
        "<50%",
        "< 50%",
        "<= 0.000326",
        "information-theoretic",
        "universal absence",
    ):
        assert forbidden not in doc.lower(), f"Stale phrase {forbidden!r} in docstring"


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
    assert payload["int8_unpack"]["pass"] is True
    assert payload["int4_kv_pack_unpack_bijection"]["exact"] == 4096
    assert payload["int4_swizzle_bank_conflicts"]["pass"] is True
    assert payload["sign_fwht128_warp_shuffle"]["pass"] is True
    assert payload["asym_k4v4_attention_algebra"]["pass"] is True
    assert payload["decide_fail_closed"]["pass"] is True


# ---------------------------------------------------------------- positive control
def test_positive_control_bundled_e39_passes_k4v4_full_win(
    bundled_report: dict[str, Any],
) -> None:
    report = bundled_report
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
    assert "BURN_IN_DID_NOT_REACH_STEADY_TEMPERATURE" in report["flags"]
    assert "SW_POWER_CAP_OBSERVED_707_OF_720_BLOCKS" in report["flags"]
    assert (
        "SINGLE_BLOCK_WALL_VS_EVENT_GAP_EXCEEDS_2PCT_6_OF_720_BLOCKS"
        in (report["flags"])
    )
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
    assert dig["rademacher_mask_u32"] == list(val.EXPECTED_RADEMACHER_MASK_U32)

    env = report["envelope"]
    assert env["simulation_only"] is False
    assert env["fleet_watt_credit_w"] == 0.0
    assert env["status"] == "COMPLETE"
    assert env["receipt_verdict"] == "E39_K4V4_FULL_WIN"
    assert env["derived_receipt_verdict"] == "E39_K4V4_FULL_WIN"

    hw = report["hardware"]
    assert hw["gpu_name"] == "Tesla T4"
    assert hw["memory_total_mib"] == 15360
    assert hw["power_limit_w"] == pytest.approx(70.0, abs=0.1)

    kern = report["kernels"]
    assert kern["num_sm"] == 40
    assert kern["ptxas_entries_checked"] == 46
    assert kern["ptxas_zero_spill_entries"] == 46
    assert kern["total_spill_bytes"] == 0
    assert kern["total_stack_bytes"] == 0
    assert kern["all_kernels_local_bytes_zero"] is True
    assert kern["runtime_kernels_checked"] == 30
    assert kern["runtime_zero_local_kernels"] == 30

    ctrl = report["controls"]
    assert ctrl["positive_controls_pass"] is True
    assert ctrl["e39_kv4_tile_pack_unpack_exact"] == 4096
    assert ctrl["e37_w4_lop3_unpack_exact"] == 128
    assert ctrl["e36_int8_unpack_exact"] == 1024
    assert ctrl["pre_timing_arm_checks"] == 360
    assert ctrl["negative_controls_total"] == 90
    assert ctrl["negative_controls_rejected"] == 90

    top8 = ctrl["pre_timing_top8_softmax_mass_by_length"]
    assert top8["32k"]["min_pct"] == pytest.approx(90.6454, abs=0.05)
    assert top8["32k"]["max_pct"] == pytest.approx(94.2363, abs=0.05)
    assert top8["64k"]["min_pct"] == pytest.approx(83.7135, abs=0.05)
    assert top8["64k"]["max_pct"] == pytest.approx(88.7192, abs=0.05)
    assert top8["128k"]["min_pct"] == pytest.approx(73.1722, abs=0.05)
    assert top8["128k"]["max_pct"] == pytest.approx(80.7244, abs=0.05)

    acc = ctrl["accuracy_stress_suite"]
    assert acc["kernel_dequant_equiv_checks"] == 8
    assert acc["kernel_dequant_equiv_max_rel_l2"] == pytest.approx(0.00032623, abs=1e-8)
    assert acc["kernel_dequant_equiv_max_rel_l2"] <= 0.000327
    assert acc["kernel_dequant_equiv_max_rel_l2"] > 0.000326
    assert acc["ablation_norot_k4v4_hard_cosine"] < 0.990
    assert acc["ablation_plain_fwht_k4v4_outlier_cosine"] < 0.995
    assert acc["k8v4_vs_k4v4_logit_protection_ratio"][
        "llama_hard_competing_needles"
    ] == pytest.approx(16.843, abs=0.05)
    assert (
        acc["tier_summary"]["e39_k4v4_int4"]["passes_strict_near_lossless_0998"]
        is False
    )
    assert (
        acc["tier_summary"]["e39_k8v4_hybrid"]["passes_strict_near_lossless_0998"]
        is False
    )
    assert (
        acc["tier_summary"]["e39_k4v4_int4"]["passes_high_fidelity_4bit_0995"] is True
    )
    assert acc["tier_summary"]["e39_k4v4_int4"]["passes_stress_competing_0990"] is True

    fp128 = report["memory_footprint"]["context_128k"]
    assert fp128["e39_k4v4_int4"]["kv_32L_gib"] == pytest.approx(4.25, abs=0.001)
    assert fp128["e39_k4v4_int4"]["projected_32L_total_gib"] == pytest.approx(
        7.6021, abs=0.002
    )
    assert fp128["e39_k4v4_int4"]["pct_of_reported_t4_vram"] == pytest.approx(
        50.6803, abs=0.01
    )
    assert fp128["e39_k4v4_int4"]["fits_16gb_t4_32L_est"] is True
    assert fp128["fp16_gqa_shared"]["fits_16gb_t4_32L_est"] is False

    perf = report["performance"]
    assert perf["total_blocks"] == 720
    assert perf["total_arm_trials"] == 360
    assert perf["total_timed_iterations"] == 255784
    assert perf["primary_cells_total"] == 360
    assert perf["secondary_cells_total"] == 120
    assert perf["direct_k4v4_vs_k8v4_cells_total"] == 90
    assert perf["k4v4_vs_e38_attn_lat_wins"] == 28
    assert perf["k4v4_vs_e38_attn_lat_losses"] == 0
    assert perf["k4v4_vs_e38_layer_lat_wins"] == 30
    assert perf["k4v4_vs_e38_layer_lat_losses"] == 0
    assert perf["k8v4_vs_e38_attn_lat_wins"] == 24
    assert perf["k8v4_vs_e38_layer_lat_wins"] == 17
    assert perf["k4v4_vs_fp16_primary_wins"] == 90
    assert perf["k8v4_vs_fp16_primary_wins"] == 90
    assert perf["raw_counter_energy_wins_vs_fp16_k4v4"] == 30
    assert perf["raw_counter_energy_wins_vs_fp16_k8v4"] == 30
    assert perf["raw_counter_energy_sensitivity_non_wins_vs_fp16"] == []
    assert perf["min_k4v4_vs_fp16_bootstrap_lcb95"] >= 3.38142
    assert perf["min_k8v4_vs_fp16_bootstrap_lcb95"] >= 3.36003
    assert perf["min_k4v4_vs_e38_layer_bootstrap_lcb95"] >= 1.06895
    assert perf["min_k4v4_vs_e38_attn_win_bootstrap_lcb95"] >= 1.11505
    assert perf["max_trial_wall_vs_event_gap_pct"] < val.MAX_WALL_VS_EVENT_GAP_PCT

    sc128 = perf["scaling_128k_summary"]
    assert sc128["k4v4_128k_layer_wall_ms_min"] == pytest.approx(1.3562, abs=0.002)
    assert sc128["k4v4_32k_layer_m16_tok_s_32l"] == pytest.approx(431.6, abs=0.2)
    assert sc128["k4v4_64k_layer_m16_tok_s_32l"] == pytest.approx(300.3, abs=0.2)
    assert sc128["k4v4_128k_layer_tok_s_32l_max"] == pytest.approx(200.5, abs=0.2)

    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")


# ---------------------------------------------------------------- digest, mask, script & AST lint guard
def test_tampered_receipt_self_seal_file_pin_and_rademacher_mask_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc = _fresh(bundled_doc)
    doc["notes"].append("tampered")
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(doc)
    assert exc.value.code == "DIGEST_MISMATCH"

    with pytest.raises(val.ValidationError) as exc_f:
        val.validate_receipt(
            bundled_doc,
            receipt_file_sha256="0" * 64,
            expected_receipt_file_sha256=val.EXPECTED_RECEIPT_FILE_SHA256,
        )
    assert exc_f.value.code == "RECEIPT_FILE_SHA256_MISMATCH"

    with pytest.raises(val.ValidationError) as exc_s:
        val.validate_receipt(bundled_doc, expected_receipt_sha256="f" * 64)
    assert exc_s.value.code == "EXPECTED_DIGEST_MISMATCH"

    doc_rad = _fresh(bundled_doc)
    doc_rad["rademacher_mask_u32"] = ["0x0", "0x0", "0x0", "0x0"]
    with pytest.raises(val.ValidationError) as exc_rad:
        val.validate_receipt(_reseal(doc_rad))
    assert exc_rad.value.code == "RADEMACHER_MASK_MISMATCH"


def test_tampered_script_and_cuda_source_fail_closed(
    bundled_doc: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    tampered_script = tmp_path / "e39_tampered.py"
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
        "// VERBATIM E36/E37/E38 CORE PRIMITIVES",
        "// TAMPERED E39 KERNEL HEADER",
        1,
    )
    assert modified != original
    cuda_tampered = tmp_path / "e39_cuda_tampered.py"
    cuda_tampered.write_text(modified, encoding="utf-8")
    t_script_sha, t_cuda_sha, _ = val.load_script_digests(cuda_tampered)

    doc = _fresh(bundled_doc)
    doc["script_sha256"] = t_script_sha
    doc = _reseal(doc)
    with pytest.raises(val.ValidationError) as exc_c:
        val.validate_receipt(
            doc,
            script_sha256_actual=t_script_sha,
            cuda_source_sha256_actual=t_cuda_sha,
        )
    assert exc_c.value.code == "CUDA_SOURCE_SHA256_MISMATCH"


def test_script_without_cuda_src_or_non_literal_or_bare_docstring_fails_closed(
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

    bad3 = tmp_path / "docstring_only.py"
    bad3.write_text('"""only a module docstring"""\n', encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc3:
        val.load_script_digests(bad3)
    assert exc3.value.code == "CUDA_SRC_MISSING"


@pytest.mark.parametrize(
    ("snippet", "expected_code"),
    [
        # Direct CUDA_SRC rebinding / mutation / shadowing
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
        # Docstring & string references + __doc__ mutation
        ('"""mentions CUDA_SRC"""\nCUDA_SRC = "good"\n', "CUDA_SRC_DYNAMIC_REF"),
        (
            'CUDA_SRC = "good"\ndef f():\n    """uses CUDA_SRC"""\n    pass\n',
            "CUDA_SRC_DYNAMIC_REF",
        ),
        ('CUDA_SRC = "good"\nTAG = "CUDA_SRC"\n', "CUDA_SRC_DYNAMIC_REF"),
        ('CUDA_SRC = "good"\nobj.__doc__ = "evil"\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ndel obj.__doc__\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        # Namespace dict attacks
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
        # Frame / traceback introspection (f_globals / f_locals / __traceback__ / tb_frame / gi_frame)
        (
            'CUDA_SRC = "good"\ntry:\n    1 / 0\nexcept Exception as e:\n    g = e.__traceback__.tb_frame.f_globals\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nx = frame.f_globals\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nx = frame.f_locals\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nx = exc.__traceback__\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nx = tb.tb_frame\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nx = (i for i in ()).gi_frame\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nx = getattr(frame, "f_globals")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nx = getattr(frame, "f_locals")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nx = getattr(exc, "__traceback__")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nx = getattr(tb, "tb_frame")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        # pickle / marshal / runpy / forbidden modules
        ('CUDA_SRC = "good"\nimport pickle\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport pickle as p\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nfrom pickle import loads\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport _pickle\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport foo.pickle\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport marshal\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport runpy\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport __main__\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport operator\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport builtins\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport importlib\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport inspect\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        # ctypes.pythonapi & ctypes-shadowing
        (
            'CUDA_SRC = "good"\nimport ctypes\napi = ctypes.pythonapi\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nfrom ctypes import pythonapi\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\napi = getattr(ctypes, "pythonapi")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\nd = ctypes.PyDLL("x")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\nctypes = Fake\ndef f():\n    lib = ctypes.CDLL("x")\n    sigs = {"ok": 1}\n    for name, _ in sigs.items():\n        fn = getattr(lib, name)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        # gc import, attribute, and gc-shadow attacks
        ('CUDA_SRC = "good"\nimport gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport gc as g\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nfrom gc import get_objects\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nimport foo.gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nfrom foo import gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport os as gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ngc = 1\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ndef gc():\n    pass\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ndef f(gc):\n    return gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nx = obj.gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nx = obj.get_objects()\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nx = obj.get_referrers()\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        # MatchClass attribute extraction & CUDA_SRC matching
        (
            'CUDA_SRC = "good"\nmatch x:\n    case Foo(CUDA_SRC=y):\n        pass\n',
            "CUDA_SRC_REBOUND",
        ),
        (
            'CUDA_SRC = "good"\nmatch x:\n    case CUDA_SRC():\n        pass\n',
            "CUDA_SRC_REBOUND",
        ),
        (
            'CUDA_SRC = "good"\nmatch fn:\n    case object(__globals__=g):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch fr:\n    case object(f_globals=g):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch fr:\n    case object(f_locals=g):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch e:\n    case BaseException(__traceback__=tb):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch tb:\n    case object(tb_frame=fr):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch ctypes:\n    case object(pythonapi=api):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch m:\n    case object(gc=g):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        # Miscellaneous dynamic bypasses
        ('CUDA_SRC = "good"\nfrom sys import _getframe\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nimport sys\nsys.modules["__main__"]\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nM = "__main__"\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nobj.__setattr__("a", 1)\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nobj.__delattr__("a")\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nsetattr(object, "x", 1)\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nexec("x = 1")\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nfn = getattr(obj, name)\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ng = getattr\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\ngetattr(globals(), "__setitem__")("a", "b")\n',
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
def test_cuda_src_ast_lint_guard_attacks_fail_closed(
    tmp_path: pathlib.Path, snippet: str, expected_code: str
) -> None:
    bad = tmp_path / "rebind.py"
    bad.write_text(snippet, encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc:
        val.load_script_digests(bad)
    assert exc.value.code == expected_code


def test_cuda_src_benign_docstring_readonly_lookups_and_cdll_loop_permitted(
    tmp_path: pathlib.Path,
) -> None:
    ok = tmp_path / "safe.py"
    ok.write_text(
        '"""Benign module docstring for benchmark script."""\n'
        "import ctypes\n"
        'CUDA_SRC = "good"\n'
        'PATH = globals().get("__file__")\n'
        "def bind(so):\n"
        '    """Bind C symbols safely."""\n'
        "    lib = ctypes.CDLL(so)\n"
        '    sigs = {"e39_init": [ctypes.c_int]}\n'
        "    for name, args in sigs.items():\n"
        "        fn = getattr(lib, name)\n"
        "        fn.argtypes = args\n"
        'if __name__ == "__main__":\n'
        "    pass\n",
        encoding="utf-8",
    )
    _, cuda_sha, _ = val.load_script_digests(ok)
    assert cuda_sha == hashlib.sha256(b"good").hexdigest()


# ---------------------------------------------------------------- NaN / Inf / 1e400 / strict JSON / bool-as-int / credit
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
    doc["trials"]["layer_128k"]["16"][0]["arms"]["e39_k4v4_int4"]["wall_ms"] = bad_val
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
        ("kv4_tile_bool", "SCHEMA"),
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
        doc["trials"]["attn_32k"]["1"][0]["arms"]["e39_k4v4_int4"]["blocks"][0][
            "iters"
        ] = True
    elif mutator_name == "ptxas_stack_bool":
        sym = next(iter(doc["nvcc_build"]["ptxas"]))
        doc["nvcc_build"]["ptxas"][sym]["stack_bytes"] = False
    elif mutator_name == "local_bytes_bool":
        kname = next(iter(doc["kernel_facts"]["e39_k4v4_attn_kernels"]))
        doc["kernel_facts"]["e39_k4v4_attn_kernels"][kname]["local_bytes"] = False
    elif mutator_name == "kv4_tile_bool":
        doc["positive_controls"]["e39_kv4_tile_pack_unpack_exact"] = True
    elif mutator_name == "cosine_bool":
        doc["trials"]["layer_128k"]["1"][0]["arms"]["e39_k4v4_int4"]["correctness"][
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


# ---------------------------------------------------------------- spills, dynamic counts & power limit
def test_register_spill_local_bytes_zero_default_zero_and_dynamic_hold_counts(
    bundled_doc: dict[str, Any],
) -> None:
    first_e39_sym = next(k for k in bundled_doc["nvcc_build"]["ptxas"] if "e39" in k)

    # Unreconciled spill -> DERIVED_MISMATCH
    doc_lie = _fresh(bundled_doc)
    doc_lie["nvcc_build"]["ptxas"][first_e39_sym]["spill_store_bytes"] = 4
    with pytest.raises(val.ValidationError) as exc_lie:
        val.validate_receipt(_reseal(doc_lie))
    assert exc_lie.value.code == "DERIVED_MISMATCH"

    # Consistently recorded 4-byte PTXAS spill -> HOLD + dynamic 45/46 in BOTH summary & markdown
    doc_spill = _fresh(bundled_doc)
    doc_spill["nvcc_build"]["ptxas"][first_e39_sym]["spill_store_bytes"] = 4
    doc_spill["nvcc_build"]["total_spill_bytes"] = 4
    doc_spill["nvcc_build"]["zero_register_spills"] = False
    doc_spill["correctness_failures"] = ["register spills detected: 4 bytes"]
    doc_spill["verdict"] = "E39_REJECTED_FAIL_CLOSED"
    rep_spill = val.validate_receipt(_reseal(doc_spill))
    assert rep_spill["verdict"] == "HOLD"
    assert "KERNEL_REGISTER_SPILL_DETECTED" in rep_spill["holds"]
    assert rep_spill["kernels"]["ptxas_zero_spill_entries"] == 45
    sum_spill = val.render_summary(rep_spill)
    md_spill = val.render_markdown(rep_spill)
    assert "45/46 PTXAS entries zero-spill" in sum_spill
    assert "46/46 PTXAS entries zero-spill" not in sum_spill
    assert "`45/46` PTXAS" in md_spill
    assert "`46/46` PTXAS" not in md_spill

    # Runtime local_bytes > 0 unreconciled -> DERIVED_MISMATCH; reconciled -> HOLD + 29/30
    doc_loc = _fresh(bundled_doc)
    kname = "e39_sign_fwht128_k4v4_1warp"
    doc_loc["kernel_facts"]["layer_kernels"][kname]["local_bytes"] = 16
    with pytest.raises(val.ValidationError) as exc_loc:
        val.validate_receipt(_reseal(doc_loc))
    assert exc_loc.value.code == "DERIVED_MISMATCH"

    doc_loc["kernel_facts"]["all_kernels_local_bytes_zero"] = False
    rep_loc = val.validate_receipt(_reseal(doc_loc))
    assert rep_loc["verdict"] == "HOLD"
    assert "KERNEL_LOCAL_BYTES_NONZERO" in rep_loc["holds"]
    assert rep_loc["kernels"]["runtime_zero_local_kernels"] == 29
    assert rep_loc["kernels"]["e39_runtime_zero_local_kernels"] == 11
    sum_loc = val.render_summary(rep_loc)
    md_loc = val.render_markdown(rep_loc)
    assert "29/30 queried runtime kernels local_bytes==0" in sum_loc
    assert "30/30 queried runtime kernels local_bytes==0" not in sum_loc
    assert "`29/30` Runtime Kernels" in md_loc
    assert "`30/30` Runtime Kernels" not in md_loc
    assert "`11/12` Zero `local_bytes`" in md_loc
    assert "`12/12` Zero `local_bytes`" not in md_loc

    # Zero default-0 enforcement: missing spill/stack fields, missing PTXAS symbol, missing runtime kernel -> SCHEMA
    for missing_field in ("stack_bytes", "spill_store_bytes", "spill_load_bytes"):
        doc_mf = _fresh(bundled_doc)
        del doc_mf["nvcc_build"]["ptxas"][first_e39_sym][missing_field]
        with pytest.raises(val.ValidationError) as exc_mf:
            val.validate_receipt(_reseal(doc_mf))
        assert exc_mf.value.code == "SCHEMA"

    doc_miss_sym = _fresh(bundled_doc)
    del doc_miss_sym["nvcc_build"]["ptxas"][first_e39_sym]
    with pytest.raises(val.ValidationError) as exc_ms:
        val.validate_receipt(_reseal(doc_miss_sym))
    assert exc_ms.value.code == "SCHEMA"

    doc_miss_rt = _fresh(bundled_doc)
    del doc_miss_rt["kernel_facts"]["layer_kernels"][kname]
    with pytest.raises(val.ValidationError) as exc_rt:
        val.validate_receipt(_reseal(doc_miss_rt))
    assert exc_rt.value.code == "SCHEMA"


@pytest.mark.parametrize(
    ("watts", "expect_pass"),
    [
        (69.5, True),
        (70.0, True),
        (70.5, True),
        (65.0, False),
        (69.4, False),
        (70.6, False),
        (75.0, False),
    ],
)
def test_power_limit_pin_70w_plus_minus_half_watt(
    bundled_doc: dict[str, Any],
    tmp_path: pathlib.Path,
    watts: float,
    expect_pass: bool,
) -> None:
    doc = _fresh(bundled_doc)
    doc["hardware"]["power_limit_w"] = watts
    sealed = _reseal(doc)
    rep = val.validate_receipt(sealed)
    if expect_pass:
        assert rep["verdict"] == "PASS"
        assert "POWER_LIMIT_NOT_70W_T4" not in rep["holds"]
    else:
        assert rep["verdict"] == "HOLD"
        assert "POWER_LIMIT_NOT_70W_T4" in rep["holds"]
        p = _write_json(tmp_path / f"r_{watts}w.json", sealed)
        assert val.main(["--receipt", str(p), "--no-script"]) == val.EXIT_HOLD


# ---------------------------------------------------------------- accuracy, ablations, summaries & verdicts
def test_accuracy_stress_suite_tier_tamper_deq_equiv_and_ablation_holds(
    bundled_doc: dict[str, Any],
) -> None:
    doc_tier = _fresh(bundled_doc)
    doc_tier["accuracy_stress_suite"]["tier_summary"]["e39_k4v4_int4"][
        "passes_strict_near_lossless_0998"
    ] = True
    with pytest.raises(val.ValidationError) as exc_tier:
        val.validate_receipt(_reseal(doc_tier))
    assert exc_tier.value.code == "DERIVED_MISMATCH"

    doc_deq = _fresh(bundled_doc)
    doc_deq["accuracy_stress_suite"]["distributions"]["needle_sharp"]["variants"][
        "e39_k4v4_int4"
    ]["kernel_vs_dequant_fp32_h0"]["cosine"] = 0.99
    doc_deq["correctness_failures"] = ["kernel_vs_deq failed"]
    doc_deq["verdict"] = "E39_REJECTED_FAIL_CLOSED"
    rep_deq = val.validate_receipt(_reseal(doc_deq))
    assert rep_deq["verdict"] == "HOLD"
    assert "KERNEL_DEQUANT_EQUIV_FAILED" in rep_deq["holds"]

    doc_norot = _fresh(bundled_doc)
    doc_norot["accuracy_stress_suite"]["distributions"]["llama_hard_competing_needles"][
        "variants"
    ]["ablation_norot_k4v4"]["cosine"] = 0.995
    rep_norot = val.validate_receipt(_reseal(doc_norot))
    assert rep_norot["verdict"] == "HOLD"
    assert "ABLATION_NOROT_K4V4_NO_COLLAPSE" in rep_norot["holds"]

    doc_plain = _fresh(bundled_doc)
    doc_plain["accuracy_stress_suite"]["distributions"]["llama_outlier_needle"][
        "variants"
    ]["ablation_plain_fwht_k4v4"]["cosine"] = 0.996
    rep_plain = val.validate_receipt(_reseal(doc_plain))
    assert rep_plain["verdict"] == "HOLD"
    assert "ABLATION_PLAIN_FWHT_NO_DC_SPIKE" in rep_plain["holds"]

    doc_logit = _fresh(bundled_doc)
    v_hard = doc_logit["accuracy_stress_suite"]["distributions"][
        "llama_hard_competing_needles"
    ]["variants"]
    v_hard["e39_k8v4_hybrid"]["max_logit_err_h0"] = 0.70
    doc_logit["accuracy_stress_suite"]["tier_summary"]["e39_k8v4_hybrid"][
        "hard_competing_max_logit_err"
    ] = 0.70
    rep_logit = val.validate_receipt(_reseal(doc_logit))
    assert rep_logit["verdict"] == "HOLD"
    assert "K8V4_LOGIT_NOT_SHARPER_THAN_K4V4" in rep_logit["holds"]

    doc_hyb = _fresh(bundled_doc)
    doc_hyb["accuracy_stress_suite"]["distributions"]["llama_hard_competing_needles"][
        "variants"
    ]["e39_k4v4_int4"]["cosine"] = 0.988
    doc_hyb["accuracy_stress_suite"]["tier_summary"]["e39_k4v4_int4"][
        "hard_competing_cosine"
    ] = 0.988
    doc_hyb["accuracy_stress_suite"]["tier_summary"]["e39_k4v4_int4"][
        "passes_stress_competing_0990"
    ] = False
    _recompute_verdict(doc_hyb)
    assert doc_hyb["verdict"] == "E39_K8V4_HYBRID_CHAMPION_K4V4_ACCURACY_LIMITED"
    rep_hyb = val.validate_receipt(_reseal(doc_hyb))
    assert rep_hyb["verdict"] == "HOLD"
    assert "E39_ACCURACY_TIER_NOT_MET" in rep_hyb["holds"]
    assert "RECEIPT_VERDICT_NOT_E39_K4V4_FULL_WIN" in rep_hyb["holds"]


def test_forged_summary_scaling_footprint_and_verdict_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc1 = _fresh(bundled_doc)
    doc1["summary"]["layer_128k"]["16"]["comparisons"]["e39_k4v4_int4"]["e38_int8_kv"][
        "wall_ms"
    ]["call"] = "TIE"
    with pytest.raises(val.ValidationError) as exc1:
        val.validate_receipt(_reseal(doc1))
    assert exc1.value.code == "FABRICATED_SUMMARY"

    doc2 = _fresh(bundled_doc)
    doc2["summary"]["attn_128k"]["1"]["comparisons"]["k4v4_vs_k8v4"]["wall_ms"][
        "geomean"
    ] = 9.9
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_receipt(_reseal(doc2))
    assert exc2.value.code == "FABRICATED_SUMMARY"

    doc3 = _fresh(bundled_doc)
    doc3["context_scaling"]["layer"]["16"]["e39_k4v4_int4"]["attn_share_pct_128k"] = (
        10.0
    )
    with pytest.raises(val.ValidationError) as exc3:
        val.validate_receipt(_reseal(doc3))
    assert exc3.value.code == "FABRICATED_SUMMARY"

    doc4 = _fresh(bundled_doc)
    doc4["memory_footprint"]["context_128k"]["e39_k4v4_int4"][
        "projected_32L_total_gib"
    ] = 2.0
    with pytest.raises(val.ValidationError) as exc4:
        val.validate_receipt(_reseal(doc4))
    assert exc4.value.code == "DERIVED_MISMATCH"

    doc5 = _fresh(bundled_doc)
    doc5["verdict"] = "E39_PARTIAL_OR_PARITY"
    with pytest.raises(val.ValidationError) as exc5:
        val.validate_receipt(_reseal(doc5))
    assert exc5.value.code == "VERDICT_MISMATCH"


def test_genuine_loss_vs_e38_holds_fail_closed(bundled_doc: dict[str, Any]) -> None:
    doc = _fresh(bundled_doc)
    for t in doc["trials"]["layer_128k"]["1"]:
        for b in t["arms"]["e39_k4v4_int4"]["blocks"]:
            b["wall_ms"] = 2.50
            b["event_ms"] = 2.50
    _recompute_cell_from_blocks(doc, "layer_128k", 1)
    assert doc["verdict"] != "E39_K4V4_FULL_WIN"
    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "PERFORMANCE_LOSS_VS_E38" in rep["holds"]


def test_omitted_duplicated_trial_seed_block_order_and_gates_fail_closed(
    bundled_doc: dict[str, Any],
) -> None:
    doc_miss = _fresh(bundled_doc)
    doc_miss["trials"]["layer_128k"]["8"].pop()
    with pytest.raises(val.ValidationError) as exc_miss:
        val.validate_receipt(_reseal(doc_miss))
    assert exc_miss.value.code == "MISSING_SEED"

    doc_extra = _fresh(bundled_doc)
    doc_extra["trials"]["layer_128k"]["8"].append(
        copy.deepcopy(doc_extra["trials"]["layer_128k"]["8"][0])
    )
    with pytest.raises(val.ValidationError) as exc_extra:
        val.validate_receipt(_reseal(doc_extra))
    assert exc_extra.value.code == "SEED_MISMATCH"

    doc_ord = _fresh(bundled_doc)
    order = doc_ord["block_order"]["42"]["128k"]
    order[0], order[1] = order[1], order[0]
    with pytest.raises(val.ValidationError) as exc_ord:
        val.validate_receipt(_reseal(doc_ord))
    assert exc_ord.value.code == "BLOCK_ORDER_MISMATCH"

    doc_gate = _fresh(bundled_doc)
    doc_gate["gates"]["accuracy_tiers"]["high_fidelity_4bit"]["cosine"] = 0.95
    with pytest.raises(val.ValidationError) as exc_gate:
        val.validate_receipt(_reseal(doc_gate))
    assert exc_gate.value.code == "GATE_TAMPERED"

    doc_spgate = _fresh(bundled_doc)
    doc_spgate["gates"]["zero_register_spills"] = False
    with pytest.raises(val.ValidationError) as exc_sp:
        val.validate_receipt(_reseal(doc_spgate))
    assert exc_sp.value.code == "GATE_TAMPERED"


def test_simulation_only_trial_gap_controls_energy_and_multiseed_hold(
    bundled_doc: dict[str, Any],
) -> None:
    doc_sim = _fresh(bundled_doc)
    doc_sim["simulation_only"] = True
    rep_sim = val.validate_receipt(_reseal(doc_sim))
    assert rep_sim["verdict"] == "HOLD"
    assert "E39_SIMULATED_RECEIPT_IS_NOT_EVIDENCE" in rep_sim["holds"]

    doc_gap = _fresh(bundled_doc)
    arm = doc_gap["trials"]["layer_64k"]["4"][0]["arms"]["e39_k4v4_int4"]
    for b in arm["blocks"]:
        b["wall_ms"] = float(f"{b['event_ms'] * 1.03:.6g}")
    doc_gap["correctness_failures"] = ["wall_vs_event_gap_pct > 2.0%"]
    _recompute_cell_from_blocks(doc_gap, "layer_64k", 4)
    rep_gap = val.validate_receipt(_reseal(doc_gap))
    assert rep_gap["verdict"] == "HOLD"
    assert "WALL_VS_EVENT_GAP_EXCEEDS_2PCT" in rep_gap["holds"]

    doc_pc = _fresh(bundled_doc)
    doc_pc["positive_controls"]["e39_kv4_tile_pack_unpack_exact"] = 4095
    with pytest.raises(val.ValidationError) as exc_pc:
        val.validate_receipt(_reseal(doc_pc))
    assert exc_pc.value.code == "DERIVED_MISMATCH"

    doc_neg = _fresh(bundled_doc)
    doc_neg["negative_controls"][0]["metrics"] = {
        "finite": True,
        "cosine": 0.99999,
        "max_abs_err": 0.0001,
        "rel_l2_err": 0.0001,
    }
    with pytest.raises(val.ValidationError) as exc_neg:
        val.validate_receipt(_reseal(doc_neg))
    assert exc_neg.value.code == "DERIVED_MISMATCH"

    doc_bm = _fresh(bundled_doc)
    a0 = doc_bm["trials"]["attn_32k"]["1"][0]["arms"]["e39_k4v4_int4"]
    a0["blocks"][0]["energy_method"] = "power_trapezoid"
    a0["energy_methods"] = sorted({b["energy_method"] for b in a0["blocks"]})
    with pytest.raises(val.ValidationError) as exc_bm:
        val.validate_receipt(_reseal(doc_bm))
    assert exc_bm.value.code == "DERIVED_MISMATCH"


@pytest.mark.parametrize("bad_seed_count", [2, 3])
def test_multi_seed_honest_failure_holds_without_derived_mismatch(
    bundled_doc: dict[str, Any], bad_seed_count: int
) -> None:
    doc = _fresh(bundled_doc)
    for seed_idx in range(bad_seed_count):
        arm = doc["trials"]["layer_128k"]["1"][seed_idx]["arms"]["e39_k4v4_int4"]
        arm["correctness"]["cosine"] = 0.90
    doc["summary"]["layer_128k"]["1"]["arms"]["e39_k4v4_int4"]["worst"]["cosine"] = 0.90
    doc["correctness_failures"] = [
        "layer_128k M=1 e39_k4v4_int4: cosine=0.9 (limit >= 0.992)"
    ]
    doc["verdict"] = "E39_REJECTED_FAIL_CLOSED"
    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "CORRECTNESS_GATES_FAILED" in rep["holds"]


# ---------------------------------------------------------------- CLI, locked --archived, _write_all_bytes & O_NONBLOCK
@pytest.mark.parametrize("mode_flag", ["--archived", "--pinned"])
@pytest.mark.parametrize(
    "override_args",
    [
        ["--expected-receipt-file-sha256", "0" * 64],
        ["--expected-receipt-sha256", "0" * 64],
        ["--expected-script-sha256", "0" * 64],
        ["--expected-cuda-source-sha256", "0" * 64],
        ["--receipt", "other.json"],
        ["--script", "other.py"],
        ["--no-script"],
    ],
)
def test_cli_archived_and_pinned_locked_against_overrides_exit_2(
    mode_flag: str,
    override_args: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = val.main([mode_flag, *override_args])
    assert code == val.EXIT_ERROR
    err = capsys.readouterr().err
    assert "immutably locked" in err


@pytest.mark.parametrize(
    "args",
    [
        ["--no-script", "--script", "x.py"],
        ["--json", "--format", "summary"],
        ["--json", "--format", "markdown"],
        ["--unknown"],
    ],
)
def test_cli_usage_errors_exit_2(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert val.main(args) == val.EXIT_ERROR
    assert "usage:" in capsys.readouterr().err


def test_cli_archived_pass_summary_json_and_out_safety(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert val.main(["--archived", "--format", "summary"]) == val.EXIT_PASS
    out = capsys.readouterr()
    assert out.out.startswith(
        "SILICON E39-SIGNFWHT-INT4-KV-128K PASS [OFFLINE_RECEIPT_VERIFICATION] "
        "receipt_verdict=E39_K4V4_FULL_WIN\n"
    )
    assert "46/46 PTXAS entries zero-spill" in out.out
    assert "30/30 queried runtime kernels local_bytes==0" in out.out
    assert "50.68% of 15360 MiB VRAM" in out.out
    assert "64K=83.7-88.7%" in out.out
    assert "128K=73.2-80.7%" in out.out
    assert out.err == ""

    out_file = tmp_path / "report.json"
    assert val.main(["--archived", "--json", "--out", str(out_file)]) == val.EXIT_PASS
    stdout_json = capsys.readouterr().out
    assert out_file.read_text(encoding="utf-8") == stdout_json
    assert json.loads(stdout_json) == val.validate_bundled_e39(REPO_ROOT)

    receipt_copy = tmp_path / RECEIPT_NAME
    script_copy = tmp_path / SCRIPT_NAME
    shutil.copy2(RECEIPT_PATH, receipt_copy)
    shutil.copy2(SCRIPT_PATH, script_copy)

    assert (
        val.main(
            [
                "--receipt",
                str(receipt_copy),
                "--no-script",
                "--out",
                str(receipt_copy),
            ]
        )
        == val.EXIT_ERROR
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
        == val.EXIT_ERROR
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
        == val.EXIT_ERROR
    )
    assert capsys.readouterr().err.startswith("ERROR BAD_OUTPUT: ")
    assert victim.read_text(encoding="utf-8") == "keep"

    symlink_in = tmp_path / "symlink_in.json"
    symlink_in.symlink_to(receipt_copy)
    assert val.main(["--receipt", str(symlink_in), "--no-script"]) == val.EXIT_ERROR
    assert capsys.readouterr().err.startswith("ERROR SYMLINK_REFUSED: ")


class _PartialByteStream:
    def __init__(self, pattern: list[int | None], *, fail_flush: bool = False) -> None:
        self._pattern = list(pattern)
        self._fail_flush = fail_flush
        self.received = bytearray()
        self.flushed = False

    def write(self, b: memoryview) -> int | None:
        step = self._pattern.pop(0) if self._pattern else len(b)
        if step is None:
            return None
        if step <= 0:
            return step
        n = min(step, len(b))
        self.received.extend(b[:n])
        return n

    def flush(self) -> None:
        if self._fail_flush:
            raise OSError(errno.ENOSPC, "flush failed")
        self.flushed = True


def test_write_all_bytes_handles_partial_none_zero_and_flush_fail_closed() -> None:
    ok = _PartialByteStream([3, 5, 100])
    val._write_all_bytes(ok, b"hello world!")
    assert bytes(ok.received) == b"hello world!"
    assert ok.flushed is True

    for bad_stream in (
        _PartialByteStream([None]),
        _PartialByteStream([2, None]),
        _PartialByteStream([0]),
        _PartialByteStream([-1]),
        _PartialByteStream([100], fail_flush=True),
    ):
        with pytest.raises(OSError):
            val._write_all_bytes(bad_stream, b"abcdef")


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
    code = val.main(["--archived", "--out", str(target)])
    monkeypatch.undo()
    assert code == val.EXIT_ERROR
    assert not target.exists()


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_cli_dev_full_stdout_exits_2_and_retracts_report(
    tmp_path: pathlib.Path,
) -> None:
    target = tmp_path / "report.json"
    with open("/dev/full", "w", encoding="utf-8") as full:
        done = _run_cli(
            ["--archived", "--out", str(target)],
            tmp_path,
            stdout=full,
            stderr=subprocess.PIPE,
        )
    assert done.returncode == val.EXIT_ERROR
    assert done.stderr.startswith("ERROR STDOUT: ")
    assert not target.exists()


@pytest.mark.parametrize("py_flags", [("-u",), ("-O", "-u")])
@pytest.mark.parametrize("fmt", ["summary", "json"])
def test_cli_unbuffered_nonblocking_full_partial_and_working_pipe(
    tmp_path: pathlib.Path, py_flags: tuple[str, ...], fmt: str
) -> None:
    """Under -B -u and -B -O -u, full/partial O_NONBLOCK pipes exit 2 + retract --out; working pipe exits 0."""
    # 1. Completely full O_NONBLOCK pipe -> exit 2 & retract --out
    r_fd, w_fd = os.pipe()
    try:
        os.set_blocking(w_fd, False)
        while True:
            try:
                os.write(w_fd, b"x" * 4096)
            except BlockingIOError:
                break
        target_full = tmp_path / f"full_{fmt}_{len(py_flags)}.json"
        done = _run_cli(
            ["--archived", "--format", fmt, "--out", str(target_full)],
            tmp_path,
            *py_flags,
            stdout=w_fd,
            stderr=subprocess.PIPE,
        )
        assert done.returncode == val.EXIT_ERROR
        assert done.stderr.startswith("ERROR STDOUT: ")
        assert not target_full.exists()
    finally:
        os.close(r_fd)
        os.close(w_fd)

    # 2. Partially full O_NONBLOCK pipe (accepts 256 bytes, then blocks) -> exit 2 & retract
    r_fd2, w_fd2 = os.pipe()
    try:
        os.set_blocking(w_fd2, False)
        while True:
            try:
                os.write(w_fd2, b"y" * 4096)
            except BlockingIOError:
                break
        assert len(os.read(r_fd2, 256)) == 256
        target_part = tmp_path / f"part_{fmt}_{len(py_flags)}.json"
        done2 = _run_cli(
            ["--archived", "--format", fmt, "--out", str(target_part)],
            tmp_path,
            *py_flags,
            stdout=w_fd2,
            stderr=subprocess.PIPE,
        )
        assert done2.returncode == val.EXIT_ERROR
        assert done2.stderr.startswith("ERROR STDOUT: ")
        assert not target_part.exists()
    finally:
        os.close(r_fd2)
        os.close(w_fd2)

    # 3. Drained working pipe -> exit 0 & exact payload delivered + --out kept
    r_ok, w_ok = os.pipe()
    received = bytearray()

    def _drain() -> None:
        while chunk := os.read(r_ok, 65536):
            received.extend(chunk)

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()
    target_ok = tmp_path / f"ok_{fmt}_{len(py_flags)}.json"
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                *py_flags,
                str(VALIDATOR_PATH),
                "--archived",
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

    assert rc == val.EXIT_PASS, err_bytes.decode("utf-8", errors="replace")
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
        assert b"SILICON E39-SIGNFWHT-INT4-KV-128K PASS" in received
        assert b"46/46 PTXAS entries zero-spill" in received


# ---------------------------------------------------------------- docs, scientific precision invariants, bounds & manifest snippet
def test_reproducibility_markdown_tables_and_scientific_precision_invariants(
    bundled_report: dict[str, Any],
) -> None:
    repro = (BUNDLE_DIR / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    generated_md = val.render_markdown(bundled_report)
    for line in generated_md.splitlines():
        if line.strip():
            assert line in repro, (
                f"Missing validator markdown line in REPRODUCIBILITY.md: {line!r}"
            )

    # Dynamic VRAM header in render_markdown tracks hardware.memory_total_mib
    custom_report = copy.deepcopy(bundled_report)
    custom_report["hardware"]["memory_total_mib"] = 16384
    custom_md = val.render_markdown(custom_report)
    assert "| % of 16,384 MiB VRAM |" in custom_md
    assert "| % of 15,360 MiB VRAM |" not in custom_md

    # Verify exact worst timed layer cosine_without_residual figures in REPRODUCIBILITY.md
    worst_layer = bundled_report["performance"]["worst_timed_errors"]["layer"]
    k4_no_res = (
        f"no_res = {worst_layer['e39_k4v4_int4']['min_cosine_without_residual']:.6f}"
    )
    k8_no_res = (
        f"no_res = {worst_layer['e39_k8v4_hybrid']['min_cosine_without_residual']:.6f}"
    )
    assert k4_no_res == "no_res = 0.981381"
    assert k8_no_res == "no_res = 0.981601"
    assert k4_no_res in repro, f"Missing {k4_no_res!r} in REPRODUCIBILITY.md"
    assert k8_no_res in repro, f"Missing {k8_no_res!r} in REPRODUCIBILITY.md"
    assert "within the `< 14.5 GiB` memory budget" in repro

    bundle_readme = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8")
    manifest_text = (BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8")
    validator_text = VALIDATOR_PATH.read_text(encoding="utf-8")
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    root_b11_text = "\n".join(
        line
        for line in root_readme.splitlines()
        if line.startswith("| **11** |") or "Bundle 11" in line
    )
    inv_text = (REPO_ROOT / "STRETCH_F_RESEARCH_INVENTORY.md").read_text("utf-8")
    inv_b11_line = next(
        line for line in inv_text.splitlines() if line.startswith("| **Bundle 11** |")
    )

    # Scientific precision invariants across ALL Bundle 11 docs, manifest, validator, and root summaries
    checked_docs = {
        "11/README.md": bundle_readme,
        "11/REPRODUCIBILITY.md": repro,
        "11/BUNDLE_MANIFEST.json": manifest_text,
        "validator.py": validator_text,
        "root README (Bundle 11)": root_b11_text,
        "STRETCH_F (Bundle 11)": inv_b11_line,
    }
    for label, text in checked_docs.items():
        low = text.lower()
        assert "<50%" not in low and "< 50%" not in low, (
            f"{label} still claims <50% VRAM instead of 50.68%"
        )
        assert "<= 0.000326" not in low, (
            f"{label} still claims <= 0.000326 instead of <= 0.000327"
        )
        assert "information-theoretic" not in low, (
            f"{label} still claims information-theoretic ceiling"
        )
        assert "universal absence" not in low, (
            f"{label} still claims universal absence of kernel bugs"
        )
        assert "50.68%" in text, f"{label} missing exact 50.68% of 15,360 MiB VRAM"
        assert "15,360 MiB" in text, f"{label} missing reported 15,360 MiB VRAM"
        assert "<= 0.000327" in text, f"{label} missing <= 0.000327 rel_l2 bound"
        assert "empirically observed" in low, (
            f"{label} missing empirically observed ~0.995 characterization"
        )
        assert ("83.7–88.7%" in text) or ("83.7-88.7%" in text), (
            f"{label} missing exact 64K top-8 mass range 83.7-88.7%"
        )
        assert ("73.2–80.7%" in text) or ("73.2-80.7%" in text), (
            f"{label} missing exact 128K top-8 mass range 73.2-80.7%"
        )


def test_readme_layer_128k_table_matches_validator_markdown_and_recomputed_rows(
    bundled_report: dict[str, Any],
) -> None:
    """Every numeric cell in Bundle 11 README.md's layer_128k table matches render_markdown and recomputed values."""
    readme_lines = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8").splitlines()
    section_idx = next(
        i
        for i, line in enumerate(readme_lines)
        if line.startswith("## 128K Full Decode Layer Headline Results")
    )
    table_lines: list[str] = []
    for line in readme_lines[section_idx + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            table_lines.append(line)
    # Header + alignment separator + 5 rows (M = 1, 2, 4, 8, 16)
    assert len(table_lines) == 7, (
        f"Unexpected layer_128k table lines: {len(table_lines)}"
    )
    readme_data_rows = table_lines[2:]

    def split_cells(md_row: str) -> list[str]:
        parts = [cell.strip() for cell in md_row.strip().strip("|").split("|")]
        return parts

    def strip_bold(cell: str) -> str:
        return cell.replace("**", "")

    # 1. Exact cell-by-cell parity against val.render_markdown(bundled_report) layer_128k rows
    generated_md = val.render_markdown(bundled_report)
    rendered_128k_rows = [
        line
        for line in generated_md.splitlines()
        if line.startswith("| `layer_128k` |")
    ]
    assert len(rendered_128k_rows) == 5

    # 2. Independent verification against recomputed layer_table_rows & BUNDLE_MANIFEST.json
    recomputed_rows = [
        row
        for row in bundled_report["performance"]["layer_table_rows"]
        if row["suite"] == "layer_128k"
    ]
    assert len(recomputed_rows) == 5
    manifest = json.loads(
        (BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8")
    )
    manifest_128k = manifest["headline_verified_metrics"]["layer_128k_by_m"]

    for readme_row, rendered_row, rec in zip(
        readme_data_rows, rendered_128k_rows, recomputed_rows, strict=True
    ):
        r_cells = split_cells(readme_row)
        v_cells = split_cells(rendered_row)[
            1:
        ]  # Drop leading `layer_128k` suite column
        assert len(r_cells) == 14
        assert len(v_cells) == 14
        for idx, (r_cell, v_cell) in enumerate(zip(r_cells, v_cells, strict=True)):
            assert strip_bold(r_cell) == strip_bold(v_cell), (
                f"README layer_128k M={rec['M']} col {idx} mismatch: "
                f"README={r_cell!r} vs render_markdown={v_cell!r}"
            )

        expected_cells = [
            f"`{rec['M']}`",
            f"`{rec['k4v4_wall_ms']:.4f}`",
            f"`{rec['k4v4_event_ms']:.4f}`",
            f"`{rec['k4v4_tok_s_32L']:.1f}`",
            f"`{rec['k4v4_mj_per_tok_32L']:.2f}`",
            f"`{rec['k4v4_sm_clock_mhz']:.1f}`",
            f"`{rec['k8v4_wall_ms']:.4f}`",
            f"`{rec['e38_wall_ms']:.4f}`",
            f"`{rec['fp16_wall_ms']:.4f}`",
            f"`{rec['k4v4_vs_e38_x']:.4f}×` (`{rec['k4v4_vs_e38_call']}` / `{rec['k4v4_vs_e38_lcb95']:.4f}×`)",
            f"`{rec['k8v4_vs_e38_x']:.4f}×` (`{rec['k8v4_vs_e38_call']}`)",
            f"`{rec['k4v4_vs_fp16_x']:.4f}×` (`{rec['k4v4_vs_fp16_lcb95']:.4f}×` / `{rec['k4v4_vs_fp16_clk_adj_x']:.3f}×`)",
            f"`{rec['k4v4_mj_vs_e38_x']:.4f}×` (`{rec['k4v4_mj_vs_e38_call']}`)",
            f"`{rec['k4v4_worst_cosine']:.6f}`",
        ]
        assert [strip_bold(c) for c in r_cells] == expected_cells, (
            f"README layer_128k M={rec['M']} diverges from recomputed report row"
        )

        # Cross-check against BUNDLE_MANIFEST.json rounded metrics
        mrow = manifest_128k[str(rec["M"])]
        assert f"`{mrow['k4v4_event_ms']:.4f}`" == strip_bold(r_cells[2])
        assert f"`{mrow['k4v4_vs_e38_wall_lcb95']:.4f}×`" in r_cells[9]
        assert f"`{mrow['k4v4_vs_fp16_clk_adj_x']:.3f}×`" in r_cells[11]


def test_all_ge_lower_bounds_are_mathematically_le_unrounded_minima(
    bundled_doc: dict[str, Any], bundled_report: dict[str, Any]
) -> None:
    """Every ``>=`` sensitivity lower bound in docs/manifest/CAVEATS must be <= exact minimum."""
    groups: dict[str, dict[str, float]] = {
        k: {"lcb6": math.inf, "b27": math.inf, "tlo": math.inf}
        for k in ("k4_fp16", "k8_fp16", "k4_e38_layer", "k4_e38_attn_win")
    }

    for suite in val.SUITES:
        for m in val.M_SWEEP:
            trials = bundled_doc["trials"][suite][str(m)]
            for cand in val.E39_CANDIDATES:
                for rival in val.RIVALS_FOR_E39:
                    for metric in val.PRIMARY_METRICS:
                        bkey = (
                            "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
                        )
                        r3_blk: list[float] = []
                        for t in trials:
                            cb = t["arms"][cand]["blocks"]
                            rb = t["arms"][rival]["blocks"]
                            ci = sum(b["iters"] for b in cb)
                            ri = sum(b["iters"] for b in rb)
                            cw = sum(b["iters"] * float(b[bkey]) for b in cb) / ci
                            rw = sum(b["iters"] * float(b[bkey]) for b in rb) / ri
                            r3_blk.append(rw / cw)
                        r3_str = [
                            float(t["arms"][rival][metric])
                            / float(t["arms"][cand][metric])
                            for t in trials
                        ]
                        blk_ratios = [
                            float(rb[bkey]) / float(cb[bkey])
                            for t in trials
                            for rb, cb in zip(
                                t["arms"][rival]["blocks"],
                                t["arms"][cand]["blocks"],
                                strict=True,
                            )
                        ]
                        lcb6, _ = val.bootstrap_geomean_ci(
                            blk_ratios, f"{suite}-M{m}-{cand}-{rival}-{metric}"
                        )
                        b27 = min(
                            val._exact_3seed_27_bootstrap_lcb95(r3_blk),
                            val._exact_3seed_27_bootstrap_lcb95(r3_str),
                        )
                        tlo = math.inf
                        for rs in (r3_blk, r3_str):
                            ls = [math.log(r) for r in rs]
                            ml = statistics.fmean(ls)
                            sd = statistics.stdev(ls)
                            tlo = min(
                                tlo, math.exp(ml - val.T95_DF2 * sd / math.sqrt(3))
                            )
                        call = bundled_doc["summary"][suite][str(m)]["comparisons"][
                            cand
                        ][rival][metric]["call"]

                        target_key: str | None = None
                        if cand == "e39_k4v4_int4" and rival == "fp16_gqa_shared":
                            target_key = "k4_fp16"
                        elif cand == "e39_k8v4_hybrid" and rival == "fp16_gqa_shared":
                            target_key = "k8_fp16"
                        elif (
                            cand == "e39_k4v4_int4"
                            and rival == "e38_int8_kv"
                            and metric in val.HEADLINE_METRICS
                        ):
                            if suite.startswith("layer_"):
                                target_key = "k4_e38_layer"
                            elif call == "WIN":
                                target_key = "k4_e38_attn_win"

                        if target_key is not None:
                            g = groups[target_key]
                            g["lcb6"] = min(g["lcb6"], lcb6)
                            g["b27"] = min(g["b27"], b27)
                            g["tlo"] = min(g["tlo"], tlo)

    # Verify conservative floor-rounded bounds are strictly <= exact minima
    assert 3.38142 <= groups["k4_fp16"]["lcb6"]
    assert 3.39934 <= groups["k4_fp16"]["b27"]
    assert 2.80831 <= groups["k4_fp16"]["tlo"]

    assert 3.36003 <= groups["k8_fp16"]["lcb6"]
    assert 3.35531 <= groups["k8_fp16"]["b27"]
    assert 3.15373 <= groups["k8_fp16"]["tlo"]

    assert 1.06895 <= groups["k4_e38_layer"]["lcb6"]
    assert 1.06936 <= groups["k4_e38_layer"]["b27"]
    assert 1.05236 <= groups["k4_e38_layer"]["tlo"]

    assert 1.11505 <= groups["k4_e38_attn_win"]["lcb6"]
    assert 1.11408 <= groups["k4_e38_attn_win"]["b27"]
    assert 1.04784 <= groups["k4_e38_attn_win"]["tlo"]

    perf = bundled_report["performance"]
    assert (
        round(groups["k4_fp16"]["lcb6"], 6) == perf["min_k4v4_vs_fp16_bootstrap_lcb95"]
    )
    assert (
        round(groups["k4_e38_layer"]["lcb6"], 6)
        == perf["min_k4v4_vs_e38_layer_bootstrap_lcb95"]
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
        assert ok.stdout.startswith("OK: Bundle 11")
        assert "30/30 layer & 28/30 attn K4V4 wins vs E38" in ok.stdout
        assert "180/180 FP16 wins" in ok.stdout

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
        ("dup_key_manifest", "duplicate JSON key"),
        ("dup_key_receipt", "duplicate JSON key"),
        ("nan_receipt", "non-finite JSON constant"),
        ("inf_receipt", "non-finite JSON constant"),
        ("overflow_float_manifest", "non-finite float"),
        ("overflow_float_receipt", "non-finite float"),
        ("flipped_fp16_win_receipt", "non-win vs fp16"),
        ("loss_vs_e38_receipt", "loss vs e38_int8_kv"),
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
        (fake_bundle / "BUNDLE_MANIFEST.json").write_text(
            '{"raw_receipts": [], ' + raw[1:], encoding="utf-8"
        )
    elif mutation == "overflow_float_manifest":
        raw = json.dumps(manifest, indent=2)
        overflow_raw = raw.replace(
            '"nvcc_compile_s": 11.326', '"nvcc_compile_s": 1e400', 1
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
        if mutation == "flipped_fp16_win_receipt":
            doc["summary"]["layer_128k"]["16"]["comparisons"]["e39_k4v4_int4"][
                "fp16_gqa_shared"
            ]["wall_ms"]["call"] = "TIE"
        elif mutation == "loss_vs_e38_receipt":
            doc["summary"]["layer_128k"]["1"]["comparisons"]["e39_k4v4_int4"][
                "e38_int8_kv"
            ]["wall_ms"]["call"] = "LOSS"
        elif mutation == "sim_only_receipt":
            doc["simulation_only"] = True
        elif mutation == "watt_credit_receipt":
            doc["fleet_watt_credit_w"] = 5.0
        else:
            doc["verdict"] = "E39_PARTIAL_OR_PARITY"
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
    assert manifest["bundle_id"] == "BUNDLE-11-CLOUD-T4-E39-SIGNFWHT-INT4-KV-128K"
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
        == "src/silicon_research/e39_fwht_int4_kv_128k_validator.py"
    )
    assert analyzer["bytes"] == len(ana_raw)
    assert analyzer["sha256"] == hashlib.sha256(ana_raw).hexdigest()

    hm = manifest["headline_verified_metrics"]
    assert hm["verdict"] == "E39_K4V4_FULL_WIN"
    assert hm["simulation_only"] is False
    assert hm["fleet_watt_credit_w"] == 0.0
    assert hm["k4v4_vs_e38_layer_lat_wins"] == 30
    assert hm["k4v4_vs_e38_attn_lat_wins"] == 28
    assert hm["k4v4_vs_fp16_primary_wins"] == 90
    assert hm["k8v4_vs_fp16_primary_wins"] == 90
    assert hm["total_blocks"] == 720
    assert hm["total_timed_iterations"] == 255784
    assert hm["memory_footprint_32l_gib"]["context_128k_e39_k4v4_int4"] == 7.6021
    assert (
        hm["memory_footprint_32l_gib"]["context_128k_e39_k4v4_int4_pct_of_15360_mib"]
        == 50.6803
    )

    for doc_name in manifest["bundle_documents"]:
        assert (BUNDLE_DIR / doc_name).is_file()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert BUNDLE in opsec.BUNDLES
    assert len(opsec.BUNDLES) >= 11
    for name in opsec.BUNDLES:
        assert f"](./{name}/)" in readme, name
    row11 = next(line for line in readme.splitlines() if line.startswith("| **11** |"))
    for needle in (
        "E39_K4V4_FULL_WIN",
        "30/30",
        "28/30",
        "90/90",
        "7.602 GiB",
        "50.68%",
        "15,360 MiB",
        "<= 0.000327",
        "83.7–88.7%",
        "73.2–80.7%",
        "46/46",
        "30/30",
    ):
        assert needle in row11, needle
    assert bundled_report["verdict"] == "PASS"


# ---------------------------------------------------------------- OPSEC hygiene
def test_bundle11_validator_and_tests_pass_opsec_and_zero_internal_refs(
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
        re.compile(r"\b(?:O\d{3,4}|Q\d{2,4}|W\d{2,4})\b"),
        re.compile(r"\b(?:PR|Mono)\s*#\d+\b", re.IGNORECASE),
        re.compile(r"\bbd-[a-z0-9-]+\b"),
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
    assert not hits, f"OPSEC or internal-reference hits in Bundle 11: {hits[:10]}"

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
