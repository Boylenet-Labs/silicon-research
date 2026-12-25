"""Hermetic tests for the SILICON E40 K4V6 4+2 lop3 Near-Lossless & 256K T4 validator & CLI.

Covers:
  * Positive control against the immutable frozen live T4 receipt & benchmark script
    under ``12_colab_t4_k4v6_kv_256k_e40/`` (exact file digests,
    ``SHA256SUMS.txt`` manifest, internal canonical self-seal, AST-extracted immutable
    ``CUDA_SRC`` digest, Rademacher sign mask, symmetric 16-level Lloyd-Max binary16
    table & Gaussian MSE, all 720 timed blocks, 360 arm trials, 171,909 timed iters,
    30/30 attn + 28/30 layer WIN with 0 losses for K4V6 vs E38, 60/60 WIN for E39 K4V4,
    0/30 attn / 4 LOSS & 0.9833x MIO-pipe saturation for LM4-g32 ->
    ``E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH`` PASS, 61/61 PTXAS zero-spill + 36/36
    runtime kernels ``local_bytes == 0``, 70.0 W T4 power cap pin, positive controls,
    4-dist accuracy + norot K4V6 ablation + 12/12 dequant equiv, 360 prechecks, 90/90
    negative controls incl. V6 hi2 bitplane-only corruption, physical live 32L 256K T4
    allocation & finite execution proof, and trial wall-vs-event gap <= 2.0%).
  * Negative tamper controls: digest/manifest mismatches, Rademacher mask & Lloyd-Max
    16-level centroid tampering, script/CUDA source tampering, exhaustive AST rebinding/
    mutation/shadowing/dynamic-ref/gc attacks on ``CUDA_SRC``, NaN/Inf/1e400/1e999 tokens
    & in-memory non-finite floats, duplicate keys, bool-as-int injection, omitted/
    duplicated trials/M/seeds/blocks, forged summary / direct e39_k4v4_vs_e38_int8 /
    context_scaling / footprint / verdict, live 32L 256K allocation/NVML/OOM/throughput/
    finiteness tampering, accuracy & ablation tampering (norot_k4v6, tier lies, 12/12
    kernel-vs-dequant failure, K4V6 hard-needle degradation), V6 hi2 bitplane negative
    control tampering, genuine loss vs E38 (HOLD), register spills / stack frames /
    ``local_bytes > 0`` / missing spill fields (zero default-0) + dynamic formatted spill
    counts (60/61, 35/36 — never 61/61 or 36/36 on HOLD!), resealed 65 W & 250 W non-70 W power
    limits (``POWER_LIMIT_NOT_70W`` HOLD + dynamic telemetry caveats), trial wall-vs-event gap > 2.0%, broken positive/
    negative controls, per-block ``energy_method`` vs ``energy.is_fallback``, multi-seed
    honest ``HOLD`` parity, ``simulation_only != False``, ``fleet_watt_credit_w != 0.0``
    and extra credit fields, precision-polished bounds & VRAM disclosures, and CLI / atomic I/O / ``/dev/full``
    / real ``os.pipe()`` ``O_NONBLOCK`` full & partial pipes under BOTH ``python3 -B -u``
    AND ``python3 -B -O -u`` with ``--out`` retraction verified.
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
import shutil
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silicon_research import e40_k4v6_256k_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / "e40_k4v6_256k_validator.py"
CLI_PATH = MODULE_PATH
ARCHIVE_DIR = REPO_ROOT / val.BUNDLED_DIR_REL
ARCHIVED_RECEIPT = REPO_ROOT / val.BUNDLED_RECEIPT_REL
ARCHIVED_SCRIPT = REPO_ROOT / val.BUNDLED_SCRIPT_REL
CLI = val


@pytest.fixture(scope="module")
def base_doc() -> dict[str, Any]:
    doc, file_sha, _ = val.load_receipt(ARCHIVED_RECEIPT)
    assert file_sha == val.EXPECTED_RECEIPT_FILE_SHA256
    return doc


def _fresh(base: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(base)


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = val.canonical_sha256(out, "receipt_sha256")
    return out


def _write_json(path: Path, doc: dict[str, Any]) -> Path:
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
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


def _recompute_cell_from_blocks(doc: dict[str, Any], suite: str, m: int) -> None:
    """Consistently recompute trial, summary, context_scaling, bootstrap, and verdict fields."""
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

    for cand in val.E40_CANDIDATES:
        for rival in val.RIVALS_FOR_E40:
            for metric in (*val.PRIMARY_METRICS, val.SECONDARY_METRIC):
                s_cell["comparisons"][cand][rival][metric] = _paired_entry(
                    trials, suite, m, cand, rival, metric
                )
    for metric in val.PRIMARY_METRICS:
        s_cell["comparisons"]["e39_k4v4_vs_e38_int8"][metric] = _paired_entry(
            trials, suite, m, "e39_k4v4_g128", "e38_int8_kv", metric
        )

    for kind in ("attn", "layer"):
        for arm_name in val.ALL_ARMS:
            w64 = doc["summary"][f"{kind}_64k"][str(m)]["arms"][arm_name]["wall_ms"][
                "mean"
            ]
            w128 = doc["summary"][f"{kind}_128k"][str(m)]["arms"][arm_name]["wall_ms"][
                "mean"
            ]
            w256 = doc["summary"][f"{kind}_256k"][str(m)]["arms"][arm_name]["wall_ms"][
                "mean"
            ]
            row: dict[str, float] = {
                "wall_ms_64k": float(f"{w64:.6g}"),
                "wall_ms_128k": float(f"{w128:.6g}"),
                "wall_ms_256k": float(f"{w256:.6g}"),
                "ratio_128k_over_64k": float(f"{w128 / w64:.6g}"),
                "ratio_256k_over_64k": float(f"{w256 / w64:.6g}"),
                "ratio_256k_over_128k": float(f"{w256 / w128:.6g}"),
            }
            if kind == "layer":
                for tag in ("64k", "128k", "256k"):
                    aw = doc["summary"][f"attn_{tag}"][str(m)]["arms"][arm_name][
                        "wall_ms"
                    ]["mean"]
                    lw = doc["summary"][f"layer_{tag}"][str(m)]["arms"][arm_name][
                        "wall_ms"
                    ]["mean"]
                    row[f"attn_share_pct_{tag}"] = float(f"{100.0 * aw / lw:.6g}")
            doc["context_scaling"][kind][str(m)][arm_name] = row

    _recompute_verdict(doc)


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
        for cand in val.E40_CANDIDATES
        for riv in val.RIVALS_FOR_E40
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

    k6_a_w, k6_a_l = _tallies("e40_k4v6_pack", "e38_int8_kv", "attn_")
    k6_l_w, k6_l_l = _tallies("e40_k4v6_pack", "e38_int8_kv", "layer_")
    lm_a_w, lm_a_l = _tallies("e40_lm4_g32", "e38_int8_kv", "attn_")
    _lm_l_w, lm_l_l = _tallies("e40_lm4_g32", "e38_int8_kv", "layer_")

    t6 = doc["accuracy_stress_suite"]["tier_summary"]["e40_k4v6_pack"]
    k6_all4 = bool(t6["passes_strict_near_lossless_0998_all4"])
    k6_core = bool(t6["passes_strict_near_lossless_0998_core"]) and bool(
        t6["passes_stress_competing_0990"]
    )
    k6_fits_live = bool(
        doc["live_256k_32layer_t4_proof"]["e40_k4v6_pack"]["fits_live_16gb_t4"]
    )

    if doc["correctness_failures"]:
        doc["verdict"] = "E40_REJECTED_FAIL_CLOSED"
    elif (
        k6_all4
        and k6_fits_live
        and k6_a_l == 0
        and k6_l_l == 0
        and k6_a_w >= 24
        and k6_l_w >= 20
    ):
        doc["verdict"] = "E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH"
    elif (
        k6_core
        and k6_fits_live
        and k6_a_l == 0
        and k6_l_l == 0
        and k6_a_w >= 20
        and k6_l_w >= 16
    ):
        doc["verdict"] = "E40_K4V6_CORE_NEAR_LOSSLESS_WIN"
    elif (k6_a_l == 0 and k6_l_l == 0 and k6_a_w >= 16) or (
        lm_a_l == 0 and lm_l_l == 0 and lm_a_w >= 16
    ):
        doc["verdict"] = "E40_PARETO_FRONTIER_WIN"
    else:
        doc["verdict"] = "E38_OR_E39_REMAINS_CHAMPION"


def _run_cli(
    args: list[str],
    cwd: Path,
    *py_flags: str,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.PIPE,
) -> subprocess.CompletedProcess[str]:
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, "-B", *py_flags, str(CLI_PATH), *args],
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
        text=True,
        check=False,
        timeout=180,
    )


# ---------------------------------------------------------------- hygiene & archive
@pytest.mark.parametrize("path", [MODULE_PATH, CLI_PATH])
def test_module_and_cli_contain_no_assert_statements(path: Path) -> None:
    """Ensure python3 -O cannot strip any validation or safety check."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"{path} has assert statements on lines {asserts}"


def _make_manifest_dir(tmp_path: Path) -> Path:
    ev = tmp_path / "ev"
    ev.mkdir()
    shutil.copy2(ARCHIVED_SCRIPT, ev / val.BUNDLED_SCRIPT_NAME)
    shutil.copy2(ARCHIVED_RECEIPT, ev / val.BUNDLED_RECEIPT_NAME)
    readme = ev / "README.md"
    readme.write_text("bundle12\n", encoding="utf-8")
    lines = [
        f"{hashlib.sha256((ev / name).read_bytes()).hexdigest()}  {name}"
        for name in (val.BUNDLED_SCRIPT_NAME, val.BUNDLED_RECEIPT_NAME, "README.md")
    ]
    (ev / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ev


def test_archived_evidence_sha256sums_verify_byte_for_byte() -> None:
    lines = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    entries = {
        parts[1]: parts[0]
        for line in lines
        if len(parts := line.strip().split("  ", 1)) == 2
    }
    script_rel = val.BUNDLED_SCRIPT_REL.as_posix()
    receipt_rel = val.BUNDLED_RECEIPT_REL.as_posix()
    assert entries[script_rel] == val.EXPECTED_SCRIPT_SHA256
    assert entries[receipt_rel] == val.EXPECTED_RECEIPT_FILE_SHA256
    for rel in (script_rel, receipt_rel):
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert actual == entries[rel]


def test_manifest_tamper_missing_path_traversal_and_symlink_fail_closed(
    tmp_path: Path,
) -> None:
    ev = _make_manifest_dir(tmp_path)

    (ev / "README.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc_tamper:
        val.verify_sha256sums_manifest(ev)
    assert exc_tamper.value.code == "MANIFEST_SHA256_MISMATCH"

    (ev / "SHA256SUMS.txt").write_text(f"{'0' * 64}  ../escape.txt\n", encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc_trav:
        val.verify_sha256sums_manifest(ev)
    assert exc_trav.value.code == "MANIFEST_BAD"

    (ev / "SHA256SUMS.txt").unlink()
    with pytest.raises(val.ValidationError) as exc_miss:
        val.validate_evidence_dir(ev, require_manifest=True)
    assert exc_miss.value.code == "MANIFEST_MISSING"

    real_m = tmp_path / "real_manifest.txt"
    real_m.write_text("", encoding="utf-8")
    (ev / "SHA256SUMS.txt").symlink_to(real_m)
    with pytest.raises(val.ValidationError) as exc_sym:
        val.validate_evidence_dir(ev)
    assert exc_sym.value.code == "SYMLINK_REFUSED"


def test_archived_script_cpu_self_test_passes_offline(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-B", str(ARCHIVED_SCRIPT), "--self-test"],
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
    assert payload["lm4_g32_table_and_bijection"]["pass"] is True
    assert payload["lm4_g32_table_and_bijection"]["tile_exact"] == 4096
    assert payload["v6_4plus2_lop3_and_bijection"]["pass"] is True
    assert payload["v6_4plus2_lop3_and_bijection"]["lop3_512_exact"] == 512
    assert payload["v6_4plus2_lop3_and_bijection"]["tile_exact"] == 4096
    assert payload["swizzle_bank_conflicts"]["pass"] is True
    assert payload["sign_fwht128_warp_shuffle"]["pass"] is True
    assert payload["e40_attention_algebra"]["pass"] is True
    assert payload["decide_fail_closed"]["pass"] is True


# ---------------------------------------------------------------- positive control
def test_positive_control_archived_e40_passes_k4v6_256k_breakthrough() -> None:
    report = val.validate_bundled_e40(REPO_ROOT)
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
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
    assert dig["lm16_fp16_centroids_hex"] == list(val.EXPECTED_LM16_FP16_HEX)
    assert 0.00945 <= dig["lm16_gaussian_mse"] <= 0.00955
    assert dig["manifest_verified"] is True

    env = report["envelope"]
    assert env["simulation_only"] is False
    assert env["fleet_watt_credit_w"] == 0.0
    assert env["status"] == "COMPLETE"
    assert env["receipt_verdict"] == "E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH"
    assert env["derived_receipt_verdict"] == "E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH"

    hw = report["hardware"]
    assert hw["gpu_name"] == "Tesla T4"
    assert hw["power_limit_w"] == pytest.approx(70.0, abs=0.1)
    assert hw["burn_in_steady"] is True

    kern = report["kernels"]
    assert kern["num_sm"] == 40
    assert kern["ptxas_entries_checked"] == 61
    assert kern["ptxas_zero_spill_entries"] == 61
    assert kern["total_spill_bytes"] == 0
    assert kern["total_stack_bytes"] == 0
    assert kern["all_kernels_local_bytes_zero"] is True
    assert kern["runtime_kernels_checked"] == 36
    assert kern["runtime_zero_local_kernels"] == 36

    ctrl = report["controls"]
    assert ctrl["positive_controls_pass"] is True
    assert ctrl["e40_v6_lop3_unpack_exact"] == 512
    assert ctrl["e40_v6_lop3_unpack_wrong_bias_exact"] == 0
    assert ctrl["e40_v6_tile_pack_unpack_exact"] == 4096
    assert ctrl["e40_lm4_tile_vs_deq_exact"] == 4096
    assert ctrl["e39_kv4_tile_pack_unpack_exact"] == 4096
    assert ctrl["e37_w4_lop3_unpack_exact"] == 128
    assert ctrl["e36_int8_unpack_exact"] == 1024
    assert ctrl["pre_timing_arm_checks"] == 360
    assert ctrl["negative_controls_total"] == 90
    assert ctrl["negative_controls_rejected"] == 90

    acc = ctrl["accuracy_stress_suite"]
    assert acc["kernel_dequant_equiv_checks"] == 12
    assert acc["ablation_norot_k4v6_hard_cosine"] == pytest.approx(0.993558, abs=1e-5)
    assert acc["tier_summary"]["e40_k4v6_pack"]["min_core_cosine"] >= 0.99968
    assert acc["tier_summary"]["e40_k4v6_pack"]["hard_competing_cosine"] >= 0.99837
    assert (
        acc["tier_summary"]["e40_k4v6_pack"]["passes_strict_near_lossless_0998_all4"]
        is True
    )
    assert (
        acc["tier_summary"]["e40_lm4_g32"]["passes_strict_near_lossless_0998_core"]
        is False
    )
    assert acc["tier_summary"]["e40_lm4_g32"]["passes_high_fidelity_4bit_0995"] is True

    fp256 = report["memory_footprint"]["context_256k"]
    assert fp256["e38_int8_kv"]["fits_16gb_t4_32L_est"] is False
    assert fp256["e38_int8_kv"]["projected_32L_total_gib"] == pytest.approx(
        19.6021, abs=0.002
    )
    assert fp256["e40_k4v6_pack"]["fits_16gb_t4_32L_est"] is True
    assert fp256["e40_k4v6_pack"]["projected_32L_total_gib"] == pytest.approx(
        13.8521, abs=0.002
    )

    live = report["live_256k_32layer_t4_proof"]
    assert live["e38_int8_kv"]["fits_live_16gb_t4"] is False
    assert live["e40_k4v6_pack"]["fits_live_16gb_t4"] is True
    assert live["e40_k4v6_pack"]["nvml_used_mib"] == pytest.approx(14788.2, abs=0.5)
    assert live["e40_k4v6_pack"]["nvml_total_mib"] == pytest.approx(15360.0, abs=0.5)
    assert live["e40_k4v6_pack"]["live_32L_decode_256k"]["M1"]["output_finite"] is True
    assert live["e40_k4v6_pack"]["live_32L_decode_256k"]["M16"]["output_finite"] is True
    assert live["e40_k4v6_pack"]["live_32L_decode_256k"]["M16"][
        "tok_s_32L_live"
    ] == pytest.approx(124.914, abs=0.1)
    assert live["e39_k4v4_g128"]["live_32L_decode_256k"]["M1"]["output_finite"] is False
    assert live["e40_lm4_g32"]["live_32L_decode_256k"]["M1"]["output_finite"] is False
    assert (
        "LIVE_256K_32L_SYNTHETIC_M1_OVERFLOW_ON_E39_K4V4_G128_AND_E40_LM4_G32"
        in report["flags"]
    )

    perf = report["performance"]
    assert perf["total_blocks"] == 720
    assert perf["total_arm_trials"] == 360
    assert perf["total_timed_iterations"] == 171909
    assert perf["primary_cells_total"] == 360
    assert perf["direct_e39_vs_e38_cells_total"] == 90
    assert perf["k4v6_vs_e38_attn_lat_wins"] == 30
    assert perf["k4v6_vs_e38_attn_lat_losses"] == 0
    assert perf["k4v6_vs_e38_layer_lat_wins"] == 28
    assert perf["k4v6_vs_e38_layer_lat_losses"] == 0
    assert perf["e39_vs_e38_lat_wins"] == 60
    assert perf["lm4_vs_e38_attn_lat_wins"] == 0
    assert perf["lm4_vs_e38_attn_lat_losses"] == 4
    assert perf["lm4_vs_e38_layer_lat_losses"] == 2
    assert perf["lm4_vs_e38_attn_wall_geomean"] == pytest.approx(0.9833, abs=0.001)
    assert perf["min_k4v6_vs_e38_attn_lat_lcb95"] >= 1.08918
    assert perf["min_k4v6_vs_e38_layer_lat_lcb95"] >= 1.05096
    assert perf["min_e39_vs_e38_lat_lcb95"] >= 1.11296
    assert perf["max_trial_wall_vs_event_gap_pct"] < val.MAX_WALL_VS_EVENT_GAP_PCT

    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")


# ---------------------------------------------------------------- digest, mask, LM16, script & AST tamper
def test_tampered_seal_file_pin_rademacher_and_lm16_centroids_fail_closed(
    base_doc: dict[str, Any],
) -> None:
    doc = _fresh(base_doc)
    doc["notes"].append("tampered")
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(doc)
    assert exc.value.code == "DIGEST_MISMATCH"

    with pytest.raises(val.ValidationError) as exc_f:
        val.validate_receipt(
            base_doc,
            receipt_file_sha256="0" * 64,
            expected_receipt_file_sha256=val.EXPECTED_RECEIPT_FILE_SHA256,
        )
    assert exc_f.value.code == "RECEIPT_FILE_SHA256_MISMATCH"

    with pytest.raises(val.ValidationError) as exc_s:
        val.validate_receipt(base_doc, expected_receipt_sha256="f" * 64)
    assert exc_s.value.code == "EXPECTED_DIGEST_MISMATCH"

    doc_rad = _fresh(base_doc)
    doc_rad["rademacher_mask_u32"] = ["0x0", "0x0", "0x0", "0x0"]
    with pytest.raises(val.ValidationError) as exc_rad:
        val.validate_receipt(_reseal(doc_rad))
    assert exc_rad.value.code == "RADEMACHER_MASK_MISMATCH"

    doc_lm = _fresh(base_doc)
    doc_lm["lm16_fp16_centroids_hex"][0] = "0xc178"
    with pytest.raises(val.ValidationError) as exc_lm:
        val.validate_receipt(_reseal(doc_lm))
    assert exc_lm.value.code == "LM16_CENTROIDS_MISMATCH"

    doc_lm_short = _fresh(base_doc)
    doc_lm_short["lm16_fp16_centroids_hex"].pop()
    with pytest.raises(val.ValidationError) as exc_lms:
        val.validate_receipt(_reseal(doc_lm_short))
    assert exc_lms.value.code == "LM16_CENTROIDS_MISMATCH"


def test_tampered_script_and_cuda_source_fail_closed(
    base_doc: dict[str, Any], tmp_path: Path
) -> None:
    tampered_script = tmp_path / "e40_tampered.py"
    tampered_script.write_text(
        ARCHIVED_SCRIPT.read_text(encoding="utf-8") + "\n# tampered\n",
        encoding="utf-8",
    )
    script_sha, cuda_sha, _ = val.load_script_digests(tampered_script)
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(
            base_doc,
            script_sha256_actual=script_sha,
            cuda_source_sha256_actual=cuda_sha,
        )
    assert exc.value.code == "SCRIPT_SHA256_MISMATCH"

    original = ARCHIVED_SCRIPT.read_text(encoding="utf-8")
    modified = original.replace(
        "// VERBATIM E36/E37/E38 CORE PRIMITIVES",
        "// TAMPERED E40 KERNEL HEADER",
        1,
    )
    assert modified != original
    cuda_tampered = tmp_path / "e40_cuda_tampered.py"
    cuda_tampered.write_text(modified, encoding="utf-8")
    t_script_sha, t_cuda_sha, _ = val.load_script_digests(cuda_tampered)

    doc = _fresh(base_doc)
    doc["script_sha256"] = t_script_sha
    doc = _reseal(doc)
    with pytest.raises(val.ValidationError) as exc_c:
        val.validate_receipt(
            doc,
            script_sha256_actual=t_script_sha,
            cuda_source_sha256_actual=t_cuda_sha,
        )
    assert exc_c.value.code == "CUDA_SOURCE_SHA256_MISMATCH"


def test_script_without_cuda_src_or_non_literal_fails_closed(tmp_path: Path) -> None:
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
        ('CUDA_SRC = "good"\nimport __main__\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport operator\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport builtins\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport importlib\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport inspect\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport gc as g\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nfrom gc import get_objects\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nfrom gc import collect\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nimport gc\ngc.get_objects()\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport gc\ngc.get_referrers(1)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nimport gc\nx = gc.garbage\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport gc\ng = gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport gc\ngc = object()\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport gc\ndel gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\nimport gc\ngc.collect(0)\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nimport gc\ngetattr(gc, "collect")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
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
        (
            'CUDA_SRC = "good"\nimport ctypes\ndef f():\n    lib = ctypes.CDLL("x")\n    sigs = {"ok": 1}\n    for name, _ in sigs.items():\n        name = "evil"\n        fn = getattr(lib, name)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\ndef f():\n    lib = ctypes.CDLL("x")\n    sigs = {"ok": 1}\n    for name, _ in sigs.items():\n        fn = getattr(lib, (name := "evil"))\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\ndef f(name):\n    lib = ctypes.CDLL("x")\n    sigs = {"ok": 1}\n    for name, _ in sigs.items():\n        fn = getattr(lib, name)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ntry:\n    1 / 0\nexcept Exception as e:\n    f = e.__traceback__\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ndef f(tb):\n    return tb.tb_frame\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport traceback\ntraceback.walk_stack(None)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nfrom traceback import walk_stack\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport traceback as tb\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport traceback\nt = traceback\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport traceback\ntraceback.print_exc(file=evil)\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nclass traceback:\n    pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ndef traceback():\n    pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch 1:\n    case traceback:\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nfrom os import getpid as traceback\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nimport pickle\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nfrom pickle import loads\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nimport _pickle\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nimport ctypes\nctypes.pythonapi.PyRun_SimpleString(b"x")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nfrom ctypes import pythonapi\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\ngetattr(ctypes, "pythonapi")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport ctypes\nctypes.PyDLL("x")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nclass gc:\n    pass\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        ('CUDA_SRC = "good"\ndef gc():\n    pass\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\nasync def gc():\n    pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch 1:\n    case gc:\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch [1]:\n    case [*gc]:\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch {"a": 1}:\n    case {**gc}:\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nfrom os import getpid as gc\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        ('CUDA_SRC = "good"\nimport os as gc\n', "CUDA_SRC_DYNAMIC_MUTATION"),
        (
            'CUDA_SRC = "good"\ndef f(gc):\n    return gc\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\ntry:\n    pass\nexcept Exception as gc:\n    pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nglobals()["__builtins__"].exec("x = 1")\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nimport sys\nmatch sys:\n    case object(modules=m):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
        (
            'CUDA_SRC = "good"\nmatch obj:\n    case object(__dict__=d):\n        pass\n',
            "CUDA_SRC_DYNAMIC_MUTATION",
        ),
    ],
)
def test_cuda_src_rebinding_mutation_and_gc_attacks_fail_closed(
    tmp_path: Path, snippet: str, expected_code: str
) -> None:
    bad = tmp_path / "rebind.py"
    bad.write_text(snippet, encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc:
        val.load_script_digests(bad)
    assert exc.value.code == expected_code


def test_cuda_src_safe_readonly_lookups_gc_collect_main_guard_and_cdll_loop_permitted(
    tmp_path: Path,
) -> None:
    ok = tmp_path / "safe.py"
    ok.write_text(
        "import ctypes\n"
        "import gc\n"
        "import sys\n"
        "import traceback\n"
        'CUDA_SRC = "good"\n'
        'PATH = globals().get("__file__")\n'
        "def bind(so):\n"
        "    gc.collect()\n"
        "    lib = ctypes.CDLL(so)\n"
        '    sigs = {"e40_init": [ctypes.c_int]}\n'
        "    for name, args in sigs.items():\n"
        "        fn = getattr(lib, name)\n"
        "        fn.argtypes = args\n"
        "    traceback.print_exc(file=sys.stderr)\n"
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
    base_doc: dict[str, Any], bad_val: float
) -> None:
    doc = _fresh(base_doc)
    doc["trials"]["layer_256k"]["16"][0]["arms"]["e40_k4v6_pack"]["wall_ms"] = bad_val
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(doc)
    assert exc.value.code == "NOT_CANONICAL"


def test_duplicate_json_key_utf8_depth_size_surrogate_fail_closed(
    base_doc: dict[str, Any],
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

    doc = _fresh(base_doc)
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
        ("v6_lop3_bool", "SCHEMA"),
        ("cosine_bool", "SCHEMA"),
        ("peak_vram_bool", "SCHEMA"),
        ("live_nvml_bool", "SCHEMA"),
        ("footprint_bpk_bool", "SCHEMA"),
    ],
)
def test_bool_as_int_injection_fails_closed(
    base_doc: dict[str, Any], mutator_name: str, expected_code: str
) -> None:
    doc = _fresh(base_doc)
    if mutator_name == "credit_false":
        doc["fleet_watt_credit_w"] = False
    elif mutator_name == "model_m_bool":
        doc["model_config"]["M"] = [True, 2, 4, 8, 16]
    elif mutator_name == "seeds_bool":
        doc["protocol"]["seeds"] = [True, 137, 2026]
    elif mutator_name == "cc_bool":
        doc["hardware"]["compute_capability"] = [7, True]
    elif mutator_name == "iters_bool":
        doc["trials"]["attn_64k"]["1"][0]["arms"]["e40_k4v6_pack"]["blocks"][0][
            "iters"
        ] = True
    elif mutator_name == "ptxas_stack_bool":
        sym = next(iter(doc["nvcc_build"]["ptxas"]))
        doc["nvcc_build"]["ptxas"][sym]["stack_bytes"] = False
    elif mutator_name == "local_bytes_bool":
        kname = next(iter(doc["kernel_facts"]["e40_k4v6_attn_kernels"]))
        doc["kernel_facts"]["e40_k4v6_attn_kernels"][kname]["local_bytes"] = False
    elif mutator_name == "v6_lop3_bool":
        doc["positive_controls"]["e40_v6_lop3_unpack_exact"] = True
    elif mutator_name == "cosine_bool":
        doc["trials"]["layer_256k"]["1"][0]["arms"]["e40_k4v6_pack"]["correctness"][
            "cosine"
        ] = True
    elif mutator_name == "peak_vram_bool":
        doc["peak_vram_overall_gib"] = True
    elif mutator_name == "live_nvml_bool":
        doc["live_256k_32layer_t4_proof"]["e40_k4v6_pack"]["nvml_memory"][
            "used_mib"
        ] = True
    elif mutator_name == "footprint_bpk_bool":
        doc["memory_footprint"]["context_256k"]["e40_k4v6_pack"][
            "bytes_per_kv_head_pair"
        ] = True
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(_reseal(doc))
    assert exc.value.code == expected_code


# ---------------------------------------------------------------- watt credit
@pytest.mark.parametrize("credit", [0.1, 15.0, -0.5])
def test_nonzero_fleet_watt_credit_and_extra_credit_field_fail_closed(
    base_doc: dict[str, Any], credit: float
) -> None:
    doc = _fresh(base_doc)
    doc["fleet_watt_credit_w"] = credit
    with pytest.raises(val.ValidationError) as exc:
        val.validate_receipt(_reseal(doc))
    assert exc.value.code == "WATT_CREDIT_CLAIMED"

    doc2 = _fresh(base_doc)
    doc2["speculative_watt_credit_w"] = 0.0
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_receipt(_reseal(doc2))
    assert exc2.value.code == "WATT_CREDIT_CLAIMED"


# ---------------------------------------------------------------- spills, power cap, & dynamic summary counts
def test_register_spill_stack_local_bytes_missing_fields_and_dynamic_summary_counts(
    base_doc: dict[str, Any],
) -> None:
    first_e40_sym = next(k for k in base_doc["nvcc_build"]["ptxas"] if "e40" in k)

    # Unreconciled spill_store > 0 -> DERIVED_MISMATCH
    doc_lie = _fresh(base_doc)
    doc_lie["nvcc_build"]["ptxas"][first_e40_sym]["spill_store_bytes"] = 4
    with pytest.raises(val.ValidationError) as exc_lie:
        val.validate_receipt(_reseal(doc_lie))
    assert exc_lie.value.code == "DERIVED_MISMATCH"

    # Consistently recorded 4-byte spill_store -> HOLD AND summary prints 60/61 (never 61/61!)
    doc_spill = _fresh(base_doc)
    doc_spill["nvcc_build"]["ptxas"][first_e40_sym]["spill_store_bytes"] = 4
    doc_spill["nvcc_build"]["total_spill_bytes"] = 4
    doc_spill["nvcc_build"]["zero_register_spills"] = False
    doc_spill["correctness_failures"] = ["register spills detected: 4 bytes"]
    doc_spill["verdict"] = "E40_REJECTED_FAIL_CLOSED"
    rep_spill = val.validate_receipt(_reseal(doc_spill))
    assert rep_spill["verdict"] == "HOLD"
    assert "KERNEL_REGISTER_SPILL_DETECTED" in rep_spill["holds"]
    assert rep_spill["kernels"]["ptxas_zero_spill_entries"] == 60
    rendered_spill = val.render_summary(rep_spill)
    assert "60/61 PTXAS entries zero-spill" in rendered_spill
    assert "61/61 PTXAS entries zero-spill" not in rendered_spill

    # Consistently recorded 16-byte stack frame -> HOLD AND summary prints 60/61
    doc_stack = _fresh(base_doc)
    doc_stack["nvcc_build"]["ptxas"][first_e40_sym]["stack_bytes"] = 16
    doc_stack["nvcc_build"]["total_stack_bytes"] = 16
    doc_stack["nvcc_build"]["zero_register_spills"] = False
    doc_stack["correctness_failures"] = ["register spills detected: 16 bytes"]
    doc_stack["verdict"] = "E40_REJECTED_FAIL_CLOSED"
    rep_stack = val.validate_receipt(_reseal(doc_stack))
    assert rep_stack["verdict"] == "HOLD"
    assert "KERNEL_STACK_FRAME_NONZERO" in rep_stack["holds"]
    assert "60/61 PTXAS entries zero-spill" in val.render_summary(rep_stack)

    # Runtime local_bytes > 0 unreconciled -> DERIVED_MISMATCH; reconciled -> HOLD + 35/36 (never 36/36!)
    doc_loc = _fresh(base_doc)
    kname = next(iter(doc_loc["kernel_facts"]["layer_kernels"]))
    doc_loc["kernel_facts"]["layer_kernels"][kname]["local_bytes"] = 16
    with pytest.raises(val.ValidationError) as exc_loc:
        val.validate_receipt(_reseal(doc_loc))
    assert exc_loc.value.code == "DERIVED_MISMATCH"

    doc_loc["kernel_facts"]["all_kernels_local_bytes_zero"] = False
    rep_loc = val.validate_receipt(_reseal(doc_loc))
    assert rep_loc["verdict"] == "HOLD"
    assert "KERNEL_LOCAL_BYTES_NONZERO" in rep_loc["holds"]
    assert rep_loc["kernels"]["runtime_zero_local_kernels"] == 35
    rendered_loc = val.render_summary(rep_loc)
    assert "35/36 queried runtime kernels local_bytes==0" in rendered_loc
    assert "36/36 queried runtime kernels local_bytes==0" not in rendered_loc

    # Zero default-0 enforcement: missing spill/stack fields, missing PTXAS symbol, missing runtime kernel -> SCHEMA
    for missing_field in ("stack_bytes", "spill_store_bytes", "spill_load_bytes"):
        doc_mf = _fresh(base_doc)
        del doc_mf["nvcc_build"]["ptxas"][first_e40_sym][missing_field]
        with pytest.raises(val.ValidationError) as exc_mf:
            val.validate_receipt(_reseal(doc_mf))
        assert exc_mf.value.code == "SCHEMA"

    doc_miss_sym = _fresh(base_doc)
    del doc_miss_sym["nvcc_build"]["ptxas"][first_e40_sym]
    with pytest.raises(val.ValidationError) as exc_ms:
        val.validate_receipt(_reseal(doc_miss_sym))
    assert exc_ms.value.code == "SCHEMA"

    doc_miss_rt = _fresh(base_doc)
    del doc_miss_rt["kernel_facts"]["layer_kernels"][kname]
    with pytest.raises(val.ValidationError) as exc_rt:
        val.validate_receipt(_reseal(doc_miss_rt))
    assert exc_rt.value.code == "SCHEMA"


@pytest.mark.parametrize("watts", [65.0, 250.0])
def test_resealed_non_70w_power_limit_holds_with_dynamic_telemetry_caveats(
    base_doc: dict[str, Any], tmp_path: Path, watts: float
) -> None:
    """Resealed 65 W / 250 W HOLD receipts emit dynamic caveats (never static 70 W)."""
    doc_bad = _fresh(base_doc)
    doc_bad["hardware"]["power_limit_w"] = watts
    sealed = _reseal(doc_bad)
    rep = val.validate_receipt(sealed)
    assert rep["verdict"] == "HOLD"
    assert "POWER_LIMIT_NOT_70W" in rep["holds"]
    caveats_text = " ".join(rep["caveats"])
    assert f"{watts:g} W power limit" in caveats_text
    assert f"at {watts:g} W limit" in caveats_text
    assert "70 W T4 sw_power_cap regime" not in caveats_text
    assert "70 W sw_power_cap" not in caveats_text
    assert "Receipt telemetry summary (HOLD, Tesla T4," in caveats_text

    path_bad = _write_json(tmp_path / f"r{int(watts)}w.json", sealed)
    assert CLI.main(["--receipt", str(path_bad), "--no-script"]) == 1


# ---------------------------------------------------------------- physical live 32L 256K tampering
def test_live_32l_256k_proof_tampering_and_honest_holds(
    base_doc: dict[str, Any],
) -> None:
    # 1. Forged e38_int8_kv fitting live on 16 GB T4 -> DERIVED_MISMATCH
    doc_e38 = _fresh(base_doc)
    doc_e38["live_256k_32layer_t4_proof"]["e38_int8_kv"]["fits_live_16gb_t4"] = True
    with pytest.raises(val.ValidationError) as exc_e38:
        val.validate_receipt(_reseal(doc_e38))
    assert exc_e38.value.code == "DERIVED_MISMATCH"

    # 2. Fake small PyTorch allocation (< projected 13.852 GiB) -> DERIVED_MISMATCH
    doc_small = _fresh(base_doc)
    doc_small["live_256k_32layer_t4_proof"]["e40_k4v6_pack"]["allocated_torch_gib"] = (
        1.5
    )
    with pytest.raises(val.ValidationError) as exc_small:
        val.validate_receipt(_reseal(doc_small))
    assert exc_small.value.code == "DERIVED_MISMATCH"

    # 3. Forged NVML used_mib + free_mib != total_mib -> DERIVED_MISMATCH
    doc_nvml = _fresh(base_doc)
    doc_nvml["live_256k_32layer_t4_proof"]["e40_k4v6_pack"]["nvml_memory"][
        "free_mib"
    ] = 2000.0
    with pytest.raises(val.ValidationError) as exc_nvml:
        val.validate_receipt(_reseal(doc_nvml))
    assert exc_nvml.value.code == "DERIVED_MISMATCH"

    # 4. Forged tok_s_32L_live inconsistent with wall_ms_32L_live -> DERIVED_MISMATCH
    doc_tok = _fresh(base_doc)
    doc_tok["live_256k_32layer_t4_proof"]["e40_k4v6_pack"]["live_32L_decode_256k"][
        "M16"
    ]["tok_s_32L_live"] = 999.0
    with pytest.raises(val.ValidationError) as exc_tok:
        val.validate_receipt(_reseal(doc_tok))
    assert exc_tok.value.code == "DERIVED_MISMATCH"

    # 5. peak_vram_overall_gib below live allocation -> DERIVED_MISMATCH
    doc_pk = _fresh(base_doc)
    doc_pk["peak_vram_overall_gib"] = 10.0
    with pytest.raises(val.ValidationError) as exc_pk:
        val.validate_receipt(_reseal(doc_pk))
    assert exc_pk.value.code == "DERIVED_MISMATCH"

    # 6. Honest non-finite output on K4V6 M1 live 32L -> HOLD LIVE_256K_K4V6_OUTPUT_NONFINITE
    doc_nf = _fresh(base_doc)
    doc_nf["live_256k_32layer_t4_proof"]["e40_k4v6_pack"]["live_32L_decode_256k"]["M1"][
        "output_finite"
    ] = False
    rep_nf = val.validate_receipt(_reseal(doc_nf))
    assert rep_nf["verdict"] == "HOLD"
    assert "LIVE_256K_K4V6_OUTPUT_NONFINITE" in rep_nf["holds"]

    # 7. Honest K4V6 OOM on live 32L 256K -> verdict degrades to E40_PARETO_FRONTIER_WIN -> HOLD
    doc_oom = _fresh(base_doc)
    doc_oom["live_256k_32layer_t4_proof"]["e40_k4v6_pack"] = {
        "fits_live_16gb_t4": False,
        "error": "CUDA out of memory",
    }
    _recompute_verdict(doc_oom)
    assert doc_oom["verdict"] == "E40_PARETO_FRONTIER_WIN"
    rep_oom = val.validate_receipt(_reseal(doc_oom))
    assert rep_oom["verdict"] == "HOLD"
    assert "LIVE_256K_K4V6_DID_NOT_FIT" in rep_oom["holds"]
    assert "RECEIPT_VERDICT_NOT_E40_K4V6_BREAKTHROUGH" in rep_oom["holds"]


# ---------------------------------------------------------------- accuracy, ablations, dequant equiv & V6 hi2 neg control
def test_accuracy_stress_suite_tier_tamper_deq_equiv_and_ablation_holds(
    base_doc: dict[str, Any],
) -> None:
    # Forged passes_strict_near_lossless_0998_core=True on LM4-g32 -> DERIVED_MISMATCH
    doc_tier = _fresh(base_doc)
    doc_tier["accuracy_stress_suite"]["tier_summary"]["e40_lm4_g32"][
        "passes_strict_near_lossless_0998_core"
    ] = True
    with pytest.raises(val.ValidationError) as exc_tier:
        val.validate_receipt(_reseal(doc_tier))
    assert exc_tier.value.code == "DERIVED_MISMATCH"

    # Failing kernel_vs_dequant_fp32_h0 reconciled -> HOLD
    doc_deq = _fresh(base_doc)
    doc_deq["accuracy_stress_suite"]["distributions"]["needle_sharp"]["variants"][
        "e40_k4v6_pack"
    ]["kernel_vs_dequant_fp32_h0"]["cosine"] = 0.99
    doc_deq["correctness_failures"] = ["kernel_vs_deq failed"]
    doc_deq["verdict"] = "E40_REJECTED_FAIL_CLOSED"
    rep_deq = val.validate_receipt(_reseal(doc_deq))
    assert rep_deq["verdict"] == "HOLD"
    assert "KERNEL_DEQUANT_EQUIV_FAILED" in rep_deq["holds"]

    # Tampered norot K4V6 ablation (no degradation below 0.998) -> HOLD
    doc_norot = _fresh(base_doc)
    doc_norot["accuracy_stress_suite"]["distributions"]["llama_hard_competing_needles"][
        "variants"
    ]["ablation_norot_k4v6"]["cosine"] = 0.999
    rep_norot = val.validate_receipt(_reseal(doc_norot))
    assert rep_norot["verdict"] == "HOLD"
    assert "ABLATION_NOROT_K4V6_NO_DEGRADATION" in rep_norot["holds"]

    # Honest K4V6 hard-needle degradation below 0.998 -> E40_K4V6_CORE_NEAR_LOSSLESS_WIN -> HOLD
    doc_core = _fresh(base_doc)
    doc_core["accuracy_stress_suite"]["distributions"]["llama_hard_competing_needles"][
        "variants"
    ]["e40_k4v6_pack"]["cosine"] = 0.997
    ts_k6 = doc_core["accuracy_stress_suite"]["tier_summary"]["e40_k4v6_pack"]
    ts_k6["hard_competing_cosine"] = 0.997
    ts_k6["min_all4_cosine"] = 0.997
    ts_k6["passes_strict_near_lossless_0998_all4"] = False
    _recompute_verdict(doc_core)
    assert doc_core["verdict"] == "E40_K4V6_CORE_NEAR_LOSSLESS_WIN"
    rep_core = val.validate_receipt(_reseal(doc_core))
    assert rep_core["verdict"] == "HOLD"
    assert "K4V6_STRICT_NEAR_LOSSLESS_NOT_MET" in rep_core["holds"]
    assert "RECEIPT_VERDICT_NOT_E40_K4V6_BREAKTHROUGH" in rep_core["holds"]


def test_v6_hi2_bitplane_negative_control_tampering_and_honest_hold(
    base_doc: dict[str, Any],
) -> None:
    hi2_idx = next(
        idx
        for idx, item in enumerate(base_doc["negative_controls"])
        if "hi2 bitplane only" in item["control"]
    )

    # Forged rejected=True while metrics pass K4V6 attn gate -> DERIVED_MISMATCH
    doc_forged = _fresh(base_doc)
    doc_forged["negative_controls"][hi2_idx]["metrics"] = {
        "finite": True,
        "cosine": 0.9999,
        "max_abs_err": 0.01,
        "rel_l2_err": 0.01,
    }
    with pytest.raises(val.ValidationError) as exc_f:
        val.validate_receipt(_reseal(doc_forged))
    assert exc_f.value.code == "DERIVED_MISMATCH"

    # Honestly unrejected hi2 bitplane fault -> HOLD NEGATIVE_CONTROL_NOT_REJECTED
    doc_unrej = _fresh(doc_forged)
    doc_unrej["negative_controls"][hi2_idx]["rejected"] = False
    doc_unrej["correctness_failures"] = ["negative control not rejected: hi2 bitplane"]
    doc_unrej["verdict"] = "E40_REJECTED_FAIL_CLOSED"
    rep_unrej = val.validate_receipt(_reseal(doc_unrej))
    assert rep_unrej["verdict"] == "HOLD"
    assert "NEGATIVE_CONTROL_NOT_REJECTED" in rep_unrej["holds"]
    assert rep_unrej["controls"]["negative_controls_rejected"] == 89


# ---------------------------------------------------------------- summary, scaling, footprint, verdicts & controls
def test_forged_summary_scaling_footprint_and_verdict_fail_closed(
    base_doc: dict[str, Any],
) -> None:
    doc1 = _fresh(base_doc)
    doc1["summary"]["layer_256k"]["16"]["comparisons"]["e40_k4v6_pack"]["e38_int8_kv"][
        "wall_ms"
    ]["call"] = "TIE"
    with pytest.raises(val.ValidationError) as exc1:
        val.validate_receipt(_reseal(doc1))
    assert exc1.value.code == "FABRICATED_SUMMARY"

    doc2 = _fresh(base_doc)
    doc2["summary"]["attn_256k"]["1"]["comparisons"]["e39_k4v4_vs_e38_int8"]["wall_ms"][
        "geomean"
    ] = 9.9
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_receipt(_reseal(doc2))
    assert exc2.value.code == "FABRICATED_SUMMARY"

    doc3 = _fresh(base_doc)
    doc3["context_scaling"]["layer"]["16"]["e40_k4v6_pack"]["attn_share_pct_256k"] = (
        10.0
    )
    with pytest.raises(val.ValidationError) as exc3:
        val.validate_receipt(_reseal(doc3))
    assert exc3.value.code == "FABRICATED_SUMMARY"

    doc4 = _fresh(base_doc)
    doc4["memory_footprint"]["context_256k"]["e40_k4v6_pack"][
        "projected_32L_total_gib"
    ] = 2.0
    with pytest.raises(val.ValidationError) as exc4:
        val.validate_receipt(_reseal(doc4))
    assert exc4.value.code == "DERIVED_MISMATCH"

    doc5 = _fresh(base_doc)
    doc5["verdict"] = "E40_PARETO_FRONTIER_WIN"
    with pytest.raises(val.ValidationError) as exc5:
        val.validate_receipt(_reseal(doc5))
    assert exc5.value.code == "VERDICT_MISMATCH"


def test_genuine_loss_k4v6_vs_e38_holds_fail_closed(base_doc: dict[str, Any]) -> None:
    doc = _fresh(base_doc)
    for t in doc["trials"]["layer_256k"]["1"]:
        for b in t["arms"]["e40_k4v6_pack"]["blocks"]:
            b["wall_ms"] = 4.50
            b["event_ms"] = 4.50
    _recompute_cell_from_blocks(doc, "layer_256k", 1)
    assert doc["verdict"] != "E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH"
    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "PERFORMANCE_LOSS_K4V6_VS_E38" in rep["holds"]


def test_omitted_duplicated_trial_m_seed_block_order_and_gates_fail_closed(
    base_doc: dict[str, Any],
) -> None:
    doc_miss = _fresh(base_doc)
    doc_miss["trials"]["layer_256k"]["8"].pop()
    with pytest.raises(val.ValidationError) as exc_miss:
        val.validate_receipt(_reseal(doc_miss))
    assert exc_miss.value.code == "MISSING_SEED"

    doc_extra = _fresh(base_doc)
    doc_extra["trials"]["layer_256k"]["8"].append(
        copy.deepcopy(doc_extra["trials"]["layer_256k"]["8"][0])
    )
    with pytest.raises(val.ValidationError) as exc_extra:
        val.validate_receipt(_reseal(doc_extra))
    assert exc_extra.value.code == "SEED_MISMATCH"

    doc_ord = _fresh(base_doc)
    order = doc_ord["block_order"]["42"]["256k"]
    order[0], order[1] = order[1], order[0]
    with pytest.raises(val.ValidationError) as exc_ord:
        val.validate_receipt(_reseal(doc_ord))
    assert exc_ord.value.code == "BLOCK_ORDER_MISMATCH"

    doc_gate = _fresh(base_doc)
    doc_gate["gates"]["accuracy_tiers"]["strict_near_lossless"]["cosine"] = 0.95
    with pytest.raises(val.ValidationError) as exc_gate:
        val.validate_receipt(_reseal(doc_gate))
    assert exc_gate.value.code == "GATE_TAMPERED"

    doc_spgate = _fresh(base_doc)
    doc_spgate["gates"]["zero_register_spills"] = False
    with pytest.raises(val.ValidationError) as exc_sp:
        val.validate_receipt(_reseal(doc_spgate))
    assert exc_sp.value.code == "GATE_TAMPERED"


def test_simulation_only_trial_gap_controls_energy_and_multiseed_hold(
    base_doc: dict[str, Any],
) -> None:
    # simulation_only=True -> HOLD
    doc_sim = _fresh(base_doc)
    doc_sim["simulation_only"] = True
    rep_sim = val.validate_receipt(_reseal(doc_sim))
    assert rep_sim["verdict"] == "HOLD"
    assert "E40_SIMULATED_RECEIPT_IS_NOT_EVIDENCE" in rep_sim["holds"]

    # Trial wall_vs_event_gap_pct > 2.0% -> HOLD
    doc_gap = _fresh(base_doc)
    arm = doc_gap["trials"]["layer_128k"]["4"][0]["arms"]["e40_k4v6_pack"]
    for b in arm["blocks"]:
        b["wall_ms"] = float(f"{b['event_ms'] * 1.03:.6g}")
    doc_gap["correctness_failures"] = ["wall_vs_event_gap_pct > 2.0%"]
    _recompute_cell_from_blocks(doc_gap, "layer_128k", 4)
    rep_gap = val.validate_receipt(_reseal(doc_gap))
    assert rep_gap["verdict"] == "HOLD"
    assert "WALL_VS_EVENT_GAP_EXCEEDS_2PCT" in rep_gap["holds"]

    # Forged positive_controls.pass -> DERIVED_MISMATCH
    doc_pc = _fresh(base_doc)
    doc_pc["positive_controls"]["e40_v6_lop3_unpack_exact"] = 511
    with pytest.raises(val.ValidationError) as exc_pc:
        val.validate_receipt(_reseal(doc_pc))
    assert exc_pc.value.code == "DERIVED_MISMATCH"

    # Per-block fallback energy method while energy.is_fallback=False -> DERIVED_MISMATCH
    doc_bm = _fresh(base_doc)
    a0 = doc_bm["trials"]["attn_64k"]["1"][0]["arms"]["e40_k4v6_pack"]
    a0["blocks"][0]["energy_method"] = "power_trapezoid"
    a0["energy_methods"] = sorted({b["energy_method"] for b in a0["blocks"]})
    with pytest.raises(val.ValidationError) as exc_bm:
        val.validate_receipt(_reseal(doc_bm))
    assert exc_bm.value.code == "DERIVED_MISMATCH"


@pytest.mark.parametrize("bad_seed_count", [2, 3])
def test_multi_seed_honest_failure_holds_without_derived_mismatch(
    base_doc: dict[str, Any], bad_seed_count: int
) -> None:
    """Honest 2-seed and 3-seed cosine failures must HOLD, never false DERIVED_MISMATCH."""
    doc = _fresh(base_doc)
    for seed_idx in range(bad_seed_count):
        arm = doc["trials"]["layer_256k"]["1"][seed_idx]["arms"]["e40_k4v6_pack"]
        arm["correctness"]["cosine"] = 0.90
    doc["summary"]["layer_256k"]["1"]["arms"]["e40_k4v6_pack"]["worst"]["cosine"] = 0.90
    doc["correctness_failures"] = [
        "layer_256k M=1 e40_k4v6_pack: cosine=0.9 (limit >= 0.995)"
    ]
    doc["verdict"] = "E40_REJECTED_FAIL_CLOSED"
    rep = val.validate_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "CORRECTNESS_GATES_FAILED" in rep["holds"]


# ---------------------------------------------------------------- CLI, atomic --out & stdout retraction
def test_cli_archived_pinned_markdown_and_json_match_api(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert CLI.main(["--archived", "--format", "summary"]) == 0
    out = capsys.readouterr()
    assert out.out.startswith(
        "SILICON E40-K4V6-256K PASS [OFFLINE_RECEIPT_VERIFICATION] "
        "receipt_verdict=E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH\n"
    )
    assert "K4V6 vs E38 latency: attn=30/30 WIN (0 LOSS" in out.out
    assert "layer=28/30 WIN (0 LOSS" in out.out
    assert "61/61 PTXAS entries zero-spill" in out.out
    assert "36/36 queried runtime kernels local_bytes==0" in out.out
    assert "Watt credit: fleet 0.0 W, speculative 0.0 W" in out.out
    assert out.err == ""

    assert CLI.main(["--pinned", "--format", "markdown"]) == 0
    md = capsys.readouterr().out
    assert "#### Suite A —" in md
    assert "0.00032623" in md
    assert "0.000994205" in md
    assert "15,095.1 MiB" in md
    assert "2,004 MiB" in md

    assert CLI.main(["--archived", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    api_rep = val.validate_bundled_e40(REPO_ROOT)
    # CLI --archived does not scan repo-root SHA256SUMS.txt; all other fields match.
    parsed_d = dict(parsed["digests"])
    api_d = dict(api_rep["digests"])
    assert api_d["manifest_verified"] is True
    parsed_d["manifest_verified"] = True
    assert {**parsed, "digests": parsed_d} == {
        k: v for k, v in api_rep.items() if k != "report_sha256"
    } | {"report_sha256": parsed["report_sha256"]}


def test_cli_out_writes_atomically_and_refuses_input_clobber_or_symlink(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt_copy = tmp_path / val.BUNDLED_RECEIPT_NAME
    script_copy = tmp_path / val.BUNDLED_SCRIPT_NAME
    shutil.copy2(ARCHIVED_RECEIPT, receipt_copy)
    shutil.copy2(ARCHIVED_SCRIPT, script_copy)

    out_file = tmp_path / "report.json"
    assert (
        CLI.main(
            [
                "--receipt",
                str(receipt_copy),
                "--script",
                str(script_copy),
                "--json",
                "--out",
                str(out_file),
            ]
        )
        == 0
    )
    assert out_file.read_text(encoding="utf-8") == capsys.readouterr().out

    assert (
        CLI.main(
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
        CLI.main(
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
        CLI.main(
            [
                "--receipt",
                str(receipt_copy),
                "--script",
                str(script_copy),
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
    assert CLI.main(["--receipt", str(symlink_in), "--no-script"]) == 2
    assert capsys.readouterr().err.startswith("ERROR SYMLINK_REFUSED: ")


@pytest.mark.parametrize(
    "args",
    [
        ["--archived", "--receipt", "x.json"],
        ["--archived", "--script", "x.py"],
        ["--archived", "--no-script"],
        ["--archived", "--expected-receipt-file-sha256", "0" * 64],
        ["--archived", "--expected-receipt-sha256", "0" * 64],
        ["--archived", "--expected-script-sha256", "0" * 64],
        ["--archived", "--expected-cuda-source-sha256", "0" * 64],
        ["--pinned", "--expected-receipt-sha256", ""],
        ["--pinned", "--no-script"],
        ["--json", "--format", "markdown"],
        ["--unknown"],
    ],
)
def test_cli_usage_errors_exit_2(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert CLI.main(args) == 2
    err = capsys.readouterr().err
    assert "usage:" in err
    if any(a in args for a in ("--archived", "--pinned")):
        assert "immutably locked and cannot be combined with" in err


def test_validate_evidence_dir_refuses_pin_archived_with_expected_overrides() -> None:
    zero = "0" * 64
    with pytest.raises(val.ValidationError) as exc1:
        val.validate_evidence_dir(
            ARCHIVE_DIR, pin_archived=True, expected_receipt_file_sha256=zero
        )
    assert exc1.value.code == "CONFLICTING_PINS"

    with pytest.raises(val.ValidationError) as exc2:
        val.validate_evidence_dir(
            ARCHIVE_DIR, pin_archived=True, expected_receipt_sha256=zero
        )
    assert exc2.value.code == "CONFLICTING_PINS"

    with pytest.raises(val.ValidationError) as exc3:
        val.validate_evidence_dir(
            ARCHIVE_DIR, pin_archived=True, expected_script_sha256=zero
        )
    assert exc3.value.code == "CONFLICTING_PINS"

    with pytest.raises(val.ValidationError) as exc4:
        val.validate_evidence_dir(
            ARCHIVE_DIR, pin_archived=True, expected_cuda_source_sha256=zero
        )
    assert exc4.value.code == "CONFLICTING_PINS"


def test_live_32l_caveats_disclose_chained_passes_zero_kv_and_unexplained_gap() -> None:
    joined = " ".join(val.CAVEATS)
    assert "256 chained layer applications" in joined
    assert "torch.zeros" in joined
    assert "not evidence of greater numerical stability" in joined
    assert "unexplained by recorded telemetry" in joined
    assert "cooler" not in joined.casefold()


def test_cli_help_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    assert CLI.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "--archived" in out
    assert "--pinned" in out
    assert "--format" in out
    assert "--json" in out


class _FullStream(io.StringIO):
    def write(self, text: str) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")


class _ScriptedRawStream:
    def __init__(self, plan: list[Any], *, fail_flush: bool = False) -> None:
        self._plan = list(plan)
        self._fail_flush = fail_flush
        self.received = bytearray()
        self.flushed = False

    def write(self, b: memoryview) -> Any:
        if not self._plan:
            self.received.extend(b)
            return len(b)
        step = self._plan.pop(0)
        if type(step) is not int or step <= 0:
            return step
        n = min(step, len(b))
        self.received.extend(b[:n])
        return n

    def flush(self) -> None:
        if self._fail_flush:
            raise BlockingIOError(errno.EAGAIN, "flush would block")
        self.flushed = True


def test_cli_write_all_bytes_handles_short_writes_and_fails_closed_on_none_zero_bool_or_flush() -> (
    None
):
    ok_raw = _ScriptedRawStream([3, 4, 100])
    CLI._write_all_bytes(ok_raw, b"hello world!")
    assert bytes(ok_raw.received) == b"hello world!"
    assert ok_raw.flushed is True

    for bad_plan in ([None], [2, None], [0], [-1], [True]):
        bad_raw = _ScriptedRawStream(bad_plan)
        with pytest.raises(OSError, match="stdout write failed or would block"):
            CLI._write_all_bytes(bad_raw, b"hello")

    flush_err_raw = _ScriptedRawStream([100], fail_flush=True)
    with pytest.raises(OSError, match="stdout write failed or would block"):
        CLI._write_all_bytes(flush_err_raw, b"hello")


@pytest.mark.parametrize("broken", ["full", "missing", "closed"])
def test_cli_undeliverable_stdout_exits_2_and_retracts_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    stream: Any = None
    if broken == "full":
        stream = _FullStream()
    elif broken == "closed":
        stream = io.StringIO()
        stream.close()
    target = tmp_path / "report.json"
    monkeypatch.setattr(sys, "stdout", stream)
    code = CLI.main(["--archived", "--out", str(target)])
    monkeypatch.undo()
    assert code == 2
    assert not target.exists()


def test_cli_broken_stderr_does_not_change_exit_code(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stderr", _FullStream())
    passed = CLI.main(["--archived"])
    usage = CLI.main(["--unknown"])
    monkeypatch.undo()
    assert (passed, usage) == (0, 2)
    assert capsys.readouterr().out.startswith("SILICON E40-K4V6-256K PASS ")


def test_cli_subprocess_under_optimized_python_covers_pass_refuse_and_hold(
    base_doc: dict[str, Any], tmp_path: Path
) -> None:
    ok = _run_cli(["--archived", "--json"], tmp_path, "-O")
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["verdict"] == "PASS"

    tampered = tmp_path / "tampered.json"
    tampered.write_text(
        ARCHIVED_RECEIPT.read_text(encoding="utf-8").replace(
            "E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH", "E40_TAMPERED", 1
        ),
        encoding="utf-8",
    )
    bad = _run_cli(["--receipt", str(tampered), "--json"], tmp_path, "-O")
    assert bad.returncode == 2
    assert json.loads(bad.stdout)["error_code"] == "DIGEST_MISMATCH"

    sim_doc = _fresh(base_doc)
    sim_doc["simulation_only"] = True
    sim_path = _write_json(tmp_path / "sim.json", _reseal(sim_doc))
    held = _run_cli(["--receipt", str(sim_path), "--no-script"], tmp_path, "-O")
    assert held.returncode == 1
    assert "SILICON E40-K4V6-256K HOLD" in held.stdout
    assert "E40_SIMULATED_RECEIPT_IS_NOT_EVIDENCE" in held.stdout


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_cli_dev_full_stdout_exits_2_and_retracts_report(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    with open("/dev/full", "w", encoding="utf-8") as full:
        done = _run_cli(
            ["--archived", "--out", str(target)],
            tmp_path,
            stdout=full,
            stderr=subprocess.PIPE,
        )
    assert done.returncode == 2
    assert done.stderr.startswith("ERROR STDOUT: ")
    assert not target.exists()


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
@pytest.mark.parametrize("extra_args", [[], ["--json"]])
def test_cli_unbuffered_nonblocking_full_and_partial_pipes_exit_2_and_retract_out(
    tmp_path: Path, py_flags: tuple[str, ...], extra_args: list[str]
) -> None:
    """End-to-end subprocess regression under BOTH python3 -B -u AND -B -O -u."""
    # 1. Completely full O_NONBLOCK pipe: FileIO.write returns None -> exit 2 & retract --out
    target_full = tmp_path / "full_report.json"
    r_fd, w_fd = os.pipe()
    try:
        prefilled = _fill_pipe_nonblocking(w_fd)
        assert prefilled > 0
        done_full = _run_cli(
            ["--archived", *extra_args, "--out", str(target_full)],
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

    # 2. Partially full O_NONBLOCK pipe (only 256B free -> short write then None) -> exit 2 & retract --out
    target_partial = tmp_path / "partial_report.json"
    r_fd2, w_fd2 = os.pipe()
    try:
        _fill_pipe_nonblocking(w_fd2)
        assert len(os.read(r_fd2, 256)) == 256
        done_partial = _run_cli(
            ["--archived", *extra_args, "--out", str(target_partial)],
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

    # 3. Positive control: normal working pipe delivers exit 0 & exact full report bytes
    target_ok = tmp_path / "ok_report.json"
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
                str(CLI_PATH),
                "--archived",
                *extra_args,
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
    if "--json" in extra_args:
        assert bytes(received) == out_bytes
    else:
        expected_summary = (val.render_summary(parsed_out) + "\n").encode("utf-8")
        assert bytes(received) == expected_summary
        assert b"SILICON E40-K4V6-256K PASS" in received
        assert b"61/61 PTXAS entries zero-spill" in received


def test_precision_polish_dequant_bounds_vram_and_qualified_wording() -> None:
    """Verify precision-audit fixes: conservative bounds, VRAM, MIO/OOM/embed wording."""
    assert val.TESLA_T4_USABLE_VRAM_MIB == pytest.approx(15095.1, abs=1e-6)
    assert val.T4_REPORTED_VRAM_MIB == 15360

    rep = val.validate_bundled_e40(REPO_ROOT)
    joined = " ".join(rep["caveats"])
    assert "rel_l2 <= 0.000327" in joined
    assert "0.00032623" in joined
    assert "max_abs_err <= 0.000995" in joined
    assert "0.000994205" in joined
    assert "<= 0.000326" not in joined
    assert "<= 0.000994" not in joined
    assert "no direct hardware MIO-saturation counters" in joined
    assert "analytical rather than an attempted allocation" in joined
    assert "2,004 MiB" in joined
    assert "15,095.1 MiB" in joined
    assert "first-ever" not in joined.casefold()
    assert "70 W T4 sw_power_cap regime" in joined
