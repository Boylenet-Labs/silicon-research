"""Hermetic tests for Bundle 20 (SILICON E51 + E52) unified validator & CLI.

All synthetic OPSEC test probes are constructed dynamically so this file contains
zero private IPs, zero hostnames, zero local home paths, and zero secret literals.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

STAGING_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = STAGING_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silicon_research import e51_e52_hetero_v2_dissection_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / val.COMPANION_ANALYZER_NAME
TEST_SUITE_PATH = Path(__file__).resolve()
BUNDLE_DIR = STAGING_ROOT / val.BUNDLED_DIR_REL


@pytest.fixture(scope="module")
def e51_base() -> dict[str, Any]:
    doc, fsha, fbytes, _ = val.load_receipt(val.default_e51_receipt_path(STAGING_ROOT))
    assert fsha == val.EXPECTED_E51_RECEIPT_FILE_SHA256
    assert fbytes == val.EXPECTED_E51_RECEIPT_BYTES
    return doc


@pytest.fixture(scope="module")
def e52_base() -> dict[str, Any]:
    doc, fsha, fbytes, _ = val.load_receipt(val.default_e52_receipt_path(STAGING_ROOT))
    assert fsha == val.EXPECTED_E52_RECEIPT_FILE_SHA256
    assert fbytes == val.EXPECTED_E52_RECEIPT_BYTES
    return doc


@pytest.fixture(scope="module")
def paired_report(e51_base: dict[str, Any], e52_base: dict[str, Any]) -> dict[str, Any]:
    return val.validate_bundle20(
        e51_base,
        e52_base,
        e51_file_sha256=val.EXPECTED_E51_RECEIPT_FILE_SHA256,
        e52_file_sha256=val.EXPECTED_E52_RECEIPT_FILE_SHA256,
        e51_file_bytes=val.EXPECTED_E51_RECEIPT_BYTES,
        e52_file_bytes=val.EXPECTED_E52_RECEIPT_BYTES,
        pin_archived=True,
    )


@pytest.fixture(scope="module")
def manifest_base() -> dict[str, Any]:
    doc, _, _, _ = val.load_receipt(val.default_manifest_path(STAGING_ROOT))
    return doc


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = val.canonical_sha256(out, "receipt_sha256")
    return out


def _reseal_report(rep: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(rep)
    out["report_sha256"] = val.canonical_sha256(out, "report_sha256")
    return out


def _copy_fake_archived_repo(tmp_path: Path, name: str = "repo") -> Path:
    fake_repo = tmp_path / name
    shutil.copytree(BUNDLE_DIR, fake_repo / val.BUNDLED_DIR_REL)
    for rel in (val.COMPANION_ANALYZER_REL, val.COMPANION_TEST_SUITE_REL):
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STAGING_ROOT / rel, dst)
    rels = [
        val.BUNDLED_E51_RECEIPT_REL.as_posix(),
        val.BUNDLED_E52_RECEIPT_REL.as_posix(),
        val.BUNDLED_MANIFEST_REL.as_posix(),
        val.BUNDLED_README_REL.as_posix(),
        val.COMPANION_ANALYZER_REL.as_posix(),
        val.COMPANION_TEST_SUITE_REL.as_posix(),
    ]
    lines = [
        f"{hashlib.sha256((fake_repo / r).read_bytes()).hexdigest()}  {r}"
        for r in sorted(rels)
    ]
    (fake_repo / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    return fake_repo


def _run_cli(
    args: list[str], *, optimize: bool = True
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-B"]
    if optimize:
        cmd.append("-O")
    cmd.extend(["-m", "silicon_research.e51_e52_hetero_v2_dissection_validator", *args])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)


# ---------------------------------------------------------------- hygiene & immutability
def test_hygiene_ascii_zero_assert_and_frozen_globals() -> None:
    files = [
        MODULE_PATH,
        TEST_SUITE_PATH,
        BUNDLE_DIR / "README.md",
        BUNDLE_DIR / "BUNDLE_MANIFEST.json",
        BUNDLE_DIR / "receipts" / val.BUNDLED_E51_RECEIPT_NAME,
        BUNDLE_DIR / "receipts" / val.BUNDLED_E52_RECEIPT_NAME,
    ]
    for path in files:
        raw = path.read_bytes()
        non_ascii = [b for b in raw if b > 127]
        assert not non_ascii, f"Non-ASCII bytes in {path}: {non_ascii[:5]}"

    src = MODULE_PATH.read_text(encoding="ascii")
    tree = ast.parse(src)
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"Found bare assert statements in validator: {asserts}"
    assert "e31_e34" not in src

    mutable_globals: list[str] = []
    for name, obj in vars(val).items():
        if name.startswith("__") or callable(obj):
            continue
        if isinstance(obj, (dict, list, set)):
            mutable_globals.append(f"{name}:{type(obj).__name__}")
    assert not mutable_globals, f"Mutable module globals: {mutable_globals}"


def _join(sep: str, *parts: str) -> str:
    return sep.join(parts)


def test_dynamic_opsec_probes_blocked() -> None:
    dyn_rfc = _join(".", "10", "42", "7", "9")
    dyn_cgnat = _join(".", "100", "99", "12", "34")
    dyn_home = _join("/", "", "home", "alice", ".ssh")
    dyn_alias = _join("-", "bm", "node", "01")
    dyn_email = _join("@", "person", "corp-private.test")
    dyn_secret = _join("-", "sk", "A" * 24)
    dyn_uuid = _join("-", "12345678", "1234", "1234", "1234", "123456789abc")
    dyn_mac = _join(":", "aa", "bb", "cc", "dd", "ee", "ff")
    dyn_priv = _join("_", "PRIVATE", "DRAFT", "ONLY")
    dyn_partial = _join(" ", "host", _join("", ".", "77"), "down")
    for _label, probe in (
        ("rfc1918", dyn_rfc),
        ("cgnat", dyn_cgnat),
        ("partial", dyn_partial),
        ("home", dyn_home),
        ("alias", dyn_alias),
        ("email", dyn_email),
        ("secret", dyn_secret),
        ("uuid", dyn_uuid),
        ("mac", dyn_mac),
        ("priv_wm", dyn_priv),
    ):
        with pytest.raises(val.ValidationError):
            val._scan_doc({"note": probe}, "$probe")
        with pytest.raises(val.ValidationError):
            val._scan_doc({probe: "ok"}, "$probe")


def test_strict_json_and_utc_validation(e51_base: dict[str, Any]) -> None:
    for bad in (
        b'{"a":1,"a":2}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":10' + b"0" * 30 + b"}",
    ):
        with pytest.raises(val.ValidationError):
            val.parse_receipt(bad)

    tampered = copy.deepcopy(e51_base)
    tampered["timestamp_utc"] = "2026-02-30T00:00:00Z"
    with pytest.raises(val.ValidationError, match="BAD_TIMESTAMP"):
        val.validate_e51_receipt(_reseal(tampered))

    tampered_credit = copy.deepcopy(e51_base)
    tampered_credit["fleet_watt_credit_w"] = 1.0
    with pytest.raises(val.ValidationError, match="WATT_CREDIT_NONZERO"):
        val.validate_e51_receipt(_reseal(tampered_credit))

    tampered_bool = copy.deepcopy(e51_base)
    tampered_bool["fleet_watt_credit_w"] = False
    with pytest.raises(val.ValidationError, match="UNEXPECTED_CREDIT"):
        val.validate_e51_receipt(_reseal(tampered_bool))


# ---------------------------------------------------------------- clean baseline
def test_baseline_e51_e52_and_paired_pass(
    e51_base: dict[str, Any], e52_base: dict[str, Any], paired_report: dict[str, Any]
) -> None:
    r51 = val.validate_e51_receipt(
        e51_base,
        receipt_file_sha256=val.EXPECTED_E51_RECEIPT_FILE_SHA256,
        expected_receipt_file_sha256=val.EXPECTED_E51_RECEIPT_FILE_SHA256,
        expected_receipt_sha256=val.EXPECTED_E51_RECEIPT_SHA256,
        expected_cuda_source_sha256=val.EXPECTED_E51_CUDA_SOURCE_SHA256,
    )
    r52 = val.validate_e52_receipt(
        e52_base,
        receipt_file_sha256=val.EXPECTED_E52_RECEIPT_FILE_SHA256,
        expected_receipt_file_sha256=val.EXPECTED_E52_RECEIPT_FILE_SHA256,
        expected_receipt_sha256=val.EXPECTED_E52_RECEIPT_SHA256,
        expected_script_sha256=val.EXPECTED_E52_UNBUNDLED_SCRIPT_SHA256,
        expected_cuda_source_sha256=val.EXPECTED_E52_CUDA_SOURCE_SHA256,
    )
    assert r51["verdict"] == "PASS" and r51["holds"] == []
    assert r52["verdict"] == "PASS" and r52["holds"] == []
    assert paired_report["verdict"] == "PASS" and paired_report["holds"] == []
    assert paired_report["cross_receipt_consistency"]["max_sigma_perp_abs_diff"] == 0.0
    assert paired_report["cross_receipt_consistency"]["max_shared_ppl_abs_diff"] == 0.0
    assert (
        paired_report["cross_receipt_consistency"]["max_shared_per_window_nll_abs_diff"]
        == 0.0
    )
    assert "53.14" in "\n".join(paired_report["caveats"])
    assert "54.67" in "\n".join(paired_report["caveats"])
    assert "0.05469" in "\n".join(paired_report["caveats"])
    assert "0.00131" in "\n".join(paired_report["caveats"])
    assert "27/48" in "\n".join(paired_report["caveats"])
    assert "21/48" in "\n".join(paired_report["caveats"])
    assert "53.14" in val.render_summary(paired_report)
    assert "E51" in val.render_markdown(paired_report)


# ---------------------------------------------------------------- E51 adversarial
def test_e51_timing_polytope_and_unchained_drift(e51_base: dict[str, Any]) -> None:
    d = copy.deepcopy(e51_base)
    cell = d["suite1_unified_sm75_kernels"]["single_layer_768k_decode_baseline"][
        "k3v2"
    ]["M1"]
    cell["mean_ms"] = cell["max_ms"]
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val.validate_e51_receipt(_reseal(d))

    d2 = copy.deepcopy(e51_base)
    s3_m1 = d2["suite3_live_32l_768k_hetero_residency"]["live_32l_decode"]["M1"]
    s3_m1["median_ms"] = s3_m1["p95_ms"] + 0.5
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val.validate_e51_receipt(_reseal(d2))

    d3 = copy.deepcopy(e51_base)
    d3["suite3_live_32l_768k_hetero_residency"]["live_32l_decode"]["M1"][
        "pct_t4_320gbs_peak"
    ] += 0.1
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e51_receipt(_reseal(d3))

    d4 = copy.deepcopy(e51_base)
    d4["suite3_live_32l_768k_hetero_residency"]["vram_accounting"][
        "kv_vram_savings_vs_uniform_k2v2_pct"
    ] = 29.50
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e51_receipt(_reseal(d4))


def test_e51_bootstrap_grid_support_fp16_and_top1(e51_base: dict[str, Any]) -> None:
    # Removed 0.05 slack on delta_nll_vs_fp16_ci95
    d = copy.deepcopy(e51_base)
    m = d["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["methods"]["hetero_top25_k3v2"]
    m["delta_nll_vs_fp16_ci95"][0] = m["delta_nll_vs_fp16"] + 0.01
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e51_receipt(_reseal(d))

    # p_boot off 1/5000 grid
    d2 = copy.deepcopy(e51_base)
    c = d2["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["paired_contrasts"]["hetero_top25_vs_bottom25"]
    c["p_boot_two_sided"] = 0.7143
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_PVAL"):
        val.validate_e51_receipt(_reseal(d2))

    # Unanimous-sign lock (all diffs > 0 must have p_boot == 0.0)
    d3 = copy.deepcopy(e51_base)
    c3 = d3["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["paired_contrasts"]["hetero_top25_vs_uniform_k2v2"]
    c3["p_boot_two_sided"] = 0.0002
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_BOOTSTRAP"):
        val.validate_e51_receipt(_reseal(d3))

    # CI-vs-p inconsistency (CI crosses zero but p < 0.05)
    d4 = copy.deepcopy(e51_base)
    c4 = d4["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["paired_contrasts"]["hetero_top25_vs_bottom25"]
    c4["p_boot_two_sided"] = 0.01
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_BOOTSTRAP"):
        val.validate_e51_receipt(_reseal(d4))

    # fp16_ref lock & top1 grid
    d5 = copy.deepcopy(e51_base)
    d5["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["methods"]["fp16_ref"]["kl_div_mean"] = 0.001
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e51_receipt(_reseal(d5))

    d6 = copy.deepcopy(e51_base)
    d6["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["methods"]["hetero_top25_k3v2"]["top1_agree_pct"] = 77.251
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_GRID"):
        val.validate_e51_receipt(_reseal(d6))


def test_e51_hold_gates(e51_base: dict[str, Any]) -> None:
    d = copy.deepcopy(e51_base)
    first_k = next(iter(d["cuda_build_and_spill_proof"]["ptxas_kernels"]))
    d["cuda_build_and_spill_proof"]["ptxas_kernels"][first_k]["spill_stores_b"] = 4
    d["cuda_build_and_spill_proof"]["ptxas_zero_spill_kernels"] = 24
    d["cuda_build_and_spill_proof"]["ptxas_all_zero_spill"] = False
    d["verdict_summary"]["ptxas_zero_spill_ok"] = False
    rep = val.validate_e51_receipt(_reseal(d))
    assert rep["verdict"] == "HOLD"
    assert "E51_PTXAS_SPILLS_DETECTED" in rep["holds"]


# ---------------------------------------------------------------- E52 adversarial
def test_e52_s3_exact_p95_and_s1_polytope(e52_base: dict[str, Any]) -> None:
    d = copy.deepcopy(e52_base)
    c = d["suite1_unified_sm75_kernels"]["single_layer_decode_baselines"]["512K"][
        "k3v2"
    ]["M1"]
    c["mean_ms"] = c["max_ms"]
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val.validate_e52_receipt(_reseal(d))

    d2 = copy.deepcopy(e52_base)
    d2["suite3_live_32l_residency_and_latency"]["part3a_512k_exact_68b_abccba"][
        "raw_blocks"
    ][0]["decode"]["M1"]["p95_ms"] += 0.01
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e52_receipt(_reseal(d2))

    d3 = copy.deepcopy(e52_base)
    d3["suite3_live_32l_residency_and_latency"]["part3a_512k_exact_68b_abccba"][
        "summary_by_config"
    ]["uniform_k2v2"]["M1"]["p95_ms"] += 0.01
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e52_receipt(_reseal(d3))

    d4 = copy.deepcopy(e52_base)
    d4["suite3_live_32l_residency_and_latency"]["part3b_uniform_k1v2_52b_high_context"][
        "result"
    ]["decode"]["M1"]["p95_ms"] += 0.01
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e52_receipt(_reseal(d4))

    d5 = copy.deepcopy(e52_base)
    d5["suite3_live_32l_residency_and_latency"]["part3a_512k_exact_68b_abccba"][
        "summary_by_config"
    ]["uniform_k2v2"]["M1"]["temp_c_blocks"][0] += 5
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TELEMETRY"):
        val.validate_e52_receipt(_reseal(d5))


def test_e52_bootstrap_per_model_pooled_and_fp16(e52_base: dict[str, Any]) -> None:
    # delta_ppl_window_ci95 outside support
    d = copy.deepcopy(e52_base)
    cv = d["suite2_real_llm_compiled_eval"]["models"]["qwen25_3b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["paired_contrasts"]["hetero_25_50_25_top_vs_uniform_k2v2"]
    cv["delta_ppl_window_ci95"][1] = 9.0
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e52_receipt(_reseal(d))

    # per-model p_boot_two_sided off 1/5000 grid
    d2 = copy.deepcopy(e52_base)
    cv2 = d2["suite2_real_llm_compiled_eval"]["models"]["qwen25_3b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["paired_contrasts"]["hetero_25_50_25_top_vs_uniform_k2v2"]
    cv2["p_boot_two_sided"] = 0.0011
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_PVAL"):
        val.validate_e52_receipt(_reseal(d2))

    # pooled N=16 delta_nll_ci95 & p_boot_two_sided checks
    d3 = copy.deepcopy(e52_base)
    pc3 = d3["suite2_real_llm_compiled_eval"][
        "pooled_cross_model_n16_ppl_and_n48_niah"
    ]["ppl_paired_contrasts_n16"]["hetero_25_50_25_top_vs_uniform_k2v2"]
    pc3["delta_nll_ci95"][1] = 5.0
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e52_receipt(_reseal(d3))

    d4 = copy.deepcopy(e52_base)
    pc4 = d4["suite2_real_llm_compiled_eval"][
        "pooled_cross_model_n16_ppl_and_n48_niah"
    ]["ppl_paired_contrasts_n16"]["uniform_k2v2_vs_uniform_k1v2"]
    pc4["p_boot_two_sided"] = 0.0002
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_BOOTSTRAP"):
        val.validate_e52_receipt(_reseal(d4))

    # fp16_ref per_window_kl must be 0.0
    d5 = copy.deepcopy(e52_base)
    d5["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["methods"]["fp16_ref"]["per_window_kl"][0] = 0.001
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e52_receipt(_reseal(d5))


# ---------------------------------------------------------------- cross-receipt
def test_cross_receipt_mismatch_rejected() -> None:
    xref51: dict[str, Any] = {
        "qwen25_1p5b": {
            "meta": {"id": "a"},
            "ranked_layers_desc": [0, 1],
            "top25": [0],
            "bot25": [1],
            "top50": [0],
            "sigma_perp_by_layer": [2.0, 1.0],
            "shared_ppl": {
                k: {"ppl": 8.0, "nll": 2.0, "kl": 0.0, "top1": 100.0, "pwn": [2.0]}
                for k in ("fp16_ref", "uniform_k2v2", "k1v1_cn_g90")
            },
        },
        "qwen25_3b": {
            "meta": {"id": "b"},
            "ranked_layers_desc": [0, 1],
            "top25": [0],
            "bot25": [1],
            "top50": [0],
            "sigma_perp_by_layer": [2.0, 1.0],
            "shared_ppl": {
                k: {"ppl": 7.0, "nll": 1.9, "kl": 0.0, "top1": 100.0, "pwn": [1.9]}
                for k in ("fp16_ref", "uniform_k2v2", "k1v1_cn_g90")
            },
        },
    }
    xref52_bad_sp = copy.deepcopy(xref51)
    xref52_bad_sp["qwen25_1p5b"]["sigma_perp_by_layer"][0] = 2.01
    with pytest.raises(val.ValidationError, match="CROSS_RECEIPT_MISMATCH"):
        val._check_cross_receipt_consistency({"d": 1}, {"d": 1}, xref51, xref52_bad_sp)

    xref52_bad_ppl = copy.deepcopy(xref51)
    xref52_bad_ppl["qwen25_3b"]["shared_ppl"]["uniform_k2v2"]["pwn"][0] = 1.95
    with pytest.raises(val.ValidationError, match="CROSS_RECEIPT_MISMATCH"):
        val._check_cross_receipt_consistency({"d": 1}, {"d": 1}, xref51, xref52_bad_ppl)

    xref52_bad_rank = copy.deepcopy(xref51)
    xref52_bad_rank["qwen25_1p5b"]["ranked_layers_desc"] = [1, 0]
    with pytest.raises(val.ValidationError, match="CROSS_RECEIPT_MISMATCH"):
        val._check_cross_receipt_consistency(
            {"d": 1}, {"d": 1}, xref51, xref52_bad_rank
        )

    with pytest.raises(val.ValidationError, match="CROSS_RECEIPT_MISMATCH"):
        val._check_cross_receipt_consistency({"d": 1}, {"d": 2}, xref51, xref51)


# ---------------------------------------------------------------- report seal hardening
def test_verify_report_seal_hardening(
    e51_base: dict[str, Any],
    paired_report: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    single_rep = val.validate_e51_receipt(e51_base)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.validate_bundle_manifest(manifest_base, single_rep)

    # Huge 10**400 int must raise ValidationError, never OverflowError
    huge = copy.deepcopy(paired_report)
    huge["fleet_watt_credit_w"] = 10**400
    huge = _reseal_report(huge)
    for fn in (val.render_summary, val.render_markdown):
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            fn(huge)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.write_report(tmp_path / "huge.json", huge)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.validate_bundle_manifest(manifest_base, huge)

    # Boolean False watt credit must be rejected
    bad_bool = copy.deepcopy(paired_report)
    bad_bool["fleet_watt_credit_w"] = False
    bad_bool = _reseal_report(bad_bool)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_summary(bad_bool)

    # Tampered caveat must be rejected even with re-sealed report_sha256
    bad_cav = copy.deepcopy(paired_report)
    bad_cav["caveats"][0] = "forged"
    bad_cav = _reseal_report(bad_cav)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_markdown(bad_cav)

    # Foreign hold code inside single report
    bad_hold = copy.deepcopy(single_rep)
    bad_hold["holds"] = ["E52_PTXAS_SPILLS_DETECTED"]
    bad_hold["verdict"] = "HOLD"
    bad_hold = _reseal_report(bad_hold)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_summary(bad_hold)


# ---------------------------------------------------------------- manifest prose & root SHA256SUMS
def test_manifest_prose_unicode_and_contradictions(
    manifest_base: dict[str, Any], paired_report: dict[str, Any]
) -> None:
    val.validate_bundle_manifest(
        manifest_base,
        paired_report,
        e51_file_bytes=val.EXPECTED_E51_RECEIPT_BYTES,
        e52_file_bytes=val.EXPECTED_E52_RECEIPT_BYTES,
        readme_path=BUNDLE_DIR / "README.md",
        analyzer_path=MODULE_PATH,
        test_suite_path=TEST_SUITE_PATH,
    )

    bad_title = copy.deepcopy(manifest_base)
    bad_title["title"] = "Lossless Production-Ready Bundle 20"
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_title, paired_report)

    bad_fw = copy.deepcopy(manifest_base)
    bad_fw["cross_references"]["extra"] = (
        "E51 achieved \uff13\uff10\uff0f\uff13\uff10 PTXAS kernels."
    )
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_fw, paired_report)

    bad_zw = copy.deepcopy(manifest_base)
    bad_zw["cross_references"]["extra"] = "Grants 1\u200b.0 W fleet watt credit."
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_zw, paired_report)

    bad_missing_tok = copy.deepcopy(manifest_base)
    for k in list(bad_missing_tok["cross_references"]):
        bad_missing_tok["cross_references"][k] = "redacted"
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_missing_tok, paired_report)

    bad_dup = copy.deepcopy(manifest_base)
    bad_dup["raw_receipts"][1] = copy.deepcopy(bad_dup["raw_receipts"][0])
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_dup, paired_report)


def test_archived_repo_and_root_sha256sums_checks(tmp_path: Path) -> None:
    fake_repo = _copy_fake_archived_repo(tmp_path)
    rep = val.validate_archived_bundle20(fake_repo)
    assert rep["verdict"] == "PASS"
    assert rep["manifest_verified"] is True
    assert rep["root_sha256sums_verified"] is True

    sums_path = fake_repo / "SHA256SUMS.txt"
    orig_sums = sums_path.read_text(encoding="ascii")

    # CRLF rejected
    sums_path.write_bytes(orig_sums.replace("\n", "\r\n").encode("ascii"))
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_archived_bundle20(fake_repo)

    # Duplicate entry rejected
    first_line = orig_sums.splitlines()[0]
    sums_path.write_text(orig_sums + first_line + "\n", encoding="ascii")
    with pytest.raises(val.ValidationError, match="BAD_MANIFEST"):
        val.validate_archived_bundle20(fake_repo)

    # Missing file entry rejected
    sums_path.write_text("\n".join(orig_sums.splitlines()[1:]) + "\n", encoding="ascii")
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_archived_bundle20(fake_repo)


# ---------------------------------------------------------------- CLI & self-clobber
def test_cli_modes_and_self_clobber_guard(tmp_path: Path) -> None:
    res = _run_cli(["--bundle-dir", str(BUNDLE_DIR), "--json"])
    assert res.returncode == 0, res.stderr
    parsed = json.loads(res.stdout)
    assert parsed["verdict"] == "PASS"
    assert parsed["holds"] == []
    assert parsed["manifest_verified"] is True

    res_md = _run_cli(["--bundle-dir", str(BUNDLE_DIR), "--format", "markdown"])
    assert res_md.returncode == 0
    assert "# Bundle 20 (SILICON E51 + E52) Validation Report -- PASS" in res_md.stdout

    res_e51 = _run_cli(
        ["--e51-receipt", str(val.default_e51_receipt_path(STAGING_ROOT))]
    )
    assert res_e51.returncode == 0
    assert "SILICON_E51" in res_e51.stdout

    res_e52 = _run_cli(
        ["--e52-receipt", str(val.default_e52_receipt_path(STAGING_ROOT))]
    )
    assert res_e52.returncode == 0
    assert "SILICON_E52" in res_e52.stdout

    # Self-clobber protection: refuse overwriting analyzer or receipts or same --out/--markdown-out
    out_same = tmp_path / "same.txt"
    for bad_args in (
        ["--bundle-dir", str(BUNDLE_DIR), "--out", str(MODULE_PATH)],
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--out",
            str(val.default_e51_receipt_path(STAGING_ROOT)),
        ],
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--out",
            str(val.default_e52_receipt_path(STAGING_ROOT)),
        ],
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--out",
            str(out_same),
            "--markdown-out",
            str(out_same),
        ],
    ):
        rc = _run_cli(bad_args)
        assert rc.returncode == 2
        assert "OUTPUT_CLOBBERS_INPUT" in rc.stderr

    # Symlink output refused
    target = tmp_path / "real.json"
    target.write_text("{}", encoding="ascii")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    rc_link = _run_cli(["--bundle-dir", str(BUNDLE_DIR), "--out", str(link)])
    assert rc_link.returncode == 2
    assert "BAD_OUTPUT" in rc_link.stderr

    # Valid --out and --markdown-out succeed
    out_j = tmp_path / "report.json"
    out_m = tmp_path / "report.md"
    rc_ok = _run_cli(
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--out",
            str(out_j),
            "--markdown-out",
            str(out_m),
        ]
    )
    assert rc_ok.returncode == 0
    assert json.loads(out_j.read_text(encoding="ascii"))["verdict"] == "PASS"
    assert "Report SHA-256" in out_m.read_text(encoding="ascii")

    # Sanity check: dynamic regex compilation still matches zero issues on staged files
    assert (
        re.compile(r"\b10\.\d+\.\d+\.\d+\b").search(
            MODULE_PATH.read_text(encoding="ascii")
        )
        is None
    )


def test_e51_dual_mechanism_and_mcnemar_and_excluded_emb_holds(
    e51_base: dict[str, Any],
) -> None:
    # McNemar contingency count tamper fails closed
    d = copy.deepcopy(e51_base)
    mc = d["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_passkey_niah_compiled"
    ]["paired_mcnemar_tests"]["hetero_top25_vs_bottom25"]
    mc["a_only_wins"] = 5
    mc["discordant_total"] = 5
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MCNEMAR"):
        val.validate_e51_receipt(_reseal(d))

    # Excluded embeddings note missing lm_head triggers HOLD
    d2 = copy.deepcopy(e51_base)
    d2["suite3_live_32l_768k_hetero_residency"]["vram_accounting"][
        "excluded_fp16_embeddings_disclosure"
    ]["honest_note"] = "redacted note"
    rep2 = val.validate_e51_receipt(_reseal(d2))
    assert rep2["verdict"] == "HOLD"
    assert "E51_SUITE3_EXCLUDED_EMBEDDINGS_NOT_DISCLOSED" in rep2["holds"]

    # Single-receipt render_summary and render_markdown work and reject invalid schema
    r51 = val.validate_e51_receipt(e51_base)
    assert "SILICON_E51" in val.render_summary(r51)
    assert "E51" in val.render_markdown(r51)
    assert "53.14" in val.render_summary(r51)


def test_e52_dissection_ci_layer_assignment_and_abccba(
    e52_base: dict[str, Any],
) -> None:
    # Dissection window share bootstrap CI outside support fails closed
    d = copy.deepcopy(e52_base)
    d["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["v2_vs_v1_mechanistic_dissection"]["nll_v1_to_v2_share_window_boot_ci95"][
        1
    ] = 99.0
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e52_receipt(_reseal(d))

    # Layer assignment tamper fails closed
    d2 = copy.deepcopy(e52_base)
    d2["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "suite2_4k_wikitext2_ppl_compiled"
    ]["methods"]["hetero_50_50_top"]["layer_assignment"]["k3v2"][0] = 999
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_LAYER_ASSIGNMENT"):
        val.validate_e52_receipt(_reseal(d2))

    # ABCCBA block order tamper fails closed
    d3 = copy.deepcopy(e52_base)
    d3["suite3_live_32l_residency_and_latency"]["part3a_512k_exact_68b_abccba"][
        "raw_blocks"
    ][0]["abba_tag"] = "B1"
    with pytest.raises(val.ValidationError, match="BAD_ABCCBA_ORDER"):
        val.validate_e52_receipt(_reseal(d3))

    # Single-receipt E52 render_summary exposes 0.05469 vs 0.001 vs 0.00131
    r52 = val.validate_e52_receipt(e52_base)
    s52 = val.render_summary(r52)
    assert "0.05469" in s52
    assert "0.001" in s52
    assert "0.00131" in s52
    assert "SILICON_E52" in val.render_markdown(r52)


def test_paired_report_cross_receipt_tamper_end_to_end(
    e51_base: dict[str, Any], e52_base: dict[str, Any]
) -> None:
    d52 = copy.deepcopy(e52_base)
    sp = d52["suite2_real_llm_compiled_eval"]["models"]["qwen25_1p5b"][
        "sigma_perp_zero_calib_ranking"
    ]
    # Shift one layer's q_rms slightly and recompute sigma_perp, min/mean/max/ratio
    pl = sp["per_layer"]
    pl[0]["q_rms"] += 0.001
    pl[0]["sigma_perp"] = pl[0]["q_rms"] * pl[0]["k_mc_rms"] * (val.SIGMA_PERP_CONST)
    vals = [r["sigma_perp"] for r in pl]
    sp["sigma_perp_min"] = min(vals)
    sp["sigma_perp_mean"] = sum(vals) / len(vals)
    sp["sigma_perp_max"] = max(vals)
    sp["sigma_perp_max_over_min_ratio"] = max(vals) / min(vals)
    with pytest.raises(val.ValidationError, match="CROSS_RECEIPT_MISMATCH"):
        val.validate_bundle20(e51_base, _reseal(d52))


def test_retract_report_only_unlinks_matching_identity(tmp_path: Path) -> None:
    p = tmp_path / "pub.json"
    p.write_text("a", encoding="ascii")
    st = os.lstat(p)
    assert not val.retract_report(p, (st.st_dev, st.st_ino + 1))
    assert p.exists()
    assert val.retract_report(p, (st.st_dev, st.st_ino))
    assert not p.exists()


# ---------------------------------------------------------------- seal, prose & atomic CLI hardening
def test_readme_quickstart_and_all_relative_links_and_manifest_paths() -> None:
    readme_text = (BUNDLE_DIR / "README.md").read_text(encoding="ascii")
    assert (
        "PYTHONPATH=src python3 -m silicon_research.e51_e52_hetero_v2_dissection_validator --archived"
        in readme_text
    )
    for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", readme_text):
        href = match.group(1)
        if href.startswith(("http://", "https://", "#")):
            continue
        target = (BUNDLE_DIR / href.split("#", 1)[0]).resolve()
        assert target.exists(), f"Broken relative link in Bundle 20 README: {href}"

    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("ascii"))
    for key, ref in manifest["cross_references"].items():
        if isinstance(ref, str) and ref.startswith(("./", "../")):
            target = (BUNDLE_DIR / ref).resolve()
            assert target.exists(), f"Broken manifest cross_ref {key}: {ref}"
    for rec in manifest["raw_receipts"]:
        assert (BUNDLE_DIR / rec["bundled_path"]).is_file()
    assert (BUNDLE_DIR / manifest["readme_document"]["bundled_path"]).is_file()
    an = manifest["companion_analyzer"]
    assert (STAGING_ROOT / an["repo_relative_path"]).is_file()
    assert (STAGING_ROOT / an["test_suite"]).is_file()


def test_n2_timing_ordering_and_safe_exp() -> None:
    cell_ok = {
        "n": 2,
        "min_ms": 1.0,
        "median_ms": 2.0,
        "mean_ms": 2.0,
        "p95_ms": 1.0,
        "max_ms": 3.0,
    }
    n, med, mean, mn, p95, mx = val._check_timing_ordering(cell_ok, "t_n2")
    assert (n, mn, p95, med, mean, mx) == (2, 1.0, 1.0, 2.0, 2.0, 3.0)

    cell_bad = dict(cell_ok, p95_ms=3.0)
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val._check_timing_ordering(cell_bad, "t_n2_bad")

    with pytest.raises(val.ValidationError, match="BAD_FLOAT"):
        val._safe_exp(1000.0, "overflow_probe")
    assert val._safe_exp(0.0, "ok_probe") == 1.0


def test_manifest_prose_linear_time_stress(
    manifest_base: dict[str, Any], paired_report: dict[str, Any]
) -> None:
    m2 = copy.deepcopy(manifest_base)
    m2["cross_references"]["stress"] = ", \u00a0" * 1600
    t0 = time.perf_counter()
    val.validate_bundle_manifest(m2, paired_report)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, f"Manifest prose check too slow: {elapsed:.4f}s"

    # Also verify spaced/newline unit normalization stays strict
    m_bad_nl = copy.deepcopy(manifest_base)
    m_bad_nl["cross_references"]["extra"] = "E51 verified 30/30\nPTXAS kernels."
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(m_bad_nl, paired_report)

    # Thousands separator normalization preserves 2,004.0 MiB check
    m_bad_emb = copy.deepcopy(manifest_base)
    m_bad_emb["cross_references"]["extra"] = (
        "Excluded 2,\u200b048.0 MiB of untied FP16 embeddings."
    )
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(m_bad_emb, paired_report)


def _assert_rejected_cleanly(fn: Any, args: tuple[Any, ...], label: str) -> None:
    try:
        fn(*args)
    except val.ValidationError:
        return
    except (KeyError, OverflowError, ValueError, TypeError) as exc:
        raise AssertionError(f"{label} raised raw {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"{label} unexpectedly succeeded")


def _make_e51_hold_receipt(e51_base: dict[str, Any]) -> dict[str, Any]:
    d = copy.deepcopy(e51_base)
    first_k = next(iter(d["cuda_build_and_spill_proof"]["ptxas_kernels"]))
    d["cuda_build_and_spill_proof"]["ptxas_kernels"][first_k]["spill_stores_b"] = 4
    d["cuda_build_and_spill_proof"]["ptxas_zero_spill_kernels"] = 24
    d["cuda_build_and_spill_proof"]["ptxas_all_zero_spill"] = False
    d["verdict_summary"]["ptxas_zero_spill_ok"] = False
    return _reseal(d)


def _make_e52_hold_receipt(e52_base: dict[str, Any]) -> dict[str, Any]:
    d = copy.deepcopy(e52_base)
    d["hardware_start"]["enforced_power_cap_w"] = 65.0
    return _reseal(d)


def test_exhaustive_report_seal_key_mutation_sweep(
    e51_base: dict[str, Any],
    e52_base: dict[str, Any],
    paired_report: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    r51_pass = val.validate_e51_receipt(e51_base)
    r51_hold = val.validate_e51_receipt(_make_e51_hold_receipt(e51_base))
    r52_pass = val.validate_e52_receipt(e52_base)
    r52_hold = val.validate_e52_receipt(_make_e52_hold_receipt(e52_base))
    paired_hold = val.validate_bundle20(
        _make_e51_hold_receipt(e51_base), _make_e52_hold_receipt(e52_base)
    )
    assert r51_hold["verdict"] == "HOLD"
    assert r52_hold["verdict"] == "HOLD"
    assert paired_hold["verdict"] == "HOLD"

    # Valid HOLD reports must still render and write cleanly
    for hrep in (r51_hold, r52_hold, paired_hold):
        assert "HOLD" in val.render_summary(hrep)
        assert "HOLD" in val.render_markdown(hrep)
        val.write_report(tmp_path / f"ok_{hrep['verdict']}_{id(hrep)}.json", hrep)

    out_p = tmp_path / "sweep_out.json"
    sweep_count = 0
    bad_vals: tuple[Any, ...] = ([], {}, False, 10**400, "")

    def _sweep_dict(
        base: dict[str, Any],
        path_fn: Any,
        *,
        is_paired: bool,
        tag: str,
    ) -> None:
        nonlocal sweep_count
        target_view = path_fn(base)
        keys = list(target_view.keys())
        for k in keys:
            # 1. Missing key (do not re-add report_sha256 when testing its deletion)
            m_del = copy.deepcopy(base)
            del path_fn(m_del)[k]
            if k != "report_sha256":
                m_del = _reseal_report(m_del)
            for ename, fn, fargs in (
                ("summary", val.render_summary, (m_del,)),
                ("markdown", val.render_markdown, (m_del,)),
                ("write", val.write_report, (out_p, m_del)),
                (
                    "manifest",
                    val.validate_bundle_manifest,
                    (manifest_base, m_del),
                ),
            ):
                if ename == "manifest" and not is_paired:
                    continue
                _assert_rejected_cleanly(fn, fargs, f"{tag}.del.{k}.{ename}")
                sweep_count += 1
            # 2. Type/value mutations (keep exact pass/hold coverage)
            orig = target_view[k]
            muts = (
                (bad_vals[sweep_count % len(bad_vals)],)
                if k not in ("schema_version", "verdict", "experiment", "mode")
                else ([], {}, "bad", 123)
            )
            for mv in muts:
                if isinstance(orig, bool) and isinstance(mv, bool):
                    mv = None
                if type(mv) is type(orig) and mv == orig:
                    continue
                m_val = copy.deepcopy(base)
                path_fn(m_val)[k] = mv
                if k != "report_sha256":
                    m_val = _reseal_report(m_val)
                for ename, fn, fargs in (
                    ("summary", val.render_summary, (m_val,)),
                    ("markdown", val.render_markdown, (m_val,)),
                    ("write", val.write_report, (out_p, m_val)),
                    (
                        "manifest",
                        val.validate_bundle_manifest,
                        (manifest_base, m_val),
                    ),
                ):
                    if ename == "manifest" and not is_paired:
                        continue
                    _assert_rejected_cleanly(
                        fn, fargs, f"{tag}.mut.{k}={type(mv).__name__}.{ename}"
                    )
                    sweep_count += 1

    # Top-level paired PASS & HOLD
    _sweep_dict(paired_report, lambda r: r, is_paired=True, tag="paired_pass.top")
    _sweep_dict(
        paired_report,
        lambda r: r["cross_receipt_consistency"],
        is_paired=True,
        tag="paired_pass.xref",
    )
    _sweep_dict(paired_hold, lambda r: r, is_paired=True, tag="paired_hold.top")

    # Single PASS & HOLD: top, hw_start, hw_end, metrics (all 102 E51 & 69 E52 keys!)
    for tag, rep in (
        ("e51_pass", r51_pass),
        ("e51_hold", r51_hold),
        ("e52_pass", r52_pass),
        ("e52_hold", r52_hold),
    ):
        _sweep_dict(rep, lambda r: r, is_paired=False, tag=f"{tag}.top")
        _sweep_dict(
            rep, lambda r: r["hardware_start"], is_paired=False, tag=f"{tag}.hw_start"
        )
        _sweep_dict(
            rep, lambda r: r["hardware_end"], is_paired=False, tag=f"{tag}.hw_end"
        )
        _sweep_dict(rep, lambda r: r["metrics"], is_paired=False, tag=f"{tag}.metrics")

    # Also test PASS-gate violation with re-sealed report_sha256 & recomputed caveats
    bad_hw = copy.deepcopy(r51_pass)
    bad_hw["hardware_end"]["enforced_power_cap_w"] = 65.0
    bad_hw = _reseal_report(bad_hw)
    _assert_rejected_cleanly(val.render_summary, (bad_hw,), "e51_pass.hw_end_cap")

    bad_ptx = copy.deepcopy(r51_pass)
    bad_ptx["metrics"]["ptxas_total_spill_bytes"] = 4
    bad_ptx = _reseal_report(bad_ptx)
    _assert_rejected_cleanly(val.render_markdown, (bad_ptx,), "e51_pass.spill_bytes")

    bad_e52_lat = copy.deepcopy(r52_pass)
    bad_e52_lat["metrics"]["suite3a_hetero_50_50_m1_delta_pct"] = -1.0
    bad_e52_lat = _reseal_report(bad_e52_lat)
    _assert_rejected_cleanly(val.render_summary, (bad_e52_lat,), "e52_pass.lat_gate")

    assert sweep_count > 2000


def test_cli_two_phase_atomic_dual_output_commit_and_rollback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_j = tmp_path / "out.json"
    out_m = tmp_path / "out.md"
    orig_j = b'{"original":"json"}\n'
    orig_m = b"# original markdown\n"
    out_j.write_bytes(orig_j)
    out_m.write_bytes(orig_m)

    # 1. Hardlink alias between --out and --markdown-out refused, originals untouched
    hl_m = tmp_path / "hardlink.md"
    os.link(out_j, hl_m)
    rc_hl = _run_cli(
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--out",
            str(out_j),
            "--markdown-out",
            str(hl_m),
        ]
    )
    assert rc_hl.returncode == 2
    assert "OUTPUT_CLOBBERS_INPUT" in rc_hl.stderr
    assert out_j.read_bytes() == orig_j
    hl_m.unlink()

    # 2. Missing parent on --markdown-out leaves pre-existing --out untouched
    missing_m = tmp_path / "no_such_dir" / "out.md"
    rc_miss = _run_cli(
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--out",
            str(out_j),
            "--markdown-out",
            str(missing_m),
        ]
    )
    assert rc_miss.returncode == 2
    assert out_j.read_bytes() == orig_j

    # 3. Commit failure on 2nd os.replace rolls back 1st & emits single FAIL JSON (no PASS+FAIL)
    real_replace = os.replace
    replace_calls = 0

    def _fail_second_replace(src: Any, dst: Any, **kwargs: Any) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError(28, "simulated ENOSPC")
        real_replace(src, dst, **kwargs)

    capsys.readouterr()
    with mock.patch("os.replace", side_effect=_fail_second_replace):
        rc_fail = val.main(
            [
                "--bundle-dir",
                str(BUNDLE_DIR),
                "--format",
                "json",
                "--out",
                str(out_j),
                "--markdown-out",
                str(out_m),
            ]
        )
    captured = capsys.readouterr()
    assert rc_fail == val.EXIT_ERROR
    assert out_j.read_bytes() == orig_j
    assert out_m.read_bytes() == orig_m
    parsed_err = json.loads(captured.out)
    assert parsed_err["verdict"] == "FAIL"
    assert parsed_err["error_code"] == "WRITE_FAILED"
    assert list(tmp_path.glob(".silicon-e51-e52-*.tmp")) == []

    # 4. If rollback itself fails, backup file MUST NOT be deleted
    rb_calls = 0

    def _fail_second_and_rollback(src: Any, dst: Any, **kwargs: Any) -> None:
        nonlocal rb_calls
        rb_calls += 1
        if rb_calls >= 2:
            raise OSError(5, "simulated EIO")
        real_replace(src, dst, **kwargs)

    with mock.patch("os.replace", side_effect=_fail_second_and_rollback):
        rc_rb = val.main(
            [
                "--bundle-dir",
                str(BUNDLE_DIR),
                "--out",
                str(out_j),
                "--markdown-out",
                str(out_m),
            ]
        )
    assert rc_rb == val.EXIT_ERROR
    kept_backups = list(tmp_path.glob(".silicon-e51-e52-bak-*.tmp"))
    assert len(kept_backups) == 1
    assert kept_backups[0].read_bytes() == orig_j
    kept_backups[0].unlink()
    out_j.write_bytes(orig_j)

    # 5. Stdout failure (e.g. BrokenPipeError) rolls back BOTH pre-existing outputs
    real_write = val._write

    def _fail_stdout(stream: Any, text: str) -> bool:
        if stream is sys.stdout:
            return False
        return real_write(stream, text)

    with mock.patch.object(val, "_write", side_effect=_fail_stdout):
        rc_pipe = val.main(
            [
                "--bundle-dir",
                str(BUNDLE_DIR),
                "--out",
                str(out_j),
                "--markdown-out",
                str(out_m),
            ]
        )
    assert rc_pipe == val.EXIT_ERROR
    assert out_j.read_bytes() == orig_j
    assert out_m.read_bytes() == orig_m
    assert list(tmp_path.glob(".silicon-e51-e52-*.tmp")) == []


def test_pass_gate_metric_direction_and_consistency(
    paired_report: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    def _assert_all_four_reject(rep: dict[str, Any], label: str) -> None:
        out_p = tmp_path / "gate_invalid.json"
        for ename, fn, fargs in (
            ("summary", val.render_summary, (rep,)),
            ("markdown", val.render_markdown, (rep,)),
            ("write", val.write_report, (out_p, rep)),
            ("manifest", val.validate_bundle_manifest, (manifest_base, rep)),
        ):
            _assert_rejected_cleanly(fn, fargs, f"{label}.{ename}")

    # Valid controls must still pass every entrypoint.
    assert "PASS" in val.render_summary(paired_report)
    assert "PASS" in val.render_markdown(paired_report)
    val.write_report(tmp_path / "gate_valid.json", paired_report)
    val.validate_bundle_manifest(manifest_base, paired_report)

    def _mut_paired(mut_fn: Any) -> dict[str, Any]:
        r = copy.deepcopy(paired_report)
        mut_fn(r)
        r["e51"] = _reseal_report(r["e51"])
        r["e52"] = _reseal_report(r["e52"])
        return _reseal_report(r)

    # E51 raw control inverted above top25 (single-field & full-set).
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e51"]["metrics"].__setitem__(
                "suite2_niah_combined_uip_raw", 45
            )
        ),
        "e51.uip_raw_45",
    )

    def _e51_uip_consistent_inversion(r: dict[str, Any]) -> None:
        m = r["e51"]["metrics"]
        m["suite2_qwen25_1p5b_niah_uip_raw"] = 21
        m["suite2_qwen25_3b_niah_uip_raw"] = 24
        m["suite2_niah_combined_uip_raw"] = 45
        m["suite2_niah_combined_top25_vs_uip_raw_p"] = 1e-9

    _assert_all_four_reject(
        _mut_paired(_e51_uip_consistent_inversion),
        "e51.uip_raw_45_consistent",
    )

    def _e51_cn_consistent_inversion(r: dict[str, Any]) -> None:
        m = r["e51"]["metrics"]
        m["suite2_qwen25_1p5b_niah_cn_g90"] = 21
        m["suite2_qwen25_3b_niah_cn_g90"] = 24
        m["suite2_niah_combined_cn_g90"] = 45
        m["suite2_niah_combined_top25_vs_cn_g90_p"] = 1e-5

    _assert_all_four_reject(
        _mut_paired(_e51_cn_consistent_inversion),
        "e51.cn_g90_45_consistent",
    )

    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e51"]["metrics"].__setitem__(
                "suite2_niah_combined_top25_vs_k2v2_p", 0.99
            )
        ),
        "e51.top25_vs_k2v2_p_infeasible",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e51"]["metrics"].__setitem__(
                "suite2_qwen25_1p5b_ppl_top25", 9.0
            )
        ),
        "e51.ppl_top25_beats_k2v2",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e51"]["metrics"].__setitem__(
                "suite2_qwen25_3b_ppl_cn_g90", 9.0
            )
        ),
        "e51.ppl_cn_beats_top25",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e51"]["metrics"].__setitem__(
                "suite3_kv_vram_savings_vs_k2v2_pct", 10.0
            )
        ),
        "e51.suite3_savings_mismatch",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e51"]["metrics"].__setitem__("suite3_m1_live_tok_s", 12.0)
        ),
        "e51.suite3_m1_tok_s_mismatch",
    )

    # E52 zero-gap uniform_k2v2 == uniform_k1v1 (single & paired).
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["metrics"].__setitem__(
                "suite2_niah_combined_uniform_k2v2", 21
            )
        ),
        "e52.uniform_k2v2_21",
    )

    def _e52_zero_gap_models(r: dict[str, Any]) -> None:
        r["e52"]["metrics"]["suite2_niah_combined_uniform_k2v2"] = 21
        r["e52"]["models"]["qwen25_1p5b"]["niah_hits"]["uniform_k2v2"] = 8
        r["e52"]["models"]["qwen25_3b"]["niah_hits"]["uniform_k2v2"] = 13

    _assert_all_four_reject(
        _mut_paired(_e52_zero_gap_models),
        "e52.zero_gap_with_models",
    )

    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["metrics"].__setitem__(
                "suite2_pooled_k2_nll_share_pct", 50.0
            )
        ),
        "e52.nll_share_sum_not_100",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["metrics"].__setitem__(
                "suite2_pooled_k2_niah_share_pct", 50.0
            )
        ),
        "e52.niah_share_sum_not_100",
    )

    def _e52_bad_share_pair(r: dict[str, Any]) -> None:
        r["e52"]["metrics"]["suite2_pooled_v2_niah_share_pct"] = 45.0
        r["e52"]["metrics"]["suite2_pooled_k2_niah_share_pct"] = 55.0

    _assert_all_four_reject(
        _mut_paired(_e52_bad_share_pair),
        "e52.niah_share_non_integer_k1v2",
    )

    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["models"]["qwen25_1p5b"]["niah_hits"].__setitem__(
                "uniform_k1v2_cn_g90", 15
            )
        ),
        "e52.models_k1v2_mismatch",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["models"]["qwen25_1p5b"]["ppl_by_arm"].__setitem__(
                "hetero_25_50_25_top", 9.0
            )
        ),
        "e52.models_ppl_25_beats_k2v2",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["models"]["qwen25_3b"]["v2_dissection"].__setitem__(
                "kl_k2_share_pct", 50.0
            )
        ),
        "e52.models_v2_dissection_sum",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["metrics"].__setitem__(
                "suite2_niah_combined_50_50_top_vs_bot_a_only", 10
            )
        ),
        "e52.50_50_a_only_mismatch",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["metrics"].__setitem__(
                "suite3a_hetero_25_50_25_m1_delta_pct", 1.5
            )
        ),
        "e52.suite3a_delta_mismatch",
    )
    _assert_all_four_reject(
        _mut_paired(
            lambda r: r["e52"]["metrics"].__setitem__("suite3b_kv_cold_32l_gib", 9.0)
        ),
        "e52.suite3b_kv_gib_mismatch",
    )

    # Joint two-model McNemar feasibility regressions (per-model margins constrain pooled p).
    def _e51_joint_infeasible_t25_b25(r: dict[str, Any]) -> None:
        m = r["e51"]["metrics"]
        m["suite2_qwen25_1p5b_niah_top25"] = 21
        m["suite2_qwen25_1p5b_niah_bottom25"] = 13
        m["suite2_qwen25_1p5b_niah_top25_vs_bottom25_p"] = 0.021484375
        m["suite2_qwen25_3b_niah_top25"] = 23
        m["suite2_qwen25_3b_niah_bottom25"] = 24
        m["suite2_qwen25_3b_niah_top25_vs_bottom25_p"] = 1.0
        # Pooled hits stay 44/37, but forced pooled discordance is 9-2 (p=0.065430), not 0.015625.

    _assert_all_four_reject(
        _mut_paired(_e51_joint_infeasible_t25_b25),
        "e51.joint_infeasible_top25_vs_bot25",
    )

    def _e51_joint_infeasible_t25_k2v2(r: dict[str, Any]) -> None:
        m = r["e51"]["metrics"]
        m["suite2_qwen25_1p5b_niah_top25"] = 20
        m["suite2_qwen25_1p5b_niah_uniform_k2v2"] = 24
        m["suite2_qwen25_3b_niah_top25"] = 24
        m["suite2_qwen25_3b_niah_uniform_k2v2"] = 23
        # Pooled hits stay 44/47, but b1>=4 & a2>=1 rules out (0,3) p=0.25.

    _assert_all_four_reject(
        _mut_paired(_e51_joint_infeasible_t25_k2v2),
        "e51.joint_infeasible_top25_vs_k2v2",
    )

    def _e52_joint_infeasible_v2_niah(r: dict[str, Any]) -> None:
        r["e52"]["models"]["qwen25_1p5b"]["niah_hits"]["uniform_k1v2_cn_g90"] = 24
        r["e52"]["models"]["qwen25_1p5b"]["niah_hits"]["uniform_k1v1_cn_g90"] = 2
        r["e52"]["models"]["qwen25_3b"]["niah_hits"]["uniform_k1v2_cn_g90"] = 9
        r["e52"]["models"]["qwen25_3b"]["niah_hits"]["uniform_k1v1_cn_g90"] = 19
        # Pooled hits stay 33/21, but all 6 feasible pooled tables have p>=0.050102, not 0.004181.

    _assert_all_four_reject(
        _mut_paired(_e52_joint_infeasible_v2_niah),
        "e52.joint_infeasible_v2_niah",
    )

    def _e52_joint_infeasible_k2_niah(r: dict[str, Any]) -> None:
        r["e52"]["models"]["qwen25_1p5b"]["niah_hits"]["uniform_k1v2_cn_g90"] = 9
        r["e52"]["models"]["qwen25_1p5b"]["niah_hits"]["uniform_k2v2"] = 24
        r["e52"]["models"]["qwen25_3b"]["niah_hits"]["uniform_k1v2_cn_g90"] = 24
        r["e52"]["models"]["qwen25_3b"]["niah_hits"]["uniform_k2v2"] = 23
        # Forced unique pooled table is (15,1) (p=0.000519); claiming (14,0) p=0.000122 must fail.
        r["e52"]["metrics"]["suite2_pooled_k2_niah_p_mcnemar"] = 0.0001220703125

    _assert_all_four_reject(
        _mut_paired(_e52_joint_infeasible_k2_niah),
        "e52.joint_infeasible_k2_niah",
    )


def test_discard_and_stdout_base_exception_rollback(tmp_path: Path) -> None:
    # _discard handles missing fileno, ValueError/OSError, non-int, and negative fd.
    class _NoFileno:
        pass

    class _RaisesValueError:
        def fileno(self) -> int:
            raise ValueError("closed stream")

    class _RaisesOSError:
        def fileno(self) -> int:
            raise OSError(9, "bad fd")

    class _ReturnsMock:
        def fileno(self) -> Any:
            return mock.MagicMock()

    class _ReturnsNegative:
        def fileno(self) -> int:
            return -1

    for bad_stream in (
        _NoFileno(),
        _RaisesValueError(),
        _RaisesOSError(),
        _ReturnsMock(),
        _ReturnsNegative(),
    ):
        val._discard(bad_stream)  # type: ignore[arg-type]

    # _write on a fileno-less stream raising OSError returns False cleanly.
    class _FailingWriteNoFileno:
        def write(self, _text: str) -> int:
            raise OSError(32, "broken pipe")

        def flush(self) -> None:
            pass

    assert val._write(_FailingWriteNoFileno(), "hello") is False  # type: ignore[arg-type]

    out_j = tmp_path / "r2_out.json"
    out_m = tmp_path / "r2_out.md"
    orig_j = b'{"keep":"json"}\n'
    orig_m = b"# keep markdown\n"
    out_j.write_bytes(orig_j)
    out_m.write_bytes(orig_m)

    # 1. RuntimeError from _write(sys.stdout, ...) rolls back both files byte-for-byte.
    real_write = val._write

    def _raise_runtime(stream: Any, text: str) -> bool:
        if stream is sys.stdout:
            raise RuntimeError("stdout exploded")
        return real_write(stream, text)

    with mock.patch.object(val, "_write", side_effect=_raise_runtime):
        rc_rt = val.main(
            [
                "--bundle-dir",
                str(BUNDLE_DIR),
                "--out",
                str(out_j),
                "--markdown-out",
                str(out_m),
            ]
        )
    assert rc_rt == val.EXIT_ERROR
    assert out_j.read_bytes() == orig_j
    assert out_m.read_bytes() == orig_m
    assert list(tmp_path.glob(".silicon-e51-e52-*.tmp")) == []

    # 2. BaseException (KeyboardInterrupt) from _write(sys.stdout, ...) rolls back too.
    def _raise_kb_int(stream: Any, text: str) -> bool:
        if stream is sys.stdout:
            raise KeyboardInterrupt("interrupted during stdout")
        return real_write(stream, text)

    with (
        mock.patch.object(val, "_write", side_effect=_raise_kb_int),
        pytest.raises(KeyboardInterrupt, match="interrupted during stdout"),
    ):
        val._run_cli(
            [
                "--bundle-dir",
                str(BUNDLE_DIR),
                "--out",
                str(out_j),
                "--markdown-out",
                str(out_m),
            ]
        )
    assert out_j.read_bytes() == orig_j
    assert out_m.read_bytes() == orig_m
    assert list(tmp_path.glob(".silicon-e51-e52-*.tmp")) == []

    # 3. Real fileno-less failing sys.stdout triggers rollback & EXIT_ERROR (no AttributeError).
    with mock.patch.object(sys, "stdout", _FailingWriteNoFileno()):
        rc_broken = val.main(
            [
                "--bundle-dir",
                str(BUNDLE_DIR),
                "--out",
                str(out_j),
                "--markdown-out",
                str(out_m),
            ]
        )
    assert rc_broken == val.EXIT_ERROR
    assert out_j.read_bytes() == orig_j
    assert out_m.read_bytes() == orig_m
    assert list(tmp_path.glob(".silicon-e51-e52-*.tmp")) == []
