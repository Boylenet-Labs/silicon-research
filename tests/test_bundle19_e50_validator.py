"""Hermetic tests for Bundle 19 (SILICON E50 sm_75 1-bit 1M s_cn) validator & CLI.

All synthetic OPSEC test probes are constructed dynamically so this test file contains
zero private IPs, zero hostnames, zero local home paths, and zero secret literals.
"""

from __future__ import annotations

import ast
import copy
import errno
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

STAGING_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = STAGING_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silicon_research import e50_k1v1_cn_1m_sm75_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / "e50_k1v1_cn_1m_sm75_validator.py"
TEST_SUITE_PATH = Path(__file__).resolve()
BUNDLE_DIR = STAGING_ROOT / val.BUNDLED_DIR_REL


@pytest.fixture(scope="module")
def e50_base() -> dict[str, Any]:
    doc, fsha, fbytes, _ = val.load_receipt(val.default_receipt_path(STAGING_ROOT))
    assert fsha == val.EXPECTED_RECEIPT_FILE_SHA256
    assert fbytes == 99434
    return doc


@pytest.fixture(scope="module")
def e50_base_report(e50_base: dict[str, Any]) -> dict[str, Any]:
    return val.validate_e50_receipt(
        e50_base,
        receipt_file_sha256=val.EXPECTED_RECEIPT_FILE_SHA256,
        receipt_file_bytes=99434,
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


def _write_json(path: Path, doc: dict[str, Any]) -> Path:
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _copy_fake_archived_repo(tmp_path: Path, name: str = "repo") -> Path:
    fake_repo = tmp_path / name
    shutil.copytree(BUNDLE_DIR, fake_repo / val.BUNDLED_DIR_REL)
    for rel in (val.COMPANION_ANALYZER_REL, val.COMPANION_TEST_SUITE_REL):
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STAGING_ROOT / rel, dst)
    rels = [
        val.BUNDLED_RECEIPT_REL.as_posix(),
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
    args: list[str],
    *,
    optimize: bool = False,
    unbuffered: bool = False,
    extra_env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-B"]
    if optimize:
        cmd.append("-O")
    if unbuffered:
        cmd.append("-u")
    cmd.extend(["-m", "silicon_research.e50_k1v1_cn_1m_sm75_validator", *args])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        cmd,
        cwd=str(cwd if cwd is not None else STAGING_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _assert_seal_rejected_everywhere(
    bad_rep: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_summary(bad_rep)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_markdown(bad_rep)
    out = tmp_path / "should_not_exist.json"
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.write_report(out, bad_rep)
    assert not out.exists()
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.validate_bundle_manifest(manifest_base, bad_rep)


# ---------------------------------------------------------------- positive & hygiene
def test_staged_bundle_dir_and_archived_repo_pass(tmp_path: Path) -> None:
    rep = val.validate_bundle_dir(BUNDLE_DIR, pin_archived=True, require_manifest=True)
    assert rep["verdict"] == "PASS"
    assert rep["holds"] == []
    assert rep["manifest_verified"] is True
    assert rep["root_sha256sums_verified"] is False
    assert rep["live_gpu_activation"] is False
    assert rep["fleet_watt_credit_w"] == 0.0
    assert rep["speculative_watt_credit_w"] == 0.0
    assert rep["receipt_file_sha256"] == val.EXPECTED_RECEIPT_FILE_SHA256
    assert rep["receipt_sha256"] == val.EXPECTED_RECEIPT_SHA256
    assert rep["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert rep["report_sha256"] == val.canonical_sha256(rep, "report_sha256")

    fake_repo = _copy_fake_archived_repo(tmp_path)
    arch_rep = val.validate_archived_bundle19(fake_repo)
    assert arch_rep["verdict"] == "PASS"
    assert arch_rep["holds"] == []
    assert arch_rep["manifest_verified"] is True
    assert arch_rep["root_sha256sums_verified"] is True

    m = arch_rep["metrics"]
    assert m["ptxas_zero_spill_kernels"] == 19
    assert m["ptxas_total_kernels"] == 19
    assert m["runtime_zero_local_mem_kernels"] == 19
    assert m["runtime_total_kernels"] == 19
    assert m["sass_kv_insn_delta"] == -104
    assert m["sass_kv_rcp_uip"] == 2
    assert m["sass_kv_rcp_cn"] == 0
    assert m["e42_actual_bytes_per_kv"] == 36
    assert m["suite1_pack_kv_wins"] == 29
    assert m["suite1_pack_k_only_wins"] == 30
    assert m["suite1_decode_zero_overhead_cells"] == 6
    assert m["suite1_decode_min_speedup_ratio"] == pytest.approx(0.999363, abs=1e-4)
    assert m["suite1_decode_max_speedup_ratio"] == pytest.approx(1.023709, abs=1e-4)
    assert m["suite2_post_alloc_nvml_used_mib"] < 15360.0
    assert m["suite2_excluded_fp16_embeddings_mib"] == 2004.0
    assert m["suite3_total_real_layers"] == 64
    assert m["suite3_global_min_cuda_vs_py_parity_cos"] >= 0.99999
    assert m["suite3_qwen25_1p5b_4k_cn_g90_wins"] == 8
    assert m["suite3_qwen25_3b_4k_cn_g90_wins"] == 8
    assert val.render_summary(arch_rep).isascii()
    assert val.render_markdown(arch_rep).isascii()
    assert "uip_raw_ms/s_cn_ms" in val.render_summary(arch_rep)
    assert "uip_raw_ms / s_cn_ms" in val.render_markdown(arch_rep)


def test_pure_ascii_zero_assert_stdlib_only_and_default_rel_tol() -> None:
    for path in (
        MODULE_PATH,
        TEST_SUITE_PATH,
        BUNDLE_DIR / val.BUNDLED_README_NAME,
        BUNDLE_DIR / val.BUNDLED_MANIFEST_NAME,
        BUNDLE_DIR / "receipts" / val.BUNDLED_RECEIPT_NAME,
    ):
        raw = path.read_bytes()
        non_ascii = [b for b in raw if b >= 128]
        assert non_ascii == [], f"non-ASCII byte in {path.name}"

    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"bare assert at lines {asserts}"

    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "unexpected relative import"
            assert node.module is not None
            assert node.module.split(".")[0] in stdlib

    sig = inspect.signature(val._check_close)
    assert sig.parameters["rel_tol"].default == 0.0
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val._check_close("zero_rel", 1000.001, 1000.0)


def test_module_globals_recursively_immutable() -> None:
    assert isinstance(val.__all__, tuple)
    assert isinstance(val.EXPECTED_MODELS, types.MappingProxyType)
    assert isinstance(val._SUITE3B_METHOD_SPECS, types.MappingProxyType)
    assert isinstance(val._SUITE3B_CONTRAST_SPECS, types.MappingProxyType)

    with pytest.raises(TypeError):
        val.EXPECTED_MODELS["extra"] = {}  # type: ignore[index]
    for model_meta in val.EXPECTED_MODELS.values():
        assert isinstance(model_meta, types.MappingProxyType)
        with pytest.raises(TypeError):
            model_meta["head_dim"] = 64  # type: ignore[index]
    with pytest.raises(TypeError):
        val._SUITE3B_METHOD_SPECS["x"] = ("fp16", None)  # type: ignore[index]
    with pytest.raises(TypeError):
        val._SUITE3B_CONTRAST_SPECS["x"] = ("a", "b")  # type: ignore[index]


def test_hold_codes_ast_complete_and_zero_orphans(
    e50_base_report: dict[str, Any],
) -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "holds"
        ):
            assert len(node.args) == 1
            arg = node.args[0]
            assert isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            found.add(arg.value)
    assert found == val.ALL_HOLD_CODES

    assert val._build_caveats("PASS", e50_base_report, [])[0].startswith(
        "PASS certifies"
    )
    for code in sorted(val.ALL_HOLD_CODES):
        cavs = val._build_caveats("HOLD", e50_base_report, [code])
        assert not any("PASS certifies" in c for c in cavs)
        assert code in cavs[0]
        assert any(code in c and "NOT certified" in c for c in cavs[1:-1])


# ---------------------------------------------------------------- strict JSON & OPSEC
@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"\xff\xfe", "BAD_UTF8"),
        (b"[1, 2, 3]", "NOT_OBJECT"),
        (b'{"a": NaN}', "NON_FINITE"),
        (b'{"a": Infinity}', "NON_FINITE"),
        (b'{"a": -Infinity}', "NON_FINITE"),
        (b'{"a": 1e500}', "NON_FINITE"),
        (b'{"a": 1, "a": 2}', "DUPLICATE_KEY"),
        (b'{"n": 99999999999999999999}', "INT_OUT_OF_RANGE"),
        (b"{" * 70 + b"}" * 70, "TOO_DEEP"),
        (b"{broken", "BAD_JSON"),
    ],
)
def test_strict_json_rejections(raw: bytes, code: str) -> None:
    with pytest.raises(val.ValidationError, match=code):
        val.parse_receipt(raw)


def test_dynamic_structural_opsec_probes_in_values_and_keys(
    e50_base: dict[str, Any],
) -> None:
    rfc_a = f"{10}.{0}.{70}.{220}"
    rfc_b = f"{192}.{168}.{1}.{5}"
    cgnat = f"{100}.{64}.{12}.{9}"
    alias = f"{'gpu'}-{'t4'}-{'dev01'}-{'clean'}"
    home = f"/{'home'}/{'alice'}/{'secret'}"
    uid = f"{'12345678'}-{'1234'}-{'1234'}-{'1234'}-{'1234567890ab'}"
    email = f"{'alice'}@{'corp-internal'}.{'invalid'}"
    mac = f"{'aa'}:{'bb'}:{'cc'}:{'dd'}:{'ee'}:{'ff'}"
    secret = "ghp_" + ("A" * 24)
    part_oct = f"host (.{83})"

    probes = [
        (rfc_a, "PRIVATE_IP_DETECTED"),
        (rfc_b, "PRIVATE_IP_DETECTED"),
        (cgnat, "PRIVATE_IP_DETECTED"),
        (alias, "INTERNAL_ALIAS_DETECTED"),
        (home, "HOME_PATH_DETECTED"),
        (uid, "UUID_DETECTED"),
        (email, "EMAIL_DETECTED"),
        (mac, "SERIAL_OR_MAC_DETECTED"),
        (secret, "SECRET_DETECTED"),
        (part_oct, "PARTIAL_OCTET_DETECTED"),
    ]
    for probe, exp_code in probes:
        bad = copy.deepcopy(e50_base)
        bad["software"]["python"] = probe
        with pytest.raises(val.ValidationError, match=exp_code):
            val.validate_e50_receipt(_reseal(bad))
        with pytest.raises(val.ValidationError, match=exp_code):
            val._scan_doc({f"safe.{probe}": "ok"}, "$e50")


def test_surrogate_credits_bool_and_calendar_utc(e50_base: dict[str, Any]) -> None:
    bad = copy.deepcopy(e50_base)
    bad["software"]["python"] = "3.13\ud800"
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.validate_e50_receipt(bad)

    bad = copy.deepcopy(e50_base)
    bad["fleet_watt_credit_w"] = 12.5
    with pytest.raises(val.ValidationError, match="WATT_CREDIT_NONZERO"):
        val.validate_e50_receipt(_reseal(bad))

    bad = copy.deepcopy(e50_base)
    bad["fleet_watt_credit_w"] = False
    with pytest.raises(val.ValidationError, match="UNEXPECTED_CREDIT"):
        val.validate_e50_receipt(_reseal(bad))

    bad = copy.deepcopy(e50_base)
    bad["total_wall_s"] = True
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.validate_e50_receipt(_reseal(bad))

    bad = copy.deepcopy(e50_base)
    bad["timestamp_utc"] = "2026-02-30T00:00:00Z"
    with pytest.raises(val.ValidationError, match="BAD_TIMESTAMP"):
        val.validate_e50_receipt(_reseal(bad))


# ---------------------------------------------------------------- pre-audit math traps
def test_timing_polytope_and_p95_ordering_traps(e50_base: dict[str, Any]) -> None:
    # p95 < median must fail closed
    d = copy.deepcopy(e50_base)
    t = d["suite2_live_32l_1m_residency"]["live_32l_decode"]["M1"]
    t["p95_ms"] = t["median_ms"] - 0.1
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val.validate_e50_receipt(_reseal(d))

    # mean_ms inside [min, max] but outside exact (n, min, med, p95, max) polytope
    d = copy.deepcopy(e50_base)
    t = d["suite2_live_32l_1m_residency"]["live_32l_decode"]["M1"]
    t["mean_ms"] = t["max_ms"] - 0.05
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val.validate_e50_receipt(_reseal(d))

    d = copy.deepcopy(e50_base)
    t = d["suite2_live_32l_1m_residency"]["live_32l_decode"]["M16"]
    t["mean_ms"] = t["min_ms"] + 0.05
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val.validate_e50_receipt(_reseal(d))

    # Small-n exact invariants
    lo, hi = val._timing_mean_bounds(1, 5.0, 5.0, 5.0, 5.0, "t")
    assert lo == hi == 5.0
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val._timing_mean_bounds(1, 5.0, 5.0, 5.0, 6.0, "t")
    lo2, hi2 = val._timing_mean_bounds(2, 2.0, 3.0, 2.0, 4.0, "t")
    assert lo2 == hi2 == 3.0
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val._timing_mean_bounds(3, 1.0, 2.0, 3.0, 4.0, "t")
    lo4, hi4 = val._timing_mean_bounds(4, 1.0, 2.5, 3.0, 4.0, "t")
    assert lo4 == hi4 == 2.5
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val._timing_mean_bounds(4, 1.0, 4.0, 3.0, 5.0, "t")


def test_abba_ratio_support_and_tightened_rel_tol(e50_base: dict[str, Any]) -> None:
    # Pack ci_hi above max_A / min_B
    d = copy.deepcopy(e50_base)
    cell = d["suite1_kernels_and_paired_abba"]["paired_abba_pack_kv_36b"]["524288"]
    hi_sup = cell["uip_raw_pack"]["max_ms"] / cell["cn_pack"]["min_ms"]
    cell["speedup_cn_over_uip_raw"]["ci95"][1] = hi_sup + 0.05
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e50_receipt(_reseal(d))

    # Decode ci_lo below min_A / max_B
    d = copy.deepcopy(e50_base)
    dec = d["suite1_kernels_and_paired_abba"]["paired_abba_decode_36b"]["1048576"][
        "M16"
    ]
    lo_sup = dec["uip_raw_mma"]["min_ms"] / dec["s_cn_mma"]["max_ms"]
    dec["s_cn_vs_uip_raw_ratio"]["ci95"][0] = lo_sup - 0.05
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e50_receipt(_reseal(d))

    # Ratio drift of 0.0015 (inside old 0.002 tol, rejected by tightened 1e-3 tol)
    d = copy.deepcopy(e50_base)
    cell = d["suite1_kernels_and_paired_abba"]["paired_abba_pack_kv_36b"]["32768"]
    calc = cell["uip_raw_pack"]["median_ms"] / cell["cn_pack"]["median_ms"]
    bad_ratio = calc + 0.0015
    cell["speedup_cn_over_uip_raw"]["ratio_median"] = bad_ratio
    cell["speedup_cn_over_uip_raw"]["ci95"] = [calc - 0.01, bad_ratio + 0.01]
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e50_receipt(_reseal(d))


def test_suite2_live_vs_projected_chained_drift_caught(
    e50_base: dict[str, Any],
) -> None:
    d = copy.deepcopy(e50_base)
    m1 = d["suite2_live_32l_1m_residency"]["live_32l_decode"]["M1"]
    m1["live_vs_projected_ratio"] = m1["live_vs_projected_ratio"] + 5e-5
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_MATH"):
        val.validate_e50_receipt(_reseal(d))


def test_suite3a_parity_mean_upper_bound_caught(e50_base: dict[str, Any]) -> None:
    d = copy.deepcopy(e50_base)
    aobj = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_3b"][
        "suite3a_all_layers_4k_qkv"
    ]["s0r0_pure_compiled_kernel"]["cn_g080"]
    aobj["cuda_vs_py_parity_cos_min"] = 0.99
    aobj["cuda_vs_py_parity_cos_mean"] = 0.999999
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_PARITY"):
        val.validate_e50_receipt(_reseal(d))


def test_suite3b_bootstrap_grid_support_sign_and_ci_traps(
    e50_base: dict[str, Any],
) -> None:
    # Off 1/5000 grid
    d = copy.deepcopy(e50_base)
    con = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_3b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["paired_contrasts"]["cn_g100_vs_uip_raw"]
    con["p_boot_two_sided"] = 0.4623
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_PVAL"):
        val.validate_e50_receipt(_reseal(d))

    # CI outside exact [min(diffs), max(diffs)] support
    d = copy.deepcopy(e50_base)
    s3b = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]
    con = s3b["paired_contrasts"]["cn_g90_vs_uip_raw"]
    con["ci95"][0] = -10.0
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e50_receipt(_reseal(d))

    # Unanimous-sign (8/8 negative diffs) with p > 0.0
    d = copy.deepcopy(e50_base)
    con = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["paired_contrasts"]["cn_g90_vs_uip_raw"]
    con["p_boot_two_sided"] = 0.0002
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_BOOTSTRAP"):
        val.validate_e50_receipt(_reseal(d))

    # CI_CROSSES_ZERO with p = 0.0
    d = copy.deepcopy(e50_base)
    con = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_3b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["paired_contrasts"]["cn_g100_vs_uip_raw"]
    con["p_boot_two_sided"] = 0.0
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_BOOTSTRAP"):
        val.validate_e50_receipt(_reseal(d))

    # A_BETTER (CI excludes 0) with p = 0.40
    d = copy.deepcopy(e50_base)
    con = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["paired_contrasts"]["cn_g100_vs_uip_raw"]
    con["p_boot_two_sided"] = 0.40
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_BOOTSTRAP"):
        val.validate_e50_receipt(_reseal(d))


def test_suite3b_per_method_fp16_locks_and_pct_grids(e50_base: dict[str, Any]) -> None:
    # delta_nll_vs_fp16_ci95 outside support
    d = copy.deepcopy(e50_base)
    m = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["methods"]["e50_k1v1_cn_g90"]
    m["delta_nll_vs_fp16_ci95"][1] = 10.0
    with pytest.raises(val.ValidationError, match="BAD_CI95"):
        val.validate_e50_receipt(_reseal(d))

    # fp16_ref non-zero KL / top1 != 100 / non-zero CI
    for field, bad_val in (
        ("kl_div_mean", 0.01),
        ("top1_agree_pct", 99.951171875),
        ("delta_nll_vs_fp16_ci95", [-0.01, 0.01]),
    ):
        d = copy.deepcopy(e50_base)
        fp = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
            "suite3b_compiled_kernel_ppl_4k"
        ]["methods"]["fp16_ref"]
        fp[field] = bad_val
        with pytest.raises(val.ValidationError, match="CONTRADICTORY_FP16_REF"):
            val.validate_e50_receipt(_reseal(d))

    # top1_agree_pct off 100*k/2048 grid
    d = copy.deepcopy(e50_base)
    m = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["methods"]["e50_k1v1_cn_g90"]
    m["top1_agree_pct"] = 75.01
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_GRID"):
        val.validate_e50_receipt(_reseal(d))

    # w0 top1 off 100*k/256 grid
    d = copy.deepcopy(e50_base)
    w0 = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["window0_e2e_cuda_vs_pysim_parity"]
    w0["logits_top1_exact_agree_pct"] = 98.8
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_GRID"):
        val.validate_e50_receipt(_reseal(d))


# ---------------------------------------------------------------- domain holds
def test_key_domain_holds(e50_base: dict[str, Any]) -> None:
    d = copy.deepcopy(e50_base)
    d["simulation_only"] = True
    rep = val.validate_e50_receipt(_reseal(d))
    assert rep["verdict"] == "HOLD" and "E50_SIMULATION_ONLY" in rep["holds"]

    d = copy.deepcopy(e50_base)
    d["cuda_build_and_spill_proof"]["sass_audit"]["e50_k1v1_cn_pack"]["rcp_insns"] = 1
    rep = val.validate_e50_receipt(_reseal(d))
    assert rep["verdict"] == "HOLD" and "E50_SASS_REDUCTION_FAILED" in rep["holds"]

    d = copy.deepcopy(e50_base)
    d["suite1_kernels_and_paired_abba"]["e42_byte_iso_verified"][
        "extra_bytes_vs_e42"
    ] = 4
    d["verdict_summary"]["e42_exact_36b_kv_byte_iso_ok"] = False
    rep = val.validate_e50_receipt(_reseal(d))
    assert rep["verdict"] == "HOLD" and "E50_E42_BYTE_ISO_FAILED" in rep["holds"]

    d = copy.deepcopy(e50_base)
    d["suite2_live_32l_1m_residency"]["live_32l_decode"]["M16"]["output_finite"] = False
    rep = val.validate_e50_receipt(_reseal(d))
    assert (
        rep["verdict"] == "HOLD" and "E50_SUITE2_LIVE_DECODE_NONFINITE" in rep["holds"]
    )

    # Consistent 7/8 Suite 3B window-loss HOLD
    d = copy.deepcopy(e50_base)
    s3b = d["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_3b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]
    cn90 = s3b["methods"]["e50_k1v1_cn_g90"]
    uip = s3b["methods"]["e50_k1v1_uip_raw"]
    fp16 = s3b["methods"]["fp16_ref"]
    cn90["per_window_nll"][7] = uip["per_window_nll"][7] + 0.05
    cn90["nll_mean"] = statistics.fmean(cn90["per_window_nll"])
    cn90["ppl"] = math.exp(cn90["nll_mean"])
    cn90["delta_ppl_vs_fp16"] = cn90["ppl"] - fp16["ppl"]
    cn90["delta_nll_vs_fp16"] = cn90["nll_mean"] - fp16["nll_mean"]
    dfp = [x - y for x, y in zip(cn90["per_window_nll"], fp16["per_window_nll"])]
    cn90["delta_nll_vs_fp16_ci95"] = [min(dfp), max(dfp)]
    con = s3b["paired_contrasts"]["cn_g90_vs_uip_raw"]
    diffs = [x - y for x, y in zip(cn90["per_window_nll"], uip["per_window_nll"])]
    con["delta_nll_a_minus_b"] = statistics.fmean(diffs)
    con["ci95"] = [min(diffs), max(diffs)]
    con["p_boot_two_sided"] = 0.08
    con["verdict"] = "CI_CROSSES_ZERO"
    con["window_wins_a"] = 7
    d["verdict_summary"]["qwen25_3b_4k_ppl_cn_g90"] = cn90["ppl"]
    d["verdict_summary"]["qwen25_3b_cn_g90_beats_uip_raw_ci95"] = "CI_CROSSES_ZERO"
    rep = val.validate_e50_receipt(_reseal(d))
    assert rep["verdict"] == "HOLD" and "E50_SUITE3B_PPL_RESCUE_FAILED" in rep["holds"]


# ---------------------------------------------------------------- _verify_report_seal
def test_verify_report_seal_hardening(
    e50_base_report: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Missing seal
    r = copy.deepcopy(e50_base_report)
    r.pop("report_sha256")
    _assert_seal_rejected_everywhere(r, manifest_base, tmp_path)

    # Unresealed tamper
    r = copy.deepcopy(e50_base_report)
    r["metrics"]["suite1_pack_kv_wins"] = 28
    _assert_seal_rejected_everywhere(r, manifest_base, tmp_path)

    # Resealed policy tampers: bool, nonzero, 10**400, NaN, Inf, live_gpu_activation
    for field, bad_val in (
        ("fleet_watt_credit_w", False),
        ("fleet_watt_credit_w", 1.0),
        ("fleet_watt_credit_w", 10**400),
        ("speculative_watt_credit_w", True),
        ("speculative_watt_credit_w", 10**400),
        ("live_gpu_activation", True),
        ("schema_version", "bad.schema"),
        ("mode", "LIVE"),
        ("verdict", "HOLD"),
        ("holds", ["E50_SIMULATION_ONLY"]),
        ("caveats", ["forged"]),
    ):
        r = copy.deepcopy(e50_base_report)
        r[field] = bad_val
        _assert_seal_rejected_everywhere(_reseal_report(r), manifest_base, tmp_path)

    # Non-finite NaN/Inf watt credit (cannot canonicalize -> still REPORT_SEAL_MISMATCH)
    for nf in (float("nan"), float("inf")):
        r = copy.deepcopy(e50_base_report)
        r["fleet_watt_credit_w"] = nf
        _assert_seal_rejected_everywhere(r, manifest_base, tmp_path)

    # Forged metric out of domain / count > total / missing metric key
    r = copy.deepcopy(e50_base_report)
    r["metrics"]["suite1_pack_kv_wins"] = 99
    _assert_seal_rejected_everywhere(_reseal_report(r), manifest_base, tmp_path)

    r = copy.deepcopy(e50_base_report)
    r["metrics"]["suite3_qwen25_1p5b_4k_uip_raw_ppl"] = 0.5
    _assert_seal_rejected_everywhere(_reseal_report(r), manifest_base, tmp_path)

    r = copy.deepcopy(e50_base_report)
    r["metrics"].pop("suite1_pack_kv_wins")
    _assert_seal_rejected_everywhere(_reseal_report(r), manifest_base, tmp_path)


def test_verify_report_seal_exhaustive_closure(
    e50_base: dict[str, Any],
    e50_base_report: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    hold_doc = copy.deepcopy(e50_base)
    hold_doc["simulation_only"] = True
    hold_doc["cuda_build_and_spill_proof"]["sass_audit"]["e50_k1v1_cn_pack"][
        "rcp_insns"
    ] = 1
    hold_doc["suite2_live_32l_1m_residency"]["live_32l_decode"]["M16"][
        "output_finite"
    ] = False
    hold_report = val.validate_e50_receipt(
        _reseal(hold_doc),
        receipt_file_sha256=val.EXPECTED_RECEIPT_FILE_SHA256,
        receipt_file_bytes=99434,
    )
    assert hold_report["verdict"] == "HOLD"

    _POP = object()
    mutations: tuple[Any, ...] = (_POP, 10**400, "bad", None, True, -1)
    # Explicitly valid schema states (e.g. toggling optional digests or signed metrics)
    # must never raise raw KeyError/OverflowError/ValueError/TypeError either.
    pass_valid_states: frozenset[tuple[tuple[str, ...], str]] = frozenset(
        {
            (("manifest_verified",), "True"),
            (("root_sha256sums_verified",), "True"),
            (("script_verified_on_disk",), "True"),
            (("receipt_file_sha256",), "None"),
            (("hardware_start", "driver_version"), "'bad'"),
            (("hardware_start", "temp_c"), "-1"),
            (("metrics", "nvcc_version"), "'bad'"),
            (("metrics", "suite2_vram_leak_mib"), "-1"),
            (("metrics", "suite3_qwen25_1p5b_2k_delta_ppl"), "-1"),
            (("metrics", "suite3_qwen25_3b_2k_delta_ppl"), "-1"),
        }
    )
    hold_valid_states: frozenset[tuple[tuple[str, ...], str]] = pass_valid_states | {
        (("status",), "'bad'"),
        (("hardware_start", "gpu_name"), "'bad'"),
        (("metrics", "sass_k_insn_delta"), "-1"),
        (("metrics", "sass_kv_insn_delta"), "-1"),
        (("metrics", "suite1_exactness_min_cosine"), "-1"),
        (("metrics", "suite2_residency_label"), "'bad'"),
        (("metrics", "suite3_global_min_cuda_vs_py_parity_cos"), "-1"),
        (("metrics", "suite3_qwen25_1p5b_2k_w0_cos"), "-1"),
        (("metrics", "suite3_qwen25_3b_2k_w0_cos"), "-1"),
        (("metrics", "suite3_qwen25_1p5b_3a_min_parity_cos"), "-1"),
        (("metrics", "suite3_qwen25_3b_3a_min_parity_cos"), "-1"),
        (("metrics", "suite3_qwen25_1p5b_4k_w0_cos"), "-1"),
        (("metrics", "suite3_qwen25_3b_4k_w0_cos"), "-1"),
        (("metrics", "suite3_qwen25_1p5b_4k_delta_ppl"), "-1"),
        (("metrics", "suite3_qwen25_3b_4k_delta_ppl"), "-1"),
    }
    swept = 0
    rejected = 0
    accepted_valid = 0

    for label, base_rep, allowed_valid_states in (
        ("PASS", e50_base_report, pass_valid_states),
        ("HOLD", hold_report, hold_valid_states),
    ):
        key_paths: list[tuple[str, ...]] = []
        for k in sorted(base_rep.keys()):
            key_paths.append((k,))
        for k in sorted(base_rep["hardware_start"].keys()):
            key_paths.append(("hardware_start", k))
        for k in sorted(base_rep["metrics"].keys()):
            key_paths.append(("metrics", k))
        assert len(key_paths) == 153, (
            f"unexpected key count for {label}: {len(key_paths)}"
        )

        for path in key_paths:
            for mut in mutations:
                swept += 1
                bad = copy.deepcopy(base_rep)
                target = bad if len(path) == 1 else bad[path[0]]
                leaf = path[-1]
                orig = target[leaf]
                if mut is not _POP and type(mut) is type(orig) and mut == orig:
                    continue
                if mut is _POP:
                    target.pop(leaf)
                else:
                    target[leaf] = mut
                if path != ("report_sha256",):
                    bad["report_sha256"] = val.canonical_sha256(bad, "report_sha256")
                mut_tag = "pop" if mut is _POP else repr(mut)
                if (path, mut_tag) in allowed_valid_states:
                    accepted_valid += 1
                    # Must never escape raw KeyError/OverflowError/ValueError/TypeError
                    for fn in (
                        lambda b=bad: val.render_summary(b),
                        lambda b=bad: val.render_markdown(b),
                        lambda b=bad: val.write_report(
                            tmp_path / "allowed_out.json", b
                        ),
                        lambda b=bad: val.validate_bundle_manifest(manifest_base, b),
                    ):
                        try:
                            fn()
                        except val.ValidationError as exc:
                            assert exc.code in (
                                "REPORT_SEAL_MISMATCH",
                                "MANIFEST_MISMATCH",
                                "DIGEST_MISMATCH",
                            )
                    continue
                _assert_seal_rejected_everywhere(bad, manifest_base, tmp_path)
                rejected += 1

    assert swept == 153 * 2 * 6
    assert rejected == 1785
    assert accepted_valid == 35


# ---------------------------------------------------------------- manifest & Unicode prose
def test_manifest_unicode_nfkc_and_duplicate_prose_traps(
    e50_base_report: dict[str, Any],
    manifest_base: dict[str, Any],
) -> None:
    # Contradictory duplicates across key metrics
    duplicate_traps = (
        " Later summary wrongly claims 28/30 K+V wins.",
        " Later summary wrongly claims 18/19 PTXAS zero-spill.",
        " Later summary wrongly claims 63 real layers.",
        " Later summary wrongly claims 2,005.0 MiB of untied FP16 embeddings.",
        " Later summary wrongly claims 90.0% of projected.",
        " Later summary wrongly claims 29/30 K+V and 28/30 K+V.",
    )
    for extra in duplicate_traps:
        m = copy.deepcopy(manifest_base)
        m["policy"]["selection_policy"] += extra
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(m, e50_base_report)

    # Unicode obfuscation, spaced/newline units (% / \uff05 / \u2030 / \u2031),
    # unspaced grouped separators (1'191, 1\u2019191, 1\u066c191), and huge ints
    unicode_cases = [
        "\uff12\uff18/\uff13\uff10\u202fK+V blocks",
        "excluded \uff12,\uff10\uff10\uff15 MiB FP16 embeddings",
        "zero\u200bcredit check 1.0 W fleet watt credit",
        "\u2212103 SASS insns",
        "95\uff05 of projected",
        "95\n% of projected",
        "95 \uff05 of projected",
        "95\n\uff05 of projected",
        "950\u2030 of projected",
        "95\n\u2030 of projected",
        "9500\u2031 of projected",
        "1'191 B/kv",
        "1\u2019191 B/kv",
        "1\u066c191 B/kv",
        "1'191 real layers",
        "1\u2019191\nSASS insns",
        "1\u066c191/30 K+V",
        "1'191/8 windows",
        "1\u2019191/8 windows",
        "2'005.0 MiB of untied FP16 embeddings",
        "2\u2019005 MiB of untied FP16 embeddings",
        "2\u066c005 MiB of untied FP16 embeddings",
        "2.004.0 MiB of untied FP16 embeddings",
        "28 / 30\nK+V",
        "18 / 19\nPTXAS",
        "0.5\nW\nfleet\nwatt\ncredit",
        "2/3 degraded negative controls",
        "RCP 2\n\u2192\n1",
        "inverted ratio s_cn / uip_raw",
        "inverted ratio s_cn\n/\nuip_raw",
        "inverted ratio s_cn_ms / uip_raw_ms",
        "inverted ratio s_cn_ms/uip_raw_ms",
        "inverted ratio s_cn / uip_raw_ms",
        "inverted ratio s_cn_ms / uip_raw",
        "cn_g90 wins 7/8 windows",
        "cn_g90\nwins 7/8\nwindows",
        "cn_g100 on Qwen2.5-3B 4K wins 6/8 windows",
        ("9" * 450) + " real layers",
        ("9" * 450) + "% of projected",
        "in 2026. 1'191/30 K+V",
        "in 2026. 95\n\u2030 of projected",
    ]
    for snippet in unicode_cases:
        m = copy.deepcopy(manifest_base)
        m["cross_references"]["extra_note"] = snippet
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(m, e50_base_report)

    # Valid sentence-final periods, commas after years, and scaled units must pass
    valid_snippets = (
        "Measured in 2026. 97.48% of projected.",
        "Measured in 2026. 29/30 K+V.",
        "Measured in 2026. 64 real layers.",
        "In 2026, 19/19 PTXAS and 36 B/kv.",
        "In 2026, 2, 004.0 MiB of untied FP16 embeddings.",
        "Measured in 2026. 975\u2030 of projected.",
        "Verified 97.48% and 99.90% of projected.",
    )
    for snippet in valid_snippets:
        m = copy.deepcopy(manifest_base)
        m["cross_references"]["extra_note"] = snippet
        val.validate_bundle_manifest(m, e50_base_report)

    # Strict O(n) linear-time guard: 1,600 ", \u00a0" repeats must finish < 0.05 s E2E
    filler = ", \u00a0" * 1600
    for hostile, should_fail in (
        (f"1{filler}005 MiB of untied FP16 embeddings", True),
        (f"cn_g90 {filler} 7/8 windows", True),
        (f"1{filler}97% of projected", True),
        (f"benign note {filler} end.", False),
    ):
        m = copy.deepcopy(manifest_base)
        m["cross_references"]["extra_note"] = hostile
        t0 = time.perf_counter()
        if should_fail:
            with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
                val.validate_bundle_manifest(m, e50_base_report)
        else:
            val.validate_bundle_manifest(m, e50_base_report)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.05, f"manifest prose scan too slow: {elapsed:.4f}s"

    # Forbidden hype in title (including non-breaking hyphen)
    for bad_title in (
        "Production-Ready Zero-Loss 1M Kernel",
        "Zero\u2011Loss 1M Kernel",
    ):
        m = copy.deepcopy(manifest_base)
        m["title"] = bad_title
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(m, e50_base_report)

    # Missing benign L296 predecessor disclosure
    m = copy.deepcopy(manifest_base)
    m["policy"]["selection_policy"] = m["policy"]["selection_policy"].replace(
        "e42_1bit_unbiased_1m_t4_receipt.json", "omitted"
    )
    m["cross_references"].pop("predecessor_provenance_note_disclosure", None)
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(m, e50_base_report)


# ---------------------------------------------------------------- root SHA256SUMS
def test_root_sha256sums_strict_failures(tmp_path: Path) -> None:
    # Missing
    repo = _copy_fake_archived_repo(tmp_path / "missing")
    (repo / "SHA256SUMS.txt").unlink()
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_archived_bundle19(repo)

    # CRLF
    repo = _copy_fake_archived_repo(tmp_path / "crlf")
    txt = (repo / "SHA256SUMS.txt").read_text(encoding="ascii")
    (repo / "SHA256SUMS.txt").write_bytes(txt.replace("\n", "\r\n").encode("ascii"))
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_archived_bundle19(repo)

    # Duplicate line
    repo = _copy_fake_archived_repo(tmp_path / "dup")
    lines = (repo / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    (repo / "SHA256SUMS.txt").write_text(
        "\n".join([*lines, lines[0]]) + "\n", encoding="ascii"
    )
    with pytest.raises(val.ValidationError, match="BAD_MANIFEST"):
        val.validate_archived_bundle19(repo)

    # Path traversal
    repo = _copy_fake_archived_repo(tmp_path / "trav")
    (repo / "SHA256SUMS.txt").write_text(
        f"{'0' * 64}  ../escape.txt\n", encoding="ascii"
    )
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_archived_bundle19(repo)


# ---------------------------------------------------------------- CLI & self-clobber
@pytest.mark.parametrize("optimize", [False, True])
def test_cli_bundle_dir_and_archived_modes(tmp_path: Path, optimize: bool) -> None:
    out_json = tmp_path / f"rep_{int(optimize)}.json"
    out_md = tmp_path / f"rep_{int(optimize)}.md"
    proc = _run_cli(
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--json",
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
        ],
        optimize=optimize,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["verdict"] == "PASS"
    assert parsed["holds"] == []
    assert parsed["manifest_verified"] is True
    assert json.loads(out_json.read_text(encoding="utf-8")) == parsed
    assert out_md.read_text(encoding="ascii").startswith("# SILICON E50")

    fake_repo = _copy_fake_archived_repo(tmp_path / f"arch_{int(optimize)}")
    p_arch = _run_cli(
        ["--archived", "--format", "summary"],
        optimize=optimize,
        cwd=fake_repo,
        extra_env={"PYTHONPATH": str(fake_repo / "src")},
    )
    assert p_arch.returncode == 0, p_arch.stderr
    assert "root_sha256sums=True" in p_arch.stdout


def test_cli_hold_tamper_and_usage_errors(
    tmp_path: Path, e50_base: dict[str, Any]
) -> None:
    hold_doc = copy.deepcopy(e50_base)
    hold_doc["simulation_only"] = True
    hold_path = _write_json(tmp_path / "hold.json", _reseal(hold_doc))
    p_hold = _run_cli(["--receipt", str(hold_path), "--json"])
    assert p_hold.returncode == val.EXIT_HOLD
    assert json.loads(p_hold.stdout)["verdict"] == "HOLD"

    bad_doc = copy.deepcopy(e50_base)
    bad_doc["total_wall_s"] = 1.0
    bad_path = _write_json(tmp_path / "bad.json", bad_doc)
    p_bad = _run_cli(["--receipt", str(bad_path), "--json"])
    assert p_bad.returncode == val.EXIT_ERROR
    assert json.loads(p_bad.stdout)["error_code"] == "BAD_SELF_SEAL"

    for bad_args in (
        [],
        ["--archived", "--bundle-dir", str(BUNDLE_DIR)],
        ["--archived", "--expected-receipt-sha256", "0" * 64],
        ["--archived", "--manifest", str(val.default_manifest_path(STAGING_ROOT))],
        ["--bundle-dir", str(BUNDLE_DIR), "--script", str(MODULE_PATH)],
        ["--bundle-dir", str(BUNDLE_DIR), "--json", "--format", "markdown"],
    ):
        proc = _run_cli(bad_args)
        assert proc.returncode == val.EXIT_ERROR, bad_args


def test_cli_unconditional_self_clobber_guard(tmp_path: Path) -> None:
    fake_repo = _copy_fake_archived_repo(tmp_path / "clobber")
    protected_targets = [
        fake_repo / val.COMPANION_ANALYZER_REL,
        fake_repo / val.COMPANION_TEST_SUITE_REL,
        fake_repo / val.BUNDLED_RECEIPT_REL,
        fake_repo / val.BUNDLED_MANIFEST_REL,
        fake_repo / val.BUNDLED_README_REL,
        fake_repo / "SHA256SUMS.txt",
    ]
    for tgt in protected_targets:
        before = tgt.read_bytes()
        proc = _run_cli(
            ["--archived", "--json", "--out", str(tgt)],
            cwd=fake_repo,
            extra_env={"PYTHONPATH": str(fake_repo / "src")},
        )
        assert proc.returncode == val.EXIT_ERROR, tgt
        assert "OUTPUT_CLOBBERS_INPUT" in proc.stderr
        assert tgt.read_bytes() == before

    # --out and --markdown-out pointing to the same non-existent file
    same = tmp_path / "same_out.txt"
    proc_same = _run_cli(
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--out",
            str(same),
            "--markdown-out",
            str(same),
        ]
    )
    assert proc_same.returncode == val.EXIT_ERROR
    assert "OUTPUT_CLOBBERS_INPUT" in proc_same.stderr
    assert not same.exists()


@pytest.mark.parametrize("optimize", [False, True])
def test_cli_nonblocking_pipe_retracts_both_outputs(
    tmp_path: Path, optimize: bool
) -> None:
    out_json = tmp_path / f"pipe_{int(optimize)}.json"
    out_md = tmp_path / f"pipe_{int(optimize)}.md"
    r_fd, w_fd = os.pipe()
    try:
        os.set_blocking(w_fd, False)
        while True:
            try:
                os.write(w_fd, b"X" * 65536)
            except BlockingIOError:
                break
        cmd = [sys.executable, "-B"]
        if optimize:
            cmd.append("-O")
        cmd.extend(
            [
                "-u",
                "-m",
                "silicon_research.e50_k1v1_cn_1m_sm75_validator",
                "--bundle-dir",
                str(BUNDLE_DIR),
                "--json",
                "--out",
                str(out_json),
                "--markdown-out",
                str(out_md),
            ]
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        stderr_buf: list[bytes] = []
        proc = subprocess.Popen(
            cmd,
            cwd=str(STAGING_ROOT),
            env=env,
            stdout=w_fd,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
        os.close(w_fd)
        w_fd = -1

        def _drain() -> None:
            if proc.stderr is not None:
                stderr_buf.append(proc.stderr.read())

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        rc = proc.wait(timeout=15)
        t.join(timeout=5)
        assert rc == val.EXIT_ERROR, b"".join(stderr_buf).decode("utf-8", "replace")
        assert not out_json.exists()
        assert not out_md.exists()
        assert b"ERROR STDOUT" in b"".join(stderr_buf)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        try:
            os.set_blocking(r_fd, False)
            os.read(r_fd, 64)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise
        os.close(r_fd)


# ---------------------------------------------------------------- regression guards
def test_bundle19_links_and_predecessor_paths_resolve() -> None:
    readme_text = (BUNDLE_DIR / "README.md").read_text(encoding="ascii")
    md_links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme_text)
    assert md_links, "expected at least one Markdown link in Bundle 19 README.md"
    for target in md_links:
        if target.startswith(("http://", "https://", "#")):
            continue
        rel_path = target.split("#", 1)[0]
        resolved = (BUNDLE_DIR / rel_path).resolve()
        assert resolved.is_relative_to(STAGING_ROOT), f"link escapes repo: {target}"
        assert resolved.exists(), f"dead Markdown link in Bundle 19 README: {target}"

    manifest = json.loads((BUNDLE_DIR / "BUNDLE_MANIFEST.json").read_text("ascii"))
    cross = manifest["cross_references"]
    checked_refs = 0
    for key in (
        "hardware_ceiling_bundle",
        "e42_1bit_1m_predecessor_bundle",
        "e48_e49_1bit_pareto_predecessor_bundle",
    ):
        target_path = (BUNDLE_DIR / cross[key]).resolve()
        assert target_path.exists(), f"dead manifest cross_ref {key}: {cross[key]}"
        checked_refs += 1

    pred_rel_hits = re.findall(
        r"(?:\.\./)?14_colab_t4_1bit_1m_kv_e42/[A-Za-z0-9_./-]+\.json",
        manifest["policy"]["selection_policy"]
        + " "
        + cross["predecessor_provenance_note_disclosure"],
    )
    assert len(pred_rel_hits) >= 2
    for hit in pred_rel_hits:
        base = BUNDLE_DIR if hit.startswith("../") else STAGING_ROOT
        resolved = (base / hit).resolve()
        assert resolved.is_relative_to(STAGING_ROOT)
        assert resolved.exists(), f"dead predecessor reference in manifest: {hit}"
        checked_refs += 1
    assert checked_refs >= 5
    assert (
        "PYTHONPATH=src python3 -m silicon_research.e50_k1v1_cn_1m_sm75_validator --archived"
        in readme_text
    )


def test_pass_gate_seal_unhashable_and_exp_overflow(
    e50_base: dict[str, Any],
    e50_base_report: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Resealed PASS report with failed residency/PASS gates must be rejected everywhere
    bad_swap = copy.deepcopy(e50_base_report)
    assert bad_swap["metrics"]["suite2_zero_host_swap_verified"] is True
    bad_swap["metrics"]["suite2_zero_host_swap_verified"] = False
    _assert_seal_rejected_everywhere(_reseal_report(bad_swap), manifest_base, tmp_path)

    for mkey, bad_val in (
        ("ptxas_all_zero_spill", False),
        ("ptxas_total_spill_bytes", 16),
        ("runtime_all_zero_local_mem", False),
        ("runtime_total_local_bytes", 8),
        ("sass_kv_insn_delta", -100),
        ("sass_kv_rcp_cn", 1),
        ("e42_byte_iso_ok", False),
        ("lop3_1bit_unpack_probe_max_err", 1e-4),
        ("suite1_exactness_pass_cells", 11),
        ("suite1_neg_controls_degraded", False),
        ("suite1_pack_kv_wins", 28),
        ("suite1_pack_k_only_wins", 29),
        ("suite1_decode_zero_overhead_cells", 5),
        ("suite2_fits_live_16gb_t4", False),
        ("suite2_peak_nvml_used_mib", 15360.0),
        ("suite2_vram_leak_mib", 64.0),
        ("suite3_total_real_layers", 60),
        ("suite3_global_min_cuda_vs_py_parity_cos", 0.99),
        ("suite3_qwen25_1p5b_3a_s4r64_cn90_kl", 9.0),
        ("suite3_qwen25_3b_4k_cn_g90_verdict", "CI_CROSSES_ZERO"),
        ("suite3_qwen25_1p5b_4k_cn_g90_wins", 7),
        ("suite3_qwen25_3b_4k_cn_g90_ppl", 99.0),
    ):
        bad = copy.deepcopy(e50_base_report)
        bad["metrics"][mkey] = bad_val
        _assert_seal_rejected_everywhere(_reseal_report(bad), manifest_base, tmp_path)

    bad_hw = copy.deepcopy(e50_base_report)
    bad_hw["hardware_start"]["gpu_name"] = "Other GPU"
    _assert_seal_rejected_everywhere(_reseal_report(bad_hw), manifest_base, tmp_path)

    # Unhashable list/dict values must yield REPORT_SEAL_MISMATCH, never TypeError
    unhashables: tuple[Any, ...] = ([], {})
    for unhashable in unhashables:
        bad_src = copy.deepcopy(e50_base_report)
        bad_src["script_sha256_source"] = unhashable
        _assert_seal_rejected_everywhere(
            _reseal_report(bad_src), manifest_base, tmp_path
        )
        for vkey in (
            "suite3_qwen25_1p5b_4k_cn_g100_verdict",
            "suite3_qwen25_1p5b_4k_cn_g90_verdict",
            "suite3_qwen25_3b_4k_cn_g100_verdict",
            "suite3_qwen25_3b_4k_cn_g90_verdict",
        ):
            bad_v = copy.deepcopy(e50_base_report)
            bad_v["metrics"][vkey] = unhashable
            _assert_seal_rejected_everywhere(
                _reseal_report(bad_v), manifest_base, tmp_path
            )

    # Huge per_window_nll must raise BAD_FLOAT, never OverflowError
    d_exp = copy.deepcopy(e50_base)
    m_obj = d_exp["suite3_real_llm_compiled_kernel_rescue"]["models"]["qwen25_1p5b"][
        "suite3b_compiled_kernel_ppl_4k"
    ]["methods"]["e50_k1v1_cn_g90"]
    m_obj["per_window_nll"] = [1e6] * 8
    with pytest.raises(val.ValidationError) as exc_info:
        val.validate_e50_receipt(_reseal(d_exp))
    assert exc_info.value.code == "BAD_FLOAT"


def test_timing_ordering_n_eq_2() -> None:
    # Distinct [1.0, 2.0]: p95 = s[int(0.95*1)] = s[0] = 1.0, med = 1.5, mean = 1.5
    good = {
        "n": 2,
        "min_ms": 1.0,
        "median_ms": 1.5,
        "p95_ms": 1.0,
        "max_ms": 2.0,
        "mean_ms": 1.5,
    }
    assert val._check_timing_ordering(good, "t2") == (2, 1.5, 1.5, 1.0, 1.0, 2.0)

    bad_mean = dict(good, mean_ms=1.9)
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val._check_timing_ordering(bad_mean, "t2_bad_mean")

    bad_p95 = dict(good, p95_ms=2.0)
    with pytest.raises(val.ValidationError, match="CONTRADICTORY_TIMING"):
        val._check_timing_ordering(bad_p95, "t2_bad_p95")


def test_cli_preserves_preexisting_output_on_error(tmp_path: Path) -> None:
    # 1. Pre-existing arbitrary --out survives --markdown-out symlink BAD_OUTPUT byte-identically
    out_json = tmp_path / "existing.json"
    orig_bytes = b'{"keep": true}\n'
    out_json.write_bytes(orig_bytes)
    out_md_symlink = tmp_path / "bad_md.md"
    out_md_symlink.symlink_to(tmp_path / "target.md")
    proc = _run_cli(
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--json",
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md_symlink),
        ]
    )
    assert proc.returncode == val.EXIT_ERROR
    assert "BAD_OUTPUT" in proc.stderr
    assert out_json.read_bytes() == orig_bytes

    # 2. Pre-existing valid HOLD report at --out stays 100% byte-identical on WRITE_FAILED
    hold_out = tmp_path / "previous_hold.json"
    hold_doc = json.loads(val.default_receipt_path().read_bytes())
    hold_doc["suite2_live_32l_1m_residency"]["zero_host_swap_verified"] = False
    hold_doc = _reseal(hold_doc)
    hold_report = val.validate_e50_receipt(hold_doc)
    assert hold_report["verdict"] == "HOLD"
    val.write_report(hold_out, hold_report)
    saved_hold = hold_out.read_bytes()
    proc_missing = _run_cli(
        [
            "--archived",
            "--json",
            "--out",
            str(hold_out),
            "--markdown-out",
            str(tmp_path / "missing_dir" / "report.md"),
        ]
    )
    assert proc_missing.returncode == val.EXIT_ERROR
    assert "WRITE_FAILED" in proc_missing.stderr
    assert hold_out.read_bytes() == saved_hold


def test_cli_commit_rollback_restores_preexisting_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_json = tmp_path / "existing_out.json"
    out_md = tmp_path / "existing_md.md"
    orig_json = b'{"prev": "hold"}\n'
    orig_md = b"# previous markdown\n"
    out_json.write_bytes(orig_json)
    out_md.write_bytes(orig_md)

    real_replace = os.replace
    calls = 0

    def fail_second_replace(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.EIO, "simulated second replace failure")
        real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    monkeypatch.setattr(os, "replace", fail_second_replace)
    s1 = val._stage_atomic_bytes(out_json, b'{"new": true}\n')
    s2 = val._stage_atomic_bytes(out_md, b"# new markdown\n")
    with pytest.raises(val.ValidationError) as exc_info:
        try:
            val._commit_staged_writes([s1, s2])
        finally:
            val._cleanup_staged_writes([s1, s2])
    assert exc_info.value.code == "WRITE_FAILED"
    assert out_json.read_bytes() == orig_json
    assert out_md.read_bytes() == orig_md


def test_cli_rejects_hardlinked_out_and_markdown_out(tmp_path: Path) -> None:
    out_json = tmp_path / "shared.json"
    out_md = tmp_path / "shared.md"
    orig = b'{"keep": "hardlink"}\n'
    out_json.write_bytes(orig)
    os.link(out_json, out_md)
    proc = _run_cli(
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--json",
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
        ]
    )
    assert proc.returncode == val.EXIT_ERROR
    assert "OUTPUT_CLOBBERS_INPUT" in proc.stderr
    assert out_json.read_bytes() == orig
    assert out_md.read_bytes() == orig


def test_verify_report_seal_hardware_end_and_decode_ratio_gates(
    e50_base_report: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    # 1. Resealed PASS with hardware_end.enforced_power_cap_w = 60.0 rejected 4/4
    bad_cap = copy.deepcopy(e50_base_report)
    bad_cap["hardware_end"]["enforced_power_cap_w"] = 60.0
    _assert_seal_rejected_everywhere(_reseal_report(bad_cap), manifest_base, tmp_path)

    # 2. Resealed PASS with hardware_end missing key rejected 4/4
    bad_keys = copy.deepcopy(e50_base_report)
    del bad_keys["hardware_end"]["enforced_power_cap_w"]
    _assert_seal_rejected_everywhere(_reseal_report(bad_keys), manifest_base, tmp_path)

    # 3. Resealed PASS with hardware_end wrong GPU / VRAM rejected 4/4
    bad_gpu = copy.deepcopy(e50_base_report)
    bad_gpu["hardware_end"]["gpu_name"] = "NVIDIA GeForce RTX 2080 Ti"
    _assert_seal_rejected_everywhere(_reseal_report(bad_gpu), manifest_base, tmp_path)

    # 4. Resealed PASS with suite1_decode_min_speedup_ratio = 0.95 rejected 4/4
    bad_min = copy.deepcopy(e50_base_report)
    bad_min["metrics"]["suite1_decode_min_speedup_ratio"] = 0.95
    _assert_seal_rejected_everywhere(_reseal_report(bad_min), manifest_base, tmp_path)

    # 5. Resealed PASS with boundary 0.97 / 1.03 rejected 4/4 (matches abs(r-1)<0.03)
    bad_bnd_lo = copy.deepcopy(e50_base_report)
    bad_bnd_lo["metrics"]["suite1_decode_min_speedup_ratio"] = 0.97
    _assert_seal_rejected_everywhere(
        _reseal_report(bad_bnd_lo), manifest_base, tmp_path
    )
    bad_bnd_hi = copy.deepcopy(e50_base_report)
    bad_bnd_hi["metrics"]["suite1_decode_max_speedup_ratio"] = 1.03
    _assert_seal_rejected_everywhere(
        _reseal_report(bad_bnd_hi), manifest_base, tmp_path
    )

    # 6. HOLD report with hardware_end.enforced_power_cap_w = 60.0 and decode 0.95 passes seal check
    hold_ok = copy.deepcopy(e50_base_report)
    hold_ok["holds"] = [
        "E50_HW_POWER_CAP_NOT_70W",
        "E50_SUITE1_DECODE_ZERO_OVERHEAD_FAILED",
    ]
    hold_ok["verdict"] = "HOLD"
    hold_ok["hardware_end"]["enforced_power_cap_w"] = 60.0
    hold_ok["metrics"]["suite1_decode_min_speedup_ratio"] = 0.95
    hold_ok["caveats"] = val._build_caveats("HOLD", hold_ok, hold_ok["holds"])
    hold_ok = _reseal_report(hold_ok)
    assert "HOLD" in val.render_summary(hold_ok)
    assert "HOLD" in val.render_markdown(hold_ok)
