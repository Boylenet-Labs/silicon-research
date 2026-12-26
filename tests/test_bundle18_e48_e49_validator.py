"""Hermetic tests for Bundle 18 (SILICON E48 + E49 + E49b 1-Bit Pareto) validator & CLI.

Covers:
  * Positive controls against archived Bundle 18
    (``18_colab_t4_sigma_perp_1bit_pareto_e48_e49/``) with verbatim file SHA-256 pins,
    canonical compact-ASCII ``receipt_sha256`` self-seals, recorded ``script_sha256``
    pins, ``BUNDLE_MANIFEST.json`` cross-checks (all 3 receipts, ``README.md``,
    validator, test suite, and every headline metric), and root ``SHA256SUMS.txt``
    verification across all 7 Bundle 18 files (``verdict == PASS``, ``holds == []``,
    ``0.0 W`` watt credit, ``live_gpu_activation == False``).
  * Standalone single-receipt (``--receipt``), standalone ``--bundle-dir`` (outside
    repo root), and 3-receipt (``--e48-receipt/--e49-receipt/--e49b-receipt``) modes
    under both ``python3 -B`` and ``python3 -B -O``.
  * Pure-ASCII source, recursive module-global & frozen-dataclass immutability, zero
    bare ``assert`` statements across ``src/``, and AST completeness audit of EVERY
    ``holds.append(...)`` site against ``ALL_HOLD_CODES`` with exhaustive zero-orphan
    hold-to-caveat cascade verification.
  * Strict JSON admission & OPSEC checks (``NaN``/``Infinity``/``1e400``, duplicate
    keys, int64 overflow, depth > 64, unpaired UTF-16 surrogates, bool-as-numeric,
    impossible calendar UTC timestamps, Rademacher mask underscores, RFC1918 &
    Tailscale CGNAT IPs on both keys and values, non-zero/bool/string ``*credit*``).
  * Domain-specific adversarial mutation tests across E48, E49 Main, E49b Supplement,
    and cross-receipt consistency (including fail-closed ``NULL_ATTN_KL`` on E49,
    ``gamma_predictions`` recomputation, monotonic ``sigma_perp`` / ``gamma*`` law,
    ``0/252`` ``s_cn`` vs ``s_eb50`` equivalence, McNemar & Wilson CI recomputation,
    and cross-bundle environment / shared-model consistency).
  * Unconditional self-clobber protection (``Path(__file__).resolve()``, receipts,
    manifest, README, ``SHA256SUMS.txt``) across CLI (including standalone
    ``--receipt --out``) and direct ``write_report``, plus atomic ``--out`` retraction
    under ``/dev/full`` and unbuffered ``O_NONBLOCK`` pipe backpressure.
  * Documentation precision, forbidden hype-term checks, and Markdown table column
    integrity across Bundle 18 ``README.md``, root ``README.md``, and
    ``STRETCH_F_RESEARCH_INVENTORY.md``.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import errno
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silicon_research import e48_e49_1bit_pareto_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / "e48_e49_1bit_pareto_validator.py"
TEST_SUITE_PATH = Path(__file__).resolve()
BUNDLE_DIR = REPO_ROOT / val.BUNDLED_DIR_REL


@pytest.fixture(scope="module")
def e48_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e48_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E48_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def e49_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e49_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E49_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def e49b_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e49b_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E49B_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def bundle_base_report(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> dict[str, Any]:
    return val.validate_bundle18(e48_base, e49_base, e49b_base)


@pytest.fixture(scope="module")
def manifest_base() -> dict[str, Any]:
    doc, _, _, _ = val.load_receipt(val.default_manifest_path(REPO_ROOT))
    return doc


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = val.canonical_sha256(out, "receipt_sha256")
    return out


def _write_json(path: Path, doc: dict[str, Any]) -> Path:
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _copy_bundle(tmp_path: Path, name: str = "bundle18") -> Path:
    dst = tmp_path / name
    shutil.copytree(BUNDLE_DIR, dst)
    return dst


def _copy_fake_archived_repo(tmp_path: Path, name: str = "repo") -> Path:
    """Copy all 7 archived Bundle 18 files and root SHA256SUMS.txt into a temp repo."""
    fake_repo = tmp_path / name
    shutil.copytree(BUNDLE_DIR, fake_repo / val.BUNDLED_DIR_REL)
    for rel in (val.COMPANION_ANALYZER_REL, val.COMPANION_TEST_SUITE_REL):
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    shutil.copy2(REPO_ROOT / "SHA256SUMS.txt", fake_repo / "SHA256SUMS.txt")
    return fake_repo


def _run_cli_proc(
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
    cmd.extend(["-m", "silicon_research.e48_e49_1bit_pareto_validator", *args])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        cmd,
        cwd=str(cwd if cwd is not None else REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


# ---------------------------------------------------------------- positive & AST
def test_archived_bundle18_passes_all_pins() -> None:
    report = val.validate_archived_bundle18(REPO_ROOT)
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
    assert report["manifest_verified"] is True
    assert report["root_sha256sums_verified"] is True
    assert report["live_gpu_activation"] is False
    assert report["fleet_watt_credit_w"] == 0.0
    assert report["speculative_watt_credit_w"] == 0.0
    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")

    assert report["e48"]["receipt_file_sha256"] == val.EXPECTED_E48_RECEIPT_FILE_SHA256
    assert report["e48"]["receipt_sha256"] == val.EXPECTED_E48_RECEIPT_SHA256
    assert report["e48"]["script_sha256"] == val.EXPECTED_E48_SCRIPT_SHA256
    assert report["e49"]["receipt_file_sha256"] == val.EXPECTED_E49_RECEIPT_FILE_SHA256
    assert report["e49"]["receipt_sha256"] == val.EXPECTED_E49_RECEIPT_SHA256
    assert report["e49"]["script_sha256"] == val.EXPECTED_E49_SCRIPT_SHA256
    assert (
        report["e49b"]["receipt_file_sha256"] == val.EXPECTED_E49B_RECEIPT_FILE_SHA256
    )
    assert report["e49b"]["receipt_sha256"] == val.EXPECTED_E49B_RECEIPT_SHA256
    assert report["e49b"]["script_sha256"] == val.EXPECTED_E49B_SCRIPT_SHA256

    m48 = report["e48_metrics"]
    assert m48["h1_verdict"] == "PARTIAL_PPL_RESCUED_ONLY_NIAH_UNRESCUED"
    assert m48["h3_verdict"] == "DIRECTIONAL_CI_CROSSES_ZERO"
    assert m48["suite0_attn_kl_div_all_null"] is True
    assert m48["m1_uip_raw_ppl"] == pytest.approx(115.754, abs=1e-3)
    assert m48["m1_uip_det_ppl"] == pytest.approx(120.145, abs=1e-3)
    assert m48["m1_alpha50_ppl"] == pytest.approx(17.5567, abs=1e-4)
    assert m48["m1_l2_ppl"] == pytest.approx(19.5832, abs=1e-4)
    assert m48["m2_alpha75_ppl"] == pytest.approx(10.5603, abs=1e-4)
    assert m48["m2_uip_raw_niah"] == 8
    assert m48["m2_alpha75_niah"] == 21
    assert m48["m2_alpha75_vs_raw_mcnemar_p"] == pytest.approx(0.00442505, abs=1e-6)
    assert m48["m3_s2_total"] == 20
    assert m48["m3_eb50_niah"] == 19

    m49 = report["e49_metrics"]
    assert m49["h1_verdict"] == "PARTIAL_OTHER_GAMMA"
    assert m49["h1_g95_pareto_all"] is True
    assert m49["h2_verdict"] == "PARTIAL_OR_FAIL"
    assert m49["s0_kl_lower_models_count"] == 3
    assert m49["h3_verdict"] == "PARTIAL"
    assert m49["h4_main_verdict"] == "PASS"
    assert m49["h4_supp_verdict"] == "PARTIAL_OR_FAIL"
    assert m49["h5_verdict"] == "PASS"
    assert m49["attn_kl_null_count"] == 0
    assert m49["cn_eb50_discordant_total"] == 0
    assert m49["cn_eb50_trials_total"] == 252
    assert m49["cn_eb50_max_abs_dnll"] == pytest.approx(0.001324, abs=1e-5)
    assert m49["m1_sigma_perp"] == pytest.approx(2.19533, abs=1e-5)
    assert m49["m2_sigma_perp"] == pytest.approx(1.94836, abs=1e-5)
    assert m49["m3_sigma_perp"] == pytest.approx(1.47776, abs=1e-5)
    assert m49["m2_uip_raw_niah"] == 14
    assert m49["m2_eb50_g95_niah"] == 24
    assert m49["m2_s2_total"] == 52
    assert m49["m3_supp_s2_total"] == 60
    assert m49["m3_supp_uip_raw_niah"] == 50
    assert m49["m3_supp_eb50_g95_niah"] == 48
    assert m49["m3_supp_cn_g95_niah"] == 48
    assert m49["m3_supp_eb50_g95_vs_raw_p"] == pytest.approx(0.6875, abs=1e-6)

    assert "PASS certifies" in report["caveats"][0]
    assert "115.754->120.145" in report["caveats"][0]
    assert "0/252" in report["caveats"][0]
    assert all(c.isascii() for c in report["caveats"])
    assert val.render_summary(report).isascii()
    assert val.render_markdown(report).isascii()


def test_standalone_single_receipt_validators_and_bundle_dir(
    tmp_path: Path,
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
) -> None:
    for doc, exp_id in (
        (e48_base, val.E48_EXPERIMENT_ID),
        (e49_base, val.E49_EXPERIMENT_ID),
        (e49b_base, val.E49B_EXPERIMENT_ID),
    ):
        rep = val.validate_single_receipt(doc)
        assert rep["verdict"] == "PASS"
        assert rep["holds"] == []
        assert rep["experiment"] == exp_id
        assert rep["schema_version"] == val.SINGLE_REPORT_SCHEMA
        assert val.render_summary(rep).isascii()
        assert val.render_markdown(rep).isascii()

    with pytest.raises(val.ValidationError, match="BAD_EXPERIMENT"):
        val.validate_single_receipt({"experiment": "UNKNOWN-EXP"})

    # Standalone bundle dir works outside repo root (both with and without manifest)
    bdir = _copy_bundle(tmp_path, "standalone_b18")
    rep_with_m = val.validate_bundle_dir(bdir)
    assert rep_with_m["verdict"] == "PASS"
    assert rep_with_m["manifest_verified"] is True
    assert rep_with_m["root_sha256sums_verified"] is False

    (bdir / val.BUNDLED_MANIFEST_NAME).unlink()
    rep_no_m = val.validate_bundle_dir(bdir)
    assert rep_no_m["verdict"] == "PASS"
    assert rep_no_m["manifest_verified"] is False


def test_validator_source_is_pure_ascii_and_module_containers_immutable() -> None:
    MODULE_PATH.read_bytes().decode("ascii")

    def _assert_no_mutable(obj: Any, path: str) -> None:
        assert not isinstance(obj, (dict, list, set, bytearray)), (
            f"Writable container at {path}: {type(obj).__name__}"
        )
        if isinstance(obj, types.MappingProxyType):
            for k, v in obj.items():
                _assert_no_mutable(v, f"{path}[{k!r}]")
        elif isinstance(obj, (tuple, frozenset)):
            for idx, v in enumerate(obj):
                _assert_no_mutable(v, f"{path}[{idx}]")

    for name, obj in sorted(vars(val).items()):
        if name.startswith("__") and name != "__all__":
            continue
        if isinstance(obj, type) and dataclasses.is_dataclass(obj):
            params = getattr(obj, "__dataclass_params__", None)
            assert params is not None and params.frozen is True, name
            continue
        if callable(obj) or isinstance(obj, type):
            continue
        _assert_no_mutable(obj, name)

    for cname in (
        "_E48_METHOD_META",
        "_E48_MODEL_SPECS",
        "_E49_I1_SPEC_MAP",
        "_E49_METHOD_META",
        "_E49_MAIN_MODEL_SPECS",
        "_E49B_SUPP_MODEL_SPECS",
    ):
        container = getattr(val, cname)
        assert isinstance(container, types.MappingProxyType), cname
        with pytest.raises(TypeError):
            container["__tamper__"] = 1  # type: ignore[index]

    sample_spec = val._E48_MODEL_SPECS["llama32_1b_d64"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample_spec.head_dim = 128  # type: ignore[misc]


def test_zero_bare_asserts_across_src() -> None:
    for py_path in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert asserts == [], f"bare assert(s) in {py_path}: {asserts}"


def test_every_holds_append_site_is_registered_in_all_hold_codes() -> None:
    """AST audit guaranteeing ZERO unregistered or orphaned hold codes."""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    found_codes: set[str] = set()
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
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                found_codes.add(arg.value)
            elif isinstance(arg, ast.JoinedStr):
                src_seg = ast.unparse(arg)
                if "spec.tag" in src_seg and "ctx_key" in src_seg:
                    for pfx, tags in (
                        ("E48", ("M1", "M2", "M3")),
                        ("E49", ("M1", "M2", "M3")),
                        ("E49B", ("M3",)),
                    ):
                        for t in tags:
                            for ck in ("4096", "8192"):
                                found_codes.add(
                                    src_seg.removeprefix("f'")
                                    .removesuffix("'")
                                    .replace("{prefix}", pfx)
                                    .replace("{spec.tag}", t)
                                    .replace("{ctx_key}", ck)
                                )
                elif "spec.tag" in src_seg and "prefix" in src_seg:
                    for pfx, tags in (
                        ("E48", ("M1", "M2", "M3")),
                        ("E49", ("M1", "M2", "M3")),
                        ("E49B", ("M3",)),
                    ):
                        for t in tags:
                            cand = (
                                src_seg.removeprefix("f'")
                                .removesuffix("'")
                                .replace("{prefix}", pfx)
                                .replace("{spec.tag}", t)
                            )
                            if pfx == "E48" and (
                                "_S0_ATTN_KL_" in cand
                                or "_S0_EB50_CN_" in cand
                                or "_S0_ALPHA75_KL_" in cand
                            ):
                                continue
                            found_codes.add(cand)
                elif "spec.tag" in src_seg:
                    for t in ("M1", "M2", "M3"):
                        found_codes.add(
                            src_seg.removeprefix("f'")
                            .removesuffix("'")
                            .replace("{spec.tag}", t)
                        )
                elif "dkey" in src_seg and "fmt.upper()" in src_seg:
                    for dkey in ("D64", "D128"):
                        for fmt in ("U1", "U2"):
                            found_codes.add(f"E48_BEV_{dkey}_PACK_ERROR_{fmt}")
                elif "dkey" in src_seg:
                    for dkey in ("D64", "D128"):
                        found_codes.add(
                            src_seg.removeprefix("f'")
                            .removesuffix("'")
                            .replace("{dkey}", dkey)
                        )
                elif "prefix" in src_seg:
                    if "_NOT_TESLA_T4" in src_seg or "_POWER_LIMIT_NOT_70W" in src_seg:
                        suffix = src_seg.removeprefix("f'{prefix}").removesuffix("'")
                        for pfx in ("E48", "E49", "E49B"):
                            for end in ("HW_START", "HW_END"):
                                found_codes.add(f"{pfx}_{end}{suffix}")
                    elif "_BEV_" in src_seg:
                        suffix = src_seg.removeprefix("f'{prefix}").removesuffix("'")
                        for pfx in ("E49", "E49B"):
                            found_codes.add(f"{pfx}{suffix}")
                    else:
                        suffix = src_seg.removeprefix("f'{prefix}").removesuffix("'")
                        for pfx in ("E48", "E49", "E49B"):
                            found_codes.add(f"{pfx}{suffix}")
                else:
                    pytest.fail(f"Unexpected dynamic holds.append arg: {src_seg}")
            elif isinstance(arg, ast.Name) and arg.id == "moment_hold_code":
                for pfx, tags in (
                    ("E48", ("M1", "M2", "M3")),
                    ("E49", ("M1", "M2", "M3")),
                    ("E49B", ("M3",)),
                ):
                    for t in tags:
                        found_codes.add(f"{pfx}_{t}_S0_QUANTILE_MOMENT_INFEASIBLE")
            elif isinstance(arg, ast.Name) and arg.id == "hold_code":
                for pfx, tags in (
                    ("E48", ("M1", "M2", "M3")),
                    ("E49", ("M1", "M2", "M3")),
                    ("E49B", ("M3",)),
                ):
                    for t in tags:
                        found_codes.add(f"{pfx}_{t}_S2_MCNEMAR_PRECISION_MISMATCH")
            else:
                pytest.fail(f"Unexpected holds.append AST node: {ast.dump(arg)}")
    assert found_codes == set(val.ALL_HOLD_CODES)


@pytest.mark.parametrize("hold_code", sorted(val.ALL_HOLD_CODES))
def test_every_hold_code_conditions_caveats_with_zero_orphans(
    bundle_base_report: dict[str, Any], hold_code: str
) -> None:
    caveats = val._build_bundle_caveats("HOLD", bundle_base_report, [hold_code])
    assert all(c.isascii() for c in caveats)
    assert "PASS certifies" not in caveats[0]
    assert caveats[0].startswith("HOLD: validation failed")
    assert hold_code in caveats[0]
    domain_caveats = caveats[1:6]
    assert any(hold_code in c and "NOT certified" in c for c in domain_caveats), (
        f"Orphaned hold code {hold_code!r} not reflected in domain caveats!"
    )


def test_cross_domain_and_bev_cascade_holds(
    bundle_base_report: dict[str, Any],
) -> None:
    for hold_code in sorted(val._CROSS_DOMAIN_HOLD_CODES):
        caveats = val._build_bundle_caveats("HOLD", bundle_base_report, [hold_code])
        for dom_cav in caveats[1:6]:
            assert "NOT certified" in dom_cav
            assert hold_code in dom_cav

    for hold_code in ("E48_BEV_D64_PACK_ERROR_U1", "E49_BEV_PACK_ERROR_U1"):
        caveats = val._build_bundle_caveats("HOLD", bundle_base_report, [hold_code])
        for dom_cav in caveats[1:6]:
            assert "NOT certified" in dom_cav
            assert hold_code in dom_cav


@pytest.mark.parametrize(
    ("cap_w", "gpu_name"),
    [
        (65.0, "Tesla T4"),
        (250.0, "Tesla T4"),
        (70.0, "Tesla T4\u00ae"),
    ],
)
def test_non_70w_and_non_t4_dynamic_telemetry_caveats(
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
    cap_w: float,
    gpu_name: str,
) -> None:
    d48 = copy.deepcopy(e48_base)
    d48["hardware_start"]["enforced_power_cap_w"] = cap_w
    d48["hardware_start"]["gpu_name"] = gpu_name
    d48["hardware_end"]["gpu_name"] = gpu_name
    rep = val.validate_bundle18(_reseal(d48), e49_base, e49b_base)
    assert rep["verdict"] == "HOLD"
    assert "PASS certifies" not in rep["caveats"][0]
    assert any("Telemetry anomaly (E48_HW_START)" in c for c in rep["caveats"])
    assert f"{cap_w:.1f} W" in rep["caveats"][0]
    assert all(c.isascii() for c in rep["caveats"])
    assert val.render_summary(rep).isascii()
    assert val.render_markdown(rep).isascii()


# ---------------------------------------------------------------- math helpers
def test_rademacher_masks_and_math_helpers() -> None:
    d64 = hashlib.sha256(b"SILICON-E46-RADEMACHER-64").digest()
    assert val.EXPECTED_RAD_MASK_64_HEX == tuple(
        f"0x{int.from_bytes(d64[i : i + 4], 'little'):08X}" for i in range(0, 8, 4)
    )
    d128 = hashlib.sha256(b"SILICON-E39-RADEMACHER-128").digest()
    assert val.EXPECTED_RAD_MASK_128_HEX == tuple(
        f"0x{int.from_bytes(d128[i : i + 4], 'little'):08X}" for i in range(0, 16, 4)
    )

    assert val.effective_bytes_per_kv(20, 4, 64, 1920, 64) == pytest.approx(
        28.36, abs=0.01
    )
    assert val.effective_bytes_per_kv(36, 4, 64, 1920, 128) == pytest.approx(
        52.86, abs=0.01
    )
    assert val.effective_bytes_per_kv(0, 0, 0, 1920, 128) == 0.0
    assert val.effective_bytes_per_kv(512, 0, 0, 1920, 128) == 512.0
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.effective_bytes_per_kv(True, 4, 64, 1920, 128)
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.effective_bytes_per_kv(36, 4, 64, 0, 128)

    lo, hi = val.wilson_ci95(48, 60)
    assert lo == pytest.approx(0.682182, abs=1e-5)
    assert hi == pytest.approx(0.881715, abs=1e-5)
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.wilson_ci95(True, 60)
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.wilson_ci95(61, 60)

    assert val.mcnemar_exact_two_sided(16, 3) == pytest.approx(0.00442505, abs=1e-7)
    assert val.mcnemar_exact_two_sided(11, 1) == pytest.approx(0.00634766, abs=1e-7)
    assert val.mcnemar_exact_two_sided(8, 1) == pytest.approx(0.0390625, abs=1e-7)
    assert val.mcnemar_exact_two_sided(2, 4) == pytest.approx(0.6875, abs=1e-7)
    assert val.mcnemar_exact_two_sided(0, 0) == 1.0
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.mcnemar_exact_two_sided(True, 0)
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.mcnemar_exact_two_sided(-1, 2)


# ---------------------------------------------------------------- seals, pins & JSON
def test_self_seal_and_pin_checks_fail_closed(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    t48 = copy.deepcopy(e48_base)
    t48["total_wall_s"] = 767.0
    with pytest.raises(val.ValidationError, match="RECEIPT_SEAL_MISMATCH"):
        val.validate_bundle18(t48, e49_base, e49b_base)

    t49 = copy.deepcopy(e49_base)
    t49["total_wall_s"] = 791.0
    with pytest.raises(val.ValidationError, match="RECEIPT_SEAL_MISMATCH"):
        val.validate_bundle18(e48_base, t49, e49b_base)

    t49b = copy.deepcopy(e49b_base)
    t49b["total_wall_s"] = 444.0
    with pytest.raises(val.ValidationError, match="RECEIPT_SEAL_MISMATCH"):
        val.validate_bundle18(e48_base, e49_base, t49b)

    for pin_kw in (
        "expected_e48_receipt_file_sha256",
        "expected_e48_receipt_sha256",
        "expected_e48_script_sha256",
        "expected_e49_receipt_file_sha256",
        "expected_e49_receipt_sha256",
        "expected_e49_script_sha256",
        "expected_e49b_receipt_file_sha256",
        "expected_e49b_receipt_sha256",
        "expected_e49b_script_sha256",
    ):
        kwargs: dict[str, Any] = {
            "e48_receipt_file_sha256": val.EXPECTED_E48_RECEIPT_FILE_SHA256,
            "e49_receipt_file_sha256": val.EXPECTED_E49_RECEIPT_FILE_SHA256,
            "e49b_receipt_file_sha256": val.EXPECTED_E49B_RECEIPT_FILE_SHA256,
            pin_kw: "0" * 64,
        }
        with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
            val.validate_bundle18(e48_base, e49_base, e49b_base, **kwargs)

    with pytest.raises(val.ValidationError, match="BAD_PIN"):
        val.validate_e48_receipt(e48_base, expected_receipt_sha256="\u00e9" + "a" * 63)
    with pytest.raises(val.ValidationError, match="BAD_DIGEST"):
        val.validate_e48_receipt(e48_base, receipt_file_sha256="\u00e9" + "a" * 63)
    with pytest.raises(val.ValidationError, match="MISSING_FILE_SHA256"):
        val.validate_e48_receipt(
            e48_base, expected_receipt_file_sha256=val.EXPECTED_E48_RECEIPT_FILE_SHA256
        )


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"{bad", "BAD_JSON"),
        (b"[1,2,3]", "NOT_OBJECT"),
        (b"\xff\xfe", "BAD_UTF8"),
        (b'{"a":1,"a":2}', "DUPLICATE_KEY"),
        (b'{"x":{"a":1,"a":2}}', "DUPLICATE_KEY"),
        (b'{"a":NaN}', "NON_FINITE"),
        (b'{"a":Infinity}', "NON_FINITE"),
        (b'{"a":-Infinity}', "NON_FINITE"),
        (b'{"a":1e400}', "NON_FINITE"),
        (b'{"a":99999999999999999999}', "INT_OUT_OF_RANGE"),
        (b'{"a":' + b"[" * 70 + b"0" + b"]" * 70 + b"}", "TOO_DEEP"),
    ],
)
def test_strict_json_admission_rejects_malformed_inputs(raw: bytes, code: str) -> None:
    with pytest.raises(val.ValidationError) as exc:
        val.parse_receipt(raw)
    assert exc.value.code == code


def test_surrogate_bool_calendar_utc_mask_and_opsec_rejections(
    e48_base: dict[str, Any],
) -> None:
    # Unpaired surrogate
    d_sur = copy.deepcopy(e48_base)
    d_sur["script_sha256_source"] = "bad_\ud800_surrogate"
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.validate_e48_receipt(d_sur)

    # Bool as numeric
    d_bool = copy.deepcopy(e48_base)
    d_bool["total_wall_s"] = True
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.validate_e48_receipt(_reseal(d_bool))

    # Impossible calendar UTC
    for bad_ts in ("2026-02-29T00:00:00Z", "2026-99-99T99:99:99Z"):
        d_ts = copy.deepcopy(e48_base)
        d_ts["timestamp_utc"] = bad_ts
        with pytest.raises(val.ValidationError, match="BAD_TIMESTAMP"):
            val.validate_e48_receipt(_reseal(d_ts))

    # Underscore in Rademacher mask
    d_rad = copy.deepcopy(e48_base)
    d_rad["constants"]["rad_mask_128_hex"] = [
        "0x0FDB_90A4",
        "0xC10CE303",
        "0x9F83877A",
        "0xADE3DF97",
    ]
    with pytest.raises(val.ValidationError, match="RADEMACHER_MASK_MISMATCH"):
        val.validate_e48_receipt(_reseal(d_rad))

    # RFC1918 & Tailscale CGNAT IPs in BOTH values and keys
    for octets in (
        ("10", "0", "1", "5"),
        ("192", "168", "1", "42"),
        ("172", "16", "0", "9"),
        ("100", "64", "12", "34"),
    ):
        ip = ".".join(octets)
        d_ip = copy.deepcopy(e48_base)
        d_ip["script_sha256_source"] = f"host={ip}"
        with pytest.raises(val.ValidationError, match="PRIVATE_IP_DETECTED"):
            val.validate_e48_receipt(_reseal(d_ip))
        d_k = copy.deepcopy(e48_base)
        d_k[f"k_{ip}"] = 1
        with pytest.raises(val.ValidationError, match="PRIVATE_IP_DETECTED"):
            val.validate_e48_receipt(d_k)

    # Non-zero / bool / string credit fields
    for bad_cred, exp_code in (
        (1.0, "WATT_CREDIT_NONZERO"),
        (True, "UNEXPECTED_CREDIT"),
        ("0.0", "UNEXPECTED_CREDIT"),
    ):
        d_c = copy.deepcopy(e48_base)
        d_c["fleet_watt_credit_w"] = bad_cred
        with pytest.raises(val.ValidationError, match=exp_code):
            val.validate_e48_receipt(d_c)


# ---------------------------------------------------------------- adversarial domain mutations
def test_e48_domain_mutations_and_dynamic_kl_caveat(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. Mixed null/non-null attn_kl_div in E48 -> BAD_TYPE
    d_mix = copy.deepcopy(e48_base)
    d_mix["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
        "softmax_tail_audit_1bit"
    ]["i1_uip_raw"]["attn_kl_div"]["mean"] = 0.5
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.validate_e48_receipt(_reseal(d_mix))

    # 2. If all E48 Suite 0 attn_kl_div blocks become finite, dynamic scope caveat updates
    d_fin = copy.deepcopy(e48_base)
    for mk in val.E48_MODEL_KEYS:
        sa = d_fin["models"][mk]["suite_0_tail_and_softmax_audit"][
            "softmax_tail_audit_1bit"
        ]
        for fmt_obj in sa.values():
            kl = fmt_obj["attn_kl_div"]
            for k in val._QUANTILE_ORDER_KEYS:
                kl[k] = 0.25
            kl["mean"] = 0.25
            kl["std"] = 0.0
    rep_fin = val.validate_bundle18(_reseal(d_fin), e49_base, e49b_base)
    assert rep_fin["verdict"] == "PASS"
    assert rep_fin["e48_metrics"]["suite0_attn_kl_div_all_null"] is False
    assert "finite across all 3 models" in rep_fin["caveats"][6]

    # 3. Suite 1 BAD_ARM, BAD_PVALUE, BAD_CI, and window_wins mismatch
    d_arm = copy.deepcopy(e48_base)
    d_arm["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
        "uip_eb50_vs_uip_raw"
    ]["arm_a"] = "k1v1_uip_det"
    with pytest.raises(val.ValidationError, match="BAD_ARM"):
        val.validate_e48_receipt(_reseal(d_arm))

    d_pv = copy.deepcopy(e48_base)
    d_pv["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
        "uip_eb50_vs_uip_raw"
    ]["window_p_boot_two_sided"] = 0.25
    with pytest.raises(val.ValidationError, match="BAD_PVALUE"):
        val.validate_e48_receipt(_reseal(d_pv))

    d_ci = copy.deepcopy(e48_base)
    d_ci["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
        "uip_eb50_vs_uip_raw"
    ]["window_boot_ci95"] = [-0.01, -0.02]
    with pytest.raises(val.ValidationError, match="BAD_CI"):
        val.validate_e48_receipt(_reseal(d_ci))

    # 4. Suite 2 failed_trials pointing to exact=1 trial -> ARITHMETIC_MISMATCH
    d_ft = copy.deepcopy(e48_base)
    m2_a75 = d_ft["models"]["qwen25_1p5b_hkv2"]["suite_2_passkey_niah"]["contexts"][
        "4096"
    ]["methods"]["k1v1_uip_alpha75"]
    exact_idx = m2_a75["per_trial_exact"].index(1)
    m2_a75["failed_trials"][0]["trial_idx"] = exact_idx
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e48_receipt(_reseal(d_ft))

    # 5. Suite 2 McNemar p-value tamper -> ARITHMETIC_MISMATCH
    d_mc = copy.deepcopy(e48_base)
    d_mc["models"]["qwen25_1p5b_hkv2"]["suite_2_passkey_niah"]["paired_mcnemar_tests"][
        "uip_alpha75_vs_uip_raw"
    ]["combined"]["p_mcnemar_exact_two_sided"] = 0.5
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e48_receipt(_reseal(d_mc))

    # 6. Orthogonal noise law deviation >5% -> HOLD E48_M1_S0_ORTHO_NOISE_LAW_FAILED
    d_law = copy.deepcopy(e48_base)
    d_law["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
        "softmax_tail_audit_1bit"
    ]["i1_uip_raw"]["logit_err_std_mean_across_layers"] = 3.5
    rep_law = val.validate_e48_receipt(_reseal(d_law))
    assert rep_law["verdict"] == "HOLD"
    assert "E48_M1_S0_ORTHO_NOISE_LAW_FAILED" in rep_law["holds"]


def test_e49_e49b_domain_mutations_and_cross_receipt_checks(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. Null attn_kl_div injected into E49 fails closed with NULL_ATTN_KL!
    d_nkl = copy.deepcopy(e49_base)
    kl = d_nkl["models"]["qwen25_1p5b_hkv2"]["suite_0_geometry_kl_and_gamma_pred"][
        "softmax_tail_audit_1bit"
    ]["i1_uip_raw"]["attn_kl_div"]
    for k in val._QUANTILE_STAT_KEYS:
        kl[k] = None
    with pytest.raises(val.ValidationError, match="NULL_ATTN_KL"):
        val.validate_bundle18(e48_base, _reseal(d_nkl), e49b_base)

    # 2. Tampered gamma_predictions -> ARITHMETIC_MISMATCH
    d_gp = copy.deepcopy(e49_base)
    d_gp["models"]["qwen25_1p5b_hkv2"]["suite_0_geometry_kl_and_gamma_pred"][
        "gamma_predictions"
    ]["gamma_pred_fisher_kl"] = 0.99
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_bundle18(e48_base, _reseal(d_gp), e49b_base)

    # 3. Suite 0 eb50_g90 KL worse than alpha75 -> HOLD
    d_kl_bad = copy.deepcopy(e49_base)
    sa = d_kl_bad["models"]["qwen25_1p5b_hkv2"]["suite_0_geometry_kl_and_gamma_pred"][
        "softmax_tail_audit_1bit"
    ]
    a75_mean = sa["i1_alpha75"]["attn_kl_div"]["mean"]
    sa["i1_eb50_g90"]["attn_kl_div"]["mean"] = a75_mean + 0.05
    sa["i1_eb50_g90"]["attn_kl_div"]["max"] = max(
        sa["i1_eb50_g90"]["attn_kl_div"]["max"], a75_mean + 0.1
    )
    rep_kl_bad = val.validate_bundle18(e48_base, _reseal(d_kl_bad), e49b_base)
    assert rep_kl_bad["verdict"] == "HOLD"
    assert "E49_M1_S0_ALPHA75_KL_NOT_BEATEN" in rep_kl_bad["holds"]
    assert "E49_H2_ZERO_VAR_PARTIAL_NOT_CONFIRMED" in rep_kl_bad["holds"]

    # 4. E49 Main vs E49b Supplement cross-receipt M3 window prefix drift -> HOLD
    d_m3 = copy.deepcopy(e49b_base)
    d_m3["models"]["llama32_3b_d128_hkv8"]["suite_1_multiwindow_ppl_ci"][
        "window_sha256_prefixes"
    ][0] = "0" * 16
    rep_m3 = val.validate_bundle18(e48_base, e49_base, _reseal(d_m3))
    assert rep_m3["verdict"] == "HOLD"
    assert "E49_CROSS_RECEIPT_M3_INCONSISTENT" in rep_m3["holds"]

    # 5. Cross-bundle E48 vs E49 shared model drift -> HOLD
    d_cross = copy.deepcopy(e48_base)
    d_cross["models"]["qwen25_1p5b_hkv2"]["suite_1_multiwindow_ppl_ci"][
        "window_sha256_prefixes"
    ][0] = "f" * 16
    rep_cross = val.validate_bundle18(_reseal(d_cross), e49_base, e49b_base)
    assert rep_cross["verdict"] == "HOLD"
    assert "BUNDLE18_CROSS_RECEIPT_SHARED_MODEL_INCONSISTENT" in rep_cross["holds"]

    # 6. Cross-bundle environment drift (driver version mismatch) -> HOLD
    d_env = copy.deepcopy(e49b_base)
    d_env["hardware_start"]["driver_version"] = "590.00.00"
    d_env["hardware_end"]["driver_version"] = "590.00.00"
    rep_env = val.validate_bundle18(e48_base, e49_base, _reseal(d_env))
    assert rep_env["verdict"] == "HOLD"
    assert "BUNDLE18_CROSS_RECEIPT_ENV_INCONSISTENT" in rep_env["holds"]

    # 7. E49b H5 broken (introduce 1 discordant trial between cn_g95 and eb50_g95) -> HOLD
    d_h5 = copy.deepcopy(e49b_base)
    s2 = d_h5["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]
    cn95_4k = s2["contexts"]["4096"]["methods"]["k1v1_cn_g95"]
    # Flip first failed trial (0 -> 1) cleanly so all internal stats stay consistent
    fail_idx = cn95_4k["per_trial_exact"].index(0)
    cn95_4k["per_trial_exact"][fail_idx] = 1
    cn95_4k["exact_matches"] += 1
    cn95_4k["substring_matches"] = max(
        cn95_4k["substring_matches"], cn95_4k["exact_matches"]
    )
    cn95_4k["exact_match_rate"] = cn95_4k["exact_matches"] / 30.0
    cn95_4k["wilson_ci95"] = list(val.wilson_ci95(cn95_4k["exact_matches"], 30))
    cn95_4k["failed_trials"] = [
        x for x in cn95_4k["failed_trials"] if x["trial_idx"] != fail_idx
    ]
    comb_cn95 = s2["combined_all_trials"]["k1v1_cn_g95"]
    comb_cn95["exact_matches"] += 1
    comb_cn95["exact_match_rate"] = comb_cn95["exact_matches"] / 60.0
    comb_cn95["wilson_ci95"] = list(val.wilson_ci95(comb_cn95["exact_matches"], 60))

    # Recompute affected McNemar tables & hypothesis block
    bits_4k = {
        a: s2["contexts"]["4096"]["methods"][a]["per_trial_exact"] for a in s2["arms"]
    }
    bits_8k = {
        a: s2["contexts"]["8192"]["methods"][a]["per_trial_exact"] for a in s2["arms"]
    }
    for mcn in s2["paired_mcnemar_tests"].values():
        aa, bb = mcn["arm_a"], mcn["arm_b"]
        for bname, seqs in (
            ("at_4096", (bits_4k,)),
            ("at_8192", (bits_8k,)),
            ("combined", (bits_4k, bits_8k)),
        ):
            ba = [x for s in seqs for x in s[aa]]
            bb_l = [x for s in seqs for x in s[bb]]
            ao = sum(1 for a, b in zip(ba, bb_l, strict=True) if a == 1 and b == 0)
            bo = sum(1 for a, b in zip(ba, bb_l, strict=True) if a == 0 and b == 1)
            bp = sum(1 for a, b in zip(ba, bb_l, strict=True) if a == 1 and b == 1)
            bf = sum(1 for a, b in zip(ba, bb_l, strict=True) if a == 0 and b == 0)
            mcn[bname] = {
                "a_only_wins": ao,
                "b_only_wins": bo,
                "both_pass": bp,
                "both_fail": bf,
                "discordant_total": ao + bo,
                "p_mcnemar_exact_two_sided": val.mcnemar_exact_two_sided(ao, bo),
            }
    h4b = d_h5["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
    h4b["cn_g95_vs_eb50_g95_mcnemar"] = s2["paired_mcnemar_tests"][
        "cn_g95_vs_eb50_g95"
    ]["combined"]
    h4b["cn_g95_vs_cn_g90_mcnemar"] = s2["paired_mcnemar_tests"]["cn_g95_vs_cn_g90"][
        "combined"
    ]
    pa_cn = h4b["per_arm"]["k1v1_cn_g95"]
    pa_cn["niah_exact"] = f"{comb_cn95['exact_matches']}/60"
    pa_cn["niah_rate"] = comb_cn95["exact_match_rate"]
    pa_cn["niah_wilson_ci95"] = comb_cn95["wilson_ci95"]
    pa_cn["niah_mcnemar_p_vs_raw"] = s2["paired_mcnemar_tests"]["cn_g95_vs_uip_raw"][
        "combined"
    ]["p_mcnemar_exact_two_sided"]

    rep_h5 = val.validate_bundle18(e48_base, e49_base, _reseal(d_h5))
    assert rep_h5["verdict"] == "HOLD"
    assert "E49_H5_CN_EB50_EQUIVALENCE_FAILED" in rep_h5["holds"]
    assert rep_h5["e49_metrics"]["cn_eb50_discordant_total"] == 1


# ---------------------------------------------------------------- manifest & SHA256SUMS
def test_manifest_cross_checks_and_tamper_rejections(
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
    manifest_base: dict[str, Any],
) -> None:
    rep = val.validate_bundle18(
        e48_base,
        e49_base,
        e49b_base,
        e48_receipt_file_sha256=val.EXPECTED_E48_RECEIPT_FILE_SHA256,
        e49_receipt_file_sha256=val.EXPECTED_E49_RECEIPT_FILE_SHA256,
        e49b_receipt_file_sha256=val.EXPECTED_E49B_RECEIPT_FILE_SHA256,
    )
    manifest_mutators: tuple[tuple[Callable[[dict[str, Any]], Any], str], ...] = (
        (
            lambda m: m["raw_receipts"][0].__setitem__("redacted_fields", ["ip"]),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["raw_receipts"][1].__setitem__("sha256", "0" * 64),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["readme_document"].__setitem__("bytes", 1),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["companion_analyzer"].__setitem__("sha256", "0" * 64),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["companion_analyzer"].__setitem__(
                "test_suite_sha256", "0" * 64
            ),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["headline_verified_metrics"].__setitem__(
                "e49_cn_eb50_discordant_total", 1
            ),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["headline_verified_metrics"].__setitem__(
                "fleet_watt_credit_w", 5.0
            ),
            "WATT_CREDIT_NONZERO",
        ),
    )
    for mutator, code in manifest_mutators:
        bad_m = copy.deepcopy(manifest_base)
        mutator(bad_m)
        with pytest.raises(val.ValidationError, match=code):
            val.validate_bundle_manifest(
                bad_m,
                rep,
                readme_path=BUNDLE_DIR / "README.md",
                analyzer_path=MODULE_PATH,
                test_suite_path=TEST_SUITE_PATH,
            )


def test_bundle_dir_missing_readme_and_archived_symlinks(tmp_path: Path) -> None:
    bdir = _copy_bundle(tmp_path, "missing_readme_b18")
    (bdir / "README.md").unlink()
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_dir(bdir)

    r_cli = _run_cli_proc(["--bundle-dir", str(bdir), "--json"], cwd=tmp_path)
    assert r_cli.returncode == val.EXIT_ERROR
    assert json.loads(r_cli.stdout)["error_code"] == "MANIFEST_MISMATCH"

    # Symlinked bundle directory -> SYMLINK_REFUSED
    fake_repo_b = _copy_fake_archived_repo(tmp_path, "sym_bundle_repo")
    moved_bdir = tmp_path / "moved_bundle18"
    shutil.move(str(fake_repo_b / val.BUNDLED_DIR_REL), str(moved_bdir))
    (fake_repo_b / val.BUNDLED_DIR_REL).symlink_to(moved_bdir, target_is_directory=True)
    with pytest.raises(val.ValidationError, match="SYMLINK_REFUSED"):
        val.validate_archived_bundle18(fake_repo_b)

    # Symlinked SHA256SUMS.txt -> SYMLINK_REFUSED
    fake_repo_s = _copy_fake_archived_repo(tmp_path, "sym_sums_repo")
    moved_sums = tmp_path / "real_sums.txt"
    shutil.move(str(fake_repo_s / "SHA256SUMS.txt"), str(moved_sums))
    (fake_repo_s / "SHA256SUMS.txt").symlink_to(moved_sums)
    with pytest.raises(val.ValidationError, match="SYMLINK_REFUSED"):
        val.validate_archived_bundle18(fake_repo_s)


@pytest.mark.parametrize(
    "bad_entry",
    [
        f"{'0' * 64}  caf\u00e9.txt\n",
        f"{'0' * 64}  foo.txt\u2028{'1' * 64}  bar.txt\n",
        f"{'0' * 64}  foo\x0bbar.txt\n",
        f"{'0' * 64}  ../outside.txt\n",
        f"{'0' * 64}  /abs/path.txt\n",
        f"{'0' * 64}  ./README.md\n",
        f"{'0' * 64}  dir//dup.txt\n",
        f"{'0' * 64}  dir\\win.txt\n",
    ],
)
def test_root_sha256sums_strict_rejections(tmp_path: Path, bad_entry: str) -> None:
    fake_repo = _copy_fake_archived_repo(tmp_path)
    sums_src = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="ascii")
    (fake_repo / "SHA256SUMS.txt").write_bytes((sums_src + bad_entry).encode("utf-8"))
    with pytest.raises(val.ValidationError) as exc:
        val.validate_archived_bundle18(fake_repo)
    assert exc.value.code in ("MANIFEST_MISMATCH", "BAD_MANIFEST")

    # Also reject CRLF line endings
    (fake_repo / "SHA256SUMS.txt").write_bytes(
        sums_src.replace("\n", "\r\n").encode("ascii")
    )
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_archived_bundle18(fake_repo)


def test_root_sha256sums_omission_of_any_bundle18_file_fails_closed(
    tmp_path: Path,
) -> None:
    bundle18_rels = (
        val.BUNDLED_E48_RECEIPT_REL.as_posix(),
        val.BUNDLED_E49_RECEIPT_REL.as_posix(),
        val.BUNDLED_E49B_RECEIPT_REL.as_posix(),
        val.BUNDLED_MANIFEST_REL.as_posix(),
        val.BUNDLED_README_REL.as_posix(),
        val.COMPANION_ANALYZER_REL.as_posix(),
        val.COMPANION_TEST_SUITE_REL.as_posix(),
    )
    sums_lines = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    for rel in bundle18_rels:
        fake_repo = _copy_fake_archived_repo(
            tmp_path, f"omit_{hashlib.sha256(rel.encode()).hexdigest()[:8]}"
        )
        filtered = [ln for ln in sums_lines if not ln.endswith(f"  {rel}")]
        (fake_repo / "SHA256SUMS.txt").write_text(
            "\n".join(filtered) + "\n", encoding="ascii"
        )
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_archived_bundle18(fake_repo)


# ---------------------------------------------------------------- CLI, parity, clobber & retraction
def test_cli_archived_and_modes_parity_under_b_and_bo(tmp_path: Path) -> None:
    r_b = _run_cli_proc(["--archived", "--format", "json"], optimize=False)
    r_bo = _run_cli_proc(["--archived", "--format", "json"], optimize=True)
    assert r_b.returncode == val.EXIT_PASS
    assert r_bo.returncode == val.EXIT_PASS
    j_b = json.loads(r_b.stdout)
    j_bo = json.loads(r_bo.stdout)
    assert j_b["report_sha256"] == j_bo["report_sha256"]
    assert j_b["verdict"] == "PASS"
    assert j_b["holds"] == []

    for fmt in ("summary", "markdown"):
        res = _run_cli_proc(["--pinned", "--format", fmt], optimize=True)
        assert res.returncode == val.EXIT_PASS
        assert res.stdout.isascii()

    # Immutably locked --archived rejects --expected-* overrides
    r_ov = _run_cli_proc(["--archived", "--expected-e48-receipt-sha256", "0" * 64])
    assert r_ov.returncode == val.EXIT_ERROR

    # Standalone --receipt modes work for all 3 receipts
    for rpath in (
        val.default_e48_receipt_path(REPO_ROOT),
        val.default_e49_receipt_path(REPO_ROOT),
        val.default_e49b_receipt_path(REPO_ROOT),
    ):
        r_one = _run_cli_proc(
            ["--receipt", str(rpath), "--format", "summary"],
            optimize=True,
            cwd=tmp_path,
        )
        assert r_one.returncode == val.EXIT_PASS
        assert "PASS" in r_one.stdout

    # Triple-receipt CLI mode + atomic --out write
    out_p = tmp_path / "triple_report.json"
    r_tri = _run_cli_proc(
        [
            "--e48-receipt",
            str(val.default_e48_receipt_path(REPO_ROOT)),
            "--e49-receipt",
            str(val.default_e49_receipt_path(REPO_ROOT)),
            "--e49b-receipt",
            str(val.default_e49b_receipt_path(REPO_ROOT)),
            "--manifest",
            str(val.default_manifest_path(REPO_ROOT)),
            "--json",
            "--out",
            str(out_p),
        ],
        optimize=True,
        cwd=tmp_path,
    )
    assert r_tri.returncode == val.EXIT_PASS
    assert json.loads(out_p.read_text(encoding="ascii"))["verdict"] == "PASS"

    # HOLD receipt exits with EXIT_HOLD (1)
    d_hold = copy.deepcopy(val.load_receipt(val.default_e48_receipt_path(REPO_ROOT))[0])
    d_hold["hardware_start"]["enforced_power_cap_w"] = 65.0
    hold_p = _write_json(tmp_path / "e48_hold.json", _reseal(d_hold))
    r_hold = _run_cli_proc(["--receipt", str(hold_p), "--json"], cwd=tmp_path)
    assert r_hold.returncode == val.EXIT_HOLD
    assert json.loads(r_hold.stdout)["verdict"] == "HOLD"


def test_unconditional_self_clobber_and_input_protection(
    tmp_path: Path, bundle_base_report: dict[str, Any]
) -> None:
    scratch_val = tmp_path / MODULE_PATH.name
    shutil.copyfile(MODULE_PATH, scratch_val)
    before = scratch_val.read_bytes()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    # 1. Standalone `--receipt ... --out <scratch_validator.py>` refused
    e48_p = val.default_e48_receipt_path(REPO_ROOT)
    proc_rec = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            str(scratch_val),
            "--receipt",
            str(e48_p),
            "--out",
            str(scratch_val),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_rec.returncode == val.EXIT_ERROR
    assert json.loads(proc_rec.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert scratch_val.read_bytes() == before

    # 2. Standalone `--receipt <copy> --out <copy>` refused
    e48_copy = tmp_path / "e48_copy.json"
    shutil.copyfile(e48_p, e48_copy)
    e48_before = e48_copy.read_bytes()
    proc_self_rec = _run_cli_proc(
        ["--receipt", str(e48_copy), "--out", str(e48_copy), "--json"], cwd=tmp_path
    )
    assert proc_self_rec.returncode == val.EXIT_ERROR
    assert json.loads(proc_self_rec.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert e48_copy.read_bytes() == e48_before

    # 3. Standalone `--bundle-dir` (with and without manifest) refuses clobbering validator & README
    bdir = _copy_bundle(tmp_path, "clobber_b18")
    readme_before = (bdir / "README.md").read_bytes()
    proc_rd = _run_cli_proc(
        ["--bundle-dir", str(bdir), "--out", str(bdir / "README.md"), "--json"],
        cwd=tmp_path,
    )
    assert proc_rd.returncode == val.EXIT_ERROR
    assert json.loads(proc_rd.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert (bdir / "README.md").read_bytes() == readme_before

    (bdir / val.BUNDLED_MANIFEST_NAME).unlink()
    proc_bd = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            str(scratch_val),
            "--bundle-dir",
            str(bdir),
            "--out",
            str(scratch_val),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_bd.returncode == val.EXIT_ERROR
    assert json.loads(proc_bd.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert scratch_val.read_bytes() == before

    # 4. --archived refuses clobbering validator, README, manifest, SHA256SUMS
    for target in (
        MODULE_PATH,
        BUNDLE_DIR / "README.md",
        BUNDLE_DIR / "BUNDLE_MANIFEST.json",
        REPO_ROOT / "SHA256SUMS.txt",
    ):
        r_arch = _run_cli_proc(["--archived", "--out", str(target), "--json"])
        assert r_arch.returncode == val.EXIT_ERROR
        assert json.loads(r_arch.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"

    # 5. Direct library write_report refuses clobbering executing validator, symlinks, & '..'
    with pytest.raises(val.ValidationError, match="OUTPUT_CLOBBERS_INPUT"):
        val.write_report(MODULE_PATH, bundle_base_report)

    sym_out = tmp_path / "sym_out.json"
    real_dst = tmp_path / "real_dst.json"
    real_dst.write_text("{}", encoding="ascii")
    sym_out.symlink_to(real_dst)
    with pytest.raises(val.ValidationError, match="BAD_OUTPUT"):
        val.write_report(sym_out, bundle_base_report)

    with pytest.raises(val.ValidationError, match="BAD_OUTPUT"):
        val.write_report(tmp_path / "..", bundle_base_report)


def test_atomic_out_retracted_on_dev_full_and_nonblock_pipe(tmp_path: Path) -> None:
    if Path("/dev/full").exists():
        out_full = tmp_path / "retract_full.json"
        with open("/dev/full", "wb") as full_fd:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-O",
                    "-m",
                    "silicon_research.e48_e49_1bit_pareto_validator",
                    "--archived",
                    "--json",
                    "--out",
                    str(out_full),
                ],
                cwd=str(REPO_ROOT),
                env={
                    **os.environ,
                    "PYTHONPATH": str(SRC_DIR),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                stdout=full_fd,
                stderr=subprocess.PIPE,
                check=False,
            )
        assert proc.returncode == val.EXIT_ERROR
        assert not out_full.exists()

    # Unbuffered O_NONBLOCK pipe filled past capacity retracts --out cleanly
    out_nb = tmp_path / "retract_nb.json"
    r_fd, w_fd = os.pipe()
    try:
        os.set_blocking(w_fd, False)
        fill = b"x" * 4096
        while True:
            try:
                os.write(w_fd, fill)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                raise
        proc_nb = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-O",
                "-u",
                "-m",
                "silicon_research.e48_e49_1bit_pareto_validator",
                "--archived",
                "--json",
                "--out",
                str(out_nb),
            ],
            cwd=str(REPO_ROOT),
            env={
                **os.environ,
                "PYTHONPATH": str(SRC_DIR),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            stdout=w_fd,
            stderr=subprocess.PIPE,
        )
        os.close(w_fd)
        w_fd = -1
        stderr_buf: list[bytes] = []

        def _drain() -> None:
            assert proc_nb.stderr is not None
            stderr_buf.append(proc_nb.stderr.read())

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        rc = proc_nb.wait(timeout=15)
        t.join(timeout=5)
        assert rc == val.EXIT_ERROR
        assert not out_nb.exists()
        assert b"ERROR STDOUT" in b"".join(stderr_buf)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


# ---------------------------------------------------------------- docs & Markdown tables
def test_bundle18_docs_precision_no_hype_and_markdown_table_integrity() -> None:
    forbidden = re.compile(r"\b(?:lossless|losslessly|sustained)\b", re.IGNORECASE)
    for rel in ("BUNDLE_MANIFEST.json", "README.md"):
        text = (BUNDLE_DIR / rel).read_text(encoding="utf-8")
        assert forbidden.search(text) is None, f"forbidden term in {rel}"

    readme_text = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8")
    for token in (
        "115.754",
        "120.145",
        "17.5567",
        "10.5603",
        "21/60",
        "0.00442505",
        "2.19533",
        "1.94836",
        "1.47776",
        "0.803703",
        "0.839684",
        "0.850579",
        "24/52",
        "48/60",
        "0/252",
        "0.001324",
    ):
        assert token in readme_text, f"missing exact receipt figure {token!r}"

    # Verify EVERY Markdown table in Bundle 18 README has consistent unescaped pipe counts
    lines = readme_text.splitlines()
    i = 0
    table_count = 0
    while i < len(lines):
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("|---")
        ):
            table_count += 1
            header_pipes = len(re.findall(r"(?<!\\)\|", lines[i]))
            j = i + 1
            while j < len(lines) and lines[j].startswith("|"):
                row_pipes = len(re.findall(r"(?<!\\)\|", lines[j]))
                assert row_pipes == header_pipes, (
                    f"Markdown table pipe mismatch on line {j + 1}: "
                    f"{row_pipes} != {header_pipes}"
                )
                j += 1
            i = j
        else:
            i += 1
    assert table_count >= 6

    # Verify root README.md row 18 & STRETCH_F_RESEARCH_INVENTORY.md Bundle 18 row
    for rel, marker, expected_cols in (
        ("README.md", "| **18**", 4),
        ("STRETCH_F_RESEARCH_INVENTORY.md", "| **Bundle 18**", 5),
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        row = next(line for line in txt.splitlines() if marker in line)
        pipes = len(re.findall(r"(?<!\\)\|", row))
        assert pipes == expected_cols + 1, (rel, pipes)
        for token in ("115.754", "21/60", "24/52", "48/60", "0/252"):
            assert token in row, (rel, token)


# ---------------------------------------------------------------- statistical & hardening regressions
def test_sigma_perp_formula_2p5pct_tolerance_on_e48_and_e49(
    e48_base: dict[str, Any], e49_base: dict[str, Any]
) -> None:
    # +25% and +5% q_rms tamper both trip HOLD on E48
    for scale in (1.25, 1.05):
        d = copy.deepcopy(e48_base)
        d["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
            "q_rms_mean_across_layers"
        ] *= scale
        rep = val.validate_e48_receipt(_reseal(d))
        assert rep["verdict"] == "HOLD"
        assert "E48_M1_S0_ORTHO_NOISE_LAW_FAILED" in rep["holds"]

    # +25% q_rms tamper also trips HOLD on E49 Main
    d49 = copy.deepcopy(e49_base)
    d49["models"]["qwen25_1p5b_hkv2"]["suite_0_geometry_kl_and_gamma_pred"][
        "q_rms_mean_across_layers"
    ] *= 1.25
    rep49 = val.validate_e49_main_receipt(_reseal(d49))
    assert rep49["verdict"] == "HOLD"
    assert "E49_M1_S0_ORTHO_NOISE_LAW_FAILED" in rep49["holds"]

    # Small +0.5% perturbation within 2.5% Jensen envelope remains PASS
    d_ok = copy.deepcopy(e48_base)
    d_ok["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
        "q_rms_mean_across_layers"
    ] *= 1.005
    assert val.validate_e48_receipt(_reseal(d_ok))["verdict"] == "PASS"


def test_feasible_moments_ci_domains_fp16_identity_and_bootstrap_support(
    e48_base: dict[str, Any],
) -> None:
    # 1. Impossible tiny std (1e-10) on eb50 key_norm_ratio_hat_over_true -> HOLD
    d_std = copy.deepcopy(e48_base)
    d_std["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
        "softmax_tail_audit_1bit"
    ]["i1_uip_eb50"]["key_norm_ratio_hat_over_true"]["std"] = 1e-10
    rep_std = val.validate_e48_receipt(_reseal(d_std))
    assert rep_std["verdict"] == "HOLD"
    assert "E48_M1_S0_QUANTILE_MOMENT_INFEASIBLE" in rep_std["holds"]

    # 2. Popoviciu upper-bound std violation -> HOLD
    d_pop = copy.deepcopy(e48_base)
    d_pop["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
        "softmax_tail_audit_1bit"
    ]["i1_uip_eb50"]["key_norm_ratio_hat_over_true"]["std"] = 0.05
    rep_pop = val.validate_e48_receipt(_reseal(d_pop))
    assert rep_pop["verdict"] == "HOLD"
    assert "E48_M1_S0_QUANTILE_MOMENT_INFEASIBLE" in rep_pop["holds"]

    # 3. Metric CI domain violation: top1_agree_window_ci95 = [-100, 250] -> HOLD
    d_ci = copy.deepcopy(e48_base)
    d_ci["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"]["methods"][
        "k1v1_uip_raw"
    ]["top1_agree_window_ci95"] = [-100, 250]
    rep_ci = val.validate_e48_receipt(_reseal(d_ci))
    assert rep_ci["verdict"] == "HOLD"
    assert "E48_M1_S1_CI_DOMAIN_OUT_OF_BOUNDS" in rep_ci["holds"]

    # 4. Negative KL CI bound -> HOLD
    d_kl_ci = copy.deepcopy(e48_base)
    d_kl_ci["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"]["methods"][
        "k1v1_uip_raw"
    ]["kl_div_window_ci95"][0] = -0.05
    rep_kl_ci = val.validate_e48_receipt(_reseal(d_kl_ci))
    assert rep_kl_ci["verdict"] == "HOLD"
    assert "E48_M1_S1_CI_DOMAIN_OUT_OF_BOUNDS" in rep_kl_ci["holds"]

    # 5. Reference identity violation: fp16_ref top1_agree_pct = 0 -> HOLD
    d_ref = copy.deepcopy(e48_base)
    d_ref["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"]["methods"][
        "fp16_ref"
    ].update(top1_agree_pct=0, top1_agree_window_ci95=[0, 0])
    rep_ref = val.validate_e48_receipt(_reseal(d_ref))
    assert rep_ref["verdict"] == "HOLD"
    assert "E48_M1_S1_FP16_REF_IDENTITY_VIOLATED" in rep_ref["holds"]

    # 6. Bootstrap support invariant: 16/16 strictly negative diffs with p=0.03 -> HOLD
    d_boot = copy.deepcopy(e48_base)
    d_boot["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"][
        "paired_contrasts"
    ]["uip_alpha50_vs_uip_raw"]["window_p_boot_two_sided"] = 0.03
    rep_boot = val.validate_e48_receipt(_reseal(d_boot))
    assert rep_boot["verdict"] == "HOLD"
    assert "E48_M1_S1_BOOTSTRAP_SUPPORT_VIOLATED" in rep_boot["holds"]

    # 7. Bootstrap CI outside [min(diffs), max(diffs)] -> HOLD
    d_bci = copy.deepcopy(e48_base)
    d_bci["models"]["llama32_1b_d64"]["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
        "uip_alpha50_vs_uip_raw"
    ]["window_boot_ci95"][0] = -5.0
    rep_bci = val.validate_e48_receipt(_reseal(d_bci))
    assert rep_bci["verdict"] == "HOLD"
    assert "E48_M1_S1_BOOTSTRAP_SUPPORT_VIOLATED" in rep_bci["holds"]


def test_niah_bounds_failed_trial_consistency_and_mcnemar_precision(
    e48_base: dict[str, Any],
) -> None:
    # 1. Ordered needle bounds: min_needle_start = 5000 (> max_needle_end) -> HOLD
    d_bnd = copy.deepcopy(e48_base)
    d_bnd["models"]["llama32_1b_d64"]["suite_2_passkey_niah"]["contexts"]["4096"][
        "min_needle_start"
    ] = 5000
    rep_bnd = val.validate_e48_receipt(_reseal(d_bnd))
    assert rep_bnd["verdict"] == "HOLD"
    assert "E48_M1_S2_4096_NEEDLE_OUTSIDE_QUANT_REGION" in rep_bnd["holds"]

    # 2. Remaining-token sum mismatch: max_needle_end + min_tokens_after_needle != seq_len -> HOLD
    d_rem = copy.deepcopy(e48_base)
    d_rem["models"]["llama32_1b_d64"]["suite_2_passkey_niah"]["contexts"]["4096"][
        "min_tokens_after_needle"
    ] = 200
    rep_rem = val.validate_e48_receipt(_reseal(d_rem))
    assert rep_rem["verdict"] == "HOLD"
    assert "E48_M1_S2_4096_NEEDLE_OUTSIDE_QUANT_REGION" in rep_rem["holds"]

    # 3. Failed trial extracted == passkey -> HOLD
    d_ft = copy.deepcopy(e48_base)
    ft0 = d_ft["models"]["llama32_1b_d64"]["suite_2_passkey_niah"]["contexts"]["4096"][
        "methods"
    ]["k1v1_l2"]["failed_trials"][0]
    ft0["extracted"] = ft0["passkey"]
    rep_ft = val.validate_e48_receipt(_reseal(d_ft))
    assert rep_ft["verdict"] == "HOLD"
    assert "E48_M1_S2_4096_FAILED_TRIAL_MATCHES_PASSKEY" in rep_ft["holds"]

    # 4. Precision-aware McNemar: replacing 2/2^21 (~9.5367e-7) with 0.0 -> HOLD
    d_mc = copy.deepcopy(e48_base)
    d_mc["models"]["qwen25_1p5b_hkv2"]["suite_2_passkey_niah"]["paired_mcnemar_tests"][
        "uip_alpha75_vs_l2"
    ]["combined"]["p_mcnemar_exact_two_sided"] = 0
    rep_mc = val.validate_e48_receipt(_reseal(d_mc))
    assert rep_mc["verdict"] == "HOLD"
    assert "E48_M2_S2_MCNEMAR_PRECISION_MISMATCH" in rep_mc["holds"]


def test_mcnemar_exact_large_n_no_overflow_and_parse_receipt_surrogates() -> None:
    assert val.mcnemar_exact_two_sided(512, 512) == 1.0
    assert val.mcnemar_exact_two_sided(600, 600) == 1.0
    tiny_p = val.mcnemar_exact_two_sided(1024, 0)
    assert 0.0 < tiny_p < 1e-300

    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.parse_receipt(b'{"a":"\\ud800"}')
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.parse_receipt(b'{"\\udfff":"ok"}')


def test_render_summary_and_markdown_dynamic_on_hold_reports(
    bundle_base_report: dict[str, Any],
) -> None:
    rep = copy.deepcopy(bundle_base_report)
    rep["verdict"] = "HOLD"
    rep["holds"] = ["E49_MONOTONIC_SIGMA_GAMMA_LAW_FAILED"]
    rep["e48"]["software"]["compute_capability"] = [8, 9]
    rep["e48_metrics"]["m1_alpha50_ppl"] = 25.0
    rep["e48_metrics"]["m1_l2_ppl"] = 19.5832
    rep["e49_metrics"]["m1_sigma_perp"] = 1.1
    rep["e49_metrics"]["m2_sigma_perp"] = 1.9
    rep["e49_metrics"]["m3_sigma_perp"] = 2.5
    rep["e49_metrics"]["m1_gamma_pred_fisher_kl"] = 0.90
    rep["e49_metrics"]["m2_gamma_pred_fisher_kl"] = 0.85
    rep["e49_metrics"]["m3_gamma_pred_fisher_kl"] = 0.80
    rep["e49_metrics"]["h1_g95_pareto_all"] = False
    rep["e49_metrics"]["m3_main_s2_total"] = 14
    rep["e49_metrics"]["m3_main_eb50_g95_niah"] = 12
    rep["e49_metrics"]["m3_main_uip_raw_niah"] = 12
    rep["e49_metrics"]["m3_supp_s2_total"] = 40
    rep["e49_metrics"]["m3_supp_eb50_g95_niah"] = 32
    rep["e49_metrics"]["m3_supp_cn_g95_niah"] = 32
    rep["e49_metrics"]["m3_supp_eb50_g90_niah"] = 28
    rep["e49_metrics"]["m3_supp_uip_raw_niah"] = 34
    rep["e49_metrics"]["m3_supp_eb95_delta_pp"] = (
        100.0
        * (
            rep["e49_metrics"]["m3_supp_eb50_g95_niah"]
            - rep["e49_metrics"]["m3_supp_uip_raw_niah"]
        )
        / 40.0
    )
    rep["caveats"] = val._build_bundle_caveats("HOLD", rep, rep["holds"])

    # Unsealed / tampered report dicts MUST fail closed with REPORT_SEAL_MISMATCH
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_summary(rep)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_markdown(rep)

    rep["report_sha256"] = val.canonical_sha256(rep, "report_sha256")
    summ = val.render_summary(rep)
    md = val.render_markdown(rep)
    for out in (summ, md):
        assert out.isascii()
        assert "sm_89" in out
    assert "GPU: Tesla T4 sm_89" in summ
    assert "GPU: Tesla T4 sm_75" not in summ
    assert "(`sm_89`," in md
    assert "(`sm_75`," not in md
    assert "alpha50=25.0000 > l2=19.5832" in summ
    assert "sigma_perp 1.100<1.900<2.500" in summ
    assert "gamma_pred_fisher_kl 0.900>0.850>0.800" in summ
    assert "HOLD@g95" in summ
    assert "`alpha50` `25.0000` > `l2` `19.5832`" in md
    assert "`sigma_perp`: `1.100` < `1.900` < `2.500`" in md
    assert "`gamma_pred_fisher_kl`: `0.900` > `0.850` > `0.800`" in md
    assert "(`HOLD` at `gamma=0.95`)" in md
    e49b_row = next(line for line in md.splitlines() if line.startswith("| E49b "))
    assert "(`N=14`)" in e49b_row
    assert "(`N=40`:" in e49b_row
    assert "/40`" in e49b_row
    assert "N=20" not in e49b_row
    assert "/60`" not in e49b_row

    # Malformed compute_capability falls back cleanly to sm_?? (after re-sealing)
    rep["e48"]["software"]["compute_capability"] = "bad"
    rep["report_sha256"] = val.canonical_sha256(rep, "report_sha256")
    assert "sm_??" in val.render_summary(rep)
    assert "sm_??" in val.render_markdown(rep)


def test_e49_s1_s2_holds_condition_e49_law_caveat(
    bundle_base_report: dict[str, Any],
) -> None:
    for hold_code in (
        "E49_M1_S1_NEG_CTRL_NOT_EXPLODED",
        "E49_M2_S2_4096_NEEDLE_OUTSIDE_QUANT_REGION",
        "E49B_M3_S1_BOOTSTRAP_SUPPORT_VIOLATED",
        "E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH",
    ):
        caveats = val._build_bundle_caveats("HOLD", bundle_base_report, [hold_code])
        for idx in (3, 4, 5):
            assert "NOT certified" in caveats[idx]
            assert hold_code in caveats[idx]


def test_standalone_e49_and_e49b_parity_with_joint_gates(
    e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. Standalone E49 Main: non-zero cn_g90 vs eb50_g90 discordance -> HOLD H5
    d_disc = copy.deepcopy(e49_base)
    s2 = d_disc["models"]["qwen25_1p5b_hkv2"]["suite_2_passkey_niah"]
    cn90_4k = s2["contexts"]["4096"]["methods"]["k1v1_cn_g90"]
    recorded_fidx = {x["trial_idx"] for x in cn90_4k["failed_trials"]}
    fail_idx = next(
        i
        for i, b in enumerate(cn90_4k["per_trial_exact"])
        if b == 0 and i not in recorded_fidx
    )
    cn90_4k["per_trial_exact"][fail_idx] = 1
    cn90_4k["exact_matches"] += 1
    cn90_4k["substring_matches"] = max(
        cn90_4k["substring_matches"], cn90_4k["exact_matches"]
    )
    cn90_4k["exact_match_rate"] = cn90_4k["exact_matches"] / 30.0
    cn90_4k["wilson_ci95"] = list(val.wilson_ci95(cn90_4k["exact_matches"], 30))
    comb_cn = s2["combined_all_trials"]["k1v1_cn_g90"]
    comb_cn["exact_matches"] += 1
    comb_cn["exact_match_rate"] = comb_cn["exact_matches"] / 60.0
    comb_cn["wilson_ci95"] = list(val.wilson_ci95(comb_cn["exact_matches"], 60))
    for mcn in s2["paired_mcnemar_tests"].values():
        aa, bb = mcn["arm_a"], mcn["arm_b"]
        for bucket, ctxs in (
            ("at_4096", ("4096",)),
            ("at_8192", ("8192",)),
            ("combined", ("4096", "8192")),
        ):
            ba = [
                x
                for ck in ctxs
                for x in s2["contexts"][ck]["methods"][aa]["per_trial_exact"]
            ]
            bb_bits = [
                x
                for ck in ctxs
                for x in s2["contexts"][ck]["methods"][bb]["per_trial_exact"]
            ]
            ao = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 1 and b == 0)
            bo = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 0 and b == 1)
            bp = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 1 and b == 1)
            bf = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 0 and b == 0)
            mcn[bucket] = {
                "a_only_wins": ao,
                "b_only_wins": bo,
                "both_pass": bp,
                "both_fail": bf,
                "discordant_total": ao + bo,
                "p_mcnemar_exact_two_sided": val.mcnemar_exact_two_sided(ao, bo),
            }
    # Synchronize hypothesis_verdicts H1/H2/H3/H5 to match the mutated Suite 2
    hv = d_disc["hypothesis_verdicts"]
    h1_cn = hv["H1_pareto_vs_uip_raw_all_3_models"]["per_model"]["qwen25_1p5b_hkv2"][
        "k1v1_cn_g90"
    ]
    h1_cn["niah_rate"] = comb_cn["exact_match_rate"]
    h1_cn["niah_mcnemar_p_vs_raw"] = s2["paired_mcnemar_tests"]["cn_g90_vs_uip_raw"][
        "combined"
    ]["p_mcnemar_exact_two_sided"]
    h2_m1 = hv["H2_zero_variance_dominance_over_alpha75"]["per_model"][
        "qwen25_1p5b_hkv2"
    ]
    h2_m1["cn_g90_niah"] = f"{comb_cn['exact_matches']}/60"
    h2_m1["cn_g90_vs_alpha75_mcnemar_p"] = s2["paired_mcnemar_tests"][
        "cn_g90_vs_alpha75"
    ]["combined"]["p_mcnemar_exact_two_sided"]
    h3_q15 = hv["H3_qwen25_1p5b_and_3b_niah_rescue"]["qwen25_1p5b"]
    h3_q15["best_damped_arm"] = "k1v1_cn_g90"
    h3_q15["best_niah_exact"] = f"{comb_cn['exact_matches']}/60"
    h3_q15["best_niah_rate"] = comb_cn["exact_match_rate"]
    h3_q15["best_ppl"] = d_disc["models"]["qwen25_1p5b_hkv2"][
        "suite_1_multiwindow_ppl_ci"
    ]["methods"]["k1v1_cn_g90"]["ppl"]
    h3_q15["beats_e48_35pct_niah_and_10p56_ppl"] = False
    hv["H5_cn_matches_eb50_simpler_encode"]["per_model"]["qwen25_1p5b_hkv2"][
        "abs_niah_diff_hits"
    ] = 1
    rep_disc = val.validate_e49_main_receipt(_reseal(d_disc))
    assert rep_disc["verdict"] == "HOLD"
    assert "E49_H5_CN_EB50_EQUIVALENCE_FAILED" in rep_disc["holds"]

    # 2. Standalone E49b Supplement: non-zero cn_g95 vs eb50_g95 discordance -> HOLD H5
    d_sdisc = copy.deepcopy(e49b_base)
    s2s = d_sdisc["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]
    cn95_4k = s2s["contexts"]["4096"]["methods"]["k1v1_cn_g95"]
    fidx = cn95_4k["per_trial_exact"].index(0)
    cn95_4k["per_trial_exact"][fidx] = 1
    cn95_4k["exact_matches"] += 1
    cn95_4k["substring_matches"] = max(
        cn95_4k["substring_matches"], cn95_4k["exact_matches"]
    )
    cn95_4k["exact_match_rate"] = cn95_4k["exact_matches"] / 30.0
    cn95_4k["wilson_ci95"] = list(val.wilson_ci95(cn95_4k["exact_matches"], 30))
    cn95_4k["failed_trials"] = [
        x for x in cn95_4k["failed_trials"] if x["trial_idx"] != fidx
    ]
    comb_s = s2s["combined_all_trials"]["k1v1_cn_g95"]
    comb_s["exact_matches"] += 1
    comb_s["exact_match_rate"] = comb_s["exact_matches"] / 60.0
    comb_s["wilson_ci95"] = list(val.wilson_ci95(comb_s["exact_matches"], 60))
    for mcn in s2s["paired_mcnemar_tests"].values():
        aa, bb = mcn["arm_a"], mcn["arm_b"]
        for bucket, ctxs in (
            ("at_4096", ("4096",)),
            ("at_8192", ("8192",)),
            ("combined", ("4096", "8192")),
        ):
            ba = [
                x
                for ck in ctxs
                for x in s2s["contexts"][ck]["methods"][aa]["per_trial_exact"]
            ]
            bb_bits = [
                x
                for ck in ctxs
                for x in s2s["contexts"][ck]["methods"][bb]["per_trial_exact"]
            ]
            ao = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 1 and b == 0)
            bo = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 0 and b == 1)
            bp = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 1 and b == 1)
            bf = sum(1 for a, b in zip(ba, bb_bits, strict=True) if a == 0 and b == 0)
            mcn[bucket] = {
                "a_only_wins": ao,
                "b_only_wins": bo,
                "both_pass": bp,
                "both_fail": bf,
                "discordant_total": ao + bo,
                "p_mcnemar_exact_two_sided": val.mcnemar_exact_two_sided(ao, bo),
            }
    h4b = d_sdisc["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
    h4b["cn_g95_vs_eb50_g95_mcnemar"] = s2s["paired_mcnemar_tests"][
        "cn_g95_vs_eb50_g95"
    ]["combined"]
    h4b["cn_g95_vs_cn_g90_mcnemar"] = s2s["paired_mcnemar_tests"]["cn_g95_vs_cn_g90"][
        "combined"
    ]
    pa_cn = h4b["per_arm"]["k1v1_cn_g95"]
    pa_cn["niah_exact"] = f"{comb_s['exact_matches']}/60"
    pa_cn["niah_rate"] = comb_s["exact_match_rate"]
    pa_cn["niah_wilson_ci95"] = comb_s["wilson_ci95"]
    pa_cn["niah_mcnemar_p_vs_raw"] = s2s["paired_mcnemar_tests"]["cn_g95_vs_uip_raw"][
        "combined"
    ]["p_mcnemar_exact_two_sided"]
    rep_sdisc = val.validate_e49b_supplement_receipt(_reseal(d_sdisc))
    assert rep_sdisc["verdict"] == "HOLD"
    assert "E49_H5_CN_EB50_EQUIVALENCE_FAILED" in rep_sdisc["holds"]
    assert "E49_H4_FULL_N60_HONEST_REFINEMENT_FAILED" in rep_sdisc["holds"]


def test_bhatia_davis_two_extreme_and_equal_extrema_moments(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    specs = (
        (
            e48_base,
            val.validate_e48_receipt,
            "llama32_1b_d64",
            "suite_0_tail_and_softmax_audit",
            "E48_M1_S0_QUANTILE_MOMENT_INFEASIBLE",
        ),
        (
            e49_base,
            val.validate_e49_main_receipt,
            "qwen25_1p5b_hkv2",
            "suite_0_geometry_kl_and_gamma_pred",
            "E49_M1_S0_QUANTILE_MOMENT_INFEASIBLE",
        ),
        (
            e49b_base,
            val.validate_e49b_supplement_receipt,
            "llama32_3b_d128_hkv8",
            "suite_0_geometry_kl_and_gamma_pred",
            "E49B_M3_S0_QUANTILE_MOMENT_INFEASIBLE",
        ),
    )
    for base, fn, mk, s0k, hold_code in specs:
        t0 = base["models"][mk][s0k]["s_uip_over_s_l2_bit1"]
        x = t0["mean"] - t0["min"]
        y = t0["max"] - t0["mean"]
        n = t0["n"]
        low = math.sqrt((x * x + y * y + (x - y) ** 2 / (n - 2)) / n)
        high = math.sqrt(x * y)
        for bad_std in (
            high * 1.01,
            high * 1.0001,
            math.sqrt(x * y * n / (n - 1)) * 1.00002,
            low * 0.99,
            low * 0.9999,
        ):
            d = copy.deepcopy(base)
            d["models"][mk][s0k]["s_uip_over_s_l2_bit1"]["std"] = bad_std
            rep = fn(_reseal(d))
            assert rep["verdict"] == "HOLD"
            assert hold_code in rep["holds"]

        # Equal-extrema infeasible moments (std=5e-5 > 6g half-ULP, or std=0 with shifted mean) -> HOLD
        for deg_std, mean_shift in ((5e-5, 0.0), (0.0, 1e-6)):
            d = copy.deepcopy(base)
            blk = next(iter(d["models"][mk][s0k]["softmax_tail_audit_1bit"].values()))[
                "key_norm_ratio_hat_over_true"
            ]
            for k in blk:
                if k != "n":
                    blk[k] = 1.0
            blk["std"] = deg_std
            blk["mean"] += mean_shift
            rep = fn(_reseal(d))
            assert rep["verdict"] == "HOLD"
            assert hold_code in rep["holds"]

        # Exact finite-sample extremal upper bound & quantile-weighted lower bound
        sp_ref = next(
            iter(base["models"][mk][s0k]["softmax_tail_audit_1bit"].values())
        )["max_logit_spike_quant_region"]
        ns = sp_ref["n"]
        for mass_sq, expect_pass in ((1.25, True), (1.44, False)):
            d = copy.deepcopy(base)
            sp = next(iter(d["models"][mk][s0k]["softmax_tail_audit_1bit"].values()))[
                "max_logit_spike_quant_region"
            ]
            for k in val._QUANTILE_STAT_KEYS:
                sp[k] = 0.0
            sp["max"] = 1.0
            sp["mean"] = 1.5 / ns
            sp["std"] = math.sqrt((mass_sq - 2.25 / ns) / (ns - 1))
            rep = fn(_reseal(d))
            if expect_pass:
                assert rep["verdict"] == "PASS"
            else:
                assert rep["verdict"] == "HOLD"
                assert hold_code in rep["holds"]

        d_q = copy.deepcopy(base)
        next(iter(d_q["models"][mk][s0k]["softmax_tail_audit_1bit"].values()))[
            "max_logit_spike_quant_region"
        ]["std"] = 0.1
        rep_q = fn(_reseal(d_q))
        assert rep_q["verdict"] == "HOLD"
        assert hold_code in rep_q["holds"]

    # Valid 6-sig-fig rounded distributions (n-1 ones + one 1+2^-18 or 1+2^-12) PASS
    for eps_val in (2.0**-18, 2.0**-12):
        d_rnd = copy.deepcopy(e48_base)
        sp = next(
            iter(
                d_rnd["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
                    "softmax_tail_audit_1bit"
                ].values()
            )
        )["max_logit_spike_quant_region"]
        ns = sp["n"]
        for k in val._QUANTILE_STAT_KEYS:
            sp[k] = 1.0
        sp["max"] = float(f"{1.0 + eps_val:.6g}")
        sp["mean"] = float(f"{1.0 + eps_val / ns:.6g}")
        sp["std"] = float(f"{eps_val / math.sqrt(ns):.6g}")
        assert val.validate_e48_receipt(_reseal(d_rnd))["verdict"] == "PASS"

    # Helper-level n=1, n=2, n=3 exact boundary behavior (with linear quantiles)
    def _make_qblock(xs: list[float]) -> dict[str, Any]:
        s = sorted(xs)
        nn = len(s)

        def _pct(alpha: float) -> float:
            pos = (nn - 1) * alpha
            j = int(pos)
            return s[j] + (pos - j) * (s[min(nn - 1, j + 1)] - s[j])

        mean_val = sum(s) / nn
        sd_val = (
            math.sqrt(sum((v - mean_val) ** 2 for v in s) / (nn - 1)) if nn > 1 else 0.0
        )
        raw_blk: dict[str, Any] = {
            "n": nn,
            "min": s[0],
            "max": s[-1],
            "mean": mean_val,
            "std": sd_val,
            **{qk: _pct(alpha) for qk, alpha in val._QUANTILE_ALPHA_MAP},
        }
        return {k: float(f"{v:.6g}") if k != "n" else v for k, v in raw_blk.items()}

    # Valid extreme-cone %.6g distributions across n=3, 10, 32768 MUST PASS
    for valid_xs in (
        [1.0, 1.0, 1.1],
        [1.0] * 9 + [1.1],
        [1.000013009583] * 32767 + [1.065235000002],
        [0.0, 1.0],
        [0.0, 0.5, 1.0],
    ):
        blk_ok = _make_qblock(valid_xs)
        h_ok: list[str] = []
        val._validate_quantile_block(
            blk_ok,
            "valid_cone",
            expected_n=len(valid_xs),
            holds=h_ok,
            moment_hold_code="MOMENT",
        )
        assert not h_ok, (len(valid_xs), blk_ok, h_ok)

    # Disjoint two-tail lower bound, quantile-mean mass bound, asymmetric 10^k ULP, n=1/2/3 exactness
    q_cases: tuple[tuple[str, dict[str, Any], bool], ...] = (
        (
            "n1_ok",
            {
                "n": 1,
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "std": 0.0,
                "p05": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "p99_9": 0.0,
            },
            True,
        ),
        (
            "n1_nonzero_sd",
            {
                "n": 1,
                "min": 1.0,
                "max": 1.0,
                "mean": 1.0,
                "std": 1e-15,
                "p05": 1.0,
                "p50": 1.0,
                "p90": 1.0,
                "p95": 1.0,
                "p99": 1.0,
                "p99_9": 1.0,
            },
            False,
        ),
        (
            "n2_bad_quantiles",
            {
                "n": 2,
                "min": 0.0,
                "max": 1.0,
                "mean": 0.5,
                "std": 0.707107,
                "p05": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "p99_9": 0.0,
            },
            False,
        ),
        (
            "n2_coupled_ok",
            {
                "n": 2,
                "min": 1.231,
                "max": 1.233,
                "mean": 1.232,
                "std": 0.00141421,
                "p05": 1.2311,
                "p50": 1.232,
                "p90": 1.2328,
                "p95": 1.2329,
                "p99": 1.23298,
                "p99_9": 1.233,
            },
            True,
        ),
        (
            "n2_coupled_bad",
            {
                "n": 2,
                "min": 1.231,
                "max": 1.233,
                "mean": 1.23199,
                "std": 0.00142058,
                "p05": 1.2311,
                "p50": 1.232,
                "p90": 1.2328,
                "p95": 1.2329,
                "p99": 1.23298,
                "p99_9": 1.233,
            },
            False,
        ),
        (
            "n3_bad_sd",
            {
                "n": 3,
                "min": 0.0,
                "max": 1.0,
                "mean": 0.5,
                "std": 0.45,
                "p05": 0.05,
                "p50": 0.5,
                "p90": 0.9,
                "p95": 0.95,
                "p99": 0.99,
                "p99_9": 0.999,
            },
            False,
        ),
        (
            "tails_both_sides",
            {
                "n": 32768,
                "min": -1.0,
                "max": 1.0,
                "mean": 0.0,
                "std": 0.25,
                "p05": -1.0,
                "p50": 0.0,
                "p90": 0.0,
                "p95": 1.0,
                "p99": 1.0,
                "p99_9": 1.0,
            },
            False,
        ),
        (
            "mass_mean_impossible",
            {
                "n": 32768,
                "min": 0.0,
                "max": 1.0,
                "mean": 0.25,
                "std": 0.25,
                "p05": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "p99_9": 0.0,
            },
            False,
        ),
        (
            "decade_asym_pos",
            {
                "n": 32768,
                "min": 1.0,
                "max": 1.0,
                "mean": 1.0,
                "std": 4e-6,
                "p05": 1.0,
                "p50": 1.0,
                "p90": 1.0,
                "p95": 1.0,
                "p99": 1.0,
                "p99_9": 1.0,
            },
            False,
        ),
        (
            "decade_asym_neg",
            {
                "n": 32768,
                "min": -1.0,
                "max": -1.0,
                "mean": -1.0,
                "std": 4e-6,
                "p05": -1.0,
                "p50": -1.0,
                "p90": -1.0,
                "p95": -1.0,
                "p99": -1.0,
                "p99_9": -1.0,
            },
            False,
        ),
    )
    for cname, blk_c, expect_ok in q_cases:
        h_list: list[str] = []
        val._validate_quantile_block(
            blk_c,
            cname,
            expected_n=int(blk_c["n"]),
            holds=h_list,
            moment_hold_code="MOMENT",
        )
        assert (len(h_list) == 0) == expect_ok, (cname, h_list)

    # Disjoint two-tail lower bound catches E48 max_logit_spike std=0.65 -> HOLD
    d_65 = copy.deepcopy(e48_base)
    next(
        iter(
            d_65["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
                "softmax_tail_audit_1bit"
            ].values()
        )
    )["max_logit_spike_quant_region"]["std"] = 0.65
    rep_65 = val.validate_e48_receipt(_reseal(d_65))
    assert rep_65["verdict"] == "HOLD"
    assert "E48_M1_S0_QUANTILE_MOMENT_INFEASIBLE" in rep_65["holds"]

    # Exact quantile ordering catches p50=0.5 > p90=0.499996 -> BAD_RANGE
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val._validate_quantile_block(
            {
                "n": 32768,
                "min": 0.0,
                "max": 1.0,
                "mean": 0.5,
                "std": 0.23,
                "p05": 0.1,
                "p50": 0.5,
                "p90": 0.499996,
                "p95": 0.7,
                "p99": 0.9,
                "p99_9": 0.95,
            },
            "reversed",
            expected_n=32768,
            holds=[],
            moment_hold_code="MOMENT",
        )


def test_delta_nll_ci_strict_domains_and_degenerate_zero_diff_bootstrap(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. delta_nll_vs_fp16 window/token CIs, strict [0,100] top1 CI, strict [0,1] Wilson CI
    for base, fn, mk, pfx_tag in (
        (e48_base, val.validate_e48_receipt, "llama32_1b_d64", "E48_M1"),
        (e49_base, val.validate_e49_main_receipt, "qwen25_1p5b_hkv2", "E49_M1"),
        (
            e49b_base,
            val.validate_e49b_supplement_receipt,
            "llama32_3b_d128_hkv8",
            "E49B_M3",
        ),
    ):
        d1 = copy.deepcopy(base)
        d1["models"][mk]["suite_1_multiwindow_ppl_ci"]["methods"]["k1v1_uip_raw"][
            "delta_nll_vs_fp16_window_ci95"
        ] = [-100, 250]
        rep1 = fn(_reseal(d1))
        assert rep1["verdict"] == "HOLD"
        assert f"{pfx_tag}_S1_CI_DOMAIN_OUT_OF_BOUNDS" in rep1["holds"]
        assert f"{pfx_tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED" in rep1["holds"]

        d2 = copy.deepcopy(base)
        d2["models"][mk]["suite_1_multiwindow_ppl_ci"]["methods"]["k1v1_uip_raw"][
            "delta_nll_vs_fp16_token_ci95"
        ] = [-1e9, 1e9]
        rep2 = fn(_reseal(d2))
        assert rep2["verdict"] == "HOLD"
        assert f"{pfx_tag}_S1_CI_DOMAIN_OUT_OF_BOUNDS" in rep2["holds"]

        d3 = copy.deepcopy(base)
        d3["models"][mk]["suite_1_multiwindow_ppl_ci"]["methods"]["k1v1_uip_raw"][
            "top1_agree_window_ci95"
        ] = [-9e-5, 100.00009]
        rep3 = fn(_reseal(d3))
        assert rep3["verdict"] == "HOLD"
        assert f"{pfx_tag}_S1_CI_DOMAIN_OUT_OF_BOUNDS" in rep3["holds"]

        d4 = copy.deepcopy(base)
        d4["models"][mk]["suite_2_passkey_niah"]["contexts"]["4096"]["methods"][
            "fp16_ref"
        ]["wilson_ci95"][1] = 1.000009
        with pytest.raises(val.ValidationError, match="BAD_CI"):
            fn(_reseal(d4))

    # 2. Degenerate all-zero diff bootstrap: valid (0, 1, [0, 0]) PASS vs exploits HOLD
    for idx, (base, fn, mk, target, pfx_tag) in enumerate(
        (
            (
                e48_base,
                val.validate_e48_receipt,
                "llama32_1b_d64",
                "uip_clip180_vs_uip_raw",
                "E48_M1",
            ),
            (
                e49_base,
                val.validate_e49_main_receipt,
                "qwen25_1p5b_hkv2",
                "cn_g85_vs_eb50_g85",
                "E49_M1",
            ),
            (
                e49b_base,
                val.validate_e49b_supplement_receipt,
                "llama32_3b_d128_hkv8",
                "cn_g95_vs_eb50_g95",
                "E49B_M3",
            ),
        )
    ):
        for p_val, ci_val, expected_outcome in (
            (1.0, [0.0, 0.0], "PASS"),
            (0.9999, [0.0, 0.0], "HOLD"),
            (0.0, [-9e-5, -5e-5], "BAD_CI"),
            (0.05, [-5e-5, 5e-5], "HOLD"),
            (0.5, [0.0, 0.0], "HOLD"),
        ):
            d = copy.deepcopy(base)
            s1 = d["models"][mk]["suite_1_multiwindow_ppl_ci"]
            rows = s1["paired_contrasts"]
            z = rows[target]
            methods = s1["methods"]
            u = z["arm_a"]
            m = methods[u]
            base_m = methods[z["arm_b"]]
            fp_m = methods["fp16_ref"]
            w = list(base_m["per_window_nll"])
            nll = sum(w) / len(w)
            ppl = math.exp(nll)
            delta = nll - fp_m["nll_mean"]
            fp_diffs = [a - b for a, b in zip(w, fp_m["per_window_nll"], strict=True)]
            m.update(
                per_window_nll=w,
                nll_mean=nll,
                ppl=ppl,
                delta_nll_vs_fp16=delta,
                delta_ppl_vs_fp16=ppl - fp_m["ppl"],
                ppl_ratio_vs_fp16=ppl / fp_m["ppl"],
                delta_nll_vs_fp16_window_ci95=[min(fp_diffs), max(fp_diffs)],
                delta_nll_vs_fp16_token_ci95=[delta - 0.1, delta + 0.1],
            )
            for cname, row in rows.items():
                if u not in (row["arm_a"], row["arm_b"]):
                    continue
                diffs = [
                    a - b
                    for a, b in zip(
                        methods[row["arm_a"]]["per_window_nll"],
                        methods[row["arm_b"]]["per_window_nll"],
                        strict=True,
                    )
                ]
                row["delta_nll_a_minus_b"] = sum(diffs) / len(diffs)
                row["window_wins_a_of_16"] = sum(1 for x in diffs if x < 0.0)
                for key in ("window", "token"):
                    lo, hi = min(diffs), max(diffs)
                    if idx == 2 and cname == "cn_g95_vs_uip_raw":
                        lo, hi = -0.055, -0.028
                    if key == "window" and cname == target:
                        lo, hi = ci_val
                    verdict = (
                        "A_BETTER"
                        if hi < 0.0
                        else ("B_BETTER" if lo > 0.0 else "CI_CROSSES_ZERO")
                    )
                    row[f"{key}_boot_ci95"] = [lo, hi]
                    row[f"{key}_ci95_verdict"] = verdict
                    row[f"{key}_p_boot_two_sided"] = (
                        p_val
                        if (key == "window" and cname == target)
                        else (1.0 if verdict == "CI_CROSSES_ZERO" else 0.0)
                    )
            if idx == 0:
                d["hypothesis_verdicts"]["H1_d64_llama32_1b_rescue"]["per_estimator"][
                    u
                ]["ppl"] = ppl
            if idx == 2:
                h4 = d["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
                h4["cn_g95_vs_eb50_g95_dNLL"] = z["delta_nll_a_minus_b"]
                h4["per_arm"][u]["ppl"] = ppl
                h4["per_arm"][u]["delta_nll_vs_raw"] = rows["cn_g95_vs_uip_raw"][
                    "delta_nll_a_minus_b"
                ]
            if expected_outcome == "BAD_CI":
                with pytest.raises(val.ValidationError, match="BAD_CI"):
                    fn(_reseal(d))
            else:
                rep = fn(_reseal(d))
                if expected_outcome == "PASS":
                    assert rep["verdict"] == "PASS", (idx, rep["holds"])
                else:
                    assert rep["verdict"] == "HOLD"
                    assert f"{pfx_tag}_S1_BOOTSTRAP_SUPPORT_VIOLATED" in rep["holds"]

    # 3. Off-grid bootstrap p-value (0.0001 not on 2/10000 grid) -> HOLD
    d_og = copy.deepcopy(e49b_base)
    first_c = next(
        iter(
            d_og["models"]["llama32_3b_d128_hkv8"]["suite_1_multiwindow_ppl_ci"][
                "paired_contrasts"
            ].values()
        )
    )
    first_c["window_p_boot_two_sided"] = 0.0001
    rep_og = val.validate_e49b_supplement_receipt(_reseal(d_og))
    assert rep_og["verdict"] == "HOLD"
    assert "E49B_M3_S1_BOOTSTRAP_SUPPORT_VIOLATED" in rep_og["holds"]


def test_cross_arm_trial_passkey_and_depth_consistency(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    for base, fn, mk, hold_code in (
        (
            e48_base,
            val.validate_e48_receipt,
            "llama32_1b_d64",
            "E48_M1_S2_4096_CROSS_ARM_TRIAL_MISMATCH",
        ),
        (
            e49_base,
            val.validate_e49_main_receipt,
            "qwen25_1p5b_hkv2",
            "E49_M1_S2_4096_CROSS_ARM_TRIAL_MISMATCH",
        ),
        (
            e49b_base,
            val.validate_e49b_supplement_receipt,
            "llama32_3b_d128_hkv8",
            "E49B_M3_S2_4096_CROSS_ARM_TRIAL_MISMATCH",
        ),
    ):
        for field_kind in ("passkey", "depth_pct"):
            d = copy.deepcopy(base)
            ctx = d["models"][mk]["suite_2_passkey_niah"]["contexts"]["4096"]
            seen: dict[int, dict[str, Any]] = {}
            target_ft: dict[str, Any] | None = None
            for mv in ctx["methods"].values():
                for ft in mv["failed_trials"]:
                    tidx = ft["trial_idx"]
                    if tidx in seen and ft["passkey"] == seen[tidx]["passkey"]:
                        target_ft = ft
                        break
                    seen[tidx] = ft
                if target_ft is not None:
                    break
            assert target_ft is not None
            if field_kind == "passkey":
                target_ft["passkey"] = next(
                    p
                    for p in ("314159", "271828", "333333")
                    if p not in (target_ft["passkey"], target_ft["extracted"])
                )
            else:
                target_ft["depth_pct"] = (
                    99.99 if target_ft["depth_pct"] != 99.99 else 1.0
                )
            rep = fn(_reseal(d))
            assert rep["verdict"] == "HOLD"
            assert hold_code in rep["holds"]


def test_mcnemar_zero_floor_and_hypothesis_copy_precision(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    def _build_alpha_cut(cut_total: int) -> dict[str, Any]:
        d = copy.deepcopy(e49b_base)
        s2 = d["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]
        h4 = d["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
        for j, ctx in enumerate(s2["contexts"].values()):
            ms = ctx["methods"]
            failures = {
                x["trial_idx"]: x for row in ms.values() for x in row["failed_trials"]
            }
            bits = list(ms["k1v1_uip_raw"]["per_trial_exact"])
            if cut_total == 50:
                bits = [0] * len(bits)
            else:
                rem = cut_total // 2 + (cut_total % 2 if j == 0 else 0)
                for tidx in sorted(range(len(bits)), key=lambda t: t not in failures):
                    if rem and bits[tidx]:
                        bits[tidx] = 0
                        rem -= 1
            k = sum(bits)
            ft = [failures[t] for t in sorted(failures) if not bits[t]][:10]
            ms["k1v1_alpha75"].update(
                per_trial_exact=bits,
                exact_matches=k,
                substring_matches=k,
                exact_match_rate=k / 30.0,
                wilson_ci95=list(val.wilson_ci95(k, 30)),
                failed_trials=ft,
            )

        def _bits(arm: str, sub: str = "combined") -> list[int]:
            return [
                x
                for ck, ctx in s2["contexts"].items()
                if sub in ("combined", f"at_{ck}")
                for x in ctx["methods"][arm]["per_trial_exact"]
            ]

        kt = sum(_bits("k1v1_alpha75"))
        wt = list(val.wilson_ci95(kt, 60))
        s2["combined_all_trials"]["k1v1_alpha75"].update(
            exact_matches=kt, exact_match_rate=kt / 60.0, wilson_ci95=wt
        )
        for mcn in s2["paired_mcnemar_tests"].values():
            if "k1v1_alpha75" not in (mcn["arm_a"], mcn["arm_b"]):
                continue
            for sub in ("at_4096", "at_8192", "combined"):
                pairs = list(
                    zip(_bits(mcn["arm_a"], sub), _bits(mcn["arm_b"], sub), strict=True)
                )
                ao, bo = pairs.count((1, 0)), pairs.count((0, 1))
                mcn[sub].update(
                    a_only_wins=ao,
                    b_only_wins=bo,
                    both_pass=pairs.count((1, 1)),
                    both_fail=pairs.count((0, 0)),
                    discordant_total=ao + bo,
                    p_mcnemar_exact_two_sided=val.mcnemar_exact_two_sided(ao, bo),
                )
            if mcn["arm_b"] == "k1v1_uip_raw":
                h4["per_arm"][mcn["arm_a"]]["niah_mcnemar_p_vs_raw"] = mcn["combined"][
                    "p_mcnemar_exact_two_sided"
                ]
        h4["per_arm"]["k1v1_alpha75"].update(
            niah_exact=f"{kt}/60", niah_rate=kt / 60.0, niah_wilson_ci95=wt
        )
        return d

    for cut_n in (21, 50):
        clean = _build_alpha_cut(cut_n)
        assert val.validate_e49b_supplement_receipt(_reseal(clean))["verdict"] == "PASS"
        assert (
            val.validate_bundle18(e48_base, e49_base, _reseal(clean))["verdict"]
            == "PASS"
        )

        p_orig = clean["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"][
            "paired_mcnemar_tests"
        ]["alpha75_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"]
        for factor in (0.0, 0.5, 1.5):
            d_bad = copy.deepcopy(clean)
            d_bad["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"][
                "paired_mcnemar_tests"
            ]["alpha75_vs_uip_raw"]["combined"]["p_mcnemar_exact_two_sided"] = (
                p_orig * factor
            )
            rep = val.validate_e49b_supplement_receipt(_reseal(d_bad))
            assert rep["verdict"] == "HOLD"
            assert "E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH" in rep["holds"]

        d_h4 = copy.deepcopy(clean)
        d_h4["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]["per_arm"][
            "k1v1_alpha75"
        ]["niah_mcnemar_p_vs_raw"] = 0.0
        rep_h4 = val.validate_e49b_supplement_receipt(_reseal(d_h4))
        assert rep_h4["verdict"] == "HOLD"
        assert "E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH" in rep_h4["holds"]
        rep_j = val.validate_bundle18(e48_base, e49_base, _reseal(d_h4))
        assert rep_j["verdict"] == "HOLD"
        assert "E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH" in rep_j["holds"]


def test_dynamic_caveats_on_main11_raw49_and_192_unique_prefixes(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. Main Qwen2.5-1.5B eb50_g95 = 11/60 vs 12/60 -> caveats dynamically report 2/3, not 3/3
    d_m11 = copy.deepcopy(e49_base)
    s2 = d_m11["models"]["qwen25_1p5b_hkv2"]["suite_2_passkey_niah"]
    for ctx in s2["contexts"].values():
        row = ctx["methods"]["k1v1_eb50_g95"]
        bits = row["per_trial_exact"]
        flipped = 0
        for tidx in reversed(range(len(bits))):
            if bits[tidx] == 1:
                bits[tidx] = 0
                flipped += 1
                if flipped == 2:
                    break
        k = sum(bits)
        row.update(
            exact_matches=k,
            exact_match_rate=k / 30.0,
            substring_matches=k,
            wilson_ci95=list(val.wilson_ci95(k, 30)),
        )

    def _seq(arm: str, sub: str = "combined") -> list[int]:
        return [
            x
            for ck, ctx in s2["contexts"].items()
            if sub in ("combined", f"at_{ck}")
            for x in ctx["methods"][arm]["per_trial_exact"]
        ]

    k11 = sum(_seq("k1v1_eb50_g95"))
    s2["combined_all_trials"]["k1v1_eb50_g95"].update(
        exact_matches=k11,
        exact_match_rate=k11 / 60.0,
        wilson_ci95=list(val.wilson_ci95(k11, 60)),
    )
    for mcn in s2["paired_mcnemar_tests"].values():
        if "k1v1_eb50_g95" not in (mcn["arm_a"], mcn["arm_b"]):
            continue
        for sub in ("at_4096", "at_8192", "combined"):
            pairs = list(
                zip(_seq(mcn["arm_a"], sub), _seq(mcn["arm_b"], sub), strict=True)
            )
            ao, bo = pairs.count((1, 0)), pairs.count((0, 1))
            mcn[sub].update(
                a_only_wins=ao,
                b_only_wins=bo,
                both_pass=pairs.count((1, 1)),
                both_fail=pairs.count((0, 0)),
                discordant_total=ao + bo,
                p_mcnemar_exact_two_sided=val.mcnemar_exact_two_sided(ao, bo),
            )
    d_m11["hypothesis_verdicts"]["H1_pareto_vs_uip_raw_all_3_models"]["per_model"][
        "qwen25_1p5b_hkv2"
    ]["k1v1_eb50_g95"].update(
        niah_rate=k11 / 60.0,
        niah_mcnemar_p_vs_raw=s2["paired_mcnemar_tests"]["eb50_g95_vs_uip_raw"][
            "combined"
        ]["p_mcnemar_exact_two_sided"],
    )
    rep_m11 = val.validate_bundle18(e48_base, _reseal(d_m11), e49b_base)
    assert rep_m11["verdict"] == "PASS"
    assert rep_m11["e49_metrics"]["main_eb50_g95_hold_or_beat_count"] == 2
    assert "2/3 E49 Main models" in rep_m11["caveats"][0]
    assert "2/3 E49 Main models" in rep_m11["caveats"][4]
    assert "holds/beats point NIAH on 3/3" not in rep_m11["caveats"][4]

    # 2. Supplement raw = 49/60 (48/60 vs 49/60 -> -1.67 pp dynamically)
    d_r49 = copy.deepcopy(e49b_base)
    s2b = d_r49["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]
    c4k = s2b["contexts"]["4096"]
    failures4k = {
        x["trial_idx"]: x
        for row in c4k["methods"].values()
        for x in row["failed_trials"]
    }
    raw_m = c4k["methods"]["k1v1_uip_raw"]
    raw_bits = list(raw_m["per_trial_exact"])
    flip_i = next(i for i in sorted(failures4k) if raw_bits[i] == 1)
    raw_bits[flip_i] = 0
    k4 = sum(raw_bits)
    ft4 = [failures4k[t] for t in sorted(failures4k) if not raw_bits[t]][:10]
    raw_m.update(
        per_trial_exact=raw_bits,
        exact_matches=k4,
        substring_matches=k4,
        exact_match_rate=k4 / 30.0,
        wilson_ci95=list(val.wilson_ci95(k4, 30)),
        failed_trials=ft4,
    )

    def _bseq(arm: str, sub: str = "combined") -> list[int]:
        return [
            x
            for ck, ctx in s2b["contexts"].items()
            if sub in ("combined", f"at_{ck}")
            for x in ctx["methods"][arm]["per_trial_exact"]
        ]

    k49 = sum(_bseq("k1v1_uip_raw"))
    s2b["combined_all_trials"]["k1v1_uip_raw"].update(
        exact_matches=k49,
        exact_match_rate=k49 / 60.0,
        wilson_ci95=list(val.wilson_ci95(k49, 60)),
    )
    h4 = d_r49["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
    h4.update(uip_raw_niah=f"{k49}/60", uip_raw_niah_rate=k49 / 60.0)
    for mcn in s2b["paired_mcnemar_tests"].values():
        if "k1v1_uip_raw" not in (mcn["arm_a"], mcn["arm_b"]):
            continue
        for sub in ("at_4096", "at_8192", "combined"):
            pairs = list(
                zip(_bseq(mcn["arm_a"], sub), _bseq(mcn["arm_b"], sub), strict=True)
            )
            ao, bo = pairs.count((1, 0)), pairs.count((0, 1))
            mcn[sub].update(
                a_only_wins=ao,
                b_only_wins=bo,
                both_pass=pairs.count((1, 1)),
                both_fail=pairs.count((0, 0)),
                discordant_total=ao + bo,
                p_mcnemar_exact_two_sided=val.mcnemar_exact_two_sided(ao, bo),
            )
        if mcn["arm_b"] == "k1v1_uip_raw":
            h4["per_arm"][mcn["arm_a"]]["niah_mcnemar_p_vs_raw"] = mcn["combined"][
                "p_mcnemar_exact_two_sided"
            ]
    rep_r49 = val.validate_bundle18(e48_base, e49_base, _reseal(d_r49))
    assert rep_r49["verdict"] == "PASS"
    assert "-1.67 pp" in rep_r49["caveats"][0]
    assert "-1.67 pp" in rep_r49["caveats"][5]
    assert "-3.33 pp" not in rep_r49["caveats"][5]

    # 3. Replacing the 1 overlapping prompt prefix -> 192 distinct prompt hashes dynamically
    d_u = copy.deepcopy(e49b_base)
    vals4k = d_u["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]["contexts"][
        "4096"
    ]["prompt_sha256_prefixes"]
    main_pfxs = {
        p
        for m in e49_base["models"].values()
        for ctx in m["suite_2_passkey_niah"]["contexts"].values()
        for p in ctx["prompt_sha256_prefixes"]
    }
    ov_idx = next(i for i, p in enumerate(vals4k) if p in main_pfxs)
    vals4k[ov_idx] = hashlib.sha256(b"unique-bundle18-prompt").hexdigest()[:16]
    rep_u = val.validate_bundle18(e48_base, e49_base, _reseal(d_u))
    assert rep_u["verdict"] == "PASS"
    assert rep_u["e49_metrics"]["e49_distinct_prompt_hashes"] == 192
    assert "192 distinct prompt hashes" in rep_u["caveats"][0]
    assert "192 distinct prompt hashes" in rep_u["caveats"][5]
    assert "191 distinct" not in rep_u["caveats"][5]

    # 4. Non-negative supplement NIAH delta (48/60 vs 48/60 +0.00 pp & 48/60 vs 47/60 +1.67 pp)
    for drop_raw, exp_dpp in ((2, "+0.00 pp"), (3, "+1.67 pp")):
        d_pos = copy.deepcopy(e49b_base)
        s2p = d_pos["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]
        h4p = d_pos["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
        for j, ctx in enumerate(s2p["contexts"].values()):
            ms = ctx["methods"]
            fails = {
                x["trial_idx"]: x for row in ms.values() for x in row["failed_trials"]
            }
            raw_r = ms["k1v1_uip_raw"]
            bits = list(raw_r["per_trial_exact"])
            cut = drop_raw // 2 + (drop_raw % 2 if j == 0 else 0)
            for t in sorted(range(len(bits)), key=lambda i: i not in fails):
                if cut and bits[t]:
                    bits[t] = 0
                    cut -= 1
            k_c = sum(bits)
            ft_c = [fails[t] for t in sorted(fails) if not bits[t]][:10]
            raw_r.update(
                per_trial_exact=bits,
                exact_matches=k_c,
                substring_matches=k_c,
                exact_match_rate=k_c / 30.0,
                wilson_ci95=list(val.wilson_ci95(k_c, 30)),
                failed_trials=ft_c,
            )

        def _pseq(
            arm: str, sub: str = "combined", s2_obj: dict[str, Any] = s2p
        ) -> list[int]:
            return [
                x
                for ck, ctx in s2_obj["contexts"].items()
                if sub in ("combined", f"at_{ck}")
                for x in ctx["methods"][arm]["per_trial_exact"]
            ]

        kt_raw = sum(_pseq("k1v1_uip_raw"))
        s2p["combined_all_trials"]["k1v1_uip_raw"].update(
            exact_matches=kt_raw,
            exact_match_rate=kt_raw / 60.0,
            wilson_ci95=list(val.wilson_ci95(kt_raw, 60)),
        )
        h4p.update(uip_raw_niah=f"{kt_raw}/60", uip_raw_niah_rate=kt_raw / 60.0)
        for mcn in s2p["paired_mcnemar_tests"].values():
            if "k1v1_uip_raw" not in (mcn["arm_a"], mcn["arm_b"]):
                continue
            for sub in ("at_4096", "at_8192", "combined"):
                pairs = list(
                    zip(_pseq(mcn["arm_a"], sub), _pseq(mcn["arm_b"], sub), strict=True)
                )
                ao, bo = pairs.count((1, 0)), pairs.count((0, 1))
                mcn[sub].update(
                    a_only_wins=ao,
                    b_only_wins=bo,
                    both_pass=pairs.count((1, 1)),
                    both_fail=pairs.count((0, 0)),
                    discordant_total=ao + bo,
                    p_mcnemar_exact_two_sided=val.mcnemar_exact_two_sided(ao, bo),
                )
            if mcn["arm_b"] == "k1v1_uip_raw":
                h4p["per_arm"][mcn["arm_a"]]["niah_mcnemar_p_vs_raw"] = mcn["combined"][
                    "p_mcnemar_exact_two_sided"
                ]
        for arm_info in h4p["per_arm"].values():
            arm_info["pareto_dominates_raw"] = bool(
                arm_info["ppl_sig_better_vs_raw"]
                and arm_info["niah_rate"] >= h4p["uip_raw_niah_rate"] - 0.035
            )
        rep_pos = val.validate_bundle18(e48_base, e49_base, _reseal(d_pos))
        assert rep_pos["verdict"] == "PASS"
        assert exp_dpp in rep_pos["caveats"][0]
        assert exp_dpp in rep_pos["caveats"][5]
        assert "not strict point-NIAH dominance" not in rep_pos["caveats"][0]
        assert "trade-off" not in rep_pos["caveats"][0]
        assert "holds/beats point NIAH" in rep_pos["caveats"][0]
        assert "holds/beats point NIAH" in rep_pos["caveats"][5]


def test_h4_wilson_domain_guard_and_mcnemar_direct_recomputation(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. H4 Wilson CI lower bound < 0 -> BAD_CI even within 1e-5 of 0.0
    d_w = copy.deepcopy(e49b_base)
    s2 = d_w["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]
    h4 = d_w["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
    for ctx in s2["contexts"].values():
        ms = ctx["methods"]
        fails = {x["trial_idx"]: x for row in ms.values() for x in row["failed_trials"]}
        ms["k1v1_alpha75"].update(
            per_trial_exact=[0] * 30,
            exact_matches=0,
            substring_matches=0,
            exact_match_rate=0.0,
            wilson_ci95=list(val.wilson_ci95(0, 30)),
            failed_trials=[fails[t] for t in sorted(fails)][:10],
        )

    def _bits(arm: str, sub: str = "combined") -> list[int]:
        return [
            x
            for ck, ctx in s2["contexts"].items()
            if sub in ("combined", f"at_{ck}")
            for x in ctx["methods"][arm]["per_trial_exact"]
        ]

    w0 = list(val.wilson_ci95(0, 60))
    s2["combined_all_trials"]["k1v1_alpha75"].update(
        exact_matches=0, exact_match_rate=0.0, wilson_ci95=w0
    )
    for mcn in s2["paired_mcnemar_tests"].values():
        if "k1v1_alpha75" not in (mcn["arm_a"], mcn["arm_b"]):
            continue
        for sub in ("at_4096", "at_8192", "combined"):
            pairs = list(
                zip(_bits(mcn["arm_a"], sub), _bits(mcn["arm_b"], sub), strict=True)
            )
            ao, bo = pairs.count((1, 0)), pairs.count((0, 1))
            mcn[sub].update(
                a_only_wins=ao,
                b_only_wins=bo,
                both_pass=pairs.count((1, 1)),
                both_fail=pairs.count((0, 0)),
                discordant_total=ao + bo,
                p_mcnemar_exact_two_sided=val.mcnemar_exact_two_sided(ao, bo),
            )
        if mcn["arm_b"] == "k1v1_uip_raw":
            h4["per_arm"][mcn["arm_a"]]["niah_mcnemar_p_vs_raw"] = mcn["combined"][
                "p_mcnemar_exact_two_sided"
            ]
    h4["per_arm"]["k1v1_alpha75"].update(
        niah_exact="0/60", niah_rate=0.0, niah_wilson_ci95=[-1e-6, w0[1]]
    )
    with pytest.raises(val.ValidationError, match="BAD_CI"):
        val.validate_e49b_supplement_receipt(_reseal(d_w))

    # 2. Chained McNemar drift on eb50_g95_vs_eb50_g90 (0.125 -> 0.125011 -> 0.125022) -> HOLD
    for p1, p2 in ((0.125 * 1.00009, 0.125 * 1.00009 * 1.00009), (0.125011, 0.125022)):
        d_ch = copy.deepcopy(e49b_base)
        d_ch["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"][
            "paired_mcnemar_tests"
        ]["eb50_g95_vs_eb50_g90"]["combined"]["p_mcnemar_exact_two_sided"] = p1
        d_ch["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"][
            "eb50_g95_vs_eb50_g90_mcnemar"
        ]["p_mcnemar_exact_two_sided"] = p2
        rep_ch = val.validate_e49b_supplement_receipt(_reseal(d_ch))
        assert rep_ch["verdict"] == "HOLD"
        assert "E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH" in rep_ch["holds"]
        rep_cj = val.validate_bundle18(e48_base, e49_base, _reseal(d_ch))
        assert rep_cj["verdict"] == "HOLD"
        assert "E49B_M3_S2_MCNEMAR_PRECISION_MISMATCH" in rep_cj["holds"]


def test_failed_trial_sequence_depth_grid_and_pairwise_spread(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. Omitting first failure and appending an unrecorded failure -> HOLD sequence + depth
    d_omit = copy.deepcopy(e48_base)
    ms = d_omit["models"]["llama32_1b_d64"]["suite_2_passkey_niah"]["contexts"]["4096"][
        "methods"
    ]
    row = ms["neg_ctrl_zero_kv"]
    seen = {x["trial_idx"] for m in ms.values() for x in m["failed_trials"]}
    tail_idx = next(
        k for k in reversed(range(len(row["per_trial_exact"]))) if k not in seen
    )
    first_item = row["failed_trials"].pop(0)
    row["failed_trials"].append(
        dict(first_item, trial_idx=tail_idx, passkey="314159", depth_pct=5.0)
    )
    rep_omit = val.validate_e48_receipt(_reseal(d_omit))
    assert rep_omit["verdict"] == "HOLD"
    assert "E48_M1_S2_4096_FAILED_TRIAL_SEQUENCE_MISMATCH" in rep_omit["holds"]
    assert "E48_M1_S2_4096_CROSS_ARM_TRIAL_MISMATCH" in rep_omit["holds"]

    # 2. Sub-1e-6 deterministic depth drift (+5e-7) and opposite-sign pairwise spread (1.8e-6) -> HOLD
    for base, fn, mk, hold_code in (
        (
            e48_base,
            val.validate_e48_receipt,
            "llama32_1b_d64",
            "E48_M1_S2_4096_CROSS_ARM_TRIAL_MISMATCH",
        ),
        (
            e49_base,
            val.validate_e49_main_receipt,
            "qwen25_1p5b_hkv2",
            "E49_M1_S2_4096_CROSS_ARM_TRIAL_MISMATCH",
        ),
        (
            e49b_base,
            val.validate_e49b_supplement_receipt,
            "llama32_3b_d128_hkv8",
            "E49B_M3_S2_4096_CROSS_ARM_TRIAL_MISMATCH",
        ),
    ):
        # Test single-arm sub-1e-6 deterministic depth drift (+5e-7) on 4096
        d_dr = copy.deepcopy(base)
        methods_dr = d_dr["models"][mk]["suite_2_passkey_niah"]["contexts"]["4096"][
            "methods"
        ]
        target_dr = next(
            m["failed_trials"][0] for m in methods_dr.values() if m["failed_trials"]
        )
        target_dr["depth_pct"] += 5e-7
        rep_dr = fn(_reseal(d_dr))
        assert rep_dr["verdict"] == "HOLD"
        assert hold_code in rep_dr["holds"]

        # Test opposite-sign pairwise spread (1.8e-6) on a trial failed by >= 3 arms
        d_sp = copy.deepcopy(base)
        ctxs = d_sp["models"][mk]["suite_2_passkey_niah"]["contexts"]
        chosen_ctx = ""
        chosen_grp: list[dict[str, Any]] = []
        for ck in ("4096", "8192"):
            by_tidx: dict[int, list[dict[str, Any]]] = {}
            for m in ctxs[ck]["methods"].values():
                for ft in m["failed_trials"]:
                    by_tidx.setdefault(int(ft["trial_idx"]), []).append(ft)
            for grp in by_tidx.values():
                if len(grp) >= 3:
                    chosen_ctx = ck
                    chosen_grp = grp
                    break
            if chosen_grp:
                break
        assert len(chosen_grp) >= 3
        chosen_grp[1]["depth_pct"] -= 9e-7
        chosen_grp[2]["depth_pct"] += 9e-7
        rep_sp = fn(_reseal(d_sp))
        assert rep_sp["verdict"] == "HOLD"
        exp_sp_hold = hold_code.replace("_4096_", f"_{chosen_ctx}_")
        assert exp_sp_hold in rep_sp["holds"]


def test_report_seal_authentication_and_manifest_prose_crosscheck(
    tmp_path: Path, bundle_base_report: dict[str, Any]
) -> None:
    manifest = json.loads(
        val.default_manifest_path(REPO_ROOT).read_text(encoding="ascii")
    )

    # 1. Tampering report caveats or dynamic metrics breaks seal authentication everywhere
    for mut_kind in ("caveat", "distinct", "delta", "missing_seal"):
        rep = copy.deepcopy(bundle_base_report)
        if mut_kind == "caveat":
            rep["caveats"][0] = rep["caveats"][0].replace(
                "191 distinct", "909 distinct"
            )
        elif mut_kind == "distinct":
            rep["e49_metrics"]["e49_distinct_prompt_hashes"] = 909
        elif mut_kind == "delta":
            rep["e49_metrics"]["m3_supp_eb95_delta_pp"] = 909.0
        else:
            del rep["report_sha256"]
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_summary(rep)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_markdown(rep)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.write_report(tmp_path / f"bad_{mut_kind}.json", rep)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.validate_bundle_manifest(manifest, rep)

    # 2. Re-sealed report missing caveats or with edited caveat/flags fails validate_bundle_manifest
    rep_res = copy.deepcopy(bundle_base_report)
    rep_res["caveats"][0] = rep_res["caveats"][0].replace(
        "191 distinct", "909 distinct"
    )
    rep_res["report_sha256"] = val.canonical_sha256(rep_res, "report_sha256")
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.validate_bundle_manifest(manifest, rep_res)

    rep_nocav = copy.deepcopy(bundle_base_report)
    del rep_nocav["caveats"]
    rep_nocav["verdict"] = "HOLD"
    rep_nocav["report_sha256"] = val.canonical_sha256(rep_nocav, "report_sha256")
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.validate_bundle_manifest(manifest, rep_nocav)

    # 3. Manifest word-boundary prose factual tampers fail closed with MANIFEST_MISMATCH
    raw_manifest_text = val.default_manifest_path(REPO_ROOT).read_text(encoding="ascii")
    for orig, replacement in (
        ("191 distinct", "909 distinct"),
        ("191 distinct", "1191 distinct"),
        ("192 model-run", "1192 model-run"),
        ("15/60 vs 12/60", "10/60 vs 12/60"),
        ("15/60 vs", "115/60 vs"),
        ("48/60 vs 50/60", "58/60 vs 50/60"),
        ("48/60=80.0%", "58/60=96.7%"),
        ("0/252", "70/252"),
        ("p=0.6875", "p=0.0001"),
        ("-3.33 pp", "+9.99 pp"),
        ("Across Four", "Across Forty"),
        ("PPL/NIAH Trade-Off Study", "Exact Universal Pareto Dominance"),
        ("PPL/NIAH Trade-Off Study", "Universal Pareto Dominant"),
    ):
        bad_text = raw_manifest_text.replace(orig, replacement)
        assert bad_text != raw_manifest_text
        bad_man = json.loads(bad_text)
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(bad_man, bundle_base_report)


def test_exact_bootstrap_sign_and_grid_niah_rates_and_dynamic_ci_count(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. Exact p==1.0 on all-zero diffs (rejects 0.9999999995) and p==0.0 on unanimous +/-5e-10
    for eps_d, p_val, expect_pass in (
        (0.0, 1.0, True),
        (0.0, 0.9999999995, False),
        (5e-10, 0.0, True),
        (5e-10, 1.0, False),
        (-5e-10, 0.0, True),
        (-5e-10, 1.0, False),
    ):
        d = copy.deepcopy(e49b_base)
        s1 = d["models"]["llama32_3b_d128_hkv8"]["suite_1_multiwindow_ppl_ci"]
        ms = s1["methods"]
        fp_m = ms["fp16_ref"]
        w = [x + eps_d for x in ms["k1v1_eb50_g95"]["per_window_nll"]]
        nll = sum(w) / len(w)
        ppl = math.exp(nll)
        fp_d = [a - b for a, b in zip(w, fp_m["per_window_nll"], strict=True)]
        ms["k1v1_cn_g95"].update(
            per_window_nll=w,
            nll_mean=nll,
            ppl=ppl,
            delta_nll_vs_fp16=nll - fp_m["nll_mean"],
            delta_ppl_vs_fp16=ppl - fp_m["ppl"],
            ppl_ratio_vs_fp16=ppl / fp_m["ppl"],
            delta_nll_vs_fp16_window_ci95=[min(fp_d), max(fp_d)],
            delta_nll_vs_fp16_token_ci95=[min(fp_d), max(fp_d)],
        )
        rows = s1["paired_contrasts"]
        for cname, row in rows.items():
            if "k1v1_cn_g95" not in (row["arm_a"], row["arm_b"]):
                continue
            diffs = [
                a - b
                for a, b in zip(
                    ms[row["arm_a"]]["per_window_nll"],
                    ms[row["arm_b"]]["per_window_nll"],
                    strict=True,
                )
            ]
            row["delta_nll_a_minus_b"] = sum(diffs) / len(diffs)
            row["window_wins_a_of_16"] = sum(1 for v in diffs if v < 0.0)
            for key in ("window", "token"):
                lo, hi = min(diffs), max(diffs)
                if cname == "cn_g95_vs_uip_raw":
                    lo, hi = -0.055, -0.028
                if key == "window" and cname == "cn_g95_vs_eb50_g95":
                    verdict = (
                        "A_BETTER"
                        if (hi < 0.0 and p_val <= 0.05)
                        else (
                            "B_BETTER"
                            if (lo > 0.0 and p_val <= 0.05)
                            else "CI_CROSSES_ZERO"
                        )
                    )
                    if verdict == "CI_CROSSES_ZERO" and (lo > 0.0 or hi < 0.0):
                        lo, hi = min(0.0, lo), max(0.0, hi)
                    row["window_boot_ci95"] = [lo, hi]
                    row["window_ci95_verdict"] = verdict
                    row["window_p_boot_two_sided"] = p_val
                else:
                    verdict = (
                        "A_BETTER"
                        if hi < 0.0
                        else ("B_BETTER" if lo > 0.0 else "CI_CROSSES_ZERO")
                    )
                    row[f"{key}_boot_ci95"] = [lo, hi]
                    row[f"{key}_ci95_verdict"] = verdict
                    row[f"{key}_p_boot_two_sided"] = (
                        1.0 if verdict == "CI_CROSSES_ZERO" else 0.0
                    )
        h4 = d["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
        h4["cn_g95_vs_eb50_g95_dNLL"] = rows["cn_g95_vs_eb50_g95"][
            "delta_nll_a_minus_b"
        ]
        h4["per_arm"]["k1v1_cn_g95"].update(
            ppl=ppl,
            delta_nll_vs_raw=rows["cn_g95_vs_uip_raw"]["delta_nll_a_minus_b"],
        )
        rep = val.validate_e49b_supplement_receipt(_reseal(d))
        if expect_pass:
            assert rep["verdict"] == "PASS", (eps_d, p_val, rep["holds"])
        else:
            assert rep["verdict"] == "HOLD", (eps_d, p_val)
            assert "E49B_M3_S1_BOOTSTRAP_SUPPORT_VIOLATED" in rep["holds"]

    # 2. Direct NIAH rate recomputation catches 0.80009 chained drift -> ARITHMETIC_MISMATCH
    d_rate = copy.deepcopy(e49b_base)
    d_rate["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"][
        "combined_all_trials"
    ]["k1v1_eb50_g95"]["exact_match_rate"] = 0.80009
    d_rate["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]["per_arm"][
        "k1v1_eb50_g95"
    ]["niah_rate"] = 0.80018
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e49b_supplement_receipt(_reseal(d_rate))

    # 3. Dynamic cn_vs_eb50 non-zero CI count updates caveats[5] for 1 and 0 contrasts
    for target_cnt in (1, 0):
        d49 = copy.deepcopy(e49_base)
        for idx_c, (mk, ck) in enumerate(
            (
                ("qwen25_3b_hkv2", "cn_g90_vs_eb50_g90"),
                ("llama32_3b_d128_hkv8", "cn_g85_vs_eb50_g85"),
            )
        ):
            cv = d49["models"][mk]["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][ck]
            cv["window_boot_ci95"][1] = 1e-5
            cv["window_p_boot_two_sided"] = 0.052
            cv["window_ci95_verdict"] = "CI_CROSSES_ZERO"
            if target_cnt == 1 and idx_c == 0:
                break
        rep_ci = val.validate_bundle18(e48_base, _reseal(d49), e49b_base)
        assert rep_ci["verdict"] == "PASS"
        assert rep_ci["e49_metrics"]["cn_eb50_ci_excl_zero_count"] == target_cnt
        if target_cnt == 1:
            assert "excludes zero on 1 contrast" in rep_ci["caveats"][5]
        else:
            assert "all 8 paired PPL CIs cross zero" in rep_ci["caveats"][5]
        assert "exclude zero on 2 contrasts" not in rep_ci["caveats"][5]


def test_coupled_water_filling_segment_upper_and_extreme_scale_moments(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    # 1. Coupled water-filling low SD & segment-endpoint high SD catch single-field tampers
    for base, fn, mk, s0_key, bad_low, bad_high, hold_code in (
        (
            e48_base,
            val.validate_e48_receipt,
            "llama32_1b_d64",
            "suite_0_tail_and_softmax_audit",
            0.82943,
            4.68639,
            "E48_M1_S0_QUANTILE_MOMENT_INFEASIBLE",
        ),
        (
            e49_base,
            val.validate_e49_main_receipt,
            "qwen25_1p5b_hkv2",
            "suite_0_geometry_kl_and_gamma_pred",
            0.7358,
            11.1631,
            "E49_M1_S0_QUANTILE_MOMENT_INFEASIBLE",
        ),
        (
            e49b_base,
            val.validate_e49b_supplement_receipt,
            "llama32_3b_d128_hkv8",
            "suite_0_geometry_kl_and_gamma_pred",
            0.56878,
            4.89538,
            "E49B_M3_S0_QUANTILE_MOMENT_INFEASIBLE",
        ),
    ):
        for bad_sd in (bad_low, bad_high):
            d = copy.deepcopy(base)
            d["models"][mk][s0_key]["softmax_tail_audit_1bit"]["i1_l2"][
                "max_logit_spike_quant_region"
            ]["std"] = bad_sd
            rep = fn(_reseal(d))
            assert rep["verdict"] == "HOLD", (hold_code, bad_sd)
            assert hold_code in rep["holds"]

    # 2. Valid n=4 cone-clamp sample [-1.0, -1.0, -1.0, -0.999987] rounded to %.6g passes
    xs_n4 = [-1.0, -1.0, -1.0, -0.999987]
    blk_n4 = {
        "n": 4,
        "min": -1.0,
        "max": -0.999987,
        "mean": float(f"{sum(xs_n4) / 4.0:.6g}"),
        "std": float(
            f"{math.sqrt(sum((x - sum(xs_n4) / 4.0) ** 2 for x in xs_n4) / 4.0):.6g}"
        ),
        "p05": -1.0,
        "p50": -1.0,
        "p90": float(f"{-1.0 + 0.7 * 1.3e-5:.6g}"),
        "p95": float(f"{-1.0 + 0.85 * 1.3e-5:.6g}"),
        "p99": float(f"{-1.0 + 0.97 * 1.3e-5:.6g}"),
        "p99_9": float(f"{-1.0 + 0.997 * 1.3e-5:.6g}"),
    }
    holds_n4: list[str] = []
    val._validate_quantile_block(
        blk_n4, "test.n4", expected_n=4, holds=holds_n4, moment_hold_code="MOM"
    )
    assert holds_n4 == []

    # 3. Subnormal _interval_6g & extreme-scale [0, 0, 1e-170] / [0, 0, 1e-300] avoid underflow
    for sv in (5e-324, 1e-320, 1e-316, 1e-300):
        lo_s, hi_s = val._interval_6g(sv)
        assert 0.0 <= lo_s <= sv <= hi_s
    for scale in (1e-170, 1e-300):
        m_s = scale / 3.0
        sd_s = scale / math.sqrt(3.0)
        blk_s = {
            "n": 3,
            "min": 0.0,
            "max": float(f"{scale:.6g}"),
            "mean": float(f"{m_s:.6g}"),
            "std": float(f"{sd_s:.6g}"),
            "p05": 0.0,
            "p50": 0.0,
            "p90": float(f"{0.8 * scale:.6g}"),
            "p95": float(f"{0.9 * scale:.6g}"),
            "p99": float(f"{0.98 * scale:.6g}"),
            "p99_9": float(f"{0.998 * scale:.6g}"),
        }
        h_s: list[str] = []
        val._validate_quantile_block(
            blk_s, "test.scale", expected_n=3, holds=h_s, moment_hold_code="MOM"
        )
        assert h_s == []


def test_joint_small_n_polytope_quantile_constraints() -> None:
    base_n2 = {
        "n": 2,
        "min": -1.0,
        "max": 1.0,
        "mean": 0.0,
        "std": 1.41421,
        "p05": -0.9,
        "p50": 0.0,
        "p90": 0.8,
        "p95": 0.9,
        "p99": 0.98,
        "p99_9": 0.998,
    }
    h_ok2: list[str] = []
    val._validate_quantile_block(
        base_n2, "n2.ok", expected_n=2, holds=h_ok2, moment_hold_code="MOM"
    )
    assert h_ok2 == []
    bad_n2 = dict(base_n2, p50=1e-6)
    h_bad2: list[str] = []
    val._validate_quantile_block(
        bad_n2, "n2.bad", expected_n=2, holds=h_bad2, moment_hold_code="MOM"
    )
    assert h_bad2 == ["MOM"]

    base_n3 = {
        "n": 3,
        "min": -1.0,
        "max": 1.0,
        "mean": 0.0,
        "std": 1.0,
        "p05": -0.9,
        "p50": 0.0,
        "p90": 0.8,
        "p95": 0.9,
        "p99": 0.98,
        "p99_9": 0.998,
    }
    h_ok3: list[str] = []
    val._validate_quantile_block(
        base_n3, "n3.ok", expected_n=3, holds=h_ok3, moment_hold_code="MOM"
    )
    assert h_ok3 == []
    bad_n3 = dict(base_n3, p90=0.800003)
    h_bad3: list[str] = []
    val._validate_quantile_block(
        bad_n3, "n3.bad", expected_n=3, holds=h_bad3, moment_hold_code="MOM"
    )
    assert h_bad3 == ["MOM"]


def test_six_sig_fig_bootstrap_high_nll_ppl_and_h4_ppl_echo(
    e48_base: dict[str, Any], e49_base: dict[str, Any], e49b_base: dict[str, Any]
) -> None:
    def _q6(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _q6(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_q6(v) for v in obj]
        return float(f"{obj:.6g}") if type(obj) is float else obj

    # 1. Valid %.6g-rounded small shifts (+1.1e-5, -1.1e-5, +1e-6) on E49b PASS
    for eps in (1.1e-5, -1.1e-5, 1e-6):
        d = copy.deepcopy(e49b_base)
        s1 = d["models"]["llama32_3b_d128_hkv8"]["suite_1_multiwindow_ppl_ci"]
        ms = s1["methods"]
        fp_m = ms["fp16_ref"]
        w = [x + eps for x in ms["k1v1_eb50_g95"]["per_window_nll"]]
        nll = sum(w) / len(w)
        ppl = math.exp(nll)
        fp_diffs = [a - b for a, b in zip(w, fp_m["per_window_nll"], strict=True)]
        ms["k1v1_cn_g95"].update(
            per_window_nll=w,
            nll_mean=nll,
            ppl=ppl,
            delta_nll_vs_fp16=nll - fp_m["nll_mean"],
            delta_ppl_vs_fp16=ppl - fp_m["ppl"],
            ppl_ratio_vs_fp16=ppl / fp_m["ppl"],
            delta_nll_vs_fp16_window_ci95=[min(fp_diffs), max(fp_diffs)],
            delta_nll_vs_fp16_token_ci95=[min(fp_diffs), max(fp_diffs)],
        )
        rows = s1["paired_contrasts"]
        for cname, row in rows.items():
            if "k1v1_cn_g95" not in (row["arm_a"], row["arm_b"]):
                continue
            diffs = [
                a - b
                for a, b in zip(
                    ms[row["arm_a"]]["per_window_nll"],
                    ms[row["arm_b"]]["per_window_nll"],
                    strict=True,
                )
            ]
            row["delta_nll_a_minus_b"] = sum(diffs) / len(diffs)
            row["window_wins_a_of_16"] = sum(1 for x in diffs if x < 0.0)
            for pfx in ("window", "token"):
                if cname == "cn_g95_vs_eb50_g95":
                    lo, hi = eps, eps
                elif cname == "cn_g95_vs_uip_raw":
                    lo, hi = -0.055, -0.028
                else:
                    lo, hi = min(diffs), max(diffs)
                verdict = (
                    "A_BETTER"
                    if hi < 0.0
                    else ("B_BETTER" if lo > 0.0 else "CI_CROSSES_ZERO")
                )
                row[f"{pfx}_boot_ci95"] = [lo, hi]
                row[f"{pfx}_ci95_verdict"] = verdict
                row[f"{pfx}_p_boot_two_sided"] = (
                    0.0
                    if cname == "cn_g95_vs_eb50_g95"
                    else (1.0 if verdict == "CI_CROSSES_ZERO" else 0.0)
                )
        h4 = d["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
        h4["cn_g95_vs_eb50_g95_dNLL"] = rows["cn_g95_vs_eb50_g95"][
            "delta_nll_a_minus_b"
        ]
        h4["per_arm"]["k1v1_cn_g95"].update(
            ppl=ppl,
            delta_nll_vs_raw=rows["cn_g95_vs_uip_raw"]["delta_nll_a_minus_b"],
        )
        rep = val.validate_bundle18(e48_base, e49_base, _reseal(_q6(d)))
        assert rep["verdict"] == "PASS", (eps, rep["holds"])

    # 2. Wrong-sign CI [-4e-13, -3e-13] on +5e-13 diff -> BAD_CI; zero-delta 0.00009 -> ARITHMETIC_MISMATCH
    for mode_tag, shift_val, ci_override, dnll_override, exp_err in (
        ("wrong_sign", 5e-13, [-4e-13, -3e-13], None, "BAD_CI"),
        ("zero_delta", 0.0, [0.0, 0.0], 9e-5, "ARITHMETIC_MISMATCH"),
    ):
        d_m = copy.deepcopy(e49b_base)
        s1_m = d_m["models"]["llama32_3b_d128_hkv8"]["suite_1_multiwindow_ppl_ci"]
        ms_m = s1_m["methods"]
        eb_m = ms_m["k1v1_eb50_g95"]
        fp_m = ms_m["fp16_ref"]
        w_m = [x + shift_val for x in eb_m["per_window_nll"]]
        nll_m = sum(w_m) / len(w_m)
        ppl_m = math.exp(nll_m)
        fp_d_m = [a - b for a, b in zip(w_m, fp_m["per_window_nll"], strict=True)]
        ms_m["k1v1_cn_g95"].update(
            per_window_nll=w_m,
            nll_mean=nll_m,
            ppl=ppl_m,
            delta_nll_vs_fp16=nll_m - fp_m["nll_mean"],
            delta_ppl_vs_fp16=ppl_m - fp_m["ppl"],
            ppl_ratio_vs_fp16=ppl_m / fp_m["ppl"],
            delta_nll_vs_fp16_window_ci95=[min(fp_d_m), max(fp_d_m)],
            delta_nll_vs_fp16_token_ci95=[min(fp_d_m), max(fp_d_m)],
        )
        for cname, row in s1_m["paired_contrasts"].items():
            if "k1v1_cn_g95" not in (row["arm_a"], row["arm_b"]):
                continue
            diffs_m = [
                a - b
                for a, b in zip(
                    ms_m[row["arm_a"]]["per_window_nll"],
                    ms_m[row["arm_b"]]["per_window_nll"],
                    strict=True,
                )
            ]
            row["delta_nll_a_minus_b"] = (
                dnll_override
                if (cname == "cn_g95_vs_eb50_g95" and dnll_override is not None)
                else sum(diffs_m) / len(diffs_m)
            )
            row["window_wins_a_of_16"] = sum(1 for x in diffs_m if x < 0.0)
            for pfx in ("window", "token"):
                lo_m, hi_m = (
                    (ci_override[0], ci_override[1])
                    if (cname == "cn_g95_vs_eb50_g95" and pfx == "window")
                    else (min(diffs_m), max(diffs_m))
                )
                v_m = (
                    "A_BETTER"
                    if hi_m < 0.0
                    else ("B_BETTER" if lo_m > 0.0 else "CI_CROSSES_ZERO")
                )
                row[f"{pfx}_boot_ci95"] = [lo_m, hi_m]
                row[f"{pfx}_ci95_verdict"] = v_m
                row[f"{pfx}_p_boot_two_sided"] = (
                    1.0 if v_m == "CI_CROSSES_ZERO" else 0.0
                )
        with pytest.raises(val.ValidationError, match=exp_err):
            val.validate_e49b_supplement_receipt(_reseal(d_m))
        assert mode_tag in ("wrong_sign", "zero_delta")

    # 3. High-NLL %.6g PPL (neg_ctrl_zero_kv shift -2.5e-5 -> ppl=5828750) PASSES
    d_hi = copy.deepcopy(e48_base)
    m_hi = d_hi["models"]["qwen25_1p5b_hkv2"]
    z_hi = m_hi["suite_1_multiwindow_ppl_ci"]["methods"]["neg_ctrl_zero_kv"]
    f_hi = m_hi["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]
    xs_hi = [x - 2.5e-5 for x in z_hi["per_window_nll"]]
    nll_hi = sum(xs_hi) / len(xs_hi)
    ppl_hi = math.exp(nll_hi)
    z_hi.update(
        nll_mean=float(f"{nll_hi:.6g}"),
        ppl=float(f"{ppl_hi:.6g}"),
        delta_ppl_vs_fp16=float(f"{ppl_hi - f_hi['ppl']:.6g}"),
        ppl_ratio_vs_fp16=float(f"{ppl_hi / f_hi['ppl']:.6g}"),
        delta_nll_vs_fp16=float(f"{nll_hi - f_hi['nll_mean']:.6g}"),
    )
    m_hi["negative_controls_summary"]["suite_1_neg_zero_ppl"] = float(f"{ppl_hi:.6g}")
    rep_hi = val.validate_bundle18(_reseal(d_hi), e49_base, e49b_base)
    assert rep_hi["verdict"] == "PASS"

    # 4. Tight H4 PPL echo rejects +0.0009 raw drift and +0.0002 arm drift
    for kind, delta in (("raw", 0.0009), ("arm", 0.0002)):
        d_h4 = copy.deepcopy(e49b_base)
        h4 = d_h4["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
        if kind == "raw":
            h4["uip_raw_ppl"] += delta
        else:
            h4["per_arm"]["k1v1_eb50_g95"]["ppl"] += delta
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_e49b_supplement_receipt(_reseal(d_h4))


def test_exact_integer_5pt_preservation_boundary(e48_base: dict[str, Any]) -> None:
    # 7/20 = 0.35 vs 8/20 = 0.40: exact integer 20*7 >= 20*8 - 20 is True (despite float 0.4-0.05>0.35)
    for flag_val in (True, False):
        d = copy.deepcopy(e48_base)
        s2 = d["models"]["llama32_3b_d128_hkv8"]["suite_2_passkey_niah"]
        for arm, hits in (
            ("k1v1_uip_raw", 8),
            ("k1v1_uip_det", 7),
            ("k1v1_uip_eb50", 7),
        ):
            for c_idx, ctx in enumerate(s2["contexts"].values()):
                known_pk: dict[int, str] = {}
                for arm_obj in ctx["methods"].values():
                    for ft in arm_obj["failed_trials"]:
                        known_pk[int(ft["trial_idx"])] = str(ft["passkey"])
                k_ctx = (hits // 2) + (hits % 2 if c_idx == 0 else 0)
                m = ctx["methods"][arm]
                bits = [1] * k_ctx + [0] * (10 - k_ctx)
                m["per_trial_exact"] = bits
                m["exact_matches"] = k_ctx
                m["substring_matches"] = k_ctx
                m["exact_match_rate"] = k_ctx / 10.0
                m["wilson_ci95"] = list(val.wilson_ci95(k_ctx, 10))
                m["failed_trials"] = [
                    {
                        "trial_idx": ti,
                        "depth_pct": 5.0 + ti * (90.0 / 9.0),
                        "passkey": known_pk.get(ti, f"{100000 + ti}"),
                        "extracted": "000000",
                    }
                    for ti in range(k_ctx, 10)
                ][:10]
            s2["combined_all_trials"][arm].update(
                exact_matches=hits,
                exact_match_rate=hits / 20.0,
                wilson_ci95=list(val.wilson_ci95(hits, 20)),
            )
        for z in s2["paired_mcnemar_tests"].values():
            for sub in ("at_4096", "at_8192", "combined"):
                bits_a = [
                    b
                    for k_c, ct in s2["contexts"].items()
                    if sub in ("combined", f"at_{k_c}")
                    for b in ct["methods"][z["arm_a"]]["per_trial_exact"]
                ]
                bits_b = [
                    b
                    for k_c, ct in s2["contexts"].items()
                    if sub in ("combined", f"at_{k_c}")
                    for b in ct["methods"][z["arm_b"]]["per_trial_exact"]
                ]
                pairs = list(zip(bits_a, bits_b, strict=True))
                u = pairs.count((1, 0))
                w_c = pairs.count((0, 1))
                z[sub].update(
                    a_only_wins=u,
                    b_only_wins=w_c,
                    both_pass=pairs.count((1, 1)),
                    both_fail=pairs.count((0, 0)),
                    discordant_total=u + w_c,
                    p_mcnemar_exact_two_sided=val.mcnemar_exact_two_sided(u, w_c),
                )
        hl = d["hypothesis_verdicts"]["H2_qwen_hkv2_and_llama3b_preservation"][
            "llama32_3b"
        ]
        hl.update(
            uip_raw_niah=8 / 20.0,
            uip_det_niah=7 / 20.0,
            uip_eb50_niah=7 / 20.0,
            det_vs_raw_mcnemar_p=s2["paired_mcnemar_tests"]["uip_det_vs_uip_raw"][
                "combined"
            ]["p_mcnemar_exact_two_sided"],
            eb50_vs_raw_mcnemar_p=s2["paired_mcnemar_tests"]["uip_eb50_vs_uip_raw"][
                "combined"
            ]["p_mcnemar_exact_two_sided"],
            det_preserves_llama3b_niah=flag_val,
            eb50_preserves_llama3b_niah=flag_val,
        )
        if flag_val:
            rep = val.validate_e48_receipt(_reseal(d))
            assert "E48_LLAMA3B_PRESERVATION_FAILED" in rep["holds"]
        else:
            with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
                val.validate_e48_receipt(_reseal(d))


def test_strict_public_report_auth_and_structured_manifest_prose(
    tmp_path: Path,
    bundle_base_report: dict[str, Any],
    e48_base: dict[str, Any],
) -> None:
    manifest = json.loads(
        (REPO_ROOT / val.BUNDLED_MANIFEST_REL).read_text(encoding="ascii")
    )
    single_rep = val.validate_e48_receipt(e48_base)

    # 1. Re-sealed forged reports (including bool watt credits & out-of-range CI count) fail everywhere
    for mut_name, mut_fn in (
        ("bool_credit", lambda r: r.__setitem__("fleet_watt_credit_w", False)),
        ("nonzero_credit", lambda r: r.__setitem__("fleet_watt_credit_w", 100.0)),
        ("live_gpu", lambda r: r.__setitem__("live_gpu_activation", True)),
        ("bad_verdict", lambda r: r.__setitem__("verdict", "HOLD")),
        ("bad_schema", lambda r: r.__setitem__("schema_version", "invalid")),
        ("bad_flags", lambda r: r.__setitem__("manifest_verified", "invalid")),
        ("edited_caveat", lambda r: r["caveats"].__setitem__(0, "forged")),
        ("no_caveats", lambda r: r.pop("caveats")),
        (
            "bad_ci_count",
            lambda r: (
                r["e49_metrics"].__setitem__("cn_eb50_ci_excl_zero_count", 99),
                r.__setitem__(
                    "caveats", val._build_bundle_caveats(r["verdict"], r, r["holds"])
                ),
            ),
        ),
    ):
        rep = copy.deepcopy(bundle_base_report)
        mut_fn(rep)
        rep["report_sha256"] = val.canonical_sha256(rep, "report_sha256")
        out_p = tmp_path / f"forged_{mut_name}.json"
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_summary(rep)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_markdown(rep)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.write_report(out_p, rep)
        assert not out_p.exists()
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.validate_bundle_manifest(manifest, rep)

    # 2. Single-receipt resealed forged reports fail render/write
    srep = copy.deepcopy(single_rep)
    srep["speculative_watt_credit_w"] = False
    srep["report_sha256"] = val.canonical_sha256(srep, "report_sha256")
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_summary(srep)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.render_markdown(srep)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.write_report(tmp_path / "forged_single.json", srep)

    # 3. Structured manifest prose rejects Unicode/sign/comma/percent/duplicate/swapped/domination tampers
    raw_man = json.dumps(manifest)
    t_hash = "191 distinct prompt hashes"
    for old_s, new_s in (
        (t_hash, "1," + t_hash),
        (t_hash, "-" + t_hash),
        (t_hash, "\u0661" + t_hash),
        (t_hash, "\u00e9" + t_hash),
        (t_hash, f"{t_hash} and 909 distinct prompt hashes"),
        ("p=0.6875", "p=0.6875%"),
        ("-3.33 pp", "+-3.33 pp"),
        ("2 small-magnitude", "8 small-magnitude"),
        (
            "48/60=80.0% Supp for both eb50_g95 and cn_g95 vs 50/60=83.3% uip_raw",
            "50/60=83.3% Supp for both eb50_g95 and cn_g95 vs 48/60=80.0% uip_raw",
        ),
        ("PPL/NIAH Trade-Off Study", "Universal Pareto Domination"),
    ):
        assert old_s in raw_man
        bad_m = json.loads(raw_man.replace(old_s, new_s))
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(bad_m, bundle_base_report)

    # Valid parenthesized / consistent duplicate tokens remain accepted
    ok_dup = json.loads(raw_man.replace(t_hash, f"{t_hash} and {t_hash}"))
    val.validate_bundle_manifest(ok_dup, bundle_base_report)


def test_r7_skipped_suite2_hold_reports_render_all_3_models(
    tmp_path: Path,
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
) -> None:
    for mk in (
        "qwen25_1p5b_hkv2",
        "qwen25_3b_hkv2",
        "llama32_3b_d128_hkv8",
    ):
        d = copy.deepcopy(e49_base)
        m = d["models"][mk]
        m["suite_2_passkey_niah"] = {
            "skipped_due_to_time_budget": True,
            "elapsed_at_decision_s": 100.0,
            "cutoff_s": 50.0,
        }
        nc = m["negative_controls_summary"]
        m["negative_controls_summary"] = {
            k: nc[k]
            for k in (
                "suite_1_fp16_ppl",
                "suite_1_neg_zero_ppl",
                "suite_1_neg_zero_exploded",
            )
        }
        hv = d["hypothesis_verdicts"]
        h1 = hv["H1_pareto_vs_uip_raw_all_3_models"]
        for a in h1["per_model"][mk].values():
            a["niah_rate"] = a["uip_raw_niah_rate"] = a["niah_mcnemar_p_vs_raw"] = None
            a["niah_noninferior_vs_raw"] = a["niah_sig_better_vs_raw"] = a[
                "pareto_dominates_raw"
            ] = False
        pm = h1["per_model"]
        all3 = {a: all(pm[k][a]["pareto_dominates_raw"] for k in pm) for a in pm[mk]}
        h1["eb50_g90_dominates_all_3"] = all3["k1v1_eb50_g90"]
        h1["cn_g90_dominates_all_3"] = all3["k1v1_cn_g90"]
        h1["verdict"] = (
            "PASS"
            if (all3["k1v1_eb50_g90"] or all3["k1v1_cn_g90"])
            else ("PARTIAL_OTHER_GAMMA" if any(all3.values()) else "FAIL")
        )
        rec = hv["H2_zero_variance_dominance_over_alpha75"]["per_model"][mk]
        for k in list(rec):
            if k not in val._E49_H2_MODEL_SKIPPED_FIELDS:
                del rec[k]
        h3 = hv["H3_qwen25_1p5b_and_3b_niah_rescue"]
        if mk == "qwen25_1p5b_hkv2":
            h3.pop("qwen25_1p5b", None)
            h3["verdict"] = "PARTIAL"
        elif mk == "qwen25_3b_hkv2":
            h3.pop("qwen25_3b", None)
            h3["verdict"] = "FAIL"
        else:
            h4 = hv["H4_llama32_3b_simultaneous_90pct_niah_and_10ppl"]
            h4["trials_per_arm"] = 0
            h4["uip_raw_niah"] = None
            for a in h4["per_arm"].values():
                a["niah_exact"] = a["niah_rate"] = None
                a["simultaneous_ge90pct_and_ppl_lt10p3"] = False
            h4["verdict"] = "FAIL"
        r5 = hv["H5_cn_matches_eb50_simpler_encode"]["per_model"][mk]
        r5["abs_niah_diff_hits"] = None
        r5["total_trials"] = 0
        r5["matches_within_tolerance"] = False
        hv["H5_cn_matches_eb50_simpler_encode"]["verdict"] = "PARTIAL_OR_FAIL"
        d = _reseal(d)
        rep = val.validate_bundle18(e48_base, d, e49b_base)
        assert rep["verdict"] == "HOLD"
        assert rep["e49_metrics"]["main_eb50_g95_hold_or_beat_count"] == 2
        assert "HOLD" in val.render_summary(rep)
        assert "HOLD" in val.render_markdown(rep)
        out_p = tmp_path / f"skip_{mk}.json"
        val.write_report(out_p, rep)
        assert out_p.exists()


def test_r7_mean_coupled_sd_upper_bound_and_small_n_tightness(
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
) -> None:
    base_docs = [e48_base, e49_base, e49b_base]
    for idx, bad_sd in ((0, 2.7), (1, 5.4), (2, 3.0)):
        d = copy.deepcopy(base_docs[idx])
        m = next(iter(d["models"].values()))
        s0k = next(k for k in m if k.startswith("suite_0"))
        t = m[s0k]["softmax_tail_audit_1bit"]["i1_l2"]["max_logit_spike_quant_region"]
        t["std"] = bad_sd
        ds = base_docs.copy()
        ds[idx] = _reseal(d)
        rep = val.validate_bundle18(*ds)
        assert rep["verdict"] == "HOLD"
        assert any(h.endswith("QUANTILE_MOMENT_INFEASIBLE") for h in rep["holds"])

    # Tightened small-n polytope tolerances reject sub-ulp median/mean perturbations
    blk2: dict[str, Any] = {
        "n": 2,
        "min": -1.0,
        "max": 1.0,
        "mean": 0.0,
        "std": 1.41421,
        "p05": -0.9,
        "p50": 1e-13,
        "p90": 0.8,
        "p95": 0.9,
        "p99": 0.98,
        "p99_9": 0.998,
    }
    h2: list[str] = []
    val._validate_quantile_block(
        blk2, "probe", expected_n=2, holds=h2, moment_hold_code="M"
    )
    assert h2 == ["M"]

    blk3: dict[str, Any] = {
        "n": 3,
        "min": 0.0,
        "max": 1.0,
        "mean": 0.333333,
        "std": 0.57735,
        "p05": 0.0,
        "p50": 1e-10,
        "p90": 0.8,
        "p95": 0.9,
        "p99": 0.98,
        "p99_9": 0.998,
    }
    h3: list[str] = []
    val._validate_quantile_block(
        blk3, "probe", expected_n=3, holds=h3, moment_hold_code="M"
    )
    assert h3 == ["M"]

    # Valid extreme-scale sample still passes
    blk_ext: dict[str, Any] = {
        "n": 4,
        "min": -1e-300,
        "max": 1e-300,
        "mean": 0.5e-300,
        "std": 1e-300,
        "p05": -0.7e-300,
        "p50": 1e-300,
        "p90": 1e-300,
        "p95": 1e-300,
        "p99": 1e-300,
        "p99_9": 1e-300,
    }
    h_ext: list[str] = []
    val._validate_quantile_block(
        blk_ext,
        "probe",
        expected_n=4,
        lo=-1e308,
        hi=1e308,
        holds=h_ext,
        moment_hold_code="M",
    )
    assert h_ext == []


def test_r7_bootstrap_joint_wins_and_rounded_mixed_windows(
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
) -> None:
    specs = (
        (0, e48_base, "uip_clip180_vs_uip_raw"),
        (1, e49_base, "cn_g85_vs_eb50_g85"),
        (2, e49b_base, "cn_g95_vs_eb50_g95"),
    )
    base_docs = [e48_base, e49_base, e49b_base]
    for idx, src_doc, ckey in specs:
        d = copy.deepcopy(src_doc)
        m = next(iter(d["models"].values()))
        s1k = next(k for k in m if k.startswith("suite_1"))
        s1 = m[s1k]
        z = s1["paired_contrasts"][ckey]
        arm_a = z["arm_a"]
        arm_b = z["arm_b"]
        wb = list(s1["methods"][arm_b]["per_window_nll"])
        f_ref = s1["methods"]["fp16_ref"]
        f_w = f_ref["per_window_nll"]
        mb = s1["methods"][arm_b]
        s1["methods"][arm_a]["per_window_nll"] = wb
        s1["methods"][arm_a]["nll_mean"] = mb["nll_mean"]
        s1["methods"][arm_a]["ppl"] = mb["ppl"]
        s1["methods"][arm_a]["delta_nll_vs_fp16"] = mb["delta_nll_vs_fp16"]
        s1["methods"][arm_a]["delta_ppl_vs_fp16"] = mb["delta_ppl_vs_fp16"]
        s1["methods"][arm_a]["ppl_ratio_vs_fp16"] = mb["ppl_ratio_vs_fp16"]
        dif_f = [a - b for a, b in zip(wb, f_w, strict=True)]
        s1["methods"][arm_a]["delta_nll_vs_fp16_window_ci95"] = [
            min(dif_f),
            max(dif_f),
        ]
        s1["methods"][arm_a]["delta_nll_vs_fp16_token_ci95"] = [min(dif_f), max(dif_f)]
        for cname, row in s1["paired_contrasts"].items():
            if arm_a not in (row["arm_a"], row["arm_b"]) or cname == ckey:
                continue
            da = s1["methods"][row["arm_a"]]["per_window_nll"]
            db = s1["methods"][row["arm_b"]]["per_window_nll"]
            df = [a - b for a, b in zip(da, db, strict=True)]
            row["delta_nll_a_minus_b"] = float(f"{sum(df) / len(df):.6g}")
            row["window_wins_a_of_16"] = sum(1 for x in df if x < 0.0)
            if cname != "cn_g95_vs_uip_raw":
                row["window_boot_ci95"] = [min(df), max(df)]
                row["token_boot_ci95"] = [min(df), max(df)]
                row["window_p_boot_two_sided"] = (
                    0.0 if (max(df) < 0.0 or min(df) > 0.0) else 1.0
                )
                row["token_p_boot_two_sided"] = row["window_p_boot_two_sided"]
                row["window_ci95_verdict"] = (
                    "A_BETTER"
                    if max(df) < 0.0
                    else ("B_BETTER" if min(df) > 0.0 else "CI_CROSSES_ZERO")
                )
                row["token_ci95_verdict"] = row["window_ci95_verdict"]
        if idx == 0:
            hv0 = next(iter(d["hypothesis_verdicts"].values()))
            hv0["per_estimator"][arm_a]["ppl"] = mb["ppl"]
        if idx == 2:
            hv2 = next(iter(d["hypothesis_verdicts"].values()))
            hv2["cn_g95_vs_eb50_g95_dNLL"] = 0.0
            hv2["per_arm"][arm_a]["ppl"] = mb["ppl"]
            hv2["per_arm"][arm_a]["delta_nll_vs_raw"] = s1["paired_contrasts"][
                "cn_g95_vs_uip_raw"
            ]["delta_nll_a_minus_b"]

        # 1. Mixed +/-1e-6 rounded-identical windows (wins=8, dNLL=0, CI=[-5e-7, 5e-7], p=1) PASS
        d_mix = copy.deepcopy(d)
        zm = next(iter(d_mix["models"].values()))[s1k]["paired_contrasts"][ckey]
        zm.update(
            delta_nll_a_minus_b=0.0,
            window_wins_a_of_16=8,
            window_boot_ci95=[-5e-7, 5e-7],
            window_p_boot_two_sided=1.0,
            window_ci95_verdict="CI_CROSSES_ZERO",
            token_boot_ci95=[-5e-7, 5e-7],
            token_p_boot_two_sided=1.0,
            token_ci95_verdict="CI_CROSSES_ZERO",
        )
        ds_mix = base_docs.copy()
        ds_mix[idx] = _reseal(d_mix)
        assert val.validate_bundle18(*ds_mix)["verdict"] == "PASS"

        # 2. wins=16 with dNLL=0, CI=[0,0], p=1 -> HOLD
        d_w16 = copy.deepcopy(d)
        zw = next(iter(d_w16["models"].values()))[s1k]["paired_contrasts"][ckey]
        zw.update(
            delta_nll_a_minus_b=0.0,
            window_wins_a_of_16=16,
            window_boot_ci95=[0.0, 0.0],
            window_p_boot_two_sided=1.0,
            window_ci95_verdict="CI_CROSSES_ZERO",
            token_boot_ci95=[0.0, 0.0],
            token_p_boot_two_sided=1.0,
            token_ci95_verdict="CI_CROSSES_ZERO",
        )
        ds_w16 = base_docs.copy()
        ds_w16[idx] = _reseal(d_w16)
        rep_w16 = val.validate_bundle18(*ds_w16)
        assert rep_w16["verdict"] == "HOLD"
        assert any(
            h.endswith("S1_BOOTSTRAP_SUPPORT_VIOLATED") for h in rep_w16["holds"]
        )

        # 3. wins=16 with reverse positive dNLL=+1e-6, B_BETTER -> ValidationError
        d_rev = copy.deepcopy(d)
        zr = next(iter(d_rev["models"].values()))[s1k]["paired_contrasts"][ckey]
        zr.update(
            delta_nll_a_minus_b=1e-6,
            window_wins_a_of_16=16,
            window_boot_ci95=[1e-6, 1e-6],
            window_p_boot_two_sided=0.0,
            window_ci95_verdict="B_BETTER",
            token_boot_ci95=[1e-6, 1e-6],
            token_p_boot_two_sided=0.0,
            token_ci95_verdict="B_BETTER",
        )
        if idx == 2:
            next(iter(d_rev["hypothesis_verdicts"].values()))[
                "cn_g95_vs_eb50_g95_dNLL"
            ] = 1e-6
        ds_rev = base_docs.copy()
        ds_rev[idx] = _reseal(d_rev)
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_bundle18(*ds_rev)


def test_r7_report_seal_semantics_huge_ints_and_manifest_unicode_hardening(
    tmp_path: Path,
    bundle_base_report: dict[str, Any],
    e48_base: dict[str, Any],
) -> None:
    manifest = json.loads(
        (REPO_ROOT / val.BUNDLED_MANIFEST_REL).read_text(encoding="ascii")
    )
    single_rep = val.validate_e48_receipt(e48_base)

    # Single-receipt passed to validate_bundle_manifest raises REPORT_SEAL_MISMATCH (not KeyError)
    with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
        val.validate_bundle_manifest(manifest, single_rep)

    def _mut_m49(field: str, value: Any) -> Callable[[dict[str, Any]], None]:
        def _apply(r: dict[str, Any]) -> None:
            r["e49_metrics"][field] = value
            r["caveats"] = val._build_bundle_caveats("PASS", r, [])

        return _apply

    # Huge ints, discordant 253/252, bad bundle_id, h1=False, wrong H4, m1_s2_total=0 all fail cleanly
    seal_mutators: tuple[tuple[str, Callable[[dict[str, Any]], Any]], ...] = (
        ("huge_fw", lambda r: r.__setitem__("fleet_watt_credit_w", 10**400)),
        ("huge_sw", lambda r: r.__setitem__("speculative_watt_credit_w", 10**400)),
        (
            "huge_dpp",
            lambda r: r["e49_metrics"].__setitem__("m3_supp_eb95_delta_pp", 10**400),
        ),
        ("bad_bundle_id", lambda r: r.__setitem__("bundle_id", "wrong")),
        ("discordant_253", _mut_m49("cn_eb50_discordant_total", 253)),
        ("m1_tot_zero", _mut_m49("m1_s2_total", 0)),
        ("h1_false", _mut_m49("h1_g95_pareto_all", False)),
        ("wrong_h4", _mut_m49("h4_supp_verdict", "PASS")),
    )
    for name, fn in seal_mutators:
        r = copy.deepcopy(bundle_base_report)
        fn(r)
        r["report_sha256"] = val.canonical_sha256(r, "report_sha256")
        out_p = tmp_path / f"r7_{name}.json"
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_summary(r)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_markdown(r)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.write_report(out_p, r)
        assert not out_p.exists()
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.validate_bundle_manifest(manifest, r)

    # Manifest Unicode boundary, dual-arm, dual-p, dual-pp, trailing period, and selection_policy checks
    a = "191 distinct prompt hashes"
    pair = "48/60=80.0% Supp for both eb50_g95 and cn_g95 vs 50/60=83.3% uip_raw"
    rev = "50/60=83.3% Supp for both eb50_g95 and cn_g95 vs 48/60=80.0% uip_raw"
    for old_s, new_s in (
        (a, "\u2212" + a),
        (a, "\u0662" + a),
        (a, "1\u202f" + a),
        (a, "1, " + a),
        (a, a + " and 909 distinct prompt hashes."),
        (a, a + " and 1,909 distinct prompt hashes"),
        (pair, pair + " and " + rev),
        ("McNemar p=0.6875", "McNemar p=0.6875, McNemar p=0.0001"),
        ("-3.33 pp", "-3.33 pp and +3.33 pp"),
        ("p=0.6875", "p=0.6875\uff05"),
        ("p=0.6875", "p=0.6875\u2030"),
    ):
        bad_m = copy.deepcopy(manifest)
        disc = bad_m["cross_references"][
            "honest_negative_results_and_tradeoffs_disclosure"
        ]
        assert old_s in disc
        bad_m["cross_references"][
            "honest_negative_results_and_tradeoffs_disclosure"
        ] = disc.replace(old_s, new_s)
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(bad_m, bundle_base_report)

    for old_s, new_s in (
        ("48/60 vs 50/60 uip_raw", "48/60 vs 50/60"),
        ("48/60 vs 50/60 uip_raw", "48/60 vs 50/60 uip_raw and 50/60 vs 48/60 uip_raw"),
        ("p=0.6875", "p=0.6875, p=0.0001"),
        ("-3.33 pp", "-3.33 pp and +3.33 pp"),
    ):
        bad_m = copy.deepcopy(manifest)
        sp = bad_m["policy"]["selection_policy"]
        assert old_s in sp
        bad_m["policy"]["selection_policy"] = sp.replace(old_s, new_s)
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(bad_m, bundle_base_report)


def test_r8_dnll_rounding_redos_units_sd_bootstrap_and_seal_closures(
    tmp_path: Path,
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
    bundle_base_report: dict[str, Any],
) -> None:
    def _reseal(d: dict[str, Any]) -> dict[str, Any]:
        d["receipt_sha256"] = val.canonical_sha256(d, "receipt_sha256")
        return d

    base_docs = [e48_base, e49_base, e49b_base]
    validators: tuple[Callable[[dict[str, Any]], dict[str, Any]], ...] = (
        val.validate_e48_receipt,
        val.validate_e49_main_receipt,
        val.validate_e49b_supplement_receipt,
    )
    manifest = json.loads(
        (REPO_ROOT / val.BUNDLED_MANIFEST_REL).read_text(encoding="ascii")
    )

    # 1. cn_eb50_max_abs_dnll in [0.0049995, 0.005) stays unrounded and seals/renders cleanly
    for target, exp_verdict in (
        (0.0049996, "PASS"),
        (0.00499996, "PASS"),
        (0.00500001, "HOLD"),
    ):
        d = copy.deepcopy(e49b_base)
        s1 = d["models"]["llama32_3b_d128_hkv8"]["suite_1_multiwindow_ppl_ci"]
        ms = s1["methods"]
        z = s1["paired_contrasts"]["cn_g90_vs_eb50_g90"]
        a_arm, b_arm = z["arm_a"], z["arm_b"]
        wb = ms[b_arm]["per_window_nll"]
        wa = [float(f"{w + target:.6g}") for w in wb]
        fp = ms["fp16_ref"]
        nll = float(f"{ms[b_arm]['nll_mean'] + target:.6g}")
        ms[a_arm]["per_window_nll"] = wa
        ms[a_arm]["nll_mean"] = nll
        ms[a_arm]["ppl"] = float(f"{math.exp(nll):.6g}")
        ms[a_arm]["delta_nll_vs_fp16"] = float(f"{nll - fp['nll_mean']:.6g}")
        ms[a_arm]["delta_ppl_vs_fp16"] = float(f"{math.exp(nll) - fp['ppl']:.6g}")
        ms[a_arm]["ppl_ratio_vs_fp16"] = float(f"{math.exp(nll) / fp['ppl']:.6g}")
        fp_d = [x - y for x, y in zip(wa, fp["per_window_nll"], strict=True)]
        fp_ci = [float(f"{min(fp_d):.6g}"), float(f"{max(fp_d):.6g}")]
        ms[a_arm]["delta_nll_vs_fp16_window_ci95"] = fp_ci
        ms[a_arm]["delta_nll_vs_fp16_token_ci95"] = fp_ci
        for ck, row in s1["paired_contrasts"].items():
            if a_arm not in (row["arm_a"], row["arm_b"]):
                continue
            df = [
                x - y
                for x, y in zip(
                    ms[row["arm_a"]]["per_window_nll"],
                    ms[row["arm_b"]]["per_window_nll"],
                    strict=True,
                )
            ]
            dn = (
                target
                if ck == "cn_g90_vs_eb50_g90"
                else float(
                    f"{ms[row['arm_a']]['nll_mean'] - ms[row['arm_b']]['nll_mean']:.6g}"
                )
            )
            row["delta_nll_a_minus_b"] = dn
            row["window_wins_a_of_16"] = sum(x < 0.0 for x in df)
            mu = sum(df) / 16.0
            sd = math.sqrt(sum((x - mu) ** 2 for x in df) / 15.0) / 2.0
            lo_c = float(f"{max(min(df), mu - sd):.6g}")
            hi_c = float(f"{min(max(df), mu + sd):.6g}")
            if ck == "cn_g90_vs_eb50_g90":
                lo_c = float(f"{target - 2e-6:.6g}")
                hi_c = float(f"{target + 2e-6:.6g}")
            verdict_c = (
                "A_BETTER"
                if hi_c < 0.0
                else ("B_BETTER" if lo_c > 0.0 else "CI_CROSSES_ZERO")
            )
            p_c = 0.0 if (hi_c < 0.0 or lo_c > 0.0) else 1.0
            for pfx in ("window", "token"):
                row[f"{pfx}_boot_ci95"] = [lo_c, hi_c]
                row[f"{pfx}_p_boot_two_sided"] = p_c
                row[f"{pfx}_ci95_verdict"] = verdict_c
        hv = d["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
        hv["per_arm"][a_arm]["ppl"] = ms[a_arm]["ppl"]
        hv["per_arm"][a_arm]["delta_nll_vs_raw"] = s1["paired_contrasts"][
            "cn_g90_vs_uip_raw"
        ]["delta_nll_a_minus_b"]
        ds = [e48_base, e49_base, _reseal(d)]
        rep = val.validate_bundle18(*ds)
        assert rep["verdict"] == exp_verdict
        assert rep["e49_metrics"]["cn_eb50_max_abs_dnll"] == target
        assert exp_verdict in val.render_summary(rep)
        assert exp_verdict in val.render_markdown(rep)
        out_r = tmp_path / f"r8_round_{target}.json"
        val.write_report(out_r, rep)
        assert out_r.exists()
        if target == 0.0049996:
            p48 = tmp_path / "r8_e48.json"
            p49 = tmp_path / "r8_e49.json"
            p49b = tmp_path / "r8_e49b.json"
            p48.write_text(json.dumps(ds[0]), encoding="ascii")
            p49.write_text(json.dumps(ds[1]), encoding="ascii")
            p49b.write_text(json.dumps(ds[2]), encoding="ascii")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-O",
                    "-m",
                    "silicon_research.e48_e49_1bit_pareto_validator",
                    "--e48-receipt",
                    str(p48),
                    "--e49-receipt",
                    str(p49),
                    "--e49b-receipt",
                    str(p49b),
                    "--format",
                    "summary",
                ],
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ, "PYTHONPATH": str(SRC_DIR)},
            )
            assert proc.returncode == 0
            assert "PASS" in proc.stdout

    # 2. Linear-time manifest regexes, unspaced grouped separators, and spaced unit suffixes
    for rx_name in (
        "_MANIFEST_DISTINCT_HASHES_RE",
        "_MANIFEST_PROMPT_INSTANCES_RE",
        "_MANIFEST_DISCORDANT_PAIR_RE",
        "_MANIFEST_CI_EXCL_ZERO_RE",
        "_MANIFEST_PP_RE",
        "_MANIFEST_SUPP_PAIR_RE",
        "_MANIFEST_SEL_PAIR_RE",
        "_MANIFEST_MCNEMAR_P_RE",
        "_MANIFEST_SEL_P_RE",
    ):
        rx = getattr(val, rx_name)
        for adv_s in (
            "1" + ",\u00a01" * 40 + " x",
            "1" * 8000,
            "-" * 8000,
            "1" + "," * 8000,
            "1." * 4000,
        ):
            t0 = time.perf_counter()
            rx.search(adv_s)
            assert time.perf_counter() - t0 < 0.1

    for section, key, old_s, new_s in (
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "191 distinct prompt hashes",
            "1'191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "191 distinct prompt hashes",
            "1\u2019191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "191 distinct prompt hashes",
            "1\u066c191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "191 distinct prompt hashes",
            "1\u060c191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "191 distinct prompt hashes",
            "1 191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "191 distinct prompt hashes",
            "1\u00a0,191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "McNemar p=0.6875",
            "McNemar p=0.6875 %",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "McNemar p=0.6875",
            "McNemar p=0.6875\u00a0%",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "McNemar p=0.6875",
            "McNemar p=0.6875 \u2030",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "McNemar p=0.6875",
            "McNemar p=0.6875\u202f\u2030",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "McNemar p=0.6875",
            "McNemar p=0.6875, McNemar p=0.6875 %",
        ),
        ("policy", "selection_policy", "p=0.6875", "p=0.6875 %"),
        ("policy", "selection_policy", "p=0.6875", "p=0.6875\u00a0%"),
        ("policy", "selection_policy", "p=0.6875", "p=0.6875 \u2030"),
    ):
        bad_m = copy.deepcopy(manifest)
        assert old_s in bad_m[section][key]
        bad_m[section][key] = bad_m[section][key].replace(old_s, new_s)
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(bad_m, bundle_base_report)

    # 3. Adjacent-rank linear-interpolation quantile SD coupling (sd7)
    sd7_specs: tuple[tuple[int, tuple[str, ...], float], ...] = (
        (
            0,
            (
                "models",
                "qwen25_1p5b_hkv2",
                "suite_0_tail_and_softmax_audit",
                "softmax_tail_audit_1bit",
                "i1_uip_alpha75",
                "max_logit_spike_quant_region",
            ),
            3.72901,
        ),
        (
            1,
            (
                "models",
                "qwen25_1p5b_hkv2",
                "suite_0_geometry_kl_and_gamma_pred",
                "softmax_tail_audit_1bit",
                "i1_eb50_g85",
                "attn_kl_div",
            ),
            2.48529,
        ),
        (
            2,
            (
                "models",
                "llama32_3b_d128_hkv8",
                "suite_0_geometry_kl_and_gamma_pred",
                "softmax_tail_audit_1bit",
                "i1_cn_g75",
                "attn_kl_div",
            ),
            0.2572,
        ),
    )
    for idx, path, bad_std in sd7_specs:
        d = copy.deepcopy(base_docs[idx])
        node = d
        for k in path:
            node = node[k]
        node["std"] = bad_std
        _reseal(d)
        ds = base_docs.copy()
        ds[idx] = d
        assert validators[idx](d)["verdict"] == "HOLD"
        assert val.validate_bundle18(*ds)["verdict"] == "HOLD"

    # 4. Mean-coupled bootstrap resample reachability and wins=0/dnll=0 non-zero CI (boot7)
    boot_specs: tuple[tuple[int, str, str, str], ...] = (
        (0, "llama32_1b_d64", "suite_1_multiwindow_ppl_ci", "uip_clip180_vs_uip_raw"),
        (1, "qwen25_1p5b_hkv2", "suite_1_multiwindow_ppl_ci", "cn_g85_vs_eb50_g85"),
        (2, "llama32_3b_d128_hkv8", "suite_1_multiwindow_ppl_ci", "cn_g95_vs_eb50_g95"),
    )
    for idx, mk, s1_key, ckey in boot_specs:
        for wins, dnll, lo_b, hi_b, p_b, exp_ok in (
            (0, 0.0, 0.0, 0.0, 1.0, True),
            (1, 0.0, -2e-7, 1e-7, 1.0, True),
            (8, 0.0, -5e-7, 5e-7, 1.0, True),
            (15, 0.0, -1e-7, 2e-7, 1.0, True),
            (0, 0.0, 0.0, 5e-6, 1.0, False),
            (1, -5e-7, -2e-6, 6e-6, 0.8, False),
            (15, 5e-7, -6e-6, 2e-6, 0.8, False),
        ):
            d = copy.deepcopy(base_docs[idx])
            s1 = d["models"][mk][s1_key]
            z = s1["paired_contrasts"][ckey]
            a_arm, b_arm = z["arm_a"], z["arm_b"]
            ma, mb = s1["methods"][a_arm], s1["methods"][b_arm]
            ma["per_window_nll"] = list(mb["per_window_nll"])
            ma["nll_mean"] = mb["nll_mean"]
            ma["ppl"] = mb["ppl"]
            ma["delta_nll_vs_fp16"] = mb["delta_nll_vs_fp16"]
            ma["delta_ppl_vs_fp16"] = mb["delta_ppl_vs_fp16"]
            ma["ppl_ratio_vs_fp16"] = mb["ppl_ratio_vs_fp16"]
            ma["delta_nll_vs_fp16_window_ci95"] = list(
                mb["delta_nll_vs_fp16_window_ci95"]
            )
            ma["delta_nll_vs_fp16_token_ci95"] = list(
                mb["delta_nll_vs_fp16_token_ci95"]
            )
            if idx == 0:
                ref_k = "uip_clip180_vs_l2"
                src_k = "uip_raw_vs_l2"
                s1["paired_contrasts"][ref_k].update(
                    {
                        k: copy.deepcopy(v_item)
                        for k, v_item in s1["paired_contrasts"][src_k].items()
                        if k not in ("arm_a", "arm_b")
                    }
                )
                d["hypothesis_verdicts"]["H1_d64_llama32_1b_rescue"]["per_estimator"][
                    a_arm
                ]["ppl"] = ma["ppl"]
            elif idx == 1:
                s1["paired_contrasts"]["cn_g85_vs_uip_raw"].update(
                    {
                        k: copy.deepcopy(v_item)
                        for k, v_item in s1["paired_contrasts"][
                            "eb50_g85_vs_uip_raw"
                        ].items()
                        if k not in ("arm_a", "arm_b")
                    }
                )
            else:
                for ck_o in (
                    "cn_g95_vs_uip_raw",
                    "cn_g95_vs_alpha75",
                    "cn_g95_vs_cn_g90",
                ):
                    row_o = s1["paired_contrasts"][ck_o]
                    oa, ob = row_o["arm_a"], row_o["arm_b"]
                    df_o = [
                        x - y
                        for x, y in zip(
                            s1["methods"][oa]["per_window_nll"],
                            s1["methods"][ob]["per_window_nll"],
                            strict=True,
                        )
                    ]
                    mu_o = sum(df_o) / 16.0
                    sd_o = math.sqrt(sum((x - mu_o) ** 2 for x in df_o) / 15.0) / 2.0
                    lo_o = float(f"{max(min(df_o), mu_o - sd_o):.6g}")
                    hi_o = float(f"{min(max(df_o), mu_o + sd_o):.6g}")
                    if lo_o <= 0.0 <= hi_o:
                        ver_o, p_o = "CI_CROSSES_ZERO", 1.0
                    else:
                        ver_o = "A_BETTER" if hi_o < 0.0 else "B_BETTER"
                        p_o = 0.0
                    row_o.update(
                        delta_nll_a_minus_b=float(
                            f"{s1['methods'][oa]['nll_mean'] - s1['methods'][ob]['nll_mean']:.6g}"
                        ),
                        window_wins_a_of_16=sum(x < 0.0 for x in df_o),
                        window_boot_ci95=[lo_o, hi_o],
                        window_p_boot_two_sided=p_o,
                        window_ci95_verdict=ver_o,
                        token_boot_ci95=[lo_o, hi_o],
                        token_p_boot_two_sided=p_o,
                        token_ci95_verdict=ver_o,
                    )
                hv = d["hypothesis_verdicts"]["H4_llama32_3b_full_n60_confirmation"]
                hv["per_arm"][a_arm]["ppl"] = ma["ppl"]
                hv["per_arm"][a_arm]["delta_nll_vs_raw"] = s1["paired_contrasts"][
                    "cn_g95_vs_uip_raw"
                ]["delta_nll_a_minus_b"]
                hv["cn_g95_vs_eb50_g95_dNLL"] = dnll
            z.update(
                window_wins_a_of_16=wins,
                delta_nll_a_minus_b=dnll,
                window_boot_ci95=[lo_b, hi_b],
                window_p_boot_two_sided=p_b,
                window_ci95_verdict="CI_CROSSES_ZERO",
            )
            if dnll:
                z.update(
                    token_boot_ci95=[-1e-5, 1e-5],
                    token_p_boot_two_sided=1.0,
                    token_ci95_verdict="CI_CROSSES_ZERO",
                )
            else:
                z.update(
                    token_boot_ci95=[0.0, 0.0],
                    token_p_boot_two_sided=1.0,
                    token_ci95_verdict="CI_CROSSES_ZERO",
                )
            _reseal(d)
            ds = base_docs.copy()
            ds[idx] = d
            want = "PASS" if exp_ok else "HOLD"
            assert validators[idx](d)["verdict"] == want
            assert val.validate_bundle18(*ds)["verdict"] == want

    # 5. Complete _verify_report_seal OverflowError/KeyError closure across all 4 entrypoints
    seal_closures: tuple[tuple[str, Callable[[dict[str, Any]], Any]], ...] = (
        (
            "m3_supp_s2_total",
            lambda r: r["e49_metrics"].__setitem__("m3_supp_s2_total", 10**400),
        ),
        (
            "m2_s2_total",
            lambda r: r["e49_metrics"].__setitem__("m2_s2_total", 10**400),
        ),
        (
            "m1_s2_total",
            lambda r: r["e49_metrics"].__setitem__("m1_s2_total", 10**400),
        ),
        (
            "m3_main_s2_total",
            lambda r: r["e49_metrics"].__setitem__("m3_main_s2_total", 10**400),
        ),
        (
            "prompt_inst",
            lambda r: r["e49_metrics"].__setitem__(
                "e49_prompt_instances_total", 10**400
            ),
        ),
        (
            "trials_total",
            lambda r: r["e49_metrics"].__setitem__("cn_eb50_trials_total", 10**400),
        ),
        (
            "m1_alpha50_ppl",
            lambda r: r["e48_metrics"].__setitem__("m1_alpha50_ppl", 10**400),
        ),
        (
            "m1_l2_ppl",
            lambda r: r["e48_metrics"].__setitem__("m1_l2_ppl", 10**400),
        ),
        (
            "vram_total_mib",
            lambda r: r["e48"]["hardware_start"].__setitem__("vram_total_mib", 10**400),
        ),
        (
            "missing_driver",
            lambda r: r["e48"]["hardware_start"].pop("driver_version"),
        ),
        ("missing_e48_sw", lambda r: r["e48"].pop("software")),
        ("missing_e49_sw", lambda r: r["e49"].pop("software")),
        ("missing_e49b_sw", lambda r: r["e49b"].pop("software")),
        ("missing_wall", lambda r: r["e48"].pop("total_wall_s")),
        ("missing_e48_metrics", lambda r: r.pop("e48_metrics")),
    )
    for name, fn in seal_closures:
        r = copy.deepcopy(bundle_base_report)
        fn(r)
        r["report_sha256"] = val.canonical_sha256(r, "report_sha256")
        out_p = tmp_path / f"r8_seal_{name}.json"
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_summary(r)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.render_markdown(r)
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.write_report(out_p, r)
        assert not out_p.exists()
        with pytest.raises(val.ValidationError, match="REPORT_SEAL_MISMATCH"):
            val.validate_bundle_manifest(manifest, r)


def test_linear_scan_pair_polish_and_exhaustive_seal_sweep(
    e48_base: dict[str, Any],
    e49_base: dict[str, Any],
    e49b_base: dict[str, Any],
    bundle_base_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify O(n) phrase-anchored manifest scan, pair/unit/pp polish, and exhaustive seal closure."""
    manifest = json.loads(val.default_manifest_path().read_bytes())
    orig_sel = manifest["policy"]["selection_policy"]
    orig_disc = manifest["cross_references"][
        "honest_negative_results_and_tradeoffs_disclosure"
    ]

    # 1. Strict O(n) timing at 1,600 and 10,000 repeats + 7,660-char E2E manifest check
    for sep in (",\u00a0", ", \u00a0"):
        for n in (1600, 10000):
            adv = "1" + (sep + "1") * n + " x"
            t0 = time.perf_counter()
            assert list(val._MANIFEST_DISTINCT_HASHES_RE.finditer(adv)) == []
            assert time.perf_counter() - t0 < 0.05
    adv_1600 = "1" + (", \u00a01") * 1600 + " x"
    m_big = copy.deepcopy(manifest)
    m_big["policy"]["selection_policy"] = orig_sel + " " + adv_1600
    assert len(m_big["policy"]["selection_policy"]) <= val.MAX_STRING
    t0 = time.perf_counter()
    val.validate_bundle_manifest(m_big, bundle_base_report)
    assert time.perf_counter() - t0 < 0.05

    # 2. Benign sentence-boundary insertions and negative-delta comma context PASS
    for section, key, old_s, new_s in (
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "(191 distinct prompt hashes)",
            "(in 2026. 191 distinct prompt hashes)",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "across 192 model-run prompt instances",
            "across 2026. 192 model-run prompt instances",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "with 0/252 discordant paired estimator",
            "with 2026. 0/252 discordant paired estimator",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            "(2 small-magnitude PPL CIs excluding zero)",
            "(in 2026. 2 small-magnitude PPL CIs excluding zero)",
        ),
        (
            "policy",
            "selection_policy",
            ", -3.33 pp,",
            ", N=20, -3.33 pp,",
        ),
        (
            "policy",
            "selection_policy",
            "within -3.5 pp tolerance",
            "within 2026. -3.5 pp tolerance",
        ),
    ):
        ok_m = copy.deepcopy(manifest)
        assert old_s in ok_m[section][key]
        ok_m[section][key] = ok_m[section][key].replace(old_s, new_s, 1)
        val.validate_bundle_manifest(ok_m, bundle_base_report)

    # 3. Glued separators, grouped pairs (lhs & rhs), newline units, and glued pp signs FAIL
    bad_appends: tuple[tuple[str, str, str], ...] = (
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 2026.191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1, 191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1, \u00a0191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1'191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1\u2019191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1\u066c191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1\u060c191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1 191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1\u00a0191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1\u202f191 distinct prompt hashes",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1, \u00a00/252 discordant paired estimator",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 0/1'252 discordant paired estimator",
        ),
        ("policy", "selection_policy", " 1'48/60 vs 50/60 uip_raw"),
        ("policy", "selection_policy", " 1,48/60 vs 50/60 uip_raw"),
        ("policy", "selection_policy", " 1 48/60 vs 50/60 uip_raw"),
        ("policy", "selection_policy", " 48/60 vs 1'50/60 uip_raw"),
        ("policy", "selection_policy", " 48/60 vs 1,50/60 uip_raw"),
        ("policy", "selection_policy", " 48/60 vs 1 50/60 uip_raw"),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 48/60=80.0% Supp for both eb50_g95 and cn_g95 vs 1'50/60=83.3% uip_raw",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 1'48/60=80.0% Supp for both eb50_g95 and cn_g95 vs 50/60=83.3% uip_raw",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 48/60=80.0% Supp for both eb50_g95 and cn_g95 vs 1,50/60=83.3% uip_raw",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 48/60=80.0% Supp for both eb50_g95 and cn_g95 vs 1 50/60=83.3% uip_raw",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 48/60=80.0% Supp for both eb50_g95 and cn_g95 vs 50/60=83.3 % uip_raw",
        ),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " McNemar p=0.6875\n%",
        ),
        ("policy", "selection_policy", " p=0.6875\n%"),
        ("policy", "selection_policy", " 5-3.33 pp"),
        (
            "cross_references",
            "honest_negative_results_and_tradeoffs_disclosure",
            " 5-3.33 pp",
        ),
        ("policy", "selection_policy", " 5-3.5 pp"),
        ("policy", "selection_policy", " -2.5 pp"),
    )
    for section, key, suffix in bad_appends:
        bad_m = copy.deepcopy(manifest)
        bad_m[section][key] = bad_m[section][key] + suffix
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.validate_bundle_manifest(bad_m, bundle_base_report)
    assert "McNemar p=0.6875" in orig_disc
    bad_rep = copy.deepcopy(manifest)
    bad_rep["cross_references"]["honest_negative_results_and_tradeoffs_disclosure"] = (
        orig_disc.replace("McNemar p=0.6875", "McNemar p=0.6875\n%")
    )
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_rep, bundle_base_report)

    # 4. Exhaustive _verify_report_seal key-mutation sweep across BUNDLE_PASS, BUNDLE_HOLD, SINGLE_PASS
    base_docs = [e48_base, e49_base, e49b_base]
    d48_hold = copy.deepcopy(base_docs[0])
    d48_hold["models"]["llama32_1b_d64"]["suite_0_tail_and_softmax_audit"][
        "softmax_tail_audit_1bit"
    ]["i1_l2"]["max_logit_spike_quant_region"]["std"] = 2.7
    d48_hold = _reseal(d48_hold)
    bundle_hold = val.validate_bundle18(d48_hold, base_docs[1], base_docs[2])
    assert bundle_hold["verdict"] == "HOLD"
    assert any(h.startswith("E48_") for h in bundle_hold["holds"])

    single_reports = (
        val.validate_e48_receipt(base_docs[0]),
        val.validate_e49_main_receipt(base_docs[1]),
        val.validate_e49b_supplement_receipt(base_docs[2]),
    )
    assert all(sr["verdict"] == "PASS" for sr in single_reports)

    def _run_4_entrypoints(
        rep: dict[str, Any], out_p: Path, *, expected_re: str | None
    ) -> None:
        calls: tuple[Callable[[], Any], ...] = (
            lambda: val.render_summary(rep),
            lambda: val.render_markdown(rep),
            lambda: val.write_report(out_p, rep),
            lambda: val.validate_bundle_manifest(manifest, rep),
        )
        for fn in calls:
            if expected_re is not None:
                with pytest.raises(val.ValidationError, match=expected_re):
                    fn()
                assert not out_p.exists()
            else:
                try:
                    fn()
                except val.ValidationError:
                    pass
                else:
                    if out_p.exists():
                        out_p.unlink()
                    continue
                assert not out_p.exists()

    def _mutate_target(
        root: dict[str, Any], path: tuple[str, ...], key: str, mode: str
    ) -> None:
        cur: Any = root
        for part in path:
            cur = cur[part]
        if mode == "pop":
            cur.pop(key)
        elif mode == "huge":
            cur[key] = 10**400
        else:
            cur[key] = "bad"

    optional_meta_keys = frozenset({"power_cap_70w_ok", "temp_c", "compute_capability"})
    sweep_count = 0
    out_probe = tmp_path / "sweep_probe.json"
    bundle_paths: tuple[tuple[str, ...], ...] = (
        (),
        ("e48",),
        ("e49",),
        ("e49b",),
        ("e48", "software"),
        ("e48", "hardware_start"),
        ("e48", "hardware_end"),
        ("e49", "software"),
        ("e49", "hardware_start"),
        ("e49", "hardware_end"),
        ("e49b", "software"),
        ("e49b", "hardware_start"),
        ("e49b", "hardware_end"),
        ("e48_metrics",),
        ("e49_metrics",),
    )
    for base_rep in (bundle_base_report, bundle_hold):
        for path in bundle_paths:
            cur_node: Any = base_rep
            for part in path:
                cur_node = cur_node[part]
            for key in tuple(cur_node.keys()):
                orig_val = cur_node[key]
                for mode in ("pop", "huge", "bad"):
                    mut = copy.deepcopy(base_rep)
                    _mutate_target(mut, path, key, mode)
                    if not (path == () and key == "report_sha256"):
                        mut["report_sha256"] = val.canonical_sha256(
                            mut, "report_sha256"
                        )
                    if path == () and key == "report_sha256":
                        exp_re: str | None = "REPORT_SEAL_MISMATCH|BAD_TYPE|BAD_DIGEST"
                    elif key in optional_meta_keys or (
                        mode == "bad"
                        and isinstance(orig_val, str)
                        and key
                        not in (
                            "timestamp_utc",
                            "receipt_sha256",
                            "script_sha256",
                            "receipt_file_sha256",
                            "schema_version",
                            "bundle_id",
                            "mode",
                            "verdict",
                            "experiment",
                        )
                    ):
                        exp_re = None
                    else:
                        exp_re = "REPORT_SEAL_MISMATCH"
                    _run_4_entrypoints(mut, out_probe, expected_re=exp_re)
                    sweep_count += 1

    single_paths: tuple[tuple[str, ...], ...] = (
        (),
        ("software",),
        ("hardware_start",),
        ("hardware_end",),
        ("metrics",),
    )
    for sr in single_reports:
        for path in single_paths:
            cur_node = sr
            for part in path:
                cur_node = cur_node[part]
            for key in tuple(cur_node.keys()):
                orig_val = cur_node[key]
                for mode in ("pop", "huge", "bad"):
                    mut = copy.deepcopy(sr)
                    _mutate_target(mut, path, key, mode)
                    if not (path == () and key == "report_sha256"):
                        mut["report_sha256"] = val.canonical_sha256(
                            mut, "report_sha256"
                        )
                    if path == () and key == "report_sha256":
                        exp_re = "REPORT_SEAL_MISMATCH|BAD_TYPE|BAD_DIGEST"
                    elif (
                        path == ("metrics",)
                        or key in optional_meta_keys
                        or (
                            mode == "bad"
                            and isinstance(orig_val, str)
                            and key
                            not in (
                                "timestamp_utc",
                                "receipt_sha256",
                                "script_sha256",
                                "receipt_file_sha256",
                                "schema_version",
                                "mode",
                                "verdict",
                                "experiment",
                            )
                        )
                    ):
                        exp_re = None
                    else:
                        exp_re = "REPORT_SEAL_MISMATCH"
                    _run_4_entrypoints(mut, out_probe, expected_re=exp_re)
                    sweep_count += 1
    assert sweep_count == 1926
