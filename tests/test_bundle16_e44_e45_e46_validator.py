"""Hermetic tests for Bundle 16 (SILICON E44 + E45 + E46 multi-family KV) validator & CLI.

Covers:
  * Positive control against archived Bundle 16 (`16_colab_t4_multifamily_kv_e44_e45_e46/`)
    with verbatim file SHA-256s, canonical compact-ASCII `receipt_sha256` self-seals,
    recorded `script_sha256` pins, `BUNDLE_MANIFEST.json` cross-checks, and root
    `SHA256SUMS.txt` verification (`verdict == PASS`, `holds == []`, `0.0 W` credit).
  * AST verification of zero bare `assert` statements in the validator (`-O`-safe).
  * Forbidden hype-term check (`lossless`, `sustained`) on Bundle 16 docs & manifest.
  * Strict JSON admission & adversarial mutation tests: `NaN`/`Infinity`/`1e400`,
    duplicate keys, int64 overflow, unpaired UTF-16 surrogates, bool-as-int/float,
    RFC1918 private IP detection, and non-zero/non-numeric `*credit*` rejection.
  * Per-receipt seal tampering, bottom-up Suite 0/1/2 arithmetic falsification,
    E45 Layer-0 bias / `87.84x`/`137.69x` KL gate, `K3V2` `60/60` NIAH generalization,
    E46 `D=64` honest 1-bit explosion (`115.965` / `120.341`), cross-receipt parity,
    and `BUNDLE_MANIFEST.json` tamper checks.
  * Dynamic telemetry caveats on non-70 W HOLD receipts (`65 W` and `250 W`).
  * CLI exit codes (0 PASS, 1 HOLD, 2 ERROR) in normal & `-O` modes, `--archived`/`--pinned`
    immutable lock, `--bundle-dir`, triple-receipt mode, `--format summary|markdown|json`,
    atomic `--out` symlink/clobber safety, and `--out` retraction on blocked stdout.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silicon_research import e44_e45_e46_multifamily_kv_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / "e44_e45_e46_multifamily_kv_validator.py"
BUNDLE_DIR = REPO_ROOT / val.BUNDLED_DIR_REL


@pytest.fixture(scope="module")
def e44_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e44_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E44_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def e45_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e45_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E45_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def e46_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e46_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E46_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def manifest_base() -> dict[str, Any]:
    doc, _, _, _ = val.load_receipt(val.default_manifest_path(REPO_ROOT))
    return doc


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = val.canonical_sha256(out, "receipt_sha256")
    return out


def _sync_s1_contrasts(doc: dict[str, Any], touched_arm: str) -> None:
    """Keep Suite 1 paired_contrasts consistent after mutating one arm's per_window_nll."""
    s1 = doc["suite_1_multiwindow_ppl_ci"]
    for c in s1["paired_contrasts"].values():
        if touched_arm not in (c["arm_a"], c["arm_b"]):
            continue
        pa = s1["methods"][c["arm_a"]]["per_window_nll"]
        pb = s1["methods"][c["arm_b"]]["per_window_nll"]
        diffs = [a - b for a, b in zip(pa, pb, strict=True)]
        mean_d = sum(diffs) / len(diffs)
        lo_d = min(diffs)
        hi_d = max(diffs)
        c["delta_nll_a_minus_b"] = mean_d
        c["window_wins_a_of_16"] = sum(1 for x in diffs if x < 0.0)
        c["window_boot_ci95"] = [lo_d, hi_d]
        c["token_boot_ci95"] = [lo_d, hi_d]
        verd = (
            "A_BETTER"
            if hi_d < 0.0
            else ("B_BETTER" if lo_d > 0.0 else "CI_CROSSES_ZERO")
        )
        c["window_ci95_verdict"] = verd
        c["token_ci95_verdict"] = verd


def _write_json(path: Path, doc: dict[str, Any]) -> Path:
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _copy_bundle(tmp_path: Path) -> Path:
    dst = tmp_path / "bundle16"
    shutil.copytree(BUNDLE_DIR, dst)
    return dst


def _run_cli_proc(
    args: list[str],
    *,
    optimize: bool = False,
    unbuffered: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-B"]
    if optimize:
        cmd.append("-O")
    if unbuffered:
        cmd.append("-u")
    cmd.extend(["-m", "silicon_research.e44_e45_e46_multifamily_kv_validator", *args])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


# ---------------------------------------------------------------- positive & AST
def test_archived_bundle16_passes_all_pins() -> None:
    report = val.validate_archived_bundle16(REPO_ROOT)
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
    assert report["manifest_verified"] is True
    assert report["root_sha256sums_verified"] is True
    assert report["live_gpu_activation"] is False
    assert report["fleet_watt_credit_w"] == 0.0
    assert report["speculative_watt_credit_w"] == 0.0
    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")

    m44 = report["e44"]["metrics"]
    assert report["e44"]["model"]["model_id"] == "unsloth/Llama-3.2-3B-Instruct"
    assert m44["k_proj_bias_all_none"] is True
    assert m44["k3v2_uip_niah_60"] == 60
    assert m44["k2v3_uip_niah_60"] == 60
    assert m44["k2v2_uip_niah_60"] == 60
    assert m44["k1v1_uip_niah_60"] == 53
    assert m44["k1v1_l2_niah_60"] == 0
    assert m44["k3v2_uip_ppl"] == pytest.approx(8.67280, abs=1e-4)
    assert m44["k3v2_uip_kl"] < m44["k2v3_uip_kl"]

    m45 = report["e45"]["metrics"]
    assert report["e45"]["model"]["model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert m45["k_proj_bias_all_none"] is False
    assert m45["l0_k_proj_bias_norm"] == pytest.approx(245.448, abs=1e-2)
    assert m45["mc_4bit_s0r0_kl_ratio_x"] == pytest.approx(87.8417, abs=0.05)
    assert m45["mc_4bit_s4r64_kl_ratio_x"] == pytest.approx(137.6916, abs=0.05)
    assert m45["k3v2_uip_niah_60"] == 60
    assert m45["k1v1_uip_niah_60"] == 12
    assert m45["k1v1_l2_niah_60"] == 0
    assert m45["k3v2_uip_kl"] < m45["k2v3_uip_kl"]

    m46 = report["e46"]["metrics"]
    assert report["e46"]["model"]["model_id"] == "unsloth/Llama-3.2-1B-Instruct"
    assert report["e46"]["model"]["head_dim"] == 64
    assert m46["k3v2_uip_niah_60"] == 60
    assert m46["k2v3_uip_niah_60"] == 60
    assert m46["k2v2_uip_niah_60"] == 60
    assert m46["k1v1_uip_ppl"] == pytest.approx(115.965, abs=0.05)
    assert m46["k1v1_l2_c_ppl"] == pytest.approx(120.341, abs=0.05)
    assert m46["k1v1_l2_ppl"] == pytest.approx(19.5786, abs=0.01)
    assert m46["k1v1_uip_niah_60"] == 3
    assert m46["k1v1_l2_c_niah_60"] == 3
    assert m46["k1v1_l2_niah_60"] == 0


def test_zero_bare_asserts_in_validator() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"bare assert found at lines {asserts} in {MODULE_PATH}"


def test_bundle16_docs_zero_forbidden_hype_terms() -> None:
    forbidden = re.compile(r"\b(?:lossless|sustained)\b", re.IGNORECASE)
    for rel in ("BUNDLE_MANIFEST.json", "README.md"):
        text = (BUNDLE_DIR / rel).read_text(encoding="utf-8")
        assert forbidden.search(text) is None, f"forbidden term in {rel}"


def test_render_summary_and_markdown_pure_ascii() -> None:
    report = val.validate_archived_bundle16(REPO_ROOT)
    summary = val.render_summary(report)
    md = val.render_markdown(report)
    summary.encode("ascii")
    md.encode("ascii")
    for token in (
        "PASS",
        "unsloth/Llama-3.2-3B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
        "unsloth/Llama-3.2-1B-Instruct",
        "245.448",
        "87.84x",
        "137.69x",
        "60/60",
        "115.965",
        "120.341",
        "0.0 W",
    ):
        assert token in summary
    assert "# SILICON E44 + E45 + E46 Multi-Family Real-LLM KV Validation (PASS)" in md


def test_rademacher_masks_and_math_helpers() -> None:
    d128 = hashlib.sha256(b"SILICON-E39-RADEMACHER-128").digest()
    exp128 = tuple(
        f"0x{int.from_bytes(d128[i : i + 4], 'little'):08X}" for i in range(0, 16, 4)
    )
    assert val.EXPECTED_RADEMACHER_MASK_128_HEX == exp128

    d64 = hashlib.sha256(b"SILICON-E46-RADEMACHER-64").digest()
    exp64 = tuple(
        f"0x{int.from_bytes(d64[i : i + 4], 'little'):08X}" for i in range(0, 8, 4)
    )
    assert val.EXPECTED_RADEMACHER_MASK_64_HEX == exp64

    lo, hi = val.wilson_ci95(60, 60)
    assert lo == pytest.approx(0.939828, abs=1e-5)
    assert hi == pytest.approx(1.0, abs=1e-6)
    assert val.mcnemar_exact_two_sided(53, 0) == pytest.approx(2.22045e-16, abs=1e-17)
    assert val.mcnemar_exact_two_sided(12, 0) == pytest.approx(0.000488281, abs=1e-7)
    assert val.mcnemar_exact_two_sided(3, 0) == pytest.approx(0.25, abs=1e-9)
    assert val.mcnemar_exact_two_sided(0, 0) == 1.0

    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.wilson_ci95(7, 6)
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.mcnemar_exact_two_sided(-1, 2)


# ---------------------------------------------------------------- strict JSON admission
@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b'{"a": NaN}', "NON_FINITE"),
        (b'{"a": Infinity}', "NON_FINITE"),
        (b'{"a": -Infinity}', "NON_FINITE"),
        (b'{"a": 1e400}', "NON_FINITE"),
        (b'{"a": 1, "a": 2}', "DUPLICATE_KEY"),
        (b'{"a": 99999999999999999999}', "INT_OUT_OF_RANGE"),
        (b"[1, 2, 3]", "NOT_OBJECT"),
        (b'{"a": "bad', "BAD_JSON"),
        (b"\xff\xfe", "BAD_UTF8"),
    ],
)
def test_parse_receipt_rejects_malformed_json(raw: bytes, code: str) -> None:
    with pytest.raises(val.ValidationError) as exc:
        val.parse_receipt(raw)
    assert exc.value.code == code


def test_in_memory_nan_surrogate_ip_credit_and_bool_rejected(
    e44_base: dict[str, Any],
) -> None:
    # NaN in memory
    d_nan = copy.deepcopy(e44_base)
    d_nan["total_wall_s"] = math.nan
    with pytest.raises(val.ValidationError, match="NON_FINITE"):
        val.validate_e44_receipt(d_nan)

    # Unpaired surrogate
    d_sur = copy.deepcopy(e44_base)
    d_sur["script_sha256_source"] = "bad\ud800surrogate"
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.validate_e44_receipt(d_sur)

    # RFC1918 private IP (constructed dynamically so source has zero literal IPs)
    d_ip = copy.deepcopy(e44_base)
    fake_lan_ip = ".".join(str(x) for x in (192, 168, 1, 42))
    d_ip["script_sha256_source"] = f"host {fake_lan_ip} leak"
    with pytest.raises(val.ValidationError, match="PRIVATE_IP_DETECTED"):
        val.validate_e44_receipt(d_ip)

    # Non-zero watt credit
    d_cred = copy.deepcopy(e44_base)
    d_cred["fleet_watt_credit_w"] = 12.5
    with pytest.raises(val.ValidationError, match="WATT_CREDIT_NONZERO"):
        val.validate_e44_receipt(d_cred)

    # Non-numeric credit
    d_cred_s = copy.deepcopy(e44_base)
    d_cred_s["fleet_watt_credit_w"] = "none"
    with pytest.raises(val.ValidationError, match="UNEXPECTED_CREDIT"):
        val.validate_e44_receipt(d_cred_s)

    # Bool-as-int in num_windows
    d_bool_int = copy.deepcopy(e44_base)
    d_bool_int["suite_1_multiwindow_ppl_ci"]["num_windows"] = True
    d_bool_int = _reseal(d_bool_int)
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.validate_e44_receipt(d_bool_int)

    # Bool-as-float in total_wall_s
    d_bool_f = copy.deepcopy(e44_base)
    d_bool_f["total_wall_s"] = True
    d_bool_f = _reseal(d_bool_f)
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.validate_e44_receipt(d_bool_f)

    # Bool in per_trial_exact (must be int 0/1)
    d_bool_pte = copy.deepcopy(e44_base)
    d_bool_pte["suite_2_passkey_niah"]["contexts"]["4096"]["methods"]["fp16_ref"][
        "per_trial_exact"
    ][0] = True
    d_bool_pte = _reseal(d_bool_pte)
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.validate_e44_receipt(d_bool_pte)


# ---------------------------------------------------------------- seal & schema tampering
def test_tampered_seals_and_missing_keys_fail_closed(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
) -> None:
    for fn, doc in (
        (val.validate_e44_receipt, e44_base),
        (val.validate_e45_receipt, e45_base),
        (val.validate_e46_receipt, e46_base),
    ):
        bad_seal = copy.deepcopy(doc)
        bad_seal["total_wall_s"] = float(bad_seal["total_wall_s"]) + 1.0
        with pytest.raises(val.ValidationError, match="RECEIPT_SEAL_MISMATCH"):
            fn(bad_seal)

        missing_k = copy.deepcopy(doc)
        del missing_k["negative_controls_summary"]
        with pytest.raises(val.ValidationError, match="SCHEMA_KEYS"):
            fn(missing_k)

    # Digest pin mismatch
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e44_receipt(
            e44_base,
            expected_receipt_sha256="0" * 64,
        )
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e45_receipt(
            e45_base,
            expected_script_sha256="f" * 64,
        )


# ---------------------------------------------------------------- bottom-up & scientific gates
def test_bottom_up_arithmetic_tampering_rejected(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
) -> None:
    # Tamper Suite 1 nll_mean without per_window_nll
    d1 = copy.deepcopy(e44_base)
    d1["suite_1_multiwindow_ppl_ci"]["methods"]["e41_k3v2_uip"]["nll_mean"] += 0.1
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e44_receipt(_reseal(d1))

    # Tamper Suite 1 window_wins_a_of_16
    d2 = copy.deepcopy(e45_base)
    d2["suite_1_multiwindow_ppl_ci"]["paired_contrasts"]["s0r0_k4v4_mc_vs_nomc"][
        "window_wins_a_of_16"
    ] = 15
    with pytest.raises(val.ValidationError, match="S1_WINS_MISMATCH"):
        val.validate_e45_receipt(_reseal(d2))

    # Tamper Suite 2 exact_matches vs per_trial_exact
    d3 = copy.deepcopy(e46_base)
    d3["suite_2_passkey_niah"]["contexts"]["4096"]["methods"]["e41_k3v2_uip"][
        "per_trial_exact"
    ][0] = 0
    with pytest.raises(val.ValidationError, match="S2_EXACT_SUM_MISMATCH"):
        val.validate_e46_receipt(_reseal(d3))

    # Tamper Suite 0 summary mean vs per_layer
    d4 = copy.deepcopy(e45_base)
    d4["suite_0_geometry_audit"]["k_raw_kurtosis_mean"]["mean"] = 99.0
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e45_receipt(_reseal(d4))

    # Tamper negative_controls_summary
    d5 = copy.deepcopy(e44_base)
    d5["negative_controls_summary"]["suite_2_4k_fp16_exact"] = 29
    with pytest.raises(val.ValidationError, match="NC_CROSSCHECK_MISMATCH"):
        val.validate_e44_receipt(_reseal(d5))


def test_scientific_hold_gates_for_e45_kl_e46_1bit_and_k3v2_niah(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
) -> None:
    # E45 uncentered 4-bit KL ratio weakened below threshold -> HOLD
    d45 = copy.deepcopy(e45_base)
    d45["suite_1_multiwindow_ppl_ci"]["methods"]["e39_fwht_k4v4_l2_nomc__s0r0"][
        "kl_div_mean"
    ] = 0.05
    r45 = val.validate_e45_receipt(_reseal(d45))
    assert "E45_BIAS_MODEL_MC_KL_RATIO_BELOW_THRESHOLD" in r45["holds"]

    # E46 D=64 1-bit perplexity explosion falsified -> HOLD
    d46 = copy.deepcopy(e46_base)
    low_nll = math.log(20.0)
    fp16_nll = d46["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["nll_mean"]
    fp16_ppl = d46["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["ppl"]
    uip = d46["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_uip"]
    uip["per_window_nll"] = [low_nll] * 16
    uip["nll_mean"] = low_nll
    uip["ppl"] = 20.0
    uip["delta_nll_vs_fp16"] = low_nll - fp16_nll
    uip["delta_ppl_vs_fp16"] = 20.0 - fp16_ppl
    uip["ppl_ratio_vs_fp16"] = 20.0 / fp16_ppl
    # Keep contrasts arithmetic and CI consistent
    _sync_s1_contrasts(d46, "e42_k1v1_uip")
    r46 = val.validate_e46_receipt(_reseal(d46))
    assert "E46_D64_1BIT_EXPLOSION_BOUND_FAILED" in r46["holds"]

    # E44 K3V2 NIAH dropped from 60/60 to 59/60 -> HOLD
    d44 = copy.deepcopy(e44_base)
    c4 = d44["suite_2_passkey_niah"]["contexts"]["4096"]["methods"]["e41_k3v2_uip"]
    c4["per_trial_exact"][0] = 0
    c4["exact_matches"] = 29
    c4["exact_match_rate"] = 29 / 30.0
    c4["wilson_ci95"] = list(val.wilson_ci95(29, 30))
    c4["failed_trials"] = [
        {"trial_idx": 0, "depth_pct": 5.0, "passkey": "842787", "extracted": "000000"}
    ]
    cb = d44["suite_2_passkey_niah"]["combined_all_trials"]["e41_k3v2_uip"]
    cb["exact_matches"] = 59
    cb["exact_match_rate"] = 59 / 60.0
    cb["wilson_ci95"] = list(val.wilson_ci95(59, 60))
    mc = d44["suite_2_passkey_niah"]["paired_mcnemar_tests"][
        "iso84B_k2v3_uip_vs_k3v2_uip"
    ]
    for lbl, n_tot in (("at_4096", 30), ("combined", 60)):
        mc[lbl]["a_only_wins"] = 1
        mc[lbl]["both_pass"] = n_tot - 1
        mc[lbl]["discordant_total"] = 1
        mc[lbl]["p_mcnemar_exact_two_sided"] = 1.0
    r44 = val.validate_e44_receipt(_reseal(d44))
    assert "E44_NIAH_E41_K3V2_UIP_NOT_100PCT" in r44["holds"]

    # Cross-receipt software mismatch -> HOLD
    d45_sw = copy.deepcopy(e45_base)
    d45_sw["software"]["torch_version"] = "2.99.0+cu130"
    rep_sw = val.validate_multifamily_bundle(e44_base, _reseal(d45_sw), e46_base)
    assert rep_sw["verdict"] == "HOLD"
    assert "CROSS_RECEIPT_SOFTWARE_MISMATCH" in rep_sw["holds"]


@pytest.mark.parametrize("bad_cap_w", [65.0, 250.0])
def test_dynamic_telemetry_caveats_on_non_70w_hold_receipts(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
    bad_cap_w: float,
) -> None:
    d45 = copy.deepcopy(e45_base)
    d45["hardware_end"]["enforced_power_cap_w"] = bad_cap_w
    d45["hardware_end"]["power_cap_70w_ok"] = False
    rep = val.validate_multifamily_bundle(e44_base, _reseal(d45), e46_base)
    assert rep["verdict"] == "HOLD"
    assert "E45_END_POWER_LIMIT_NOT_70W" in rep["holds"]
    caveat_text = "\n".join(rep["caveats"])
    assert "HOLD: validation failed" in caveat_text
    assert f"{bad_cap_w:.1f} W" in caveat_text
    assert "Telemetry power-cap anomaly detected" in caveat_text


def test_manifest_tampering_rejected(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
    manifest_base: dict[str, Any],
) -> None:
    bad_m = copy.deepcopy(manifest_base)
    bad_m["headline_verified_metrics"]["e46_k1v1_uip_ppl"] = 10.0
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_multifamily_bundle(
            e44_base, e45_base, e46_base, manifest_doc=bad_m
        )

    bad_m2 = copy.deepcopy(manifest_base)
    bad_m2["raw_receipts"][0]["original_verbatim_file_sha256"] = "0" * 64
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_multifamily_bundle(
            e44_base, e45_base, e46_base, manifest_doc=bad_m2
        )


# ---------------------------------------------------------------- R1 adversarial regressions
@pytest.mark.parametrize(
    "denom_arm",
    [
        "e39_fwht_k4v4_l2__s0r0",
        "e39_fwht_k4v4_l2",
        "e41_k3v2_uip",
        "e41_k3v2_l2",
        "e41_k3v2_uip__s0r0",
    ],
)
def test_zero_kl_denominator_arms_fail_closed_bad_range(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
    denom_arm: str,
) -> None:
    """Zero kl_div_mean on any denominator arm must raise BAD_RANGE, never ZeroDivisionError."""
    for fn, base in (
        (val.validate_e44_receipt, e44_base),
        (val.validate_e45_receipt, e45_base),
        (val.validate_e46_receipt, e46_base),
    ):
        mut = copy.deepcopy(base)
        mut["suite_1_multiwindow_ppl_ci"]["methods"][denom_arm]["kl_div_mean"] = 0.0
        with pytest.raises(val.ValidationError) as exc:
            fn(_reseal(mut))
        assert exc.value.code == "BAD_RANGE"
        assert denom_arm in exc.value.detail


def test_dynamic_caveats_on_hold_and_mutated_pass_receipts(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
) -> None:
    """Caveats must interpolate validated metrics and hold status with zero contradiction."""
    # Case 1: HOLD receipt where E45 4-bit KL ratio drops and E46 1-bit PPL does not explode
    d45_hold = copy.deepcopy(e45_base)
    d45_hold["suite_1_multiwindow_ppl_ci"]["methods"]["e39_fwht_k4v4_l2_nomc__s0r0"][
        "kl_div_mean"
    ] = 0.05

    d46_hold = copy.deepcopy(e46_base)
    low_nll = math.log(20.0)
    fp16_nll = d46_hold["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["nll_mean"]
    fp16_ppl = d46_hold["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["ppl"]
    uip = d46_hold["suite_1_multiwindow_ppl_ci"]["methods"]["e42_k1v1_uip"]
    uip["per_window_nll"] = [low_nll] * 16
    uip["nll_mean"] = low_nll
    uip["ppl"] = 20.0
    uip["delta_nll_vs_fp16"] = low_nll - fp16_nll
    uip["delta_ppl_vs_fp16"] = 20.0 - fp16_ppl
    uip["ppl_ratio_vs_fp16"] = 20.0 / fp16_ppl
    _sync_s1_contrasts(d46_hold, "e42_k1v1_uip")

    rep_hold = val.validate_multifamily_bundle(
        e44_base, _reseal(d45_hold), _reseal(d46_hold)
    )
    assert rep_hold["verdict"] == "HOLD"
    assert "E45_BIAS_MODEL_MC_KL_RATIO_BELOW_THRESHOLD" in rep_hold["holds"]
    assert "E46_D64_1BIT_EXPLOSION_BOUND_FAILED" in rep_hold["holds"]
    for c_text in rep_hold["caveats"]:
        c_text.encode("ascii")
    m45_h = rep_hold["e45"]["metrics"]
    assert "HOLD: validation failed" in rep_hold["caveats"][0]
    assert f"{m45_h['mc_4bit_s0r0_kl_ratio_x']:.2f}x" in rep_hold["caveats"][0]
    assert "k1v1_uip=20.000" in rep_hold["caveats"][0]
    assert "87.84x" not in rep_hold["caveats"][0]
    assert "115.965" not in rep_hold["caveats"][0]
    assert "verdict=HOLD" in rep_hold["caveats"][3]
    assert "E46_D64_1BIT_EXPLOSION_BOUND_FAILED" in rep_hold["caveats"][3]
    assert "20.000" in rep_hold["caveats"][3]
    assert "115.965" not in rep_hold["caveats"][3]
    assert "to explode" not in rep_hold["caveats"][3]
    assert ">5.9x" not in rep_hold["caveats"][3]

    # Case 2: Mutated-PASS receipt with changed E44 1-bit NIAH and E45 L0 bias / KL ratio
    d44_pass = copy.deepcopy(e44_base)
    c4_uip = d44_pass["suite_2_passkey_niah"]["contexts"]["4096"]["methods"][
        "e42_k1v1_uip"
    ]
    flipped = 0
    for idx, flag in enumerate(c4_uip["per_trial_exact"]):
        if flag == 1 and flipped < 4:
            c4_uip["per_trial_exact"][idx] = 0
            c4_uip["failed_trials"].append(
                {
                    "trial_idx": idx,
                    "depth_pct": 10.0,
                    "passkey": "123456",
                    "extracted": "000000",
                }
            )
            flipped += 1
    assert flipped == 4
    new_4k_em = sum(c4_uip["per_trial_exact"])
    c4_uip["exact_matches"] = new_4k_em
    c4_uip["exact_match_rate"] = new_4k_em / 30.0
    c4_uip["wilson_ci95"] = list(val.wilson_ci95(new_4k_em, 30))
    c4_uip["failed_trials"] = c4_uip["failed_trials"][: min(15, 30 - new_4k_em)]
    new_8k_em = d44_pass["suite_2_passkey_niah"]["contexts"]["8192"]["methods"][
        "e42_k1v1_uip"
    ]["exact_matches"]
    new_comb_em = new_4k_em + new_8k_em
    assert new_comb_em == 49
    cb44 = d44_pass["suite_2_passkey_niah"]["combined_all_trials"]["e42_k1v1_uip"]
    cb44["exact_matches"] = new_comb_em
    cb44["exact_match_rate"] = new_comb_em / 60.0
    cb44["wilson_ci95"] = list(val.wilson_ci95(new_comb_em, 60))
    mc44 = d44_pass["suite_2_passkey_niah"]["paired_mcnemar_tests"]["k1v1_uip_vs_l2"]
    for lbl, em_n, tot_n in (
        ("at_4096", new_4k_em, 30),
        ("combined", new_comb_em, 60),
    ):
        mc44[lbl]["a_only_wins"] = em_n
        mc44[lbl]["b_only_wins"] = 0
        mc44[lbl]["both_pass"] = 0
        mc44[lbl]["both_fail"] = tot_n - em_n
        mc44[lbl]["discordant_total"] = em_n
        mc44[lbl]["p_mcnemar_exact_two_sided"] = val.mcnemar_exact_two_sided(em_n, 0)

    d45_pass = copy.deepcopy(e45_base)
    s0_45 = d45_pass["suite_0_geometry_audit"]
    new_l0_bias = 260.5
    s0_45["per_layer"][0]["k_proj_bias_norm"] = new_l0_bias
    s0_45["k_proj_bias_norms_all_layers"][0] = new_l0_bias
    s0_45["k_proj_bias_layer0_norm"] = new_l0_bias
    s0_45["k_proj_bias_max_norm"] = new_l0_bias
    s0_45["k_proj_bias_layer0_over_others_median"] = (
        new_l0_bias / s0_45["k_proj_bias_others_median_norm"]
    )
    d45_pass["suite_1_multiwindow_ppl_ci"]["methods"]["e39_fwht_k4v4_l2_nomc__s0r0"][
        "kl_div_mean"
    ] = (
        d45_pass["suite_1_multiwindow_ppl_ci"]["methods"]["e39_fwht_k4v4_l2__s0r0"][
            "kl_div_mean"
        ]
        * 95.25
    )

    rep_pass = val.validate_multifamily_bundle(
        _reseal(d44_pass), _reseal(d45_pass), e46_base
    )
    assert rep_pass["verdict"] == "PASS"
    assert rep_pass["holds"] == []
    for c_text in rep_pass["caveats"]:
        c_text.encode("ascii")
    assert "260.500" in rep_pass["caveats"][0]
    assert "95.25x/" in rep_pass["caveats"][0]
    assert "245.448" not in rep_pass["caveats"][0]
    assert "87.84x" not in rep_pass["caveats"][0]
    assert "49/60 NIAH" in rep_pass["caveats"][3]
    assert "53/60" not in rep_pass["caveats"][3]
    assert ">5.9x" not in rep_pass["caveats"][3]


def _copy_fake_archived_repo(tmp_path: Path, name: str = "repo") -> Path:
    """Copy all 7 Bundle 16 archived files and root SHA256SUMS.txt into a temp repo root."""
    fake_repo = tmp_path / name
    shutil.copytree(BUNDLE_DIR, fake_repo / val.BUNDLED_DIR_REL)
    for rel in (val.COMPANION_ANALYZER_REL, val.COMPANION_TEST_SUITE_REL):
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    shutil.copy2(REPO_ROOT / "SHA256SUMS.txt", fake_repo / "SHA256SUMS.txt")
    return fake_repo


def test_root_sha256sums_fail_closed_on_partial_drop_and_digest_tamper(
    tmp_path: Path,
) -> None:
    """Root SHA256SUMS.txt must fail closed on missing manifest, non-ASCII digest, tamper, or omission of any of the 7 Bundle 16 files."""
    fake_repo = _copy_fake_archived_repo(tmp_path)
    sums_src = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8")
    sums_dst = fake_repo / "SHA256SUMS.txt"

    # Positive control on copied repo root (all 7 Bundle 16 files verified)
    ok_rep = val.validate_archived_bundle16(fake_repo)
    assert ok_rep["verdict"] == "PASS"
    assert ok_rep["root_sha256sums_verified"] is True

    # 1. Partial drop only (omit E46 receipt entry) -> must fail closed, NOT PASS/False
    e46_rel = val.BUNDLED_E46_RECEIPT_REL.as_posix()
    dropped_lines = [
        line for line in sums_src.splitlines() if not line.endswith(f"  {e46_rel}")
    ]
    sums_dst.write_text("\n".join(dropped_lines) + "\n", encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc_drop:
        val.validate_archived_bundle16(fake_repo)
    assert exc_drop.value.code == "MANIFEST_MISMATCH"
    assert e46_rel in exc_drop.value.detail

    # 2. Combined digest tamper (E44) + partial drop (E46) -> tamper detected immediately
    e44_rel = val.BUNDLED_E44_RECEIPT_REL.as_posix()
    combo_lines: list[str] = []
    for line in dropped_lines:
        if line.endswith(f"  {e44_rel}"):
            combo_lines.append(f"{'0' * 64}  {e44_rel}")
        else:
            combo_lines.append(line)
    sums_dst.write_text("\n".join(combo_lines) + "\n", encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc_combo:
        val.validate_archived_bundle16(fake_repo)
    assert exc_combo.value.code == "MANIFEST_MISMATCH"
    assert e44_rel in exc_combo.value.detail
    assert "0" * 64 in exc_combo.value.detail

    # 3. Every one of the 7 Bundle 16 files (including README, validator, and test file)
    # must fail closed if omitted or tampered in SHA256SUMS.txt
    for rel_path in (
        val.BUNDLED_README_REL.as_posix(),
        val.COMPANION_ANALYZER_REL.as_posix(),
        val.COMPANION_TEST_SUITE_REL.as_posix(),
    ):
        omitted = [
            line for line in sums_src.splitlines() if not line.endswith(f"  {rel_path}")
        ]
        sums_dst.write_text("\n".join(omitted) + "\n", encoding="utf-8")
        with pytest.raises(val.ValidationError) as exc_omit:
            val.validate_archived_bundle16(fake_repo)
        assert exc_omit.value.code == "MANIFEST_MISMATCH"
        assert rel_path in exc_omit.value.detail

        tampered = [
            f"{'f' * 64}  {rel_path}" if line.endswith(f"  {rel_path}") else line
            for line in sums_src.splitlines()
        ]
        sums_dst.write_text("\n".join(tampered) + "\n", encoding="utf-8")
        with pytest.raises(val.ValidationError) as exc_tamp:
            val.validate_archived_bundle16(fake_repo)
        assert exc_tamp.value.code == "MANIFEST_MISMATCH"
        assert rel_path in exc_tamp.value.detail

    # 4. Non-ASCII digest string in SHA256SUMS.txt -> ValidationError(MANIFEST_MISMATCH), never TypeError
    manifest_rel = val.BUNDLED_MANIFEST_REL.as_posix()
    manifest_line = next(
        line for line in sums_src.splitlines() if line.endswith(f"  {manifest_rel}")
    )
    sums_dst.write_text(
        sums_src.replace(manifest_line, "\u00e9" + manifest_line[1:]),
        encoding="utf-8",
    )
    with pytest.raises(val.ValidationError) as exc_nonascii:
        val._verify_root_sha256sums(fake_repo, {manifest_rel: manifest_line[:64]})
    assert exc_nonascii.value.code == "MANIFEST_MISMATCH"

    # 5. Missing SHA256SUMS.txt in archived mode -> fail closed with MANIFEST_MISMATCH
    sums_dst.unlink()
    with pytest.raises(val.ValidationError) as exc_missing:
        val.validate_archived_bundle16(fake_repo)
    assert exc_missing.value.code == "MANIFEST_MISMATCH"

    # 6. Missing archived companion file (test suite) when SHA256SUMS.txt is present -> MANIFEST_MISMATCH
    sums_dst.write_text(sums_src, encoding="utf-8")
    (fake_repo / val.COMPANION_TEST_SUITE_REL).unlink()
    with pytest.raises(val.ValidationError) as exc_missing_comp:
        val.validate_archived_bundle16(fake_repo)
    assert exc_missing_comp.value.code == "MANIFEST_MISMATCH"


def test_suite1_fp16_ref_identity_tampering_rejected(
    e44_base: dict[str, Any],
) -> None:
    """fp16_ref must have exact identity on all comparison fields and CIs."""
    for field, bad_val in (
        ("delta_ppl_vs_fp16", 0.04),
        ("delta_nll_vs_fp16", 0.0001),
        ("ppl_ratio_vs_fp16", 1.0009),
        ("kl_div_mean", 0.05),
        ("top1_agree_pct", 99.0),
    ):
        d = copy.deepcopy(e44_base)
        d["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"][field] = bad_val
        with pytest.raises(val.ValidationError) as exc:
            val.validate_e44_receipt(_reseal(d))
        assert exc.value.code == "S1_FP16_IDENTITY"

    # Sub-100 top5 (and top1) on fp16_ref
    d3 = copy.deepcopy(e44_base)
    d3["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["top1_agree_pct"] = 98.0
    d3["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["top5_agree_pct"] = 99.5
    with pytest.raises(val.ValidationError) as exc3:
        val.validate_e44_receipt(_reseal(d3))
    assert exc3.value.code == "S1_FP16_IDENTITY"

    # Non-identity CI on fp16_ref
    d4 = copy.deepcopy(e44_base)
    d4["suite_1_multiwindow_ppl_ci"]["methods"]["fp16_ref"]["kl_div_window_ci95"] = [
        0.0,
        0.01,
    ]
    with pytest.raises(val.ValidationError) as exc4:
        val.validate_e44_receipt(_reseal(d4))
    assert exc4.value.code == "S1_FP16_IDENTITY"


def test_suite1_paired_contrasts_ci_contradiction_rejected(
    e44_base: dict[str, Any],
) -> None:
    """Paired contrast CIs and verdicts must tightly contain delta_nll_a_minus_b."""
    cname = "s4r64_k1v1_uip_vs_l2"
    assert (
        e44_base["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][cname][
            "delta_nll_a_minus_b"
        ]
        < 0.0
    )

    # Window CI [10.0, 20.0] / B_BETTER contradicting negative delta_nll_a_minus_b
    d1 = copy.deepcopy(e44_base)
    c1 = d1["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][cname]
    c1["window_boot_ci95"] = [10.0, 20.0]
    c1["window_ci95_verdict"] = "B_BETTER"
    with pytest.raises(val.ValidationError) as exc1:
        val.validate_e44_receipt(_reseal(d1))
    assert exc1.value.code == "S1_CI_POINT_MISMATCH"

    # Token CI [10.0, 20.0] / B_BETTER contradicting negative delta_nll_a_minus_b
    d2 = copy.deepcopy(e44_base)
    c2 = d2["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][cname]
    c2["token_boot_ci95"] = [10.0, 20.0]
    c2["token_ci95_verdict"] = "B_BETTER"
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_e44_receipt(_reseal(d2))
    assert exc2.value.code == "S1_CI_POINT_MISMATCH"

    # Tight CI contradiction: E44 s4r64_k4v4_mc_vs_nomc point 0.000238393 outside [-0.003, 0.00005]
    tight_name = "s4r64_k4v4_mc_vs_nomc"
    for kind in ("window", "token"):
        d_tight = copy.deepcopy(e44_base)
        ct = d_tight["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][tight_name]
        ct[f"{kind}_boot_ci95"] = [-0.003, 0.00005]
        with pytest.raises(val.ValidationError) as exc_t:
            val.validate_e44_receipt(_reseal(d_tight))
        assert exc_t.value.code == "S1_CI_POINT_MISMATCH"


def test_hold_aware_dynamic_caveats_for_pack_err_gpu_and_power_flag(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
) -> None:
    """Caveats must reflect pack/unpack error, GPU hold, and power_cap_70w_ok flag without false claims."""
    # 1. Non-zero pack/unpack max_int_err -> must NOT claim "0 integer error"
    d44_pack = copy.deepcopy(e44_base)
    d44_pack["bit_exact_verification"]["pack_unpack_checks"]["u1"]["max_int_err"] = 1
    rep_pack = val.validate_multifamily_bundle(_reseal(d44_pack), e45_base, e46_base)
    assert rep_pack["verdict"] == "HOLD"
    assert "E44_PACK_UNPACK_NONZERO_ERR" in rep_pack["holds"]
    assert all(c.isascii() and "0 integer error" not in c for c in rep_pack["caveats"])
    assert "E44=1" in rep_pack["caveats"][1]

    # 2. Non-T4 GPU hold -> must NOT claim "live Tesla T4" and must stay pure ASCII
    d44_gpu = copy.deepcopy(e44_base)
    d44_gpu["hardware_start"]["gpu_name"] = "NVIDIA L4\u00e9"
    rep_gpu = val.validate_multifamily_bundle(_reseal(d44_gpu), e45_base, e46_base)
    assert rep_gpu["verdict"] == "HOLD"
    assert "E44_START_NOT_TESLA_T4" in rep_gpu["holds"]
    assert all(c.isascii() and "live Tesla T4" not in c for c in rep_gpu["caveats"])
    assert "E44_START_NOT_TESLA_T4" in rep_gpu["caveats"][1]
    val.render_markdown(rep_gpu).encode("ascii")

    # 3. power_cap_70w_ok=False with nominal 70.0 W caps -> must NOT claim 70.0 W deviates
    d44_flag = copy.deepcopy(e44_base)
    d44_flag["hardware_start"]["power_cap_70w_ok"] = False
    rep_flag = val.validate_multifamily_bundle(_reseal(d44_flag), e45_base, e46_base)
    assert rep_flag["verdict"] == "HOLD"
    assert "E44_START_POWER_LIMIT_NOT_70W" in rep_flag["holds"]
    assert all(c.isascii() for c in rep_flag["caveats"])
    assert "deviate" not in rep_flag["caveats"][-1]
    assert "power_cap_70w_ok flag is false" in rep_flag["caveats"][-1]


def test_e45_suite0_k_mc_softmax_invariance_keys_and_bounds(
    e45_base: dict[str, Any],
) -> None:
    """E45 k_mc_softmax_invariance must enforce exact keys and tight KL bounds."""
    # per_layer_fp32_kl_max = 99.0 must fail closed
    d1 = copy.deepcopy(e45_base)
    d1["suite_0_geometry_audit"]["k_mc_softmax_invariance"]["per_layer_fp32_kl_max"] = (
        99.0
    )
    with pytest.raises(val.ValidationError) as exc1:
        val.validate_e45_receipt(_reseal(d1))
    assert exc1.value.code == "BAD_RANGE"

    # Extra key rejected
    d2 = copy.deepcopy(e45_base)
    d2["suite_0_geometry_audit"]["k_mc_softmax_invariance"]["injected_key"] = 0.0
    with pytest.raises(val.ValidationError) as exc2:
        val.validate_e45_receipt(_reseal(d2))
    assert exc2.value.code == "SCHEMA_KEYS"

    # Missing required key rejected
    d3 = copy.deepcopy(e45_base)
    del d3["suite_0_geometry_audit"]["k_mc_softmax_invariance"][
        "per_layer_fp32_kl_mean"
    ]
    with pytest.raises(val.ValidationError) as exc3:
        val.validate_e45_receipt(_reseal(d3))
    assert exc3.value.code == "SCHEMA_KEYS"


def test_manifest_all_80_headline_metrics_and_companion_analyzer_verified(
    e44_base: dict[str, Any],
    e45_base: dict[str, Any],
    e46_base: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Every one of 80 headline_verified_metrics keys and companion_analyzer bytes/sha256 must be enforced."""
    r44 = val.validate_e44_receipt(e44_base)
    r45 = val.validate_e45_receipt(e45_base)
    r46 = val.validate_e46_receipt(e46_base)
    hm_orig = manifest_base["headline_verified_metrics"]
    assert len(hm_orig) == 80

    # Mutating ANY single one of the 80 keys must fail closed
    for key, orig_val in hm_orig.items():
        bad_m = copy.deepcopy(manifest_base)
        if isinstance(orig_val, str):
            bad_m["headline_verified_metrics"][key] = "HOLD"
        elif isinstance(orig_val, int):
            bad_m["headline_verified_metrics"][key] = orig_val + 1
        else:
            bad_m["headline_verified_metrics"][key] = (
                1.5 if orig_val == 0.0 else orig_val + max(1.0, abs(orig_val) * 0.5)
            )
        with pytest.raises(val.ValidationError):
            val.validate_bundle_manifest(bad_m, r44, r45, r46)

    # Extra or missing key in headline_verified_metrics rejected
    extra_m = copy.deepcopy(manifest_base)
    extra_m["headline_verified_metrics"]["bogus_metric"] = 1.0
    with pytest.raises(val.ValidationError) as exc_extra:
        val.validate_bundle_manifest(extra_m, r44, r45, r46)
    assert exc_extra.value.code == "SCHEMA_KEYS"

    missing_m = copy.deepcopy(manifest_base)
    del missing_m["headline_verified_metrics"]["e44_unrot_k4v4_s0r0_ppl"]
    with pytest.raises(val.ValidationError) as exc_missing:
        val.validate_bundle_manifest(missing_m, r44, r45, r46)
    assert exc_missing.value.code == "SCHEMA_KEYS"

    # companion_analyzer.sha256 tamper rejected
    bad_sha = copy.deepcopy(manifest_base)
    bad_sha["companion_analyzer"]["sha256"] = "0" * 64
    with pytest.raises(val.ValidationError) as exc_sha:
        val.validate_bundle_manifest(bad_sha, r44, r45, r46)
    assert exc_sha.value.code == "MANIFEST_MISMATCH"

    # companion_analyzer.bytes tamper rejected
    bad_bytes = copy.deepcopy(manifest_base)
    bad_bytes["companion_analyzer"]["bytes"] = (
        int(bad_bytes["companion_analyzer"]["bytes"]) + 1
    )
    with pytest.raises(val.ValidationError) as exc_bytes:
        val.validate_bundle_manifest(bad_bytes, r44, r45, r46)
    assert exc_bytes.value.code == "MANIFEST_MISMATCH"

    # Tampered on-disk validator file rejected via analyzer_path
    tampered_validator = tmp_path / "e44_e45_e46_multifamily_kv_validator.py"
    tampered_validator.write_bytes(MODULE_PATH.read_bytes() + b"\n# tamper\n")
    with pytest.raises(val.ValidationError) as exc_disk:
        val.validate_bundle_manifest(
            manifest_base, r44, r45, r46, analyzer_path=tampered_validator
        )
    assert exc_disk.value.code == "MANIFEST_MISMATCH"


# ---------------------------------------------------------------- CLI & atomic --out
@pytest.mark.parametrize("optimize", [False, True])
def test_cli_archived_summary_markdown_json(optimize: bool) -> None:
    for fmt in ("summary", "markdown", "json"):
        res = _run_cli_proc(["--archived", "--format", fmt], optimize=optimize)
        assert res.returncode == val.EXIT_PASS, res.stderr
        if fmt == "json":
            payload = json.loads(res.stdout)
            assert payload["verdict"] == "PASS"
            assert payload["holds"] == []
            assert payload["manifest_verified"] is True
            assert payload["root_sha256sums_verified"] is True
            assert payload["fleet_watt_credit_w"] == 0.0
        elif fmt == "summary":
            assert "PASS" in res.stdout
            assert "87.84x" in res.stdout
            assert "115.965" in res.stdout
        else:
            assert "# SILICON E44 + E45 + E46" in res.stdout


def test_cli_archived_rejects_digest_override_and_mutual_exclusion() -> None:
    res = _run_cli_proc(["--archived", "--expected-e44-receipt-sha256", "0" * 64])
    assert res.returncode == val.EXIT_ERROR

    res2 = _run_cli_proc(
        ["--e44-receipt", str(val.default_e44_receipt_path(REPO_ROOT))]
    )
    assert res2.returncode == val.EXIT_ERROR


def test_cli_bundle_dir_hold_exit_1_and_tamper_exit_2(tmp_path: Path) -> None:
    bdir = _copy_bundle(tmp_path)
    res_ok = _run_cli_proc(["--bundle-dir", str(bdir), "--format", "summary"])
    assert res_ok.returncode == val.EXIT_PASS, res_ok.stderr

    # Resealed non-70W power cap -> HOLD (exit 1)
    p45 = bdir / "receipts" / val.BUNDLED_E45_RECEIPT_NAME
    d45 = json.loads(p45.read_text(encoding="utf-8"))
    d45["hardware_end"]["enforced_power_cap_w"] = 65.0
    d45["hardware_end"]["power_cap_70w_ok"] = False
    _write_json(p45, _reseal(d45))
    # Remove manifest so manifest file-sha check does not trigger exit 2 first
    (bdir / "BUNDLE_MANIFEST.json").unlink()
    res_hold = _run_cli_proc(["--bundle-dir", str(bdir), "--json"])
    assert res_hold.returncode == val.EXIT_HOLD
    assert json.loads(res_hold.stdout)["verdict"] == "HOLD"

    # Tamper seal without resealing -> ERROR (exit 2)
    d45["total_wall_s"] = 999.0
    _write_json(p45, d45)
    res_err = _run_cli_proc(["--bundle-dir", str(bdir), "--json"])
    assert res_err.returncode == val.EXIT_ERROR
    assert json.loads(res_err.stdout)["error_code"] == "RECEIPT_SEAL_MISMATCH"


def test_cli_atomic_out_safety_and_blocked_stdout_retraction(tmp_path: Path) -> None:
    out_file = tmp_path / "report.json"
    res = _run_cli_proc(["--archived", "--format", "summary", "--out", str(out_file)])
    assert res.returncode == val.EXIT_PASS, res.stderr
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["verdict"] == "PASS"

    # Refuse symlink output
    sym = tmp_path / "link.json"
    sym.symlink_to(out_file)
    res_sym = _run_cli_proc(["--archived", "--out", str(sym)])
    assert res_sym.returncode == val.EXIT_ERROR

    # Refuse clobbering input file
    bdir = _copy_bundle(tmp_path)
    p44 = bdir / "receipts" / val.BUNDLED_E44_RECEIPT_NAME
    res_clobber = _run_cli_proc(["--bundle-dir", str(bdir), "--out", str(p44)])
    assert res_clobber.returncode == val.EXIT_ERROR

    # Retract --out if stdout write fails (closed/blocked pipe)
    retract_target = tmp_path / "retracted.json"
    r_fd, w_fd = os.pipe()
    try:
        os.set_blocking(w_fd, False)
        # Fill the pipe buffer completely so stdout write fails with EAGAIN
        chunk = b"x" * 65536
        while True:
            try:
                os.write(w_fd, chunk)
            except BlockingIOError:
                break
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "silicon_research.e44_e45_e46_multifamily_kv_validator",
                "--archived",
                "--format",
                "json",
                "--out",
                str(retract_target),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=w_fd,
            stderr=subprocess.PIPE,
            check=False,
        )
        assert proc.returncode == val.EXIT_ERROR
        assert not retract_target.exists()
    finally:
        os.close(r_fd)
        os.close(w_fd)
