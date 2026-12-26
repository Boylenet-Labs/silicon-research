"""Hermetic tests for Bundle 15 (SILICON E43 + E43b real-LLM KV) validator & CLI.

Covers:
  * Positive control against archived Bundle 15 (`15_colab_t4_real_llm_kv_e43_e43b/`)
    with all receipt file SHA-256s, canonical compact-ASCII `receipt_sha256` seals,
    recorded `script_sha256` pins, `BUNDLE_MANIFEST.json` cross-checks, and root
    `SHA256SUMS.txt` verification (`verdict == PASS`, `holds == []`, `0.0 W` credit).
  * AST verification of zero bare `assert` statements in the validator (`-O`-safe).
  * Strict JSON admission & adversarial mutation tests: `NaN`/`Infinity`/`1e400`,
    duplicate keys, int64 overflow, unpaired UTF-16 surrogates, bool-as-int/float,
    RFC1918 private IP detection, and non-zero/non-numeric `*credit*` rejection.
  * Per-field mutation & falsification tests for E43 (tampered `receipt_sha256`,
    Layer-0 norm collapse, `raw/mc` 4K KL reduction bounds, kurtosis, Suite A/B/C),
    E43b (tampered `K3V2` `100/100` NIAH, `K1V1_l2` `0/100` & `K1V1_uip` `15/100`
    honest negative result, paired CI / win-count / McNemar / Wilson invariants,
    Suite 1/2/3), cross-receipt provenance parity, and `BUNDLE_MANIFEST.json`.
  * Dynamic telemetry caveats on non-70 W HOLD receipts (`65 W` and `250 W`).
  * CLI exit codes (0 PASS, 1 HOLD, 2 ERROR), `--archived`/`--pinned` immutable lock,
    `--bundle-dir`, `--e43-receipt`/`--e43b-receipt`, `--format summary|markdown|json`,
    atomic `--out` clobber/symlink safety, and `--out` retraction on blocked stdout.
"""

from __future__ import annotations

import ast
import copy
import errno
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

from silicon_research import e43_e43b_real_llm_kv_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / "e43_e43b_real_llm_kv_validator.py"
BUNDLE_DIR = REPO_ROOT / val.BUNDLED_DIR_REL


@pytest.fixture(scope="module")
def e43_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e43_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E43_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def e43b_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_e43b_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E43B_RECEIPT_FILE_SHA256
    return doc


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


def _copy_bundle(tmp_path: Path) -> Path:
    dst = tmp_path / "bundle15"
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
    cmd.extend(["-m", "silicon_research.e43_e43b_real_llm_kv_validator", *args])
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
def test_archived_bundle15_passes_all_pins() -> None:
    report = val.validate_archived_bundle15(REPO_ROOT)
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
    assert report["manifest_verified"] is True
    assert report["root_sha256sums_verified"] is True
    assert report["live_gpu_activation"] is False
    assert report["fleet_watt_credit_w"] == 0.0
    assert report["speculative_watt_credit_w"] == 0.0
    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")

    m43 = report["e43"]["metrics"]
    assert m43["l0_k_bias_max_head_l2_norm"] == pytest.approx(821.164)
    assert m43["l0_norm_reduction_x"] == pytest.approx(41.7223)
    assert m43["raw_mc_4k_kl_reduction_min_x"] == pytest.approx(85.4602, abs=1e-2)
    assert m43["raw_mc_4k_kl_reduction_max_x"] == pytest.approx(377.0967, abs=1e-2)

    m43b = report["e43b"]["metrics"]
    assert m43b["rotation_4bit_dppl_gain_x"] > 4.5
    assert m43b["k3v2_uip_ppl"] < m43b["k2v3_uip_ppl"]
    assert m43b["k3v2_uip_kl"] < m43b["k2v3_uip_kl"]
    assert m43b["k3v2_uip_niah_100"] == 100
    assert m43b["k2v3_uip_niah_100"] == 100
    assert m43b["k2v2_uip_niah_100"] == 100
    assert m43b["k2v2_l2_niah_100"] == 98
    assert m43b["k1v1_uip_niah_100"] == 15
    assert m43b["k1v1_l2_const_niah_100"] == 11
    assert m43b["k1v1_l2_niah_100"] == 0
    assert m43b["neg_ctrl_zero_kv_niah_100"] == 0
    assert m43b["k1v1_uip_ppl"] > m43b["k1v1_l2_ppl"]


def test_zero_bare_asserts_in_validator() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert asserts == [], f"bare assert found at lines {asserts} in {MODULE_PATH}"


def test_bundle15_docs_zero_forbidden_hype_terms() -> None:
    forbidden = re.compile(r"\b(?:lossless|sustained)\b", re.IGNORECASE)
    for rel in ("BUNDLE_MANIFEST.json", "README.md"):
        text = (BUNDLE_DIR / rel).read_text(encoding="utf-8")
        assert forbidden.search(text) is None, f"forbidden term in {rel}"


def test_render_summary_and_markdown_pure_ascii() -> None:
    report = val.validate_archived_bundle15(REPO_ROOT)
    summary = val.render_summary(report)
    md = val.render_markdown(report)
    summary.encode("ascii")
    md.encode("ascii")
    for token in (
        "PASS",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "821.164",
        "41.7223",
        "85.46x-377.10x",
        "K3V2_uip=100/100",
        "K2V2_l2=98/100",
        "K1V1_uip=15/100",
        "K1V1_l2=0/100",
        "0.0 W",
    ):
        assert token in summary
    assert "# SILICON E43 + E43b Real-LLM KV Validation (PASS)" in md


def test_rademacher_mask_and_math_helpers() -> None:
    digest = hashlib.sha256(b"SILICON-E39-RADEMACHER-128").digest()
    expected = tuple(
        f"0x{int.from_bytes(digest[i : i + 4], 'little'):08X}" for i in range(0, 16, 4)
    )
    assert val.EXPECTED_RADEMACHER_MASK_HEX == expected

    lo, hi = val.wilson_ci95(100, 100)
    assert lo == pytest.approx(0.963007, abs=1e-5)
    assert hi == pytest.approx(1.0, abs=1e-6)
    assert val.mcnemar_exact_two_sided(15, 0) == pytest.approx(6.10352e-5, abs=1e-7)
    assert val.mcnemar_exact_two_sided(0, 0) == 1.0
    assert val.mcnemar_exact_two_sided(11, 0) == pytest.approx(0.000976562, abs=1e-7)

    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.wilson_ci95(5, 4)
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.mcnemar_exact_two_sided(-1, 2)


# ---------------------------------------------------------------- strict JSON & admission
@pytest.mark.parametrize(
    "payload",
    [
        b'{"a": NaN}',
        b'{"a": Infinity}',
        b'{"a": -Infinity}',
        b'{"a": 1e400}',
        b'{"a": -1e400}',
        b'{"a": 1, "a": 2}',
        b'{"a": 999999999999999999999}',
        b'{"a": -999999999999999999999}',
        b"[1, 2, 3]",
        b"\xff\xfe",
        b"{bad json",
        b"[" * 70 + b"]" * 70,
    ],
)
def test_parse_receipt_rejects_malformed_json(payload: bytes) -> None:
    with pytest.raises(val.ValidationError):
        val.parse_receipt(payload)


def test_parse_receipt_rejects_oversized_payload() -> None:
    with pytest.raises(val.ValidationError, match="TOO_LARGE"):
        val.parse_receipt(b" " * (val.MAX_BYTES + 1))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_in_memory_non_finite_rejected(e43_base: dict[str, Any], bad: float) -> None:
    doc = copy.deepcopy(e43_base)
    doc["total_wall_s"] = bad
    with pytest.raises(val.ValidationError, match="NON_FINITE"):
        val.validate_e43_receipt(doc)


def test_unpaired_surrogate_rejected(e43_base: dict[str, Any]) -> None:
    doc = copy.deepcopy(e43_base)
    doc["script_sha256_source"] = "bad\ud800text"
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.validate_e43_receipt(doc)


def test_credit_fields_rejected(e43_base: dict[str, Any]) -> None:
    doc = copy.deepcopy(e43_base)
    doc["fleet_watt_credit_w"] = 1.0
    with pytest.raises(val.ValidationError, match="WATT_CREDIT_NONZERO"):
        val.validate_e43_receipt(doc)

    doc2 = copy.deepcopy(e43_base)
    doc2["extra_credit_note"] = "10W"
    with pytest.raises(val.ValidationError, match="UNEXPECTED_CREDIT"):
        val.validate_e43_receipt(doc2)

    doc3 = copy.deepcopy(e43_base)
    doc3["speculative_watt_credit_w"] = True
    with pytest.raises(val.ValidationError, match="UNEXPECTED_CREDIT"):
        val.validate_e43_receipt(doc3)


@pytest.mark.parametrize(
    "parts",
    [(10, 0, 0, 1), (172, 16, 5, 9), (192, 168, 1, 50)],
)
def test_rfc1918_private_ip_rejected(
    e43_base: dict[str, Any], parts: tuple[int, int, int, int]
) -> None:
    doc = copy.deepcopy(e43_base)
    ip = ".".join(str(p) for p in parts)
    doc["script_sha256_source"] = f"captured on {ip}"
    with pytest.raises(val.ValidationError, match="PRIVATE_IP_DETECTED"):
        val.validate_e43_receipt(doc)


# ---------------------------------------------------------------- E43 mutations
def test_e43_bad_self_seal_and_pins(e43_base: dict[str, Any]) -> None:
    doc = copy.deepcopy(e43_base)
    doc["total_wall_s"] = 483.0
    with pytest.raises(val.ValidationError, match="BAD_SELF_SEAL"):
        val.validate_e43_receipt(doc)

    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e43_receipt(
            e43_base,
            receipt_file_sha256="0" * 64,
            expected_receipt_file_sha256=val.EXPECTED_E43_RECEIPT_FILE_SHA256,
        )
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e43_receipt(e43_base, expected_receipt_sha256="1" * 64)
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e43_receipt(e43_base, expected_script_sha256="2" * 64)
    with pytest.raises(val.ValidationError, match="MISSING_DIGEST"):
        val.validate_e43_receipt(e43_base, expected_receipt_file_sha256="3" * 64)
    with pytest.raises(val.ValidationError, match="BAD_PIN"):
        val.validate_e43_receipt(e43_base, expected_receipt_sha256="not-hex")


def test_e43_missing_extra_keys_and_bad_experiment(e43_base: dict[str, Any]) -> None:
    doc = copy.deepcopy(e43_base)
    doc["experiment"] = "WRONG"
    with pytest.raises(val.ValidationError, match="BAD_EXPERIMENT"):
        val.validate_e43_receipt(_reseal(doc))

    doc2 = copy.deepcopy(e43_base)
    doc2["extra"] = 1
    with pytest.raises(val.ValidationError, match="SCHEMA_KEYS"):
        val.validate_e43_receipt(_reseal(doc2))

    doc3 = copy.deepcopy(e43_base)
    del doc3["status"]
    with pytest.raises(val.ValidationError, match="SCHEMA_KEYS"):
        val.validate_e43_receipt(_reseal(doc3))

    doc4 = copy.deepcopy(e43_base)
    doc4["timestamp_utc"] = "2026-12-25 19:54:36"
    with pytest.raises(val.ValidationError, match="BAD_TIMESTAMP"):
        val.validate_e43_receipt(_reseal(doc4))


@pytest.mark.parametrize(
    ("mut", "expected_hold"),
    [
        ("status", "E43_STATUS_NOT_OK"),
        ("gpu", "E43_HW_START_NOT_TESLA_T4"),
        ("hw_mismatch", "E43_HW_START_END_MISMATCH"),
        ("power_65w", "E43_HW_START_POWER_LIMIT_NOT_70W"),
        ("power_250w", "E43_HW_END_POWER_LIMIT_NOT_70W"),
        ("cc", "E43_NOT_SM75"),
        ("model_id", "E43_MODEL_MISMATCH"),
        ("model_rev", "E43_MODEL_REVISION_MISMATCH"),
        ("dataset", "E43_DATASET_MISMATCH"),
        ("pack_err", "E43_PACK_UNPACK_ERROR_U6_4PLUS2"),
        ("raw_mc_kl_ratio", "E43_RAW_MC_4K_KL_REDUCTION_BELOW_50X"),
        ("raw_ppl", "E43_RAW_PPL_COLLAPSE_NOT_CONFIRMED"),
        ("l0_bias", "E43_L0_BIAS_ANOMALY_NOT_CONFIRMED"),
        ("kurtosis", "E43_KURTOSIS_COLLAPSE_FAILED"),
        ("emp_uip", "E43_EMPIRICAL_UIP_RATIO_MISMATCH"),
        ("neg_b", "E43_SUITE_B_NEG_CTRL_NOT_EXPLODED"),
        ("fp16_c", "E43_SUITE_C_4096_FP16_REF_NOT_10"),
        ("neg_c", "E43_SUITE_C_8192_NEG_CTRL_ZERO_KV_NOT_ZERO"),
    ],
)
def test_e43_gate_holds(e43_base: dict[str, Any], mut: str, expected_hold: str) -> None:
    doc = copy.deepcopy(e43_base)
    if mut == "status":
        doc["status"] = "FAIL"
    elif mut == "gpu":
        doc["hardware_start"]["gpu_name"] = "Tesla V100"
    elif mut == "hw_mismatch":
        doc["hardware_end"]["driver_version"] = "999.00.00"
    elif mut == "power_65w":
        doc["hardware_start"]["enforced_power_cap_w"] = 65.0
    elif mut == "power_250w":
        doc["hardware_end"]["enforced_power_cap_w"] = 250.0
    elif mut == "cc":
        doc["software"]["compute_capability"] = [8, 0]
    elif mut == "model_id":
        doc["model"]["model_id"] = "other/model"
    elif mut == "model_rev":
        doc["model"]["revision_sha"] = "0" * 40
    elif mut == "dataset":
        doc["dataset"]["dataset_sha"] = "0" * 40
    elif mut == "pack_err":
        doc["bit_exact_verification"]["pack_unpack_checks"]["u6_4plus2"][
            "max_int_err"
        ] = 1
    elif mut == "raw_mc_kl_ratio":
        # Tamper raw_unrot_k4v4__s0r0 KL down so raw/mc ratio drops below 50x
        doc["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"][
            "raw_unrot_k4v4__s0r0"
        ]["kl_div_mean"] = 1.0
    elif mut == "raw_ppl":
        fp = doc["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"]["fp16_ref"][
            "ppl"
        ]
        m = doc["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"][
            "raw_e40_fwht_k4v6__s0r0"
        ]
        m["nll_mean"] = math.log(20.0)
        m["ppl"] = 20.0
        m["delta_ppl_vs_fp16"] = 20.0 - fp
        m["ppl_ratio_vs_fp16"] = 20.0 / fp
    elif mut == "l0_bias":
        doc["suite_a_activation_and_attention"]["kurtosis_summary"][
            "top_k_proj_bias_layers"
        ][0]["max_head_l2_norm"] = 100.0
    elif mut == "kurtosis":
        ks = doc["suite_a_activation_and_attention"]["kurtosis_summary"]
        ks["k_raw_after_fwht"]["mean"] = 6.0
        ks["k_raw_kurtosis_reduction_mean"] = ks["k_raw_before_fwht"]["mean"] / 6.0
    elif mut == "emp_uip":
        doc["suite_a_activation_and_attention"]["uip_ratio_summary"][
            "k2_fwht_s_uip_over_s_l2"
        ]["mean"] = 1.25
    elif mut == "neg_b":
        fp = doc["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"]["fp16_ref"][
            "ppl"
        ]
        m = doc["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"][
            "neg_ctrl_zero_kv"
        ]
        m["nll_mean"] = math.log(50.0)
        m["ppl"] = 50.0
        m["delta_ppl_vs_fp16"] = 50.0 - fp
        m["ppl_ratio_vs_fp16"] = 50.0 / fp
        doc["negative_controls_summary"]["suite_b_4k_neg_zero_ppl"] = 50.0
    elif mut == "fp16_c":
        m = doc["suite_c_passkey_niah"]["contexts"]["4096"]["methods"]["fp16_ref"]
        m["exact_matches"] = 9
        m["exact_match_rate"] = 0.9
        m["per_depth_exact"][0] = 0
        m["samples"][0]["exact"] = False
        doc["negative_controls_summary"]["suite_c_4k_fp16_exact"] = 9
    elif mut == "neg_c":
        m = doc["suite_c_passkey_niah"]["contexts"]["8192"]["methods"][
            "neg_ctrl_zero_kv"
        ]
        m["exact_matches"] = 1
        m["exact_match_rate"] = 0.1
        m["per_depth_exact"][0] = 1
        m["samples"][0]["exact"] = True
        doc["negative_controls_summary"]["suite_c_8k_neg_zero_exact"] = 1

    res = val.validate_e43_receipt(_reseal(doc))
    assert res["verdict"] == "HOLD"
    assert expected_hold in res["holds"]


@pytest.mark.parametrize(
    "mut",
    [
        "rad_mask",
        "bool_as_int",
        "bool_as_float",
        "catalog_dup",
        "catalog_bytes",
        "pack_bytes",
        "per_layer_norm_red",
        "l0_red",
        "cos_mean",
        "sb_ppl",
        "sc_exact",
        "nc_cross",
    ],
)
def test_e43_contradictions_rejected(e43_base: dict[str, Any], mut: str) -> None:
    doc = copy.deepcopy(e43_base)
    if mut == "rad_mask":
        doc["model"]["rad_mask_hex"][0] = "0xDEADBEEF"
    elif mut == "bool_as_int":
        doc["model"]["num_hidden_layers"] = True
    elif mut == "bool_as_float":
        doc["total_wall_s"] = True
    elif mut == "catalog_dup":
        doc["method_catalog"][1]["name"] = doc["method_catalog"][0]["name"]
    elif mut == "catalog_bytes":
        doc["method_catalog"][2]["bits_per_elem_eff"] = 9.0
    elif mut == "pack_bytes":
        doc["bit_exact_verification"]["pack_unpack_checks"]["u4"][
            "packed_bytes_per_row"
        ] = 32
    elif mut == "per_layer_norm_red":
        doc["suite_a_activation_and_attention"]["per_layer_activation_stats"][0][
            "k_mc_norm_reduction_x"
        ] = 99.0
    elif mut == "l0_red":
        doc["suite_a_activation_and_attention"]["kurtosis_summary"][
            "l0_norm_reduction_x"
        ] = 99.0
    elif mut == "cos_mean":
        doc["suite_a_activation_and_attention"]["methods"]["e39_fwht_k4v4"][
            "attn_out_cosine_mean"
        ] = 0.5
    elif mut == "sb_ppl":
        doc["suite_b_ppl_kl_top1"]["contexts"]["4096"]["methods"]["e39_fwht_k4v4"][
            "ppl"
        ] = 99.0
    elif mut == "sc_exact":
        doc["suite_c_passkey_niah"]["contexts"]["4096"]["methods"]["fp16_ref"][
            "exact_matches"
        ] = 5
    elif mut == "nc_cross":
        doc["negative_controls_summary"]["suite_c_4k_fp16_exact"] = 5

    with pytest.raises(val.ValidationError):
        val.validate_e43_receipt(_reseal(doc))


# ---------------------------------------------------------------- E43b mutations
def test_e43b_bad_self_seal_and_pins(e43b_base: dict[str, Any]) -> None:
    doc = copy.deepcopy(e43b_base)
    doc["total_wall_s"] = 587.0
    with pytest.raises(val.ValidationError, match="BAD_SELF_SEAL"):
        val.validate_e43b_receipt(doc)

    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e43b_receipt(e43b_base, expected_receipt_sha256="a" * 64)
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e43b_receipt(
            e43b_base,
            receipt_file_sha256="b" * 64,
            expected_receipt_file_sha256=val.EXPECTED_E43B_RECEIPT_FILE_SHA256,
        )
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e43b_receipt(e43b_base, expected_script_sha256="c" * 64)


def _tamper_e43b_k3v2_niah_to_99(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    ctx = out["suite_2_high_n_passkey_niah"]["contexts"]["4096"]["methods"][
        "e41_fwht_k3v2_uip__s4r64"
    ]
    ctx["exact_matches"] = 49
    ctx["exact_match_rate"] = 0.98
    ctx["per_trial_exact"][0] = 0
    ctx["wilson_ci95"] = list(val.wilson_ci95(49, 50))
    ctx["failed_trials"] = [
        {"trial_idx": 0, "depth_pct": 5.0, "passkey": "0", "extracted": "1"}
    ]
    cb = out["suite_2_high_n_passkey_niah"]["combined_100_trials"][
        "e41_fwht_k3v2_uip__s4r64"
    ]
    cb["exact_matches_100"] = 99
    cb["exact_match_rate"] = 0.99
    cb["wilson_ci95"] = list(val.wilson_ci95(99, 100))
    for mkey, flip_a in (
        ("iso84B_k2v3_uip_vs_k3v2_uip", True),
        ("k3v2_uip_vs_l2", False),
    ):
        m = out["suite_2_high_n_passkey_niah"]["paired_mcnemar_tests"][mkey]
        for bkt in ("at_4096", "combined_100"):
            m[bkt]["both_pass"] -= 1
            m[bkt]["a_only_wins" if flip_a else "b_only_wins"] += 1
            m[bkt]["discordant_total"] = 1
            m[bkt]["p_mcnemar_exact_two_sided"] = 1.0
    return out


@pytest.mark.parametrize(
    ("mut", "expected_hold"),
    [
        ("status", "E43B_STATUS_NOT_OK"),
        ("power_65w", "E43B_HW_END_POWER_LIMIT_NOT_70W"),
        ("k3v2_niah_99", "E43B_SUITE2_84B_UIP_NOT_100"),
        ("k3v2_ppl_hold", "E43B_K3V2_UIP_BYTE_ISO_WIN_FAILED"),
        ("rot_hold", "E43B_ROTATION_4BIT_GAIN_BELOW_4X"),
        ("k1_ppl_hold", "E43B_K1V1_UIP_PPL_REGRESSION_NOT_CONFIRMED"),
        ("s3_tradeoff", "E43B_SUITE3_ALIGNMENT_TRADEOFF_NOT_CONFIRMED"),
        ("dual_cos", "E43B_DUAL_KV_EQUIV_FAILED"),
        ("overlap_pos", "E43B_SUITE1_WINDOWS_OVERLAP"),
    ],
)
def test_e43b_gate_holds(
    e43b_base: dict[str, Any], mut: str, expected_hold: str
) -> None:
    doc = copy.deepcopy(e43b_base)
    if mut == "status":
        doc["status"] = "HOLD"
    elif mut == "power_65w":
        doc["hardware_end"]["enforced_power_cap_w"] = 65.0
    elif mut == "k3v2_niah_99":
        doc = _tamper_e43b_k3v2_niah_to_99(doc)
    elif mut == "k3v2_ppl_hold":
        c = doc["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
            "iso84B_k2v3_uip_vs_k3v2_uip"
        ]
        c["token_boot_ci95"] = [-0.01, 0.02]
        c["token_ci95_verdict"] = "CI_CROSSES_ZERO"
    elif mut == "rot_hold":
        c = doc["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
            "rotation_k4v4_asym_fwht_vs_unrot"
        ]
        c["window_boot_ci95"] = [-0.03, 0.01]
        c["window_ci95_verdict"] = "CI_CROSSES_ZERO"
    elif mut == "k1_ppl_hold":
        c = doc["suite_1_multiwindow_ppl_ci"]["paired_contrasts"]["k1v1_uip_vs_l2"]
        c["window_boot_ci95"] = [-0.01, 0.2]
        c["window_ci95_verdict"] = "CI_CROSSES_ZERO"
    elif mut == "s3_tradeoff":
        c1 = doc["suite_3_alignment_sweep_fixed_v"]["alignments"]["cos_1.0"]
        c1["methods"]["k2_uip"]["softmax_l1"]["mean"] = 0.05
        c1["methods"]["k2_uip"]["softmax_l1"]["ci95"] = [0.04, 0.06]
        c1["methods"]["k2_mmse_const"]["softmax_l1"]["mean"] = 0.04
        c1["methods"]["k2_mmse_const"]["softmax_l1"]["ci95"] = [0.03, 0.05]
        # Keep paired contrasts consistent
        am = c1["methods"]
        for cname, (aa, ab) in val._E43B_SUITE3_CONTRAST_ARMS.items():
            ma = am[aa]["softmax_l1"]["mean"]
            mb = am[ab]["softmax_l1"]["mean"]
            cv = c1["paired_contrasts_softmax_l1"][cname]
            cv["delta_softmax_l1_a_minus_b"] = ma - mb
            cv["error_reduction_b_over_a"] = mb / ma
            cv["ci95"] = [ma - mb - 0.01, ma - mb + 0.01]
    elif mut == "dual_cos":
        doc["runtime_equivalence_check"]["dual_kv_vs_sequential_q72_k2v3_uip"][
            "cos"
        ] = 0.99
    elif mut == "overlap_pos":
        doc["suite_1_multiwindow_ppl_ci"]["window_starts"][1] = 100

    res = val.validate_e43b_receipt(_reseal(doc))
    assert res["verdict"] == "HOLD"
    assert expected_hold in res["holds"]


@pytest.mark.parametrize(
    "mut",
    [
        "win_wins_mismatch",
        "ci_verdict_mismatch",
        "ci_not_bracketing",
        "niah_sum_mismatch",
        "wilson_tampered",
        "mcnemar_p_tampered",
        "bool_as_int_niah",
    ],
)
def test_e43b_paired_ci_and_win_count_contradictions_rejected(
    e43b_base: dict[str, Any], mut: str
) -> None:
    doc = copy.deepcopy(e43b_base)
    if mut == "win_wins_mismatch":
        doc["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
            "rotation_k4v4_asym_fwht_vs_unrot"
        ]["window_wins_a_of_16"] = 14
    elif mut == "ci_verdict_mismatch":
        doc["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
            "rotation_k4v4_asym_fwht_vs_unrot"
        ]["window_ci95_verdict"] = "B_BETTER"
    elif mut == "ci_not_bracketing":
        doc["suite_1_multiwindow_ppl_ci"]["paired_contrasts"][
            "rotation_k4v4_asym_fwht_vs_unrot"
        ]["window_boot_ci95"] = [-0.5, -0.4]
    elif mut == "niah_sum_mismatch":
        doc["suite_2_high_n_passkey_niah"]["contexts"]["4096"]["methods"][
            "e41_fwht_k3v2_uip__s4r64"
        ]["exact_matches"] = 49
    elif mut == "wilson_tampered":
        doc["suite_2_high_n_passkey_niah"]["combined_100_trials"][
            "e41_fwht_k3v2_uip__s4r64"
        ]["wilson_ci95"] = [0.5, 1.0]
    elif mut == "mcnemar_p_tampered":
        doc["suite_2_high_n_passkey_niah"]["paired_mcnemar_tests"]["k1v1_uip_vs_l2"][
            "combined_100"
        ]["p_mcnemar_exact_two_sided"] = 0.5
    elif mut == "bool_as_int_niah":
        doc["suite_2_high_n_passkey_niah"]["contexts"]["4096"]["methods"][
            "e41_fwht_k3v2_uip__s4r64"
        ]["per_trial_exact"][0] = True

    with pytest.raises(val.ValidationError):
        val.validate_e43b_receipt(_reseal(doc))


def test_cross_receipt_provenance_mismatch_and_dynamic_power_caveat(
    e43_base: dict[str, Any], e43b_base: dict[str, Any]
) -> None:
    d43 = copy.deepcopy(e43_base)
    d43["hardware_start"]["driver_version"] = "599.00.00"
    d43["hardware_end"]["driver_version"] = "599.00.00"
    report = val.validate_e43_bundle(_reseal(d43), e43b_base)
    assert report["verdict"] == "HOLD"
    assert "CROSS_RECEIPT_PROVENANCE_MISMATCH" in report["holds"]

    d43_p = copy.deepcopy(e43_base)
    d43_p["hardware_start"]["enforced_power_cap_w"] = 65.0
    d43_p["hardware_end"]["enforced_power_cap_w"] = 250.0
    rep_p = val.validate_e43_bundle(_reseal(d43_p), e43b_base)
    assert rep_p["verdict"] == "HOLD"
    assert any("65.0 W" in c and "250.0 W" in c for c in rep_p["caveats"])


# ---------------------------------------------------------------- manifest mutations
@pytest.mark.parametrize(
    "mut",
    [
        "bad_schema",
        "bad_bundle_id",
        "bad_license",
        "tampered_k3v2_niah",
        "tampered_raw_mc_kl",
        "nonzero_credit",
        "tampered_e43_seal",
        "tampered_orig_sha",
    ],
)
def test_bundle_manifest_mutations_rejected(
    e43_base: dict[str, Any],
    e43b_base: dict[str, Any],
    manifest_base: dict[str, Any],
    mut: str,
) -> None:
    m = copy.deepcopy(manifest_base)
    if mut == "bad_schema":
        m["schema"] = "wrong.schema.v1"
    elif mut == "bad_bundle_id":
        m["bundle_id"] = "WRONG-BUNDLE"
    elif mut == "bad_license":
        m["policy"]["license"] = "MIT"
    elif mut == "tampered_k3v2_niah":
        m["headline_verified_metrics"]["e43b_k3v2_uip_niah_100"] = 99
    elif mut == "tampered_raw_mc_kl":
        m["headline_verified_metrics"]["e43_raw_mc_4k_kl_reduction_min_x"] = 10.0
    elif mut == "nonzero_credit":
        m["headline_verified_metrics"]["fleet_watt_credit_w"] = 5.0
    elif mut == "tampered_e43_seal":
        m["raw_receipts"][0]["embedded_receipt_sha256"] = "0" * 64
    elif mut == "tampered_orig_sha":
        m["raw_receipts"][0]["original_verbatim_file_sha256"] = "f" * 64

    with pytest.raises(val.ValidationError):
        val.validate_e43_bundle(
            e43_base,
            e43b_base,
            e43_receipt_file_sha256=val.EXPECTED_E43_RECEIPT_FILE_SHA256,
            e43b_receipt_file_sha256=val.EXPECTED_E43B_RECEIPT_FILE_SHA256,
            manifest_doc=m,
        )


# ---------------------------------------------------------------- atomic I/O & CLI
def test_write_and_retract_report_safety(tmp_path: Path) -> None:
    report = val.validate_archived_bundle15(REPO_ROOT)
    out = tmp_path / "report.json"
    inp = tmp_path / "input.json"
    inp.write_text("{}", encoding="utf-8")

    # Clobber input refused
    with pytest.raises(val.ValidationError, match="OUTPUT_CLOBBERS_INPUT"):
        val.write_report(inp, report, inputs=[inp])

    # Symlink target refused
    link = tmp_path / "link.json"
    link.symlink_to(out)
    with pytest.raises(val.ValidationError, match="BAD_OUTPUT"):
        val.write_report(link, report)

    # Atomic publish & retract
    ident = val.write_report(out, report, inputs=[inp])
    parsed = json.loads(out.read_text(encoding="utf-8"))
    assert parsed["verdict"] == "PASS"
    assert val.retract_report(out, ident) is True
    assert not out.exists()


@pytest.mark.parametrize("optimize", [False, True])
def test_cli_archived_summary_markdown_json_and_out(
    tmp_path: Path, optimize: bool
) -> None:
    out = tmp_path / f"out_{int(optimize)}.json"
    proc = _run_cli_proc(
        ["--archived", "--format", "summary", "--out", str(out)], optimize=optimize
    )
    assert proc.returncode == val.EXIT_PASS, proc.stderr
    assert "SILICON E43+E43b REAL-LLM-KV PASS" in proc.stdout
    assert "Holds: none" in proc.stdout
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["verdict"] == "PASS"
    assert saved["holds"] == []
    assert saved["manifest_verified"] is True
    assert saved["root_sha256sums_verified"] is True

    proc_json = _run_cli_proc(["--archived", "--format", "json"], optimize=optimize)
    assert proc_json.returncode == val.EXIT_PASS
    jdoc = json.loads(proc_json.stdout)
    assert jdoc["verdict"] == "PASS"
    assert jdoc["report_sha256"] == val.canonical_sha256(jdoc, "report_sha256")

    proc_md = _run_cli_proc(["--archived", "--format", "markdown"], optimize=optimize)
    assert proc_md.returncode == val.EXIT_PASS
    assert "# SILICON E43 + E43b Real-LLM KV Validation (PASS)" in proc_md.stdout


def test_cli_exit_codes_and_locked_archived_rejection(
    tmp_path: Path, e43b_base: dict[str, Any]
) -> None:
    # --archived rejects digest pin override (exit 2)
    proc_lock = _run_cli_proc(["--archived", "--expected-e43-receipt-sha256", "0" * 64])
    assert proc_lock.returncode == val.EXIT_ERROR

    # Missing paired receipt arg (exit 2)
    proc_pair = _run_cli_proc(
        ["--e43-receipt", str(val.default_e43_receipt_path(REPO_ROOT))]
    )
    assert proc_pair.returncode == val.EXIT_ERROR

    # HOLD receipt via --e43-receipt/--e43b-receipt exits 1 (EXIT_HOLD)
    hold_e43b = _write_json(
        tmp_path / "e43b_hold.json", _reseal(_tamper_e43b_k3v2_niah_to_99(e43b_base))
    )
    proc_hold = _run_cli_proc(
        [
            "--e43-receipt",
            str(val.default_e43_receipt_path(REPO_ROOT)),
            "--e43b-receipt",
            str(hold_e43b),
            "--format",
            "json",
        ]
    )
    assert proc_hold.returncode == val.EXIT_HOLD
    hold_doc = json.loads(proc_hold.stdout)
    assert hold_doc["verdict"] == "HOLD"
    assert "E43B_SUITE2_84B_UIP_NOT_100" in hold_doc["holds"]

    # Tampered receipt_sha256 exits 2 (EXIT_ERROR)
    bad_e43b = copy.deepcopy(e43b_base)
    bad_e43b["total_wall_s"] = 999.0
    bad_path = _write_json(tmp_path / "e43b_bad.json", bad_e43b)
    proc_err = _run_cli_proc(
        [
            "--e43-receipt",
            str(val.default_e43_receipt_path(REPO_ROOT)),
            "--e43b-receipt",
            str(bad_path),
            "--format",
            "json",
        ]
    )
    assert proc_err.returncode == val.EXIT_ERROR
    assert "BAD_SELF_SEAL" in proc_err.stderr

    # --bundle-dir copy passes cleanly
    bcopy = _copy_bundle(tmp_path)
    proc_dir = _run_cli_proc(["--bundle-dir", str(bcopy), "--format", "summary"])
    assert proc_dir.returncode == val.EXIT_PASS


@pytest.mark.parametrize("optimize", [False, True])
def test_cli_retracts_out_on_blocked_nonblocking_pipe(
    tmp_path: Path, optimize: bool
) -> None:
    r_fd, w_fd = os.pipe()
    try:
        os.set_blocking(w_fd, False)
        # Fill pipe buffer until EAGAIN
        chunk = b"X" * 4096
        while True:
            try:
                os.write(w_fd, chunk)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                raise
        out = tmp_path / f"retract_{int(optimize)}.json"
        cmd = [sys.executable, "-B"]
        if optimize:
            cmd.append("-O")
        cmd.extend(
            [
                "-u",
                "-m",
                "silicon_research.e43_e43b_real_llm_kv_validator",
                "--archived",
                "--format",
                "json",
                "--out",
                str(out),
            ]
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=w_fd,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        assert proc.returncode == val.EXIT_ERROR
        assert not out.exists()
    finally:
        os.close(r_fd)
        os.close(w_fd)
