"""Hermetic adversarial tests for the Bundle 14 SILICON E42 1-bit 1M-token T4 validator.

Covers:
  * Positive control against bundled ``14_colab_t4_1bit_1m_kv_e42/`` (all 4 pinned
    SHA-256 digests: receipt file, canonical self-seal, frozen script, and statically
    AST-extracted ``CUDA_KERNEL_SRC``, zero holds, 0.0 W watt credit).
  * AST verification of zero bare ``assert`` statements in the validator (``-O``-safe).
  * Per-field mutation/falsification tests for metadata, telemetry, CUDA/PTXAS,
    Pillar C, Pillar A, Pillar B1, and Pillar B2 invariants and arithmetic.
  * Dynamic ``_build_caveats`` verification across PASS and HOLD mutations (incl.
    65 W, 60 W, and 250 W non-70 W HOLDs, non-T4 GPU HOLD, PTXAS spill/count HOLD,
    and B2 PPL/NIAH HOLDs).
  * Strict JSON admission, NaN/Inf/1e400/duplicate-key/surrogate/bool-as-int attacks
    across data AND metadata, dynamically constructed RFC1918 address rejection, and
    non-zero ``*credit*`` rejection.
  * Manifest tampering, symlink/traversal/non-regular-file refusal, ``CUDA_KERNEL_SRC``
    AST rebinding refusal, and atomic ``write_report`` / ``retract_report`` safety.
  * CLI ``--archived`` / ``--pinned`` / ``--evidence-dir`` / ``--receipt`` / ``--script``
    / ``--format summary|markdown|json`` / ``--json`` / ``--out`` / exit codes 0, 1, 2,
    ``/dev/full``, ASCII stdout, and real ``os.pipe()`` ``O_NONBLOCK`` full and partial
    pipes under both ``python3 -B -u`` and ``python3 -B -O -u``.
"""

from __future__ import annotations

import ast
import copy
import errno
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silicon_research import e42_1bit_1m_t4_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / "e42_1bit_1m_t4_validator.py"
BUNDLE_DIR = REPO_ROOT / val.BUNDLED_DIR_REL
CLI_MOD = "silicon_research.e42_1bit_1m_t4_validator"
GROUNDING_KEY = next(k for k in val._TOP_FIELDS if k.endswith("_honest_grounding"))


def _cli_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) if not existing else f"{SRC_DIR}:{existing}"
    if extra:
        env.update(extra)
    return env


@pytest.fixture(scope="module")
def e42_base() -> dict[str, Any]:
    doc, fsha, _ = val.load_receipt(BUNDLE_DIR / val.BUNDLED_RECEIPT_NAME)
    assert fsha == val.EXPECTED_RECEIPT_FILE_SHA256
    return doc


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = val.canonical_sha256(out, "receipt_sha256")
    return out


def _write_json(path: Path, doc: dict[str, Any]) -> Path:
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _copy_evidence(tmp_path: Path) -> Path:
    dst = tmp_path / "ev"
    dst.mkdir()
    for name in (val.BUNDLED_RECEIPT_NAME, val.BUNDLED_SCRIPT_NAME):
        shutil.copy2(BUNDLE_DIR / name, dst / name)
    _rewrite_manifest(dst)
    return dst


def _rewrite_manifest(ev_dir: Path, names: list[str] | None = None) -> None:
    targets = (
        names
        if names is not None
        else [val.BUNDLED_RECEIPT_NAME, val.BUNDLED_SCRIPT_NAME]
    )
    lines = [
        f"{hashlib.sha256((ev_dir / name).read_bytes()).hexdigest()}  {name}"
        for name in targets
    ]
    (ev_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _assert_hold(report: dict[str, Any], expected_hold: str) -> None:
    assert report["verdict"] == "HOLD"
    assert expected_hold in report["holds"]
    caveats = "\n".join(report["caveats"])
    assert "PASS certifies" not in caveats
    assert "NOT certified" in caveats
    assert "0.0 W fleet watt credit" in caveats
    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")
    summary = val.render_summary(report)
    assert "HOLD" in summary
    assert "PASS certifies" not in summary
    summary.encode("ascii")


def _set_smi_csv(smi: dict[str, Any]) -> None:
    smi["raw_csv"] = (
        f"{smi['name']}, {smi['driver_version']}, "
        f"{smi['memory_total_mib']:.0f}, {smi['memory_used_mib']:.0f}, "
        f"{smi['memory_free_mib']:.0f}, {smi['power_draw_w']:.2f}, "
        f"{smi['power_limit_w']:.2f}, {smi['temp_c']}, "
        f"{smi['sm_clock_mhz']}, {smi['mem_clock_mhz']}"
    )


def _all_telem_pairs(doc: dict[str, Any]) -> list[dict[str, Any]]:
    pa = doc["pillar_a_live_1m_32layer_llama3"]
    return [
        doc["hardware_start"],
        pa["telemetry_pre_alloc"],
        pa["telemetry_post_alloc"],
        pa["telemetry_peak_end"],
        doc["hardware_end"],
    ]


def _recompute_wt_stats(wt: dict[str, Any]) -> None:
    fp = wt["methods"]["fp16_ref"]["per_window_nll"]
    for mname, mv in wt["methods"].items():
        vals = mv["per_window_nll"]
        m_nll = sum(vals) / len(vals)
        mv["mean_nll"] = round(m_nll, 6)
        mv["ppl"] = round(math.exp(m_nll), 6)
        diffs = [a - b for a, b in zip(vals, fp, strict=True)]
        md = sum(diffs) / len(diffs)
        if mname == "fp16_ref":
            sd = 0.0
        else:
            sd = math.sqrt(sum((d - md) ** 2 for d in diffs) / (len(diffs) - 1))
        mv["delta_nll_vs_fp16"] = {
            "mean": round(md, 6),
            "std": round(sd, 6),
            "ci95": [round(min(diffs), 6), round(max(diffs), 6)],
        }
    u = wt["methods"]["hybrid_cold_k1v1_uip__hot_fp16"]["per_window_nll"]
    l2 = wt["methods"]["hybrid_cold_k1v1_l2__hot_fp16"]["per_window_nll"]
    ud = [a - b for a, b in zip(u, l2, strict=True)]
    umd = sum(ud) / len(ud)
    usd = math.sqrt(sum((d - umd) ** 2 for d in ud) / (len(ud) - 1))
    wt["uip_minus_l2_delta_nll"] = {
        "mean": round(umd, 6),
        "std": round(usd, 6),
        "ci95": [round(min(ud), 6), round(max(ud), 6)],
    }


def _recompute_niah_method(mv: dict[str, Any], k: int, n: int = 20) -> None:
    lo, hi = val.wilson_ci95(k, n)
    mv["exact_matches"] = k
    mv["total_trials"] = n
    mv["accuracy"] = round(k / n, 6)
    mv["wilson_ci95"] = [round(lo, 4), round(hi, 4)]


# ---------------------------------------------------------------- positive & AST
def test_archived_receipt_passes_all_four_pins() -> None:
    report = val.validate_archived_e42(REPO_ROOT)
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
    assert report["live_gpu_activation"] is False
    assert report["fleet_watt_credit_w"] == 0.0
    assert report["speculative_watt_credit_w"] == 0.0
    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")
    s = report["summary"]
    assert s["receipt_sha256"] == val.EXPECTED_RECEIPT_SHA256
    assert s["receipt_file_sha256"] == val.EXPECTED_RECEIPT_FILE_SHA256
    assert s["script_sha256"] == val.EXPECTED_SCRIPT_SHA256
    assert s["cuda_src_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert s["script_verified_on_disk"] is True
    assert s["cuda_src_verified_on_disk"] is True
    assert s["ptxas_kernel_count"] == 20
    assert s["ptxas_zero_spill_count"] == 20
    assert s["kv_cold_1m_32l_mib"] == pytest.approx(9216.0)
    assert s["kv_hot_4k_32l_mib"] == pytest.approx(512.0)
    assert s["w4_32l_mib"] == pytest.approx(3536.51)
    assert s["w4_embed_lm_mib"] == pytest.approx(532.31)
    assert s["total_resident_mib"] == pytest.approx(13812.43)
    assert s["torch_alloc_mib"] == pytest.approx(13820.6)
    assert s["nvidia_smi_used_mib"] == pytest.approx(13973.0)
    assert s["post_nvml_used_mib"] == pytest.approx(14420.2)
    assert s["peak_nvml_used_mib"] == pytest.approx(14650.2)
    assert s["t4_usable_vram_mib"] == pytest.approx(14912.7)
    assert s["cuda_free_mib"] == pytest.approx(939.8)
    assert s["driver_reserve_mib"] == pytest.approx(447.3)
    assert s["fp16_embed_delta_mib"] == pytest.approx(1471.69)
    assert s["max_1m_checksum_err"] <= 7.58e-8
    assert s["live_1m_uip_cold_mass"] == pytest.approx(0.994091)
    assert s["live_1m_l2_cold_mass"] == pytest.approx(0.0168762)
    assert s["b2_uip_ppl"] > s["b2_l2_ppl"]
    assert s["b2_uip_niah"] == 6
    assert s["b2_l2_niah"] == 0
    assert s["b2_neg_niah"] == 0
    assert s["b2_fp16_niah"] == 20
    assert s["single_1m_lut_pct"] == pytest.approx(14.32)
    assert s["decode_32l_popc_pct"] == pytest.approx(12.19)
    caveats = "\n".join(report["caveats"])
    assert "PASS certifies" in caveats
    assert "EDEN (ICML 2022)" in caveats
    assert "RaBitQ (SIGMOD 2024)" in caveats
    assert "RaBitQCache (Li et al., ICML 2026)" in caveats
    assert "TurboQuant (Zandieh et al., 2025)" in caveats
    assert "14.32%" in caveats
    assert "12.19%" in caveats
    assert "13812.43 MiB" in caveats
    assert "13812.40" not in caveats
    assert "no hardware profiler counters collected" in caveats
    val.render_summary(report).encode("ascii")
    md = val.render_markdown(report)
    assert "13,812.43" in md
    assert "13,812.40" not in md
    assert "Projected `1-layer x 32` attention-only" in md
    assert "Live 32-Layer Synthetic-Residency" in md


def test_archived_script_and_cuda_src_digests_match() -> None:
    ssha, csha, _ = val.load_script_digests(BUNDLE_DIR / val.BUNDLED_SCRIPT_NAME)
    assert ssha == val.EXPECTED_SCRIPT_SHA256
    assert csha == val.EXPECTED_CUDA_SOURCE_SHA256
    ssha2, _ = val.load_script_sha256(BUNDLE_DIR / val.BUNDLED_SCRIPT_NAME)
    assert ssha2 == ssha
    rraw = (BUNDLE_DIR / val.BUNDLED_RECEIPT_NAME).read_bytes()
    assert hashlib.sha256(rraw).hexdigest() == val.EXPECTED_RECEIPT_FILE_SHA256


def test_zero_bare_asserts_in_validator_ast() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"bare assert(s) in {MODULE_PATH}: {asserts}"


@pytest.mark.parametrize(
    ("k", "n", "exp_lo", "exp_hi"),
    [
        (0, 20, 0.0, 0.1611),
        (6, 20, 0.1455, 0.5190),
        (7, 20, 0.1812, 0.5671),
        (20, 20, 0.8389, 1.0),
    ],
)
def test_wilson_ci95_exact(k: int, n: int, exp_lo: float, exp_hi: float) -> None:
    lo, hi = val.wilson_ci95(k, n)
    assert lo == pytest.approx(exp_lo, abs=1e-4)
    assert hi == pytest.approx(exp_hi, abs=1e-4)


@pytest.mark.parametrize(("k", "n"), [(-1, 20), (21, 20), (0, 0), (1, -5)])
def test_wilson_ci95_invalid(k: int, n: int) -> None:
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.wilson_ci95(k, n)


# ---------------------------------------------------------------- strict JSON & I/O
@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"\xff\xfe", "BAD_UTF8"),
        (b"[]", "NOT_OBJECT"),
        (b'{"a": NaN}', "NON_FINITE"),
        (b'{"a": Infinity}', "NON_FINITE"),
        (b'{"a": -Infinity}', "NON_FINITE"),
        (b'{"a": 1e400}', "NON_FINITE"),
        (b'{"a": -1e400}', "NON_FINITE"),
        (b'{"a": 99999999999999999999}', "INT_OUT_OF_RANGE"),
        (b'{"a": -99999999999999999999}', "INT_OUT_OF_RANGE"),
        (b'{"a": 1, "a": 2}', "DUPLICATE_KEY"),
        (b'{"meta": {"x": 1, "x": 2}}', "DUPLICATE_KEY"),
        (b"{" * 70 + b"}" * 70, "TOO_DEEP"),
        (b'{"a": ', "BAD_JSON"),
    ],
)
def test_parse_receipt_rejects_malformed(raw: bytes, code: str) -> None:
    with pytest.raises(val.ValidationError) as exc:
        val.parse_receipt(raw)
    assert exc.value.code == code


def test_parse_receipt_rejects_oversized_and_non_dict(
    e42_base: dict[str, Any],
) -> None:
    raw = b'{"x":"' + b"a" * val.MAX_BYTES + b'"}'
    with pytest.raises(val.ValidationError, match="TOO_LARGE"):
        val.parse_receipt(raw)
    with pytest.raises(val.ValidationError, match="NOT_OBJECT"):
        val.validate_e42_receipt(["not", "a", "dict"])  # type: ignore[arg-type]
    assert val.validate_e42_receipt(e42_base)["verdict"] == "PASS"


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_scan_rejects_nonfinite_in_memory(
    e42_base: dict[str, Any], bad_num: float
) -> None:
    bad = copy.deepcopy(e42_base)
    bad["total_wall_s"] = bad_num
    with pytest.raises(val.ValidationError, match="NON_FINITE"):
        val.validate_e42_receipt(bad)


def test_scan_rejects_surrogate_key_and_value(e42_base: dict[str, Any]) -> None:
    bad1 = copy.deepcopy(e42_base)
    bad1["script_sha256_source"] = "bad\ud800surr"
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.validate_e42_receipt(_reseal(bad1))

    bad2 = copy.deepcopy(e42_base)
    bad2["k\ud800bad"] = 1
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.validate_e42_receipt(bad2)


@pytest.mark.parametrize(
    "octets",
    [
        ("10", "0", "0", "1"),
        ("192", "168", "1", "1"),
        ("172", "16", "0", "1"),
    ],
)
def test_private_rfc1918_ip_rejected_in_receipt(
    e42_base: dict[str, Any], octets: tuple[str, str, str, str]
) -> None:
    bad = copy.deepcopy(e42_base)
    bad[GROUNDING_KEY]["prior_result"] = f"captured on {'.'.join(octets)}"
    with pytest.raises(val.ValidationError, match="PRIVATE_IP_DETECTED"):
        val.validate_e42_receipt(_reseal(bad))


@pytest.mark.parametrize(
    ("key", "value", "code"),
    [
        ("fleet_watt_credit_w", 5.0, "WATT_CREDIT_NONZERO"),
        ("speculative_watt_credit_w", -0.1, "WATT_CREDIT_NONZERO"),
        ("watt_credit_note", True, "UNEXPECTED_CREDIT"),
        ("watt_credit_str", "0", "UNEXPECTED_CREDIT"),
    ],
)
def test_credit_fields_rejected_in_metadata(
    e42_base: dict[str, Any], key: str, value: Any, code: str
) -> None:
    bad = copy.deepcopy(e42_base)
    bad[GROUNDING_KEY][key] = value
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(bad))
    assert exc.value.code == code


@pytest.mark.parametrize(
    ("key", "val_bad", "code"),
    [
        ("total_wall_s", True, "BAD_TYPE"),
        ("total_wall_s", False, "BAD_TYPE"),
        ("total_wall_s", 0.0, "BAD_RANGE"),
        ("total_wall_s", -1.0, "BAD_RANGE"),
        ("experiment", "WRONG-EXP", "BAD_EXPERIMENT"),
        ("timestamp_utc", "2026-12-25 20:57:03", "BAD_TIMESTAMP"),
        ("script_sha256", "ABCD" * 16, "BAD_SHA256"),
        ("script_sha256_source", "", "BAD_TYPE"),
        ("status", "", "BAD_TYPE"),
        ("receipt_sha256", "xyz", "BAD_SHA256"),
    ],
)
def test_metadata_bool_and_format_attacks(
    e42_base: dict[str, Any], key: str, val_bad: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mut[key] = val_bad
    if key != "receipt_sha256":
        mut = _reseal(mut)
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(mut)
    assert exc.value.code == code


@pytest.mark.parametrize(
    ("section", "field", "bad_val", "code"),
    [
        ("software", "compute_capability", [7, True], "BAD_TYPE"),
        ("software", "python_version", "", "BAD_TYPE"),
        ("software", "torch_version", 123, "BAD_TYPE"),
        ("cuda_build", "compile_wall_s", True, "BAD_TYPE"),
        ("cuda_build", "compile_wall_s", 0.0, "BAD_RANGE"),
        ("cuda_build", "nvcc_version", "", "BAD_TYPE"),
        ("cuda_build", "nvcc_cmd", 42, "BAD_TYPE"),
        ("cuda_build", "cuda_src_sha256", "bad", "BAD_SHA256"),
        (GROUNDING_KEY, "prior_result", "", "BAD_TYPE"),
        (GROUNDING_KEY, "e42_hypothesis", None, "BAD_TYPE"),
        ("pillar_b2_real_llm_hybrid_qwen25", "elapsed_s", True, "BAD_TYPE"),
        ("pillar_b2_real_llm_hybrid_qwen25", "elapsed_s", -5.0, "BAD_RANGE"),
    ],
)
def test_nested_metadata_bool_and_type_attacks(
    e42_base: dict[str, Any], section: str, field: str, bad_val: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mut[section][field] = bad_val
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(mut))
    assert exc.value.code == code


def test_top_level_schema_missing_and_extra_keys(e42_base: dict[str, Any]) -> None:
    miss = copy.deepcopy(e42_base)
    del miss["software"]
    with pytest.raises(val.ValidationError, match="SCHEMA_KEYS"):
        val.validate_e42_receipt(_reseal(miss))

    extra = copy.deepcopy(e42_base)
    extra["unexpected_field"] = 123
    with pytest.raises(val.ValidationError, match="SCHEMA_KEYS"):
        val.validate_e42_receipt(_reseal(extra))


# ---------------------------------------------------------------- digests & AST
def test_seal_and_pin_and_script_and_cuda_src_mismatches(
    e42_base: dict[str, Any],
) -> None:
    tampered = copy.deepcopy(e42_base)
    tampered["total_wall_s"] = 999.0
    with pytest.raises(val.ValidationError, match="SEAL_MISMATCH"):
        val.validate_e42_receipt(tampered)

    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e42_receipt(
            e42_base,
            receipt_file_sha256="0" * 64,
            expected_receipt_file_sha256="1" * 64,
        )
    with pytest.raises(val.ValidationError, match="BAD_PIN"):
        val.validate_e42_receipt(e42_base, expected_receipt_file_sha256="1" * 64)
    with pytest.raises(val.ValidationError, match="BAD_SHA256"):
        val.validate_e42_receipt(e42_base, receipt_file_sha256="not-hex")
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e42_receipt(e42_base, expected_receipt_sha256="0" * 64)
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e42_receipt(e42_base, expected_script_sha256="0" * 64)
    with pytest.raises(val.ValidationError, match="SCRIPT_SHA_MISMATCH"):
        val.validate_e42_receipt(e42_base, script_sha256_actual="0" * 64)
    with pytest.raises(val.ValidationError, match="BAD_SHA256"):
        val.validate_e42_receipt(e42_base, script_sha256_actual="not-hex")
    with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
        val.validate_e42_receipt(e42_base, expected_cuda_source_sha256="0" * 64)
    with pytest.raises(val.ValidationError, match="CUDA_SRC_SHA_MISMATCH"):
        val.validate_e42_receipt(e42_base, cuda_source_sha256_actual="0" * 64)


@pytest.mark.parametrize(
    "source",
    [
        "x = 1\n",
        'CUDA_KERNEL_SRC = "a"\nCUDA_KERNEL_SRC = "b"\n',
        'CUDA_KERNEL_SRC = "a" + "b"\n',
        'CUDA_KERNEL_SRC = "a"\ndef f():\n    global CUDA_KERNEL_SRC\n    CUDA_KERNEL_SRC = "b"\n',
        'CUDA_KERNEL_SRC = "a"\nobj.CUDA_KERNEL_SRC = "b"\n',
    ],
)
def test_cuda_kernel_src_ast_extractor_rejects_rebinding(
    tmp_path: Path, source: str
) -> None:
    p = tmp_path / "bad_script.py"
    p.write_text(source, encoding="utf-8")
    with pytest.raises(val.ValidationError, match="BAD_CUDA_SRC"):
        val.load_script_digests(p)


@pytest.mark.parametrize(
    "case",
    ["missing", "empty", "traversal", "self", "dup", "missing_entry", "mismatch"],
)
def test_manifest_refusals(tmp_path: Path, case: str) -> None:
    ev = _copy_evidence(tmp_path)
    if case == "missing":
        (ev / "SHA256SUMS.txt").unlink()
        with pytest.raises(val.ValidationError, match="MANIFEST_MISSING"):
            val.validate_evidence_dir(ev, require_manifest=True)
    elif case == "empty":
        (ev / "SHA256SUMS.txt").write_text("", encoding="utf-8")
        with pytest.raises(val.ValidationError, match="BAD_MANIFEST"):
            val.verify_sha256sums_manifest(ev)
    elif case == "traversal":
        (ev / "SHA256SUMS.txt").write_text(f"{'a' * 64}  ../secret\n", encoding="utf-8")
        with pytest.raises(val.ValidationError, match="BAD_MANIFEST"):
            val.verify_sha256sums_manifest(ev)
    elif case == "self":
        (ev / "SHA256SUMS.txt").write_text(
            f"{'a' * 64}  SHA256SUMS.txt\n", encoding="utf-8"
        )
        with pytest.raises(val.ValidationError, match="BAD_MANIFEST"):
            val.verify_sha256sums_manifest(ev)
    elif case == "dup":
        txt = (ev / "SHA256SUMS.txt").read_text(encoding="utf-8")
        first = txt.splitlines()[0]
        (ev / "SHA256SUMS.txt").write_text(txt + first + "\n", encoding="utf-8")
        with pytest.raises(val.ValidationError, match="BAD_MANIFEST"):
            val.verify_sha256sums_manifest(ev)
    elif case == "missing_entry":
        _rewrite_manifest(ev, names=[val.BUNDLED_SCRIPT_NAME])
        with pytest.raises(val.ValidationError, match="MANIFEST_MISSING_ENTRY"):
            val.verify_sha256sums_manifest(
                ev, required_files=val.EXPECTED_ARCHIVE_FILES
            )
    else:
        (ev / val.BUNDLED_SCRIPT_NAME).write_text("tampered\n", encoding="utf-8")
        with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
            val.verify_sha256sums_manifest(ev)


def test_symlink_and_non_regular_refusals(tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    real.write_bytes((BUNDLE_DIR / val.BUNDLED_RECEIPT_NAME).read_bytes())
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(val.ValidationError, match="SYMLINK_REFUSED"):
        val.load_receipt(link)

    dlink = tmp_path / "dlink"
    dlink.symlink_to(BUNDLE_DIR)
    with pytest.raises(val.ValidationError, match="SYMLINK_REFUSED"):
        val.check_regular_directory(dlink)

    with pytest.raises(val.ValidationError, match="NOT_REGULAR_FILE"):
        val.load_receipt(tmp_path)

    ev = _copy_evidence(tmp_path)
    (ev / val.BUNDLED_SCRIPT_NAME).unlink()
    (ev / val.BUNDLED_SCRIPT_NAME).symlink_to(BUNDLE_DIR / val.BUNDLED_SCRIPT_NAME)
    with pytest.raises(val.ValidationError, match="SYMLINK_REFUSED"):
        val.verify_sha256sums_manifest(ev)


# ---------------------------------------------------------------- telemetry & power
@pytest.mark.parametrize(
    ("cap_w", "expected_range"), [(65.0, "65.00-70.00 W"), (250.0, "70.00-250.00 W")]
)
def test_non_70w_single_snapshot_hold_and_dynamic_caveat(
    e42_base: dict[str, Any], cap_w: float, expected_range: str
) -> None:
    mut = copy.deepcopy(e42_base)
    nv = mut["hardware_start"]["nvml"]
    smi = mut["hardware_start"]["nvidia_smi"]
    nv["enforced_power_cap_w"] = cap_w
    nv["mgmt_power_cap_w"] = cap_w
    nv["power_cap_70w_ok"] = False
    smi["power_limit_w"] = cap_w
    _set_smi_csv(smi)
    report = val.validate_e42_receipt(_reseal(mut))
    _assert_hold(report, "NON_70W_POWER_LIMIT")
    caveats = "\n".join(report["caveats"])
    assert expected_range in caveats
    assert "FAILED the 70.0 +/- 0.5 W gate" in caveats


def test_non_70w_all_snapshots_hold_never_mentions_70w_ok(
    e42_base: dict[str, Any],
) -> None:
    mut = copy.deepcopy(e42_base)
    for pair in _all_telem_pairs(mut):
        pair["nvml"]["enforced_power_cap_w"] = 60.0
        pair["nvml"]["mgmt_power_cap_w"] = 60.0
        pair["nvml"]["power_cap_70w_ok"] = False
        pair["nvidia_smi"]["power_limit_w"] = 60.0
        _set_smi_csv(pair["nvidia_smi"])
    mid = mut["pillar_a_live_1m_32layer_llama3"]["telemetry_mid_1m_decode"]
    mid["enforced_power_cap_w"] = 60.0
    mid["mgmt_power_cap_w"] = 60.0
    mid["power_cap_70w_ok"] = False
    report = val.validate_e42_receipt(_reseal(mut))
    _assert_hold(report, "NON_70W_POWER_LIMIT")
    caveats = "\n".join(report["caveats"])
    assert "observed 60.00 W across snapshots" in caveats
    assert "cap=60.0 W" in val.render_summary(report)


def test_mid_decode_non_70w_hold(e42_base: dict[str, Any]) -> None:
    mut = copy.deepcopy(e42_base)
    mid = mut["pillar_a_live_1m_32layer_llama3"]["telemetry_mid_1m_decode"]
    mid["enforced_power_cap_w"] = 55.0
    mid["mgmt_power_cap_w"] = 55.0
    mid["power_cap_70w_ok"] = False
    report = val.validate_e42_receipt(_reseal(mut))
    _assert_hold(report, "NON_70W_POWER_LIMIT")
    assert "55.00-70.00 W" in "\n".join(report["caveats"])


def _mutate_smi(d: dict[str, Any], key: str, value: Any) -> None:
    smi = d["hardware_start"]["nvidia_smi"]
    smi[key] = value
    _set_smi_csv(smi)


@pytest.mark.parametrize(
    ("mutator", "code"),
    [
        (
            lambda d: d["hardware_start"]["nvml"].__setitem__(
                "enforced_power_cap_w", 65.0
            ),
            "INCONSISTENT_POWER_FLAG",
        ),
        (
            lambda d: _mutate_smi(d, "power_limit_w", 65.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["hardware_start"]["nvidia_smi"].__setitem__(
                "raw_csv",
                d["hardware_start"]["nvidia_smi"]["raw_csv"].replace("70.00", "65.00"),
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["hardware_start"]["nvidia_smi"].__setitem__(
                "raw_csv", "Tesla T4, 580.82.07"
            ),
            "BAD_TELEMETRY",
        ),
        (
            lambda d: d["hardware_start"]["nvidia_smi"].__setitem__(
                "raw_csv",
                "Tesla T4, 580.82.07, 15360, abc, 14808, 28.67, 70.00, 36, 840, 5000",
            ),
            "BAD_TELEMETRY",
        ),
        (
            lambda d: d["hardware_start"]["nvidia_smi"].__setitem__(
                "raw_csv",
                "Tesla T4, 580.82.07, 15360, nan, 14808, 28.67, 70.00, 36, 840, 5000",
            ),
            "NON_FINITE",
        ),
        (
            lambda d: _mutate_smi(d, "name", "Tesla V100"),
            "TELEMETRY_MISMATCH",
        ),
        (
            lambda d: _mutate_smi(d, "driver_version", "550.00.00"),
            "TELEMETRY_MISMATCH",
        ),
        (
            lambda d: d["hardware_start"]["nvml"].__setitem__(
                "nvml_vram_free_mib", 1000.0
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["hardware_start"]["nvml"].__setitem__(
                "torch_allocated_mib", 50.0
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["hardware_start"]["nvml"].__setitem__("temp_c", True),
            "BAD_TYPE",
        ),
        (
            lambda d: d["hardware_start"]["nvml"].__setitem__("sm_clock_mhz", False),
            "BAD_TYPE",
        ),
        (
            lambda d: d["hardware_start"]["nvidia_smi"].__setitem__(
                "mem_clock_mhz", True
            ),
            "BAD_TYPE",
        ),
    ],
)
def test_telemetry_contradictions_and_bool_rejections(
    e42_base: dict[str, Any], mutator: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(mut)
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(mut))
    assert exc.value.code == code


def test_non_t4_gpu_driver_drift_cc_and_status_holds(
    e42_base: dict[str, Any],
) -> None:
    m1 = copy.deepcopy(e42_base)
    m1["hardware_start"]["nvml"]["gpu_name"] = "NVIDIA A100"
    m1["hardware_start"]["nvidia_smi"]["name"] = "NVIDIA A100"
    _set_smi_csv(m1["hardware_start"]["nvidia_smi"])
    r1 = val.validate_e42_receipt(_reseal(m1))
    _assert_hold(r1, "NON_T4_GPU")
    assert "NVIDIA A100" in "\n".join(r1["caveats"])
    assert "All 6 telemetry snapshots report Tesla T4" not in "\n".join(r1["caveats"])

    m2 = copy.deepcopy(e42_base)
    m2["hardware_end"]["nvml"]["driver_version"] = "590.00.01"
    m2["hardware_end"]["nvidia_smi"]["driver_version"] = "590.00.01"
    _set_smi_csv(m2["hardware_end"]["nvidia_smi"])
    _assert_hold(val.validate_e42_receipt(_reseal(m2)), "DRIVER_VERSION_DRIFT")

    m3 = copy.deepcopy(e42_base)
    m3["software"]["compute_capability"] = [8, 0]
    _assert_hold(val.validate_e42_receipt(_reseal(m3)), "NON_SM75_COMPUTE_CAPABILITY")

    m4 = copy.deepcopy(e42_base)
    m4["status"] = "FAIL"
    _assert_hold(val.validate_e42_receipt(_reseal(m4)), "STATUS_NOT_OK")


# ---------------------------------------------------------------- CUDA & PTXAS
def test_ptxas_spill_and_kernel_count_holds(e42_base: dict[str, Any]) -> None:
    k0 = next(iter(e42_base["cuda_build"]["ptxas_kernels"]))

    m1 = copy.deepcopy(e42_base)
    m1["cuda_build"]["ptxas_kernels"][k0]["spill_stores_b"] = 16
    r1 = val.validate_e42_receipt(_reseal(m1))
    _assert_hold(r1, "PTXAS_SPILL_DETECTED")
    assert "19/20 kernels zero-spill" in "\n".join(r1["caveats"])
    assert "1 spilling" in "\n".join(r1["caveats"])

    m2 = copy.deepcopy(e42_base)
    m2["cuda_build"]["ptxas_kernels"][k0]["spill_loads_b"] = 8
    _assert_hold(val.validate_e42_receipt(_reseal(m2)), "PTXAS_SPILL_DETECTED")

    m3 = copy.deepcopy(e42_base)
    del m3["cuda_build"]["ptxas_kernels"][k0]
    r3 = val.validate_e42_receipt(_reseal(m3))
    _assert_hold(r3, "PTXAS_KERNEL_SET_MISMATCH")
    assert "19/19 kernels zero-spill" in "\n".join(r3["caveats"])

    m4 = copy.deepcopy(e42_base)
    m4["cuda_build"]["ptxas_kernels"]["bogus_kernel"] = m4["cuda_build"][
        "ptxas_kernels"
    ].pop(k0)
    _assert_hold(val.validate_e42_receipt(_reseal(m4)), "PTXAS_KERNEL_SET_MISMATCH")


@pytest.mark.parametrize(
    "field", ["registers", "spill_stores_b", "spill_loads_b", "smem_bytes"]
)
def test_ptxas_bool_fields_rejected(e42_base: dict[str, Any], field: str) -> None:
    mut = copy.deepcopy(e42_base)
    k0 = next(iter(mut["cuda_build"]["ptxas_kernels"]))
    mut["cuda_build"]["ptxas_kernels"][k0][field] = True
    with pytest.raises(val.ValidationError, match="BAD_TYPE"):
        val.validate_e42_receipt(_reseal(mut))


def test_ptxas_empty_and_bad_keys_rejected(e42_base: dict[str, Any]) -> None:
    m1 = copy.deepcopy(e42_base)
    m1["cuda_build"]["ptxas_kernels"] = {}
    with pytest.raises(val.ValidationError, match="BAD_SCHEMA"):
        val.validate_e42_receipt(_reseal(m1))

    m2 = copy.deepcopy(e42_base)
    k0 = next(iter(m2["cuda_build"]["ptxas_kernels"]))
    m2["cuda_build"]["ptxas_kernels"][k0]["extra_key"] = 1
    with pytest.raises(val.ValidationError, match="SCHEMA_KEYS"):
        val.validate_e42_receipt(_reseal(m2))


# ---------------------------------------------------------------- Pillar C
@pytest.mark.parametrize(
    ("mutator", "hold"),
    [
        (
            lambda b: b.__setitem__("u32_pack_unpack_bit_errors", 1),
            "PILLAR_C_BIT_ERROR",
        ),
        (lambda b: b.__setitem__("n_cold", 2048), "PILLAR_C_UNEXPECTED_DIMS"),
        (lambda b: b.__setitem__("n_hot", 256), "PILLAR_C_UNEXPECTED_DIMS"),
        (
            lambda b: b.__setitem__("w4_g128_gemv_max_abs_err", 0.01),
            "PILLAR_C_W4_GEMV_ERR_HIGH",
        ),
        (
            lambda b: b["cases"]["M=1"].__setitem__("pass", False),
            "PILLAR_C_CASE_FAILED",
        ),
        (
            lambda b: b["cases"]["M=4"].__setitem__("naive_max_abs_err", 1e-4),
            "PILLAR_C_NUMERICAL_ERR_HIGH",
        ),
        (
            lambda b: b["cases"]["M=8"].__setitem__("fused_lut_simt_max_abs_err", 1e-4),
            "PILLAR_C_NUMERICAL_ERR_HIGH",
        ),
        (
            lambda b: b["cases"]["M=16"].__setitem__("fused_wmma_max_abs_err", 0.01),
            "PILLAR_C_NUMERICAL_ERR_HIGH",
        ),
        (
            lambda b: b["cases"]["M=1"].__setitem__("fused_wmma_rel_l2_err", 0.05),
            "PILLAR_C_NUMERICAL_ERR_HIGH",
        ),
        (
            lambda b: b["cases"]["M=1"].__setitem__(
                "fused_popc_wmma_max_abs_err", 0.01
            ),
            "PILLAR_C_NUMERICAL_ERR_HIGH",
        ),
        (
            lambda b: b["cases"]["M=1"].__setitem__(
                "hybrid_cold1bit_hotfp16_max_abs_err", 0.01
            ),
            "PILLAR_C_NUMERICAL_ERR_HIGH",
        ),
        (
            lambda b: b["cases"]["M=1"].__setitem__(
                "hybrid_cold_mass_max_abs_err", 0.01
            ),
            "PILLAR_C_NUMERICAL_ERR_HIGH",
        ),
    ],
)
def test_pillar_c_holds(e42_base: dict[str, Any], mutator: Any, hold: str) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(
        mut["pillar_c_correctness_and_roofline"]["bit_exact_and_numerical_verification"]
    )
    _assert_hold(val.validate_e42_receipt(_reseal(mut)), hold)


@pytest.mark.parametrize(
    ("mutator", "code"),
    [
        (
            lambda c: c["bit_exact_and_numerical_verification"].__setitem__(
                "u32_pack_unpack_bit_errors", False
            ),
            "BAD_TYPE",
        ),
        (
            lambda c: c["bit_exact_and_numerical_verification"]["cases"][
                "M=1"
            ].__setitem__("naive_max_abs_err", False),
            "BAD_TYPE",
        ),
        (
            lambda c: c["single_layer_roofline_m1"]["N=1048576"].__setitem__(
                "kv_bytes_1layer", 123
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda c: c["single_layer_roofline_m1"]["N=1048576"]["kernels"][
                "fused_lut_simt_qfp16"
            ].__setitem__("dram_gb_s", 300.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda c: c["single_layer_roofline_m1"]["N=1048576"]["kernels"][
                "fused_lut_simt_qfp16"
            ].__setitem__("pct_t4_320gbs_peak", 99.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda c: c["single_layer_roofline_m1"]["N=1048576"].__setitem__(
                "speedup_lut_simt_vs_naive", 9.99
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda c: c["single_layer_roofline_m1"]["N=4096"]["kernels"][
                "naive_unpack_qfp16"
            ].__setitem__("min_ms", 9.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda c: c["single_layer_roofline_m1"]["N=4096"].__setitem__(
                "n_tokens", 8192
            ),
            "BAD_GEOMETRY",
        ),
    ],
)
def test_pillar_c_arithmetic_and_bool_rejections(
    e42_base: dict[str, Any], mutator: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(mut["pillar_c_correctness_and_roofline"])
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(mut))
    assert exc.value.code == code


# ---------------------------------------------------------------- Pillar A
@pytest.mark.parametrize(
    ("field", "bad_val", "code"),
    [
        ("kv_cold_bytes_per_kv", 40, "ARITHMETIC_MISMATCH"),
        ("kv_cold_1m_32l_bytes", 100, "ARITHMETIC_MISMATCH"),
        ("kv_hot_4k_32l_bytes", 100, "ARITHMETIC_MISMATCH"),
        ("w4_32l_linear_plus_norm_bytes", 100, "ARITHMETIC_MISMATCH"),
        ("w4_embed_plus_lm_head_bytes", 100, "ARITHMETIC_MISMATCH"),
        ("total_resident_tensors_bytes", 100, "ARITHMETIC_MISMATCH"),
        ("splitk_scratch_mib", 50.0, "ARITHMETIC_MISMATCH"),
        ("kv_cold_1m_32l_mib", 9000.0, "ARITHMETIC_MISMATCH"),
        ("kv_cold_1m_32l_gib", 8.0, "ARITHMETIC_MISMATCH"),
        ("kv_cold_aligned_40b_hypothetical_gib", 12.0, "ARITHMETIC_MISMATCH"),
        ("zero_host_swap_verified", 1, "BAD_TYPE"),
        ("in_place_gpu_fill_ms", True, "BAD_TYPE"),
    ],
)
def test_pillar_a_vram_falsification(
    e42_base: dict[str, Any], field: str, bad_val: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mut["pillar_a_live_1m_32layer_llama3"]["vram_accounting"][field] = bad_val
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(mut))
    assert exc.value.code == code


@pytest.mark.parametrize(
    ("geom_key", "bad_val"),
    [
        ("num_layers", 30),
        ("num_q_heads", 16),
        ("num_kv_heads", 4),
        ("gqa_ratio", 2),
        ("n_tokens_1m", 262144),
        ("n_hot_fp16", 2048),
    ],
)
def test_pillar_a_geometry_mismatch(
    e42_base: dict[str, Any], geom_key: str, bad_val: int
) -> None:
    mut = copy.deepcopy(e42_base)
    mut["pillar_a_live_1m_32layer_llama3"]["llama3_8b_geometry"][geom_key] = bad_val
    with pytest.raises(val.ValidationError, match="BAD_GEOMETRY"):
        val.validate_e42_receipt(_reseal(mut))


def test_pillar_a_disclosure_and_vram_holds(e42_base: dict[str, Any]) -> None:
    m_d = copy.deepcopy(e42_base)
    m_d["pillar_a_live_1m_32layer_llama3"]["vram_accounting"][
        "fp16_embed_lm_head_disclosure"
    ]["delta_fp16_minus_w4_mib"] = 100.0
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e42_receipt(_reseal(m_d))

    m_dw = copy.deepcopy(e42_base)
    m_dw["pillar_a_live_1m_32layer_llama3"]["vram_accounting"][
        "fp16_embed_lm_head_disclosure"
    ]["would_exceed_t4_usable_vram"] = False
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e42_receipt(_reseal(m_dw))

    m_swap = copy.deepcopy(e42_base)
    m_swap["pillar_a_live_1m_32layer_llama3"]["vram_accounting"][
        "zero_host_swap_verified"
    ] = False
    _assert_hold(
        val.validate_e42_receipt(_reseal(m_swap)), "PILLAR_A_HOST_SWAP_NOT_DISPROVEN"
    )

    m_oom = copy.deepcopy(e42_base)
    pa = m_oom["pillar_a_live_1m_32layer_llama3"]
    pa["vram_accounting"]["t4_usable_vram_mib"] = 13500.0
    pa["telemetry_post_alloc"]["nvml"]["cuda_mem_get_info_total_mib"] = 13500.0
    _assert_hold(val.validate_e42_receipt(_reseal(m_oom)), "PILLAR_A_VRAM_EXCEEDED")


@pytest.mark.parametrize(
    ("mutator", "hold"),
    [
        (lambda c: c.__setitem__("layer_verified", 1), "PILLAR_A_LAYER0_NOT_VERIFIED"),
        (lambda c: c.__setitem__("pass", False), "PILLAR_A_1M_CHECKSUM_FAILED"),
        (
            lambda c: c["pure_1m_fused_wmma"].__setitem__(
                "max_abs_err_vs_fp32_pytorch", 1e-5
            ),
            "PILLAR_A_1M_CHECKSUM_ERR_HIGH",
        ),
        (
            lambda c: c["pure_1m_fused_wmma"].__setitem__("rel_l2_err", 0.01),
            "PILLAR_A_1M_CHECKSUM_ERR_HIGH",
        ),
        (
            lambda c: c["hybrid_1m_cold1bit_hot4kfp16"].__setitem__(
                "cold_mass_max_abs_err", 1e-3
            ),
            "PILLAR_A_1M_CHECKSUM_ERR_HIGH",
        ),
    ],
)
def test_pillar_a_checksum_holds(
    e42_base: dict[str, Any], mutator: Any, hold: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(mut["pillar_a_live_1m_32layer_llama3"]["live_1m_layer0_checksums"])
    _assert_hold(val.validate_e42_receipt(_reseal(mut)), hold)


@pytest.mark.parametrize(
    ("mutator", "code"),
    [
        (
            lambda pa: pa["live_1m_layer0_checksums"][
                "hybrid_1m_cold1bit_hot4kfp16"
            ].__setitem__("n_cold", 100),
            "BAD_GEOMETRY",
        ),
        (
            lambda pa: pa["live_1m_layer0_checksums"].__setitem__(
                "n_tokens_verified", 512
            ),
            "BAD_GEOMETRY",
        ),
        (
            lambda pa: pa["live_1m_layer0_checksums"][
                "pure_1m_fused_popc_wmma"
            ].__setitem__("cuda_output_sha256", "bad"),
            "BAD_SHA256",
        ),
        (
            lambda pa: pa["decode_benchmarks_32layer"]["pure_1m_fused_popc_wmma_q1"][
                "M=1"
            ].__setitem__("per_layer_ms", 1.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda pa: pa["decode_benchmarks_32layer"]["hybrid_1m_cold1bit_hot4kfp16"][
                "M=4"
            ].__setitem__("bytes_read_32l_gb", 5.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda pa: pa["decode_benchmarks_32layer"]["pure_1m_fused_wmma_qfp16"][
                "M=8"
            ].__setitem__("kv_attn_tok_per_s", 999.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda pa: pa["decode_benchmarks_32layer"]["pure_1m_fused_wmma_qfp16"][
                "M=16"
            ].__setitem__("achieved_dram_gb_s", 200.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda pa: pa["decode_benchmarks_32layer"]["pure_1m_fused_wmma_qfp16"][
                "M=1"
            ].__setitem__("total_32l_min_ms", 999.0),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda pa: pa["resident_w4_g128_gemv_32layer"].__setitem__(
                "combined_m1_pure_1m_popc_plus_w4_ms", 10.0
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda pa: pa["resident_w4_g128_gemv_32layer"].__setitem__(
                "w4_32l_bytes_read_gb", 1.0
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda pa: pa["resident_w4_g128_gemv_32layer"].__setitem__("m", 2),
            "BAD_GEOMETRY",
        ),
    ],
)
def test_pillar_a_decode_and_gemv_falsification(
    e42_base: dict[str, Any], mutator: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(mut["pillar_a_live_1m_32layer_llama3"])
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(mut))
    assert exc.value.code == code


# ---------------------------------------------------------------- Pillar B1
@pytest.mark.parametrize(
    ("mutator", "hold"),
    [
        (
            lambda b1: b1["multi_seed_hybrid_tiered_proof"].__setitem__("num_seeds", 5),
            "PILLAR_B1_UNEXPECTED_SEEDS",
        ),
        (
            lambda b1: b1["multi_seed_hybrid_tiered_proof"]["regimes"][
                "isotropic_gaussian"
            ]["cos=1.00"]["hybrid_cold_k1_uip__hot_fp16"].__setitem__(
                "cold_mass_ratio", {"mean": 0.2, "std": 0.01, "ci95": [0.19, 0.21]}
            ),
            "PILLAR_B1_SYNTHETIC_CALIBRATION_NOT_CONFIRMED",
        ),
        (
            lambda b1: b1["multi_seed_hybrid_tiered_proof"]["regimes"][
                "heavy_tail_outliers_10x"
            ]["cos=0.90"]["hybrid_cold_k1_uip__hot_fp16"].__setitem__(
                "cold_mass_ratio", {"mean": 0.1, "std": 0.01, "ci95": [0.09, 0.11]}
            ),
            "PILLAR_B1_ROTATION_ABLATION_NOT_CONFIRMED",
        ),
        (
            lambda b1: b1["live_1m_cuda_hybrid_needle_proof"].__setitem__(
                "num_trials", 4
            ),
            "PILLAR_B1_LIVE_UNEXPECTED_TRIALS",
        ),
        (
            lambda b1: b1["live_1m_cuda_hybrid_needle_proof"]["methods"][
                "cold_k1_uip__hot_fp16"
            ].__setitem__(
                "cold_mass", {"mean": 0.2, "std": 0.01, "ci95": [0.19, 0.21]}
            ),
            "PILLAR_B1_LIVE_1M_NEEDLE_NOT_CONFIRMED",
        ),
    ],
)
def test_pillar_b1_holds(e42_base: dict[str, Any], mutator: Any, hold: str) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(mut["pillar_b1_hybrid_tiered_proof"])
    _assert_hold(val.validate_e42_receipt(_reseal(mut)), hold)


@pytest.mark.parametrize(
    ("mutator", "code"),
    [
        (
            lambda b1: b1["live_1m_cuda_hybrid_needle_proof"]["methods"][
                "cold_k1_uip__hot_fp16"
            ].__setitem__("cold_mass", {"mean": 0.5, "std": 0.01, "ci95": [0.8, 0.2]}),
            "BAD_CI",
        ),
        (
            lambda b1: b1["live_1m_cuda_hybrid_needle_proof"]["methods"][
                "cold_k1_uip__hot_fp16"
            ].__setitem__("cold_mass", {"mean": 0.5, "std": 0.01, "ci95": [0.9, 0.95]}),
            "BAD_CI",
        ),
        (
            lambda b1: b1["live_1m_cuda_hybrid_needle_proof"].__setitem__(
                "needle_depth", 1044480
            ),
            "BAD_GEOMETRY",
        ),
        (
            lambda b1: b1["live_1m_cuda_hybrid_needle_proof"].__setitem__(
                "n_cold", 500000
            ),
            "BAD_GEOMETRY",
        ),
        (
            lambda b1: b1["live_1m_cuda_hybrid_needle_proof"]["methods"][
                "cold_k1_uip__hot_fp16"
            ]["cold_mass"].__setitem__("ci95", [False, 1.0]),
            "BAD_TYPE",
        ),
    ],
)
def test_pillar_b1_ci_and_geometry_falsification(
    e42_base: dict[str, Any], mutator: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(mut["pillar_b1_hybrid_tiered_proof"])
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(mut))
    assert exc.value.code == code


# ---------------------------------------------------------------- Pillar B2
def test_pillar_b2_provenance_and_scientific_holds(e42_base: dict[str, Any]) -> None:
    m_prov = copy.deepcopy(e42_base)
    m_prov["pillar_b2_real_llm_hybrid_qwen25"]["model_revision_sha"] = "0" * 40
    _assert_hold(
        val.validate_e42_receipt(_reseal(m_prov)), "PILLAR_B2_PROVENANCE_MISMATCH"
    )

    m_ds = copy.deepcopy(e42_base)
    m_ds["pillar_b2_real_llm_hybrid_qwen25"]["dataset"]["dataset_sha"] = "f" * 40
    _assert_hold(
        val.validate_e42_receipt(_reseal(m_ds)), "PILLAR_B2_PROVENANCE_MISMATCH"
    )

    m_nd = copy.deepcopy(e42_base)
    m_nd["pillar_b2_real_llm_hybrid_qwen25"]["cold_tier_4k_niah"][
        "needle_strictly_in_cold_tier_verified"
    ] = False
    _assert_hold(
        val.validate_e42_receipt(_reseal(m_nd)), "PILLAR_B2_NEEDLE_NOT_IN_COLD_TIER"
    )

    m_nz = copy.deepcopy(e42_base)
    _recompute_niah_method(
        m_nz["pillar_b2_real_llm_hybrid_qwen25"]["cold_tier_4k_niah"]["methods"][
            "neg_ctrl_zero_cold__hot_fp16"
        ],
        2,
    )
    _assert_hold(val.validate_e42_receipt(_reseal(m_nz)), "PILLAR_B2_NEG_CTRL_NOT_ZERO")

    m_fp = copy.deepcopy(e42_base)
    _recompute_niah_method(
        m_fp["pillar_b2_real_llm_hybrid_qwen25"]["cold_tier_4k_niah"]["methods"][
            "fp16_ref"
        ],
        10,
    )
    _assert_hold(val.validate_e42_receipt(_reseal(m_fp)), "PILLAR_B2_FP16_NIAH_TOO_LOW")

    m_uip_n = copy.deepcopy(e42_base)
    _recompute_niah_method(
        m_uip_n["pillar_b2_real_llm_hybrid_qwen25"]["cold_tier_4k_niah"]["methods"][
            "hybrid_cold_k1v1_uip__hot_fp16"
        ],
        0,
    )
    r_un = val.validate_e42_receipt(_reseal(m_uip_n))
    _assert_hold(r_un, "PILLAR_B2_UIP_NIAH_DID_NOT_BEAT_L2")
    assert "without outperforming L2 on" in "\n".join(r_un["caveats"])
    assert "0/20 == L2 0/20" in val.render_summary(r_un)

    m_neg_p = copy.deepcopy(e42_base)
    wt = m_neg_p["pillar_b2_real_llm_hybrid_qwen25"]["wikitext2_hybrid_ppl"]
    wt["methods"]["neg_ctrl_zero_cold__hot_fp16"]["per_window_nll"] = [3.0] * 8
    _recompute_wt_stats(wt)
    _assert_hold(
        val.validate_e42_receipt(_reseal(m_neg_p)),
        "PILLAR_B2_NEG_CTRL_PPL_NOT_EXPLODED",
    )

    m_honest = copy.deepcopy(e42_base)
    wt2 = m_honest["pillar_b2_real_llm_hybrid_qwen25"]["wikitext2_hybrid_ppl"]
    wt2["methods"]["hybrid_cold_k1v1_uip__hot_fp16"]["per_window_nll"] = list(
        wt2["methods"]["hybrid_cold_k1v1_l2__hot_fp16"]["per_window_nll"]
    )
    wt2["methods"]["hybrid_cold_k1v1_uip__hot_fp16"]["per_window_nll"][0] -= 0.05
    _recompute_wt_stats(wt2)
    r_h = val.validate_e42_receipt(_reseal(m_honest))
    _assert_hold(r_h, "PILLAR_B2_HONEST_PPL_REGRESSION_UNEXPECTED")
    assert "UIP lowers WikiText-2 PPL" in "\n".join(r_h["caveats"])
    assert "< L2" in val.render_summary(r_h)


@pytest.mark.parametrize(
    ("mutator", "code"),
    [
        (
            lambda b2: b2["wikitext2_hybrid_ppl"].__setitem__(
                "total_eval_predictions", 2048
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda b2: b2["wikitext2_hybrid_ppl"]["hot_window"].__setitem__(
                "cold_fraction", 0.5
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda b2: b2["wikitext2_hybrid_ppl"]["methods"]["fp16_ref"].__setitem__(
                "ppl", 99.0
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda b2: b2["wikitext2_hybrid_ppl"]["uip_minus_l2_delta_nll"].__setitem__(
                "mean", 0.99
            ),
            "BAD_CI",
        ),
        (
            lambda b2: b2["wikitext2_hybrid_ppl"].__setitem__(
                "uip_minus_l2_delta_nll", {"mean": 0.99, "std": 0.1, "ci95": [0.0, 1.5]}
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda b2: b2["cold_tier_4k_niah"]["methods"][
                "hybrid_cold_k1v1_uip__hot_fp16"
            ].__setitem__("accuracy", 0.9),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda b2: b2["cold_tier_4k_niah"]["methods"][
                "hybrid_cold_k1v1_uip__hot_fp16"
            ].__setitem__("wilson_ci95", [0.0, 1.0]),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda b2: b2["cold_tier_4k_niah"]["methods"][
                "hybrid_cold_k1v1_uip__hot_fp16"
            ].__setitem__("exact_matches", True),
            "BAD_TYPE",
        ),
        (
            lambda b2: b2["wikitext2_hybrid_ppl"]["methods"]["fp16_ref"][
                "per_window_nll"
            ].__setitem__(0, True),
            "BAD_TYPE",
        ),
        (
            lambda b2: b2["cold_tier_4k_niah"]["methods"][
                "hybrid_cold_k1v1_uip__hot_fp16"
            ].__setitem__("total_trials", 10),
            "BAD_RANGE",
        ),
    ],
)
def test_pillar_b2_arithmetic_falsification(
    e42_base: dict[str, Any], mutator: Any, code: str
) -> None:
    mut = copy.deepcopy(e42_base)
    mutator(mut["pillar_b2_real_llm_hybrid_qwen25"])
    with pytest.raises(val.ValidationError) as exc:
        val.validate_e42_receipt(_reseal(mut))
    assert exc.value.code == code


# ---------------------------------------------------------------- atomic output
def test_write_and_retract_report_safety(tmp_path: Path) -> None:
    report = val.validate_archived_e42(REPO_ROOT)
    out = tmp_path / "rep.json"
    ident = val.write_report(out, report)
    assert out.exists()
    assert (
        json.loads(out.read_text(encoding="utf-8"))["report_sha256"]
        == report["report_sha256"]
    )
    assert val.retract_report(out, (ident[0], ident[1] + 999)) is False
    assert out.exists()
    assert val.retract_report(out, ident) is True
    assert not out.exists()

    target = tmp_path / "target.json"
    target.write_text("keep", encoding="utf-8")
    sym = tmp_path / "sym.json"
    sym.symlink_to(target)
    with pytest.raises(val.ValidationError, match="BAD_OUTPUT"):
        val.write_report(sym, report)

    with pytest.raises(val.ValidationError, match="BAD_OUTPUT"):
        val.write_report(tmp_path / ".", report)

    inp = tmp_path / "in.json"
    inp.write_text("{}", encoding="utf-8")
    with pytest.raises(val.ValidationError, match="OUTPUT_CLOBBERS_INPUT"):
        val.write_report(inp, report, inputs=[inp])


# ---------------------------------------------------------------- CLI
def test_cli_archived_summary_markdown_json_out_and_receipt_mode(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "report.json"
    p1 = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            CLI_MOD,
            "--archived",
            "--json",
            "--out",
            str(out_path),
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    parsed = json.loads(p1.stdout)
    assert parsed["verdict"] == "PASS"
    assert (
        json.loads(out_path.read_text(encoding="utf-8"))["report_sha256"]
        == parsed["report_sha256"]
    )

    p_sum = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            "-m",
            CLI_MOD,
            "--archived",
            "--format",
            "summary",
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_sum.returncode == 0, p_sum.stderr
    assert "SILICON E42 1-BIT-1M-T4 PASS" in p_sum.stdout

    p_md = subprocess.run(
        [sys.executable, "-B", "-m", CLI_MOD, "--pinned", "--format", "markdown"],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_md.returncode == 0, p_md.stderr
    assert "Projected `1-layer x 32` attention-only" in p_md.stdout

    p2 = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            CLI_MOD,
            "--receipt",
            str(BUNDLE_DIR / val.BUNDLED_RECEIPT_NAME),
            "--json",
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert json.loads(p2.stdout)["summary"]["script_verified_on_disk"] is False

    p3 = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            CLI_MOD,
            "--receipt",
            str(BUNDLE_DIR / val.BUNDLED_RECEIPT_NAME),
            "--script",
            str(BUNDLE_DIR / val.BUNDLED_SCRIPT_NAME),
            "--expected-receipt-sha256",
            "0" * 64,
            "--json",
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 2
    assert json.loads(p3.stdout)["verdict"] == "FAIL"


def test_cli_evidence_dir_pass_and_hold_exit_1(
    tmp_path: Path, e42_base: dict[str, Any]
) -> None:
    ev = _copy_evidence(tmp_path)
    p1 = subprocess.run(
        [sys.executable, "-B", "-m", CLI_MOD, "--evidence-dir", str(ev)],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr

    bad = copy.deepcopy(e42_base)
    bad["hardware_start"]["nvml"]["enforced_power_cap_w"] = 65.0
    bad["hardware_start"]["nvml"]["mgmt_power_cap_w"] = 65.0
    bad["hardware_start"]["nvml"]["power_cap_70w_ok"] = False
    bad["hardware_start"]["nvidia_smi"]["power_limit_w"] = 65.0
    _set_smi_csv(bad["hardware_start"]["nvidia_smi"])
    _write_json(ev / val.BUNDLED_RECEIPT_NAME, _reseal(bad))
    _rewrite_manifest(ev)

    p2 = subprocess.run(
        [sys.executable, "-B", "-m", CLI_MOD, "--evidence-dir", str(ev), "--json"],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == val.EXIT_HOLD, p2.stderr
    rep = json.loads(p2.stdout)
    _assert_hold(rep, "NON_70W_POWER_LIMIT")
    assert "65.00-70.00 W" in "\n".join(rep["caveats"])


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--archived", "--evidence-dir", "/tmp"],
        ["--archived", "--receipt", "/tmp/x.json"],
        ["--archived", "--expected-receipt-sha256", "0" * 64],
        ["--archived", "--expected-cuda-source-sha256", "0" * 64],
        ["--archived", "--script", "/tmp/x.py"],
        ["--archived", "--no-script"],
        ["--evidence-dir", "/tmp", "--script", "/tmp/x.py"],
        ["--archived", "--json", "--format", "markdown"],
    ],
)
def test_cli_usage_errors_exit_2(args: list[str]) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", CLI_MOD, *args],
        env=_cli_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2


def test_cli_dev_full_retracts_out(tmp_path: Path) -> None:
    dev_full = Path("/dev/full")
    if not dev_full.exists():
        pytest.skip("/dev/full unavailable")
    out_path = tmp_path / "should_retract.json"
    with dev_full.open("wb") as sink:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                CLI_MOD,
                "--archived",
                "--json",
                "--out",
                str(out_path),
            ],
            env=_cli_env(),
            stdout=sink,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    assert proc.returncode == 2
    assert not out_path.exists()
    assert "ERROR STDOUT" in proc.stderr


def test_cli_ascii_encoding_passes() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", CLI_MOD, "--archived", "--format", "summary"],
        env=_cli_env({"PYTHONIOENCODING": "ascii"}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("opt_flags", [["-B", "-u"], ["-B", "-O", "-u"]])
@pytest.mark.parametrize("prefill_full", [True, False])
def test_cli_nonblocking_pipe_retracts_out(
    tmp_path: Path, opt_flags: list[str], prefill_full: bool
) -> None:
    out_path = tmp_path / f"retract_{int(prefill_full)}_{len(opt_flags)}.json"
    r_fd, w_fd = os.pipe()
    try:
        os.set_blocking(w_fd, False)
        if prefill_full:
            while True:
                try:
                    os.write(w_fd, b"X" * 65536)
                except BlockingIOError:
                    break
        else:
            chunks = 0
            while chunks < 64:
                try:
                    os.write(w_fd, b"X" * 65536)
                    chunks += 1
                except BlockingIOError:
                    break
            os.set_blocking(r_fd, False)
            try:
                os.read(r_fd, 64)
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise

        stderr_buf: list[bytes] = []
        proc = subprocess.Popen(
            [
                sys.executable,
                *opt_flags,
                "-m",
                CLI_MOD,
                "--archived",
                "--json",
                "--out",
                str(out_path),
            ],
            env=_cli_env(),
            stdout=w_fd,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
        os.close(w_fd)
        w_fd = -1

        def _drain() -> None:
            assert proc.stderr is not None
            stderr_buf.append(proc.stderr.read())

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        rc = proc.wait(timeout=15)
        t.join(timeout=5)
        assert rc == 2, b"".join(stderr_buf).decode("utf-8", "replace")
        assert not out_path.exists()
        assert b"ERROR STDOUT" in b"".join(stderr_buf)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)
