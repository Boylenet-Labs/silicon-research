"""Hermetic tests for Bundle 17 (SILICON E47 K3V2 512K sm_75 CUDA) validator & CLI.

Covers:
  * Positive control against archived Bundle 17 (``17_colab_t4_k3v2_512k_sm75_e47/``)
    with verbatim receipt file SHA-256, canonical compact-ASCII ``receipt_sha256``
    self-seal, recorded ``script_sha256`` & ``cuda_source_sha256`` pins,
    ``BUNDLE_MANIFEST.json`` cross-checks (receipt, ``README.md``, validator, test
    suite, and every headline metric), and root ``SHA256SUMS.txt`` verification
    (``verdict == PASS``, ``holds == []``, ``0.0 W`` credit, ``live_gpu_activation == False``).
  * AST verification of zero bare ``assert`` statements across ``src/`` (``-O``-safe).
  * AST completeness audit of EVERY ``holds.append(...)`` site against
    ``ALL_HOLD_CODES`` plus exhaustive hold-to-caveat cascade verification across all
    hold codes (zero orphaned holds; never emits ``"PASS certifies"`` on HOLD).
  * Forbidden hype-term check (``lossless``, ``sustained``) on Bundle 17 docs/manifest.
  * Strict JSON admission & adversarial mutation tests: ``NaN``/``Infinity``/``1e400``,
    duplicate keys, nested duplicate keys, int64 overflow, depth > 64, unpaired UTF-16
    surrogates, bool-as-int/float, RFC1918 & Tailscale IP detection on BOTH keys and
    values, and non-zero/bool/non-numeric ``*credit*`` rejection.
  * Per-field mutation & tamper tests across metadata, quantizer constants, hardware
    (including non-ASCII GPU names and non-70 W power cap dynamic caveats), Suite 0
    (50/50 PTXAS & 40/40 runtime zero-spill + plan algebra), Suite 1 (probes, 6/6
    exactness grid, full-layer sanity, 20/20 negative controls), Suite 2a (16/16 ABBA
    sweep schedules, quantiles, roofline BW, speedup ratios & tight ``1e-12`` CI
    containment), Suite 2b (physical 32L 512K residency, alloc deltas, 84 B parity,
    VRAM leak, thermal/embedding disclosures), and Suite 3 (Qwen2.5-1.5B capture parity,
    480-head compiled-kernel vs Python-sim parity, per-layer -> aggregate & h2h
    re-derivation, zero-denominator fail-closed ``BAD_RANGE``, exact 2-bit K identity).
  * Fail-closed root ``SHA256SUMS.txt`` checks (missing, symlinked ``SYMLINK_REFUSED``,
    non-ASCII digest, duplicate entry, omission/tamper of all 5 Bundle 17 files).
  * Standalone ``--bundle-dir`` / ``--receipt`` modes working without repo root,
    immutably locked ``--archived``/``--pinned`` CLI (exit 0/1/2), ``-B`` & ``-B -O``
    modes, atomic ``--out`` safety, ``/dev/full`` & ``O_NONBLOCK`` pipe retraction.
"""

from __future__ import annotations

import ast
import copy
import errno
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from silicon_research import e47_k3v2_512k_sm75_validator as val

MODULE_PATH = SRC_DIR / "silicon_research" / "e47_k3v2_512k_sm75_validator.py"
TEST_SUITE_PATH = Path(__file__).resolve()
BUNDLE_DIR = REPO_ROOT / val.BUNDLED_DIR_REL


@pytest.fixture(scope="module")
def e47_base() -> dict[str, Any]:
    doc, fsha, _, _ = val.load_receipt(val.default_receipt_path(REPO_ROOT))
    assert fsha == val.EXPECTED_E47_RECEIPT_FILE_SHA256
    return doc


@pytest.fixture(scope="module")
def e47_base_report(e47_base: dict[str, Any]) -> dict[str, Any]:
    return val.validate_e47_receipt(e47_base)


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


def _copy_bundle(tmp_path: Path, name: str = "bundle17") -> Path:
    dst = tmp_path / name
    shutil.copytree(BUNDLE_DIR, dst)
    return dst


def _copy_fake_archived_repo(tmp_path: Path, name: str = "repo") -> Path:
    """Copy all 5 archived Bundle 17 files and root SHA256SUMS.txt into a temp repo."""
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
    cmd.extend(["-m", "silicon_research.e47_k3v2_512k_sm75_validator", *args])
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
def test_archived_bundle17_passes_all_pins() -> None:
    report = val.validate_archived_bundle17(REPO_ROOT)
    assert report["verdict"] == "PASS"
    assert report["holds"] == []
    assert report["manifest_verified"] is True
    assert report["root_sha256sums_verified"] is True
    assert report["receipt_file_sha256"] == val.EXPECTED_E47_RECEIPT_FILE_SHA256
    assert report["receipt_sha256"] == val.EXPECTED_E47_RECEIPT_SHA256
    assert report["script_sha256"] == val.EXPECTED_E47_SCRIPT_SHA256
    assert report["cuda_source_sha256"] == val.EXPECTED_CUDA_SOURCE_SHA256
    assert report["live_gpu_activation"] is False
    assert report["fleet_watt_credit_w"] == 0.0
    assert report["speculative_watt_credit_w"] == 0.0
    assert report["report_sha256"] == val.canonical_sha256(report, "report_sha256")

    m = report["metrics"]
    assert m["ptxas_zero_spill_kernels"] == 50
    assert m["ptxas_total_kernels"] == 50
    assert m["ptxas_total_stack_bytes"] == 0
    assert m["ptxas_total_spill_bytes"] == 0
    assert m["runtime_zero_local_kernels"] == 40
    assert m["runtime_total_kernels"] == 40
    assert m["suite1_probes_pass"] is True
    assert m["suite1_i3_lop3_exact"] == 128
    assert m["suite1_i3_tile_exact"] == 4096
    assert m["suite1_grid_pass_cells"] == 6
    assert m["suite1_grid_total_cells"] == 6
    assert m["suite1_k3v2_deq_min_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert m["suite1_k3v2_deq_max_abs_err"] == pytest.approx(0.000616312, abs=1e-9)
    assert m["suite1_neg_controls_rejected"] == 20
    assert m["suite1_neg_controls_total"] == 20
    assert m["suite2a_k3v2_vs_k2v3_wins"] == 16
    assert m["suite2a_total_cells"] == 16
    assert m["suite2a_clock_matched_wins"] == 1
    assert m["suite2a_lower_clock_wins"] == 2
    assert m["suite2a_higher_clock_wins"] == 13
    assert m["suite2a_min_speedup"] == pytest.approx(1.015519, abs=1e-5)
    assert m["suite2a_max_speedup"] == pytest.approx(1.054506, abs=1e-5)
    assert m["suite2b_k3v2_peak_nvml_mib"] == pytest.approx(14784.19, abs=1e-2)
    assert m["suite2b_k3v2_peak_cuda_mib"] == pytest.approx(14336.88, abs=1e-2)
    assert m["suite2b_k3v2_peak_free_mib"] == pytest.approx(575.81, abs=1e-2)
    assert m["suite2b_k2v3_peak_nvml_mib"] == pytest.approx(14784.19, abs=1e-2)
    assert m["suite2b_k2v3_m16_temp_c"] == 85
    assert m["suite2b_k2v3_m16_sm_clock_mhz"] == pytest.approx(616.7561, abs=0.1)
    assert m["suite3_total_heads"] == 480
    assert m["suite3_s0r0_wins_kl"] == 40
    assert m["suite3_s4r64_wins_kl"] == 40
    assert m["suite3_s0r0_kl_reduction_x"] == pytest.approx(3.718174, abs=1e-4)
    assert m["suite3_s4r64_kl_reduction_x"] == pytest.approx(4.370674, abs=1e-4)
    assert m["suite3_s0r0_k3v2_worst_pysim_cos"] == pytest.approx(0.9999995, abs=1e-7)
    assert m["suite3_s4r64_k3v2_worst_pysim_cos"] == pytest.approx(1.0, abs=1e-7)
    assert "PASS certifies" in report["caveats"][0]
    assert "13/16 mean, 13/16 wall, 13/16 event" in report["caveats"][3]
    assert (
        "1 clock-matched (|dclk| <= 10 MHz), 2 lower-clock (dclk < -10 MHz), "
        "13 higher-clock (dclk > +10 MHz)" in report["caveats"][3]
    )
    assert "layer 256k M1 wall 0.9556x" in report["caveats"][3]
    assert "layer 512k M1 wall 0.9750x" in report["caveats"][3]
    assert "layer 512k M16 wall 0.9506x" in report["caveats"][3]
    assert "85 C thermal throttling" in report["caveats"][4]
    assert "2004.0 MiB" in report["caveats"][4]
    assert "L0" in report["caveats"][5]
    assert "s0r0 cos 20/40" in report["caveats"][5]
    assert "MSE 19/40" in report["caveats"][5]
    assert "s4r64 cos 28/40" in report["caveats"][5]
    assert "MSE 27/40" in report["caveats"][5]
    assert "L27 MSE 0.02654 vs 0.02915" in report["caveats"][5]
    assert "dominates deep semantic layers" not in report["caveats"][5]


def test_validator_source_is_pure_ascii_and_module_containers_immutable() -> None:
    MODULE_PATH.read_bytes().decode("ascii")

    def _assert_no_mutable(obj: Any, path: str) -> None:
        assert not isinstance(obj, (dict, list, set, bytearray)), (
            f"Writable container at {path}: {type(obj).__name__}"
        )
        if isinstance(obj, types.MappingProxyType):
            for k, v in obj.items():
                _assert_no_mutable(v, f"{path}[{k!r}]")
        elif isinstance(obj, tuple):
            for idx, v in enumerate(obj):
                _assert_no_mutable(v, f"{path}[{idx}]")

    for name, obj in sorted(vars(val).items()):
        if name.startswith("__") and name != "__all__":
            continue
        if callable(obj) or isinstance(obj, type):
            continue
        _assert_no_mutable(obj, name)

    for cname in (
        "ARM_BYTES_PER_KV",
        "_EXPECTED_RUNTIME_GROUPS",
        "_ARM_TO_RUNTIME_GROUP",
        "_S1_GRID_CELLS",
        "_S2A_SEQ_TAGS",
        "_S2A_M_TAGS",
    ):
        container = getattr(val, cname)
        assert isinstance(container, types.MappingProxyType), cname
        with pytest.raises(TypeError):
            container["__tamper__"] = 1  # type: ignore[index]


def test_zero_bare_asserts_across_src() -> None:
    for py_path in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert asserts == [], f"bare assert(s) in {py_path}: {asserts}"


def test_bundle17_docs_zero_forbidden_hype_terms() -> None:
    forbidden = re.compile(r"\b(?:lossless|losslessly|sustained)\b", re.IGNORECASE)
    for rel in ("BUNDLE_MANIFEST.json", "README.md"):
        text = (BUNDLE_DIR / rel).read_text(encoding="utf-8")
        assert forbidden.search(text) is None, f"forbidden term in {rel}"


def test_rademacher_mask_and_logical_bytes_1l() -> None:
    digest = hashlib.sha256(b"SILICON-E39-RADEMACHER-128").digest()
    expected = tuple(
        hex(int.from_bytes(digest[i : i + 4], "little")) for i in range(0, 16, 4)
    )
    assert expected == ("0xfdb90a4", "0xc10ce303", "0x9f83877a", "0xade3df97")
    assert val.EXPECTED_RADEMACHER_MASK_U32 == expected

    assert val.logical_bytes_1l("attn", 524288, "e47_k3v2_pack") == 8 * 524288 * 84
    assert val.logical_bytes_1l("attn", 524288, "e41_k2v3_pack") == 8 * 524288 * 84
    assert val.logical_bytes_1l("attn", 524288, "e41_k2v2_pack") == 8 * 524288 * 68
    assert (
        val.logical_bytes_1l("layer", 32768, "e47_k3v2_pack")
        == 8 * 32768 * 84 + 112476160
    )
    with pytest.raises(val.ValidationError, match="BAD_ARM"):
        val.logical_bytes_1l("attn", 32768, "unknown_arm")
    with pytest.raises(val.ValidationError, match="BAD_KIND"):
        val.logical_bytes_1l("bad_kind", 32768, "e47_k3v2_pack")
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.logical_bytes_1l("attn", True, "e47_k3v2_pack")
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.logical_bytes_1l("attn", 0, "e47_k3v2_pack")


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
                parts = [
                    p.value if isinstance(p, ast.Constant) else "{}" for p in arg.values
                ]
                template = "".join(str(p) for p in parts)
                for rg_tag in ("S0R0", "S4R64"):
                    found_codes.add(template.format(rg_tag))
            else:
                pytest.fail(f"Unexpected dynamic holds.append arg: {ast.dump(arg)}")
    assert found_codes == set(val.ALL_HOLD_CODES)


@pytest.mark.parametrize("hold_code", sorted(val.ALL_HOLD_CODES))
def test_every_hold_code_conditions_caveats_with_zero_orphans(
    e47_base_report: dict[str, Any], hold_code: str
) -> None:
    caveats = val._build_caveats("HOLD", e47_base_report, [hold_code])
    assert all(c.isascii() for c in caveats)
    assert "PASS certifies" not in caveats[0]
    assert caveats[0].startswith("HOLD: validation failed")
    assert hold_code in caveats[0]
    domain_caveats = caveats[1:6]
    assert any(hold_code in c and "NOT certified" in c for c in domain_caveats), (
        f"Orphaned hold code {hold_code!r} not reflected in domain caveats!"
    )


def test_cross_domain_and_cascade_holds(e47_base_report: dict[str, Any]) -> None:
    for hold_code in sorted(val._CROSS_DOMAIN_HOLD_CODES):
        caveats = val._build_caveats("HOLD", e47_base_report, [hold_code])
        for dom_cav in caveats[1:6]:
            assert "NOT certified" in dom_cav
            assert hold_code in dom_cav

    s0_cavs = val._build_caveats(
        "HOLD", e47_base_report, ["E47_SUITE0_PTXAS_SPILLS_DETECTED"]
    )
    for idx in range(1, 6):
        assert "NOT certified" in s0_cavs[idx]

    s1_cavs = val._build_caveats(
        "HOLD", e47_base_report, ["E47_SUITE1_EXACTNESS_GRID_FAILED"]
    )
    assert "Suite 0 reports 50/50" in s1_cavs[1]
    for idx in range(2, 6):
        assert "NOT certified" in s1_cavs[idx]


# ---------------------------------------------------------------- seals & pins
def test_self_seal_and_pin_checks_fail_closed(e47_base: dict[str, Any]) -> None:
    tampered = copy.deepcopy(e47_base)
    tampered["total_wall_s"] = 357.0
    with pytest.raises(val.ValidationError, match="RECEIPT_SEAL_MISMATCH"):
        val.validate_e47_receipt(tampered)

    for pin_kw in (
        "expected_receipt_file_sha256",
        "expected_receipt_sha256",
        "expected_script_sha256",
        "expected_cuda_source_sha256",
    ):
        kwargs: dict[str, Any] = {
            "receipt_file_sha256": val.EXPECTED_E47_RECEIPT_FILE_SHA256,
            pin_kw: "0" * 64,
        }
        with pytest.raises(val.ValidationError, match="DIGEST_MISMATCH"):
            val.validate_e47_receipt(e47_base, **kwargs)

    # Non-ASCII and malformed pins/digests fail with ValidationError, NEVER TypeError
    with pytest.raises(val.ValidationError, match="BAD_PIN"):
        val.validate_e47_receipt(e47_base, expected_receipt_sha256="\u00e9" + "a" * 63)
    with pytest.raises(val.ValidationError, match="BAD_DIGEST"):
        val.validate_e47_receipt(e47_base, receipt_file_sha256="\u00e9" + "a" * 63)
    with pytest.raises(val.ValidationError, match="MISSING_FILE_SHA256"):
        val.validate_e47_receipt(
            e47_base,
            expected_receipt_file_sha256=val.EXPECTED_E47_RECEIPT_FILE_SHA256,
        )


# ---------------------------------------------------------------- JSON admission & OPSEC
@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (b"{bad", "BAD_JSON"),
        (b"[1,2,3]", "NOT_OBJECT"),
        (b"\xff\xfe", "BAD_UTF8"),
        (b'{"a":1,"a":2}', "DUPLICATE_KEY"),
        (b'{"a":NaN}', "NON_FINITE"),
        (b'{"a":Infinity}', "NON_FINITE"),
        (b'{"a":-Infinity}', "NON_FINITE"),
        (b'{"a":1e400}', "NON_FINITE"),
        (b'{"a":99999999999999999999}', "INT_OUT_OF_RANGE"),
        (b'{"a":' + b"[" * 70 + b"0" + b"]" * 70 + b"}", "TOO_DEEP"),
    ],
)
def test_strict_json_admission_rejections(raw: bytes, code: str) -> None:
    with pytest.raises(val.ValidationError) as exc:
        val.parse_receipt(raw)
    assert exc.value.code == code


def test_nested_duplicate_key_nan_surrogate_ip_and_credit_rejected(
    e47_base: dict[str, Any],
) -> None:
    text = json.dumps(e47_base)
    raw = text.replace(
        '"k3_bytes_per_row": 50',
        '"k3_bytes_per_row": 50, "k3_bytes_per_row": 50',
        1,
    ).encode()
    with pytest.raises(val.ValidationError, match="DUPLICATE_KEY"):
        val.parse_receipt(raw)

    d_nan = copy.deepcopy(e47_base)
    d_nan["total_wall_s"] = math.nan
    with pytest.raises(val.ValidationError, match="NON_FINITE"):
        val.validate_e47_receipt(d_nan)

    d_sur = copy.deepcopy(e47_base)
    d_sur["script_sha256_source"] = "bad\ud800str"
    with pytest.raises(val.ValidationError, match="BAD_STRING"):
        val.validate_e47_receipt(d_sur)

    # RFC1918 and Tailscale CGNAT IPs constructed dynamically (zero literal IPs in source)
    lan_ip = ".".join(str(x) for x in (192, 168, 1, 55))
    ts_ip = ".".join(str(x) for x in (100, 64, 12, 34))
    for ip_str in (lan_ip, ts_ip):
        d_val = copy.deepcopy(e47_base)
        d_val["script_sha256_source"] = f"host {ip_str}"
        with pytest.raises(val.ValidationError, match="PRIVATE_IP_DETECTED"):
            val.validate_e47_receipt(d_val)

        d_key = copy.deepcopy(e47_base)
        d_key[f"host_{ip_str}"] = "ok"
        with pytest.raises(val.ValidationError, match="PRIVATE_IP_DETECTED"):
            val.validate_e47_receipt(d_key)

    d_cred = copy.deepcopy(e47_base)
    d_cred["fleet_watt_credit_w"] = 12.5
    with pytest.raises(val.ValidationError, match="WATT_CREDIT_NONZERO"):
        val.validate_e47_receipt(d_cred)

    d_cred_b = copy.deepcopy(e47_base)
    d_cred_b["fleet_watt_credit_w"] = True
    with pytest.raises(val.ValidationError, match="UNEXPECTED_CREDIT"):
        val.validate_e47_receipt(d_cred_b)


# ---------------------------------------------------------------- top-level & hardware
@pytest.mark.parametrize(
    ("mutator", "exc_code"),
    [
        (lambda d: d.__setitem__("schema_version", "wrong.v1"), "BAD_SCHEMA"),
        (lambda d: d.__setitem__("experiment_id", "WRONG"), "BAD_EXPERIMENT"),
        (
            lambda d: d.__setitem__("started_utc", "2026-12-25 22:08:30"),
            "BAD_TIMESTAMP",
        ),
        (
            lambda d: d.__setitem__("finished_utc", "2026-12-25T22:00:00Z"),
            "BAD_TIMESTAMP",
        ),
        (lambda d: d.__setitem__("unexpected", 1), "SCHEMA_KEYS"),
        (lambda d: d.pop("arms"), "SCHEMA_KEYS"),
        (lambda d: d.__setitem__("simulation_only", 0), "BAD_TYPE"),
        (lambda d: d.__setitem__("total_wall_s", True), "BAD_TYPE"),
        (
            lambda d: d.__setitem__(
                "rademacher_mask_u32", ["0x1", "0x2", "0x3", "0x4"]
            ),
            "RADEMACHER_MASK_MISMATCH",
        ),
        (
            lambda d: d["quantizer_constants"].__setitem__("total_bytes_per_kv", 85),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["quantizer_constants"].__setitem__("k3_bytes_per_row", True),
            "BAD_TYPE",
        ),
        (
            lambda d: d["hardware"].__setitem__("gpu_uuid_sha8", "ZZZZZZZZ"),
            "BAD_DIGEST",
        ),
        (
            lambda d: d["hardware"].__setitem__("memory_total_mib", True),
            "BAD_TYPE",
        ),
        (
            lambda d: d["hardware"].__setitem__("compute_capability", [True, 5]),
            "BAD_TYPE",
        ),
        (
            lambda d: d["hardware_end"]["memory"]["nvml"].__setitem__(
                "free_mib", 100.0
            ),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["hardware_end"]["memory"].__setitem__(
                "torch_allocated_mib", 500.0
            ),
            "BAD_RANGE",
        ),
    ],
)
def test_top_level_and_hw_fail_closed_mutations(
    e47_base: dict[str, Any], mutator: Any, exc_code: str
) -> None:
    doc = copy.deepcopy(e47_base)
    mutator(doc)
    with pytest.raises(val.ValidationError, match=exc_code):
        val.validate_e47_receipt(_reseal(doc))


@pytest.mark.parametrize("bad_cap_w", [65.0, 250.0])
def test_dynamic_telemetry_caveats_on_non_70w_and_non_ascii_gpu_hold(
    e47_base: dict[str, Any], bad_cap_w: float
) -> None:
    doc = copy.deepcopy(e47_base)
    doc["hardware"]["power_limit_w"] = bad_cap_w
    rep = val.validate_e47_receipt(_reseal(doc))
    assert rep["verdict"] == "HOLD"
    assert "E47_HW_POWER_LIMIT_NOT_70W" in rep["holds"]
    caveat_text = "\n".join(rep["caveats"])
    assert "PASS certifies" not in caveat_text
    assert "HOLD: validation failed" in caveat_text
    assert f"{bad_cap_w:.1f} W" in caveat_text
    assert "Telemetry power-cap anomaly detected" in caveat_text
    assert "under the 70.0 W cap" not in caveat_text

    doc_gpu = copy.deepcopy(e47_base)
    doc_gpu["hardware"]["gpu_name"] = "NVIDIA L4\u00e9"
    rep_gpu = val.validate_e47_receipt(_reseal(doc_gpu))
    assert rep_gpu["verdict"] == "HOLD"
    assert "E47_HW_NOT_TESLA_T4" in rep_gpu["holds"]
    assert all(c.isascii() and "Tesla T4" not in c for c in rep_gpu["caveats"])
    val.render_summary(rep_gpu).encode("ascii")
    val.render_markdown(rep_gpu).encode("ascii")


# ---------------------------------------------------------------- Suite 0 tests
def test_suite0_holds_and_fail_closed_mutations(e47_base: dict[str, Any]) -> None:
    d_sp = copy.deepcopy(e47_base)
    s0 = d_sp["suite0_ptxas_and_runtime_spill_proof"]
    sym = next(iter(s0["nvcc_build"]["ptxas"]))
    s0["nvcc_build"]["ptxas"][sym]["spill_store_bytes"] = 8
    s0["nvcc_build"]["total_spill_store_bytes"] = 8
    s0["nvcc_build"]["total_spill_bytes"] = 8
    s0["nvcc_build"]["zero_register_spills"] = False
    s0["pass"] = False
    r_sp = val.validate_e47_receipt(_reseal(d_sp))
    assert r_sp["verdict"] == "HOLD"
    assert "E47_SUITE0_PTXAS_SPILLS_DETECTED" in r_sp["holds"]
    assert "E47_SUITE0_FAILED" in r_sp["holds"]

    d_loc = copy.deepcopy(e47_base)
    s0_loc = d_loc["suite0_ptxas_and_runtime_spill_proof"]
    ra = s0_loc["runtime_attributes"]
    ra["e47_k3v2_attn_kernels"]["e47_k3v2<1,4> 3/SM"]["local_bytes"] = 16
    ra["all_kernels_local_bytes_zero"] = False
    for mk in ("1", "2", "4"):
        ra["plan"]["e47_k3v2_pack"][mk]["spill_free"] = False
    s0_loc["pass"] = False
    r_loc = val.validate_e47_receipt(_reseal(d_loc))
    assert r_loc["verdict"] == "HOLD"
    assert "E47_SUITE0_RUNTIME_LOCAL_BYTES_NONZERO" in r_loc["holds"]
    assert "E47_SUITE0_PLAN_NOT_SPILL_FREE" in r_loc["holds"]

    for mutator, code in (
        (
            lambda d: d["suite0_ptxas_and_runtime_spill_proof"]["nvcc_build"][
                "flags"
            ].remove("-arch=sm_75"),
            "BAD_FLAGS",
        ),
        (
            lambda d: d["suite0_ptxas_and_runtime_spill_proof"][
                "nvcc_build"
            ].__setitem__("total_spill_bytes", 4),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["suite0_ptxas_and_runtime_spill_proof"]["runtime_attributes"][
                "e47_k3v2_attn_kernels"
            ]["e47_k3v2<1,4> 3/SM"].__setitem__("local_bytes", False),
            "BAD_TYPE",
        ),
        (
            lambda d: d["suite0_ptxas_and_runtime_spill_proof"]["runtime_attributes"][
                "plan"
            ]["e47_k3v2_pack"]["1"].__setitem__("ctas", 121),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["suite0_ptxas_and_runtime_spill_proof"].__setitem__(
                "pass", False
            ),
            "ARITHMETIC_MISMATCH",
        ),
    ):
        doc = copy.deepcopy(e47_base)
        mutator(doc)
        with pytest.raises(val.ValidationError, match=code):
            val.validate_e47_receipt(_reseal(doc))


# ---------------------------------------------------------------- Suite 1 tests
def test_suite1_holds_and_fail_closed_mutations(e47_base: dict[str, Any]) -> None:
    d1 = copy.deepcopy(e47_base)
    s1 = d1["suite1_exactness_and_negative_controls"]
    s1["hardware_probes"]["i3_lop3_unpack_exact"] = 127
    s1["hardware_probes"]["pass"] = False
    s1["pass"] = False
    assert (
        "E47_SUITE1_HARDWARE_PROBES_FAILED"
        in val.validate_e47_receipt(_reseal(d1))["holds"]
    )

    d2 = copy.deepcopy(e47_base)
    s1_2 = d2["suite1_exactness_and_negative_controls"]
    s1_2["exactness_grid"]["L32768_M16"]["e47_k3v2_vs_deq_fp32_ref"]["cosine"] = 0.95
    s1_2["exactness_grid"]["L32768_M16"]["pass"] = False
    s1_2["pass"] = False
    assert (
        "E47_SUITE1_EXACTNESS_GRID_FAILED"
        in val.validate_e47_receipt(_reseal(d2))["holds"]
    )

    d3 = copy.deepcopy(e47_base)
    s1_3 = d3["suite1_exactness_and_negative_controls"]
    s1_3["full_layer_k3v2_sanity"]["L8192_M1"] = {"finite": False, "output_rms": None}
    s1_3["pass"] = False
    assert (
        "E47_SUITE1_FULL_LAYER_NONFINITE"
        in val.validate_e47_receipt(_reseal(d3))["holds"]
    )

    d4 = copy.deepcopy(e47_base)
    s1_4 = d4["suite1_exactness_and_negative_controls"]
    s1_4["negative_controls"][0]["metrics_vs_ref"]["cosine"] = 0.99
    s1_4["negative_controls"][0]["failed_accuracy_check_as_expected"] = False
    s1_4["all_negative_controls_rejected"] = False
    s1_4["pass"] = False
    assert (
        "E47_SUITE1_NEGATIVE_CONTROLS_FAILED"
        in val.validate_e47_receipt(_reseal(d4))["holds"]
    )

    for mutator, code in (
        (
            lambda d: d["suite1_exactness_and_negative_controls"][
                "hardware_probes"
            ].__setitem__("k3v2_total_bytes_per_kv", 80),
            "ARITHMETIC_MISMATCH",
        ),
        (
            lambda d: d["suite1_exactness_and_negative_controls"]["negative_controls"][
                0
            ].__setitem__("control", "bogus_control"),
            "BAD_CONTROL",
        ),
        (
            lambda d: d["suite1_exactness_and_negative_controls"][
                "negative_controls"
            ].__setitem__(
                1,
                copy.deepcopy(
                    d["suite1_exactness_and_negative_controls"]["negative_controls"][0]
                ),
            ),
            "DUPLICATE_KEY",
        ),
    ):
        doc = copy.deepcopy(e47_base)
        mutator(doc)
        with pytest.raises(val.ValidationError, match=code):
            val.validate_e47_receipt(_reseal(doc))


# ---------------------------------------------------------------- Suite 2a & 2b tests
def test_suite2a_holds_and_tight_ci_containment(e47_base: dict[str, Any]) -> None:
    d1 = copy.deepcopy(e47_base)
    d1["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"]["attn"][
        "512k"
    ]["M16"]["arms"]["e47_k3v2_pack"]["all_finite"] = False
    assert "E47_SUITE2A_NONFINITE" in val.validate_e47_receipt(_reseal(d1))["holds"]

    d2 = copy.deepcopy(e47_base)
    a2 = d2["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"][
        "attn"
    ]["512k"]["M1"]["arms"]["e47_k3v2_pack"]
    a2["wall_ms"] = a2["event_ms"] * 1.03
    a2["wall_vs_event_gap_pct"] = 3.0
    a2["tok_s_1L_x32_projected_wall"] = 1.0 / (32.0 * a2["wall_ms"] / 1000.0)
    a2["mj_per_tok_32L"] = a2["avg_power_w"] * a2["wall_ms"] * 32.0 / 1.0
    assert (
        "E47_SUITE2A_WALL_EVENT_GAP_HIGH"
        in val.validate_e47_receipt(_reseal(d2))["holds"]
    )

    d3 = copy.deepcopy(e47_base)
    d3["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"]["layer"][
        "32k"
    ]["M1"]["comparisons"]["k3v2_vs_k2v3_speedup"]["ci95"][0] = 0.995
    assert (
        "E47_SUITE2A_K3V2_VS_K2V3_NOT_16_OF_16"
        in val.validate_e47_receipt(_reseal(d3))["holds"]
    )

    # Tight ci_tol=1e-12 check: ratio_median outside ci95 by 1e-6 must fail with BAD_CI
    d_ci = copy.deepcopy(e47_base)
    cmp_obj = d_ci["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
        "sweep"
    ]["attn"]["32k"]["M1"]["comparisons"]["k3v2_vs_k2v3_speedup"]
    rat = float(cmp_obj["ratio_median"])
    cmp_obj["ci95"] = [rat + 1e-6, rat + 1e-3]
    with pytest.raises(val.ValidationError, match="BAD_CI"):
        val.validate_e47_receipt(_reseal(d_ci))

    # Non-palindrome schedule rejected
    d_sch = copy.deepcopy(e47_base)
    d_sch["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"][
        "attn"
    ]["32k"]["M1"]["schedule"] = [
        "e47_k3v2_pack",
        "e41_k2v3_pack",
        "e41_k2v2_pack",
        "e47_k3v2_pack",
        "e41_k2v3_pack",
        "e41_k2v2_pack",
    ]
    with pytest.raises(val.ValidationError, match="BAD_SCHEDULE"):
        val.validate_e47_receipt(_reseal(d_sch))


def test_suite2b_holds_and_fail_closed_mutations(e47_base: dict[str, Any]) -> None:
    d1 = copy.deepcopy(e47_base)
    s2 = d1["suite2_speed_and_live_512k_residency"]
    s2["live_32layer_512k_residency"]["arms"]["e47_k3v2_pack"]["fits_live_16gb_t4"] = (
        False
    )
    s2["pass"] = False
    assert (
        "E47_SUITE2B_LIVE_512K_FAILED" in val.validate_e47_receipt(_reseal(d1))["holds"]
    )

    d2 = copy.deepcopy(e47_base)
    p16 = d2["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "arms"
    ]["e41_k2v3_pack"]["memory_stages"]["peak_decode_M16"]["nvml"]
    p16["used_mib"] += 20.0
    p16["free_mib"] -= 20.0
    assert (
        "E47_SUITE2B_84B_VRAM_PARITY_MISMATCH"
        in val.validate_e47_receipt(_reseal(d2))["holds"]
    )

    d3 = copy.deepcopy(e47_base)
    st6 = d3["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "stage_6_post_free_all"
    ]["nvml"]
    st6["used_mib"] += 100.0
    st6["free_mib"] -= 100.0
    assert "E47_SUITE2B_VRAM_LEAK" in val.validate_e47_receipt(_reseal(d3))["holds"]

    d_bad = copy.deepcopy(e47_base)
    d_bad["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "arms"
    ]["e47_k3v2_pack"]["kv_cache_32L_exact_bytes"] = 100
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_bad))


# ---------------------------------------------------------------- Suite 3 tests
def test_suite3_holds_zero_denominator_and_2bit_k_identity(
    e47_base: dict[str, Any],
) -> None:
    # 1. Zero-denominator softmax_kl and attn_out_mse -> BAD_RANGE (never ZeroDivisionError)
    for field in ("softmax_kl", "attn_out_mse"):
        d_zero = copy.deepcopy(e47_base)
        rg = d_zero["suite3_real_llm_compiled_kernel_quality"]["regimes"][
            "s0r0_pure_kernel"
        ]
        for lk in ("L0", "L7", "L14", "L21", "L27"):
            rg["per_layer"][lk]["e47_k3v2_pack"][field] = 0.0
        rg["aggregate"]["e47_k3v2_pack"][field] = 0.0
        with pytest.raises(val.ValidationError) as exc:
            val.validate_e47_receipt(_reseal(d_zero))
        assert exc.value.code == "BAD_RANGE"
        assert field in exc.value.detail

    # 2. Exact 2-bit-K identity violation between K2V3 and K2V2 fails closed
    d_k2 = copy.deepcopy(e47_base)
    d_k2["suite3_real_llm_compiled_kernel_quality"]["regimes"]["s0r0_pure_kernel"][
        "per_layer"
    ]["L0"]["e41_k2v2_pack"]["softmax_kl"] = 0.5
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_k2))

    # 3. Suite 3 holds
    for mutator, expected_hold in (
        (
            lambda d: d["suite3_real_llm_compiled_kernel_quality"]["model"].__setitem__(
                "revision_sha", "0" * 40
            ),
            "E47_SUITE3_MODEL_MISMATCH",
        ),
        (
            lambda d: d["suite3_real_llm_compiled_kernel_quality"][
                "dataset"
            ].__setitem__("dataset_sha", "0" * 40),
            "E47_SUITE3_DATASET_MISMATCH",
        ),
        (
            lambda d: d["suite3_real_llm_compiled_kernel_quality"].__setitem__(
                "window_starts", [0, 100, 200, 300, 400, 500, 600, 700]
            ),
            "E47_SUITE3_WINDOWS_OVERLAP",
        ),
        (
            lambda d: d["suite3_real_llm_compiled_kernel_quality"]["regimes"][
                "s0r0_pure_kernel"
            ]["k3v2_vs_k2v3_head_to_head"].__setitem__("k3v2_wins_softmax_kl", 39),
            "E47_SUITE3_S0R0_K3V2_QUALITY_WIN_FAILED",
        ),
        (
            lambda d: (
                d["suite3_real_llm_compiled_kernel_quality"]["regimes"][
                    "s4r64_hybrid_kernel"
                ]["aggregate"]["e47_k3v2_pack"].__setitem__(
                    "worst_kernel_vs_pysim_cosine", 0.998
                ),
                d["suite3_real_llm_compiled_kernel_quality"].__setitem__("pass", False),
            ),
            "E47_SUITE3_S4R64_PYSIM_PARITY_FAILED",
        ),
    ):
        doc = copy.deepcopy(e47_base)
        mutator(doc)
        rep = val.validate_e47_receipt(_reseal(doc))
        assert rep["verdict"] == "HOLD"
        assert expected_hold in rep["holds"]
        assert "NOT certified" in rep["caveats"][5]


# ---------------------------------------------------------------- manifest & root SHA256SUMS
def test_manifest_all_headline_metrics_and_file_pins_verified(
    e47_base: dict[str, Any],
    manifest_base: dict[str, Any],
    tmp_path: Path,
) -> None:
    rep = val.validate_e47_receipt(
        e47_base,
        receipt_file_sha256=val.EXPECTED_E47_RECEIPT_FILE_SHA256,
    )
    hm_orig = manifest_base["headline_verified_metrics"]
    assert len(hm_orig) == 65

    # Positive control with all on-disk files verified
    val.validate_bundle_manifest(
        manifest_base,
        rep,
        readme_path=BUNDLE_DIR / "README.md",
        analyzer_path=MODULE_PATH,
        test_suite_path=TEST_SUITE_PATH,
    )

    # Mutating ANY single headline metric must fail closed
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
            val.validate_bundle_manifest(bad_m, rep)

    # Extra/missing headline metric rejected
    extra_m = copy.deepcopy(manifest_base)
    extra_m["headline_verified_metrics"]["bogus"] = 1
    with pytest.raises(val.ValidationError, match="SCHEMA_KEYS"):
        val.validate_bundle_manifest(extra_m, rep)

    # README, validator, and test_suite tamper checks
    bad_rd = copy.deepcopy(manifest_base)
    bad_rd["readme_document"]["sha256"] = "0" * 64
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_rd, rep, readme_path=BUNDLE_DIR / "README.md")

    bad_an = copy.deepcopy(manifest_base)
    bad_an["companion_analyzer"]["sha256"] = "0" * 64
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_an, rep, analyzer_path=MODULE_PATH)

    bad_ts = copy.deepcopy(manifest_base)
    bad_ts["companion_analyzer"]["test_suite_sha256"] = "0" * 64
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(bad_ts, rep, test_suite_path=TEST_SUITE_PATH)

    tampered_val = tmp_path / "e47_k3v2_512k_sm75_validator.py"
    tampered_val.write_bytes(MODULE_PATH.read_bytes() + b"\n# tamper\n")
    with pytest.raises(val.ValidationError, match="MANIFEST_MISMATCH"):
        val.validate_bundle_manifest(manifest_base, rep, analyzer_path=tampered_val)


def test_root_sha256sums_fail_closed_missing_symlink_nonascii_and_all_5_files(
    tmp_path: Path,
) -> None:
    fake_repo = _copy_fake_archived_repo(tmp_path)
    sums_src = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8")
    sums_dst = fake_repo / "SHA256SUMS.txt"

    # Positive control on copied repo root
    ok = val.validate_archived_bundle17(fake_repo)
    assert ok["verdict"] == "PASS"
    assert ok["manifest_verified"] is True
    assert ok["root_sha256sums_verified"] is True

    # 1. Every one of the 5 Bundle 17 files fails closed if omitted or tampered
    all_5 = (
        val.BUNDLED_RECEIPT_REL.as_posix(),
        val.BUNDLED_MANIFEST_REL.as_posix(),
        val.BUNDLED_README_REL.as_posix(),
        val.COMPANION_ANALYZER_REL.as_posix(),
        val.COMPANION_TEST_SUITE_REL.as_posix(),
    )
    for rel_path in all_5:
        omitted = [
            line for line in sums_src.splitlines() if not line.endswith(f"  {rel_path}")
        ]
        sums_dst.write_text("\n".join(omitted) + "\n", encoding="utf-8")
        with pytest.raises(val.ValidationError) as exc_omit:
            val.validate_archived_bundle17(fake_repo)
        assert exc_omit.value.code == "MANIFEST_MISMATCH"
        assert rel_path in exc_omit.value.detail

        tampered = [
            f"{'f' * 64}  {rel_path}" if line.endswith(f"  {rel_path}") else line
            for line in sums_src.splitlines()
        ]
        sums_dst.write_text("\n".join(tampered) + "\n", encoding="utf-8")
        with pytest.raises(val.ValidationError) as exc_tamp:
            val.validate_archived_bundle17(fake_repo)
        assert exc_tamp.value.code == "MANIFEST_MISMATCH"
        assert rel_path in exc_tamp.value.detail

    # 2. Non-ASCII digest anywhere in SHA256SUMS.txt -> ValidationError, NEVER TypeError
    first_line = sums_src.splitlines()[0]
    sums_dst.write_text(
        sums_src.replace(first_line, "\u00e9" + first_line[1:], 1),
        encoding="utf-8",
    )
    with pytest.raises(val.ValidationError) as exc_na:
        val.validate_archived_bundle17(fake_repo)
    assert exc_na.value.code == "MANIFEST_MISMATCH"

    # 3. Duplicate line in SHA256SUMS.txt -> BAD_MANIFEST
    sums_dst.write_text(sums_src + first_line + "\n", encoding="utf-8")
    with pytest.raises(val.ValidationError) as exc_dup:
        val.validate_archived_bundle17(fake_repo)
    assert exc_dup.value.code == "BAD_MANIFEST"

    # 4. Symlinked SHA256SUMS.txt -> SYMLINK_REFUSED
    real_sums = tmp_path / "real_sums.txt"
    real_sums.write_text(sums_src, encoding="utf-8")
    sums_dst.unlink()
    sums_dst.symlink_to(real_sums)
    with pytest.raises(val.ValidationError) as exc_sym:
        val.validate_archived_bundle17(fake_repo)
    assert exc_sym.value.code == "SYMLINK_REFUSED"

    # 5. Missing SHA256SUMS.txt -> MANIFEST_MISMATCH
    sums_dst.unlink()
    with pytest.raises(val.ValidationError) as exc_miss:
        val.validate_archived_bundle17(fake_repo)
    assert exc_miss.value.code == "MANIFEST_MISMATCH"

    # 6. Missing archived companion file (test suite) -> MANIFEST_MISMATCH
    sums_dst.write_text(sums_src, encoding="utf-8")
    (fake_repo / val.COMPANION_TEST_SUITE_REL).unlink()
    with pytest.raises(val.ValidationError) as exc_comp:
        val.validate_archived_bundle17(fake_repo)
    assert exc_comp.value.code == "MANIFEST_MISMATCH"


# ---------------------------------------------------------------- standalone & CLI
def test_standalone_bundle_dir_and_receipt_modes_work_without_repo_root(
    tmp_path: Path,
) -> None:
    bdir = _copy_bundle(tmp_path, "isolated_bundle17")
    rep_dir = val.validate_bundle_dir(bdir)
    assert rep_dir["verdict"] == "PASS"
    assert rep_dir["manifest_verified"] is True
    assert rep_dir["root_sha256sums_verified"] is False

    # CLI standalone from tmp_path (no repo root / SHA256SUMS.txt)
    r_bdir = _run_cli_proc(
        ["--bundle-dir", str(bdir), "--format", "json"], cwd=tmp_path
    )
    assert r_bdir.returncode == val.EXIT_PASS, r_bdir.stderr
    assert json.loads(r_bdir.stdout)["manifest_verified"] is True

    rec_copy = tmp_path / "standalone_receipt.json"
    shutil.copy2(val.default_receipt_path(REPO_ROOT), rec_copy)
    r_rec = _run_cli_proc(
        ["--receipt", str(rec_copy), "--format", "json"], cwd=tmp_path
    )
    assert r_rec.returncode == val.EXIT_PASS, r_rec.stderr
    parsed = json.loads(r_rec.stdout)
    assert parsed["verdict"] == "PASS"
    assert parsed["manifest_verified"] is False
    assert parsed["root_sha256sums_verified"] is False


@pytest.mark.parametrize("optimize", [False, True])
def test_cli_archived_summary_markdown_json(optimize: bool) -> None:
    for fmt in ("summary", "markdown", "json"):
        res = _run_cli_proc(["--archived", "--format", fmt], optimize=optimize)
        assert res.returncode == val.EXIT_PASS, res.stderr
        res.stdout.encode("ascii")
        if fmt == "json":
            payload = json.loads(res.stdout)
            assert payload["verdict"] == "PASS"
            assert payload["holds"] == []
            assert payload["manifest_verified"] is True
            assert payload["root_sha256sums_verified"] is True
            assert payload["fleet_watt_credit_w"] == 0.0
        elif fmt == "summary":
            assert "PASS" in res.stdout
            assert "50/50 zero-spill" in res.stdout
            assert "16/16 ABBA median wins" in res.stdout
            assert "mean/wall/event 13/13/13 of 16" in res.stdout
            assert "manifest_verified=True" in res.stdout
            assert "root_sha256sums_verified=True" in res.stdout
        else:
            assert "# SILICON E47 K3V2 512K SM75 Validation (PASS)" in res.stdout


def test_cli_usage_errors_hold_exit_1_and_tamper_exit_2(
    tmp_path: Path, e47_base: dict[str, Any]
) -> None:
    for bad_args in (
        [],
        ["--archived", "--expected-receipt-sha256", "0" * 64],
        ["--archived", "--bundle-dir", str(BUNDLE_DIR)],
        [
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--manifest",
            str(val.default_manifest_path(REPO_ROOT)),
        ],
    ):
        res = _run_cli_proc(bad_args)
        assert res.returncode == val.EXIT_ERROR

    bdir = _copy_bundle(tmp_path, "hold_b17")
    (bdir / "BUNDLE_MANIFEST.json").unlink()
    rec_path = bdir / "receipts" / val.BUNDLED_RECEIPT_NAME
    held = copy.deepcopy(e47_base)
    held["hardware"]["power_limit_w"] = 65.0
    _write_json(rec_path, _reseal(held))
    r_hold = _run_cli_proc(["--bundle-dir", str(bdir), "--json"])
    assert r_hold.returncode == val.EXIT_HOLD
    payload = json.loads(r_hold.stdout)
    assert payload["verdict"] == "HOLD"
    assert "E47_HW_POWER_LIMIT_NOT_70W" in payload["holds"]

    # Tampered seal -> exit 2
    held["total_wall_s"] = 999.0
    _write_json(rec_path, held)
    r_err = _run_cli_proc(["--bundle-dir", str(bdir), "--json"])
    assert r_err.returncode == val.EXIT_ERROR
    assert json.loads(r_err.stdout)["error_code"] == "RECEIPT_SEAL_MISMATCH"


def test_cli_ascii_atomic_out_clobber_and_retraction(tmp_path: Path) -> None:
    # ASCII stdout
    r_asc = _run_cli_proc(
        ["--archived", "--format", "summary"],
        extra_env={"PYTHONIOENCODING": "ascii"},
    )
    assert r_asc.returncode == val.EXIT_PASS, r_asc.stderr

    out_file = tmp_path / "report.json"
    r_out = _run_cli_proc(["--archived", "--format", "summary", "--out", str(out_file)])
    assert r_out.returncode == val.EXIT_PASS, r_out.stderr
    assert json.loads(out_file.read_text(encoding="utf-8"))["verdict"] == "PASS"

    # Refuse symlink output
    sym = tmp_path / "sym_out.json"
    sym.symlink_to(out_file)
    assert _run_cli_proc(["--archived", "--out", str(sym)]).returncode == val.EXIT_ERROR

    # Refuse clobbering input file
    bdir = _copy_bundle(tmp_path, "clobber_b17")
    rec_p = bdir / "receipts" / val.BUNDLED_RECEIPT_NAME
    assert (
        _run_cli_proc(["--bundle-dir", str(bdir), "--out", str(rec_p)]).returncode
        == val.EXIT_ERROR
    )

    # /dev/full retracts --out
    dev_full = Path("/dev/full")
    if dev_full.exists():
        retract_df = tmp_path / "dev_full.json"
        env = {**os.environ, "PYTHONPATH": str(SRC_DIR), "PYTHONDONTWRITEBYTECODE": "1"}
        with dev_full.open("wb") as sink:
            p_df = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "silicon_research.e47_k3v2_512k_sm75_validator",
                    "--archived",
                    "--json",
                    "--out",
                    str(retract_df),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=sink,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
        assert p_df.returncode == val.EXIT_ERROR
        assert not retract_df.exists()
        assert "ERROR STDOUT" in p_df.stderr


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

        env = {**os.environ, "PYTHONPATH": str(SRC_DIR), "PYTHONDONTWRITEBYTECODE": "1"}
        stderr_buf: list[bytes] = []
        proc = subprocess.Popen(
            [
                sys.executable,
                *opt_flags,
                "-m",
                "silicon_research.e47_k3v2_512k_sm75_validator",
                "--archived",
                "--json",
                "--out",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            env=env,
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
        assert rc == val.EXIT_ERROR, b"".join(stderr_buf).decode("utf-8", "replace")
        assert not out_path.exists()
        assert b"ERROR STDOUT" in b"".join(stderr_buf)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


# ---------------------------------------------------------------- Hardening regression tests
def test_cli_clobber_protection_readme_and_validator(tmp_path: Path) -> None:
    bdir = _copy_bundle(tmp_path, "clobber_readme_b17")
    readme_p = bdir / "README.md"
    orig_readme = readme_p.read_bytes()

    # 1. --bundle-dir --out <dir>/README.md must refuse OUTPUT_CLOBBERS_INPUT
    r_rd = _run_cli_proc(
        ["--bundle-dir", str(bdir), "--json", "--out", str(readme_p)],
        cwd=tmp_path,
    )
    assert r_rd.returncode == val.EXIT_ERROR
    assert json.loads(r_rd.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert readme_p.read_bytes() == orig_readme

    # 2. --bundle-dir --out <validator> must refuse OUTPUT_CLOBBERS_INPUT
    orig_val_sha = hashlib.sha256(MODULE_PATH.read_bytes()).hexdigest()
    r_val = _run_cli_proc(
        ["--bundle-dir", str(bdir), "--json", "--out", str(MODULE_PATH)],
        cwd=tmp_path,
    )
    assert r_val.returncode == val.EXIT_ERROR
    assert json.loads(r_val.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert hashlib.sha256(MODULE_PATH.read_bytes()).hexdigest() == orig_val_sha

    # 3. --receipt --manifest --out <validator> must refuse OUTPUT_CLOBBERS_INPUT
    r_rec_man = _run_cli_proc(
        [
            "--receipt",
            str(bdir / "receipts" / val.BUNDLED_RECEIPT_NAME),
            "--manifest",
            str(bdir / "BUNDLE_MANIFEST.json"),
            "--json",
            "--out",
            str(MODULE_PATH),
        ],
        cwd=tmp_path,
    )
    assert r_rec_man.returncode == val.EXIT_ERROR
    assert json.loads(r_rec_man.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert hashlib.sha256(MODULE_PATH.read_bytes()).hexdigest() == orig_val_sha

    # 4. --archived --out <README.md> and --out <validator> must refuse OUTPUT_CLOBBERS_INPUT
    for target in (BUNDLE_DIR / "README.md", MODULE_PATH):
        r_arch = _run_cli_proc(["--archived", "--json", "--out", str(target)])
        assert r_arch.returncode == val.EXIT_ERROR
        assert json.loads(r_arch.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"


def test_bundle_dir_missing_readme_and_archived_dir_symlinks(
    tmp_path: Path,
) -> None:
    # 1. Standalone --bundle-dir with BUNDLE_MANIFEST.json but missing README.md fails closed
    bdir = _copy_bundle(tmp_path, "missing_readme_b17")
    (bdir / "README.md").unlink()
    with pytest.raises(val.ValidationError) as exc_api:
        val.validate_bundle_dir(bdir)
    assert exc_api.value.code == "MANIFEST_MISMATCH"

    r_cli = _run_cli_proc(["--bundle-dir", str(bdir), "--json"], cwd=tmp_path)
    assert r_cli.returncode == val.EXIT_ERROR
    assert json.loads(r_cli.stdout)["error_code"] == "MANIFEST_MISMATCH"

    # 2. Symlinked bundle directory in --archived / validate_archived_bundle17 -> SYMLINK_REFUSED
    fake_repo_b = _copy_fake_archived_repo(tmp_path, "sym_bundle_repo")
    moved_bdir = tmp_path / "moved_bundle17"
    shutil.move(str(fake_repo_b / val.BUNDLED_DIR_REL), str(moved_bdir))
    (fake_repo_b / val.BUNDLED_DIR_REL).symlink_to(moved_bdir, target_is_directory=True)
    with pytest.raises(val.ValidationError) as exc_b:
        val.validate_archived_bundle17(fake_repo_b)
    assert exc_b.value.code == "SYMLINK_REFUSED"

    env_b = {
        **os.environ,
        "PYTHONPATH": str(fake_repo_b / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    p_b = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "silicon_research.e47_k3v2_512k_sm75_validator",
            "--archived",
            "--json",
        ],
        cwd=str(fake_repo_b),
        env=env_b,
        text=True,
        capture_output=True,
        check=False,
    )
    assert p_b.returncode == val.EXIT_ERROR
    assert json.loads(p_b.stdout)["error_code"] == "SYMLINK_REFUSED"

    # 3. Symlinked receipts/ directory in --archived / validate_archived_bundle17 -> SYMLINK_REFUSED
    fake_repo_r = _copy_fake_archived_repo(tmp_path, "sym_receipts_repo")
    moved_rdir = tmp_path / "moved_receipts"
    rdir_target = fake_repo_r / val.BUNDLED_DIR_REL / "receipts"
    shutil.move(str(rdir_target), str(moved_rdir))
    rdir_target.symlink_to(moved_rdir, target_is_directory=True)
    with pytest.raises(val.ValidationError) as exc_r:
        val.validate_archived_bundle17(fake_repo_r)
    assert exc_r.value.code == "SYMLINK_REFUSED"

    env_r = {
        **os.environ,
        "PYTHONPATH": str(fake_repo_r / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    p_r = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "silicon_research.e47_k3v2_512k_sm75_validator",
            "--archived",
            "--json",
        ],
        cwd=str(fake_repo_r),
        env=env_r,
        text=True,
        capture_output=True,
        check=False,
    )
    assert p_r.returncode == val.EXIT_ERROR
    assert json.loads(p_r.stdout)["error_code"] == "SYMLINK_REFUSED"


@pytest.mark.parametrize(
    "bad_suffix",
    [
        f"{'0' * 64}  caf\u00e9.txt\n",
        f"{'0' * 64}  foo.txt\u2028{'1' * 64}  bar.txt\n",
        f"{'0' * 64}  foo.txt\u00a0\n",
        f"{'0' * 64}  foo\x0bbar.txt\n",
    ],
)
def test_root_sha256sums_strict_pure_ascii_rejections(
    tmp_path: Path, bad_suffix: str
) -> None:
    fake_repo = _copy_fake_archived_repo(tmp_path)
    sums_src = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8")
    (fake_repo / "SHA256SUMS.txt").write_bytes((sums_src + bad_suffix).encode("utf-8"))
    with pytest.raises(val.ValidationError) as exc:
        val.validate_archived_bundle17(fake_repo)
    assert exc.value.code in ("MANIFEST_MISMATCH", "BAD_MANIFEST")


def test_suite2b_residency_and_leak_bypasses_closed(
    e47_base: dict[str, Any],
) -> None:
    # 1. Stage 1 weights delta tampered to 0 -> ARITHMETIC_MISMATCH
    d_wt = copy.deepcopy(e47_base)
    s2b = d_wt["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"]
    s2b["stage_1_weights_32l_allocated"]["torch_allocated_mib"] = s2b[
        "stage_0_baseline"
    ]["torch_allocated_mib"]
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_wt))

    # 2. peak_decode_M1 or peak_decode_M16 set to pre_arm -> BAD_RANGE
    for pk_stage in ("peak_decode_M1", "peak_decode_M16"):
        d_pk = copy.deepcopy(e47_base)
        ms = d_pk["suite2_speed_and_live_512k_residency"][
            "live_32layer_512k_residency"
        ]["arms"]["e47_k3v2_pack"]["memory_stages"]
        ms[pk_stage] = copy.deepcopy(ms["pre_arm"])
        with pytest.raises(val.ValidationError, match="BAD_RANGE"):
            val.validate_e47_receipt(_reseal(d_pk))

    # 3. peak_decode_M1 nvml.used_mib=100 MiB or peak_decode_M16 cuda_mem_get_info=100 MiB -> BAD_RANGE
    d_nvml = copy.deepcopy(e47_base)
    p1 = d_nvml["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "arms"
    ]["e47_k3v2_pack"]["memory_stages"]["peak_decode_M1"]
    p1["nvml"]["used_mib"] = 100.0
    p1["nvml"]["free_mib"] = p1["nvml"]["total_mib"] - 100.0
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.validate_e47_receipt(_reseal(d_nvml))

    d_cuda = copy.deepcopy(e47_base)
    p16 = d_cuda["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "arms"
    ]["e47_k3v2_pack"]["memory_stages"]["peak_decode_M16"]
    p16["cuda_mem_get_info"]["used_mib"] = 100.0
    p16["cuda_mem_get_info"]["free_mib"] = p16["cuda_mem_get_info"]["total_mib"] - 100.0
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.validate_e47_receipt(_reseal(d_cuda))

    # 4. stage_6_post_free_all cuda_mem_get_info leak (14,000 MiB) -> HOLD E47_SUITE2B_VRAM_LEAK
    d_c_leak = copy.deepcopy(e47_base)
    st6_c = d_c_leak["suite2_speed_and_live_512k_residency"][
        "live_32layer_512k_residency"
    ]["stage_6_post_free_all"]["cuda_mem_get_info"]
    st6_c["used_mib"] = 14000.0
    st6_c["free_mib"] = st6_c["total_mib"] - 14000.0
    rep_c_leak = val.validate_e47_receipt(_reseal(d_c_leak))
    assert rep_c_leak["verdict"] == "HOLD"
    assert "E47_SUITE2B_VRAM_LEAK" in rep_c_leak["holds"]

    # 5. stage_6_post_free_all torch_allocated_mib leak (100 MiB consistent with cuda/nvml) -> HOLD
    d_t_leak = copy.deepcopy(e47_base)
    st6_t = d_t_leak["suite2_speed_and_live_512k_residency"][
        "live_32layer_512k_residency"
    ]["stage_6_post_free_all"]
    st6_t["torch_allocated_mib"] = 100.0
    st6_t["torch_reserved_mib"] = 128.0
    rep_t_leak = val.validate_e47_receipt(_reseal(d_t_leak))
    assert rep_t_leak["verdict"] == "HOLD"
    assert "E47_SUITE2B_VRAM_LEAK" in rep_t_leak["holds"]

    # 6. stage_6_post_free_all torch_allocated_mib=14,000 MiB with low nvml -> fails closed BAD_RANGE
    d_t_huge = copy.deepcopy(e47_base)
    st6_h = d_t_huge["suite2_speed_and_live_512k_residency"][
        "live_32layer_512k_residency"
    ]["stage_6_post_free_all"]
    st6_h["torch_allocated_mib"] = 14000.0
    st6_h["torch_reserved_mib"] = 14000.0
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.validate_e47_receipt(_reseal(d_t_huge))


def test_suite2a_tie_spoof_and_strict_ci_bounds(e47_base: dict[str, Any]) -> None:
    # 1. Strict lo <= hi (reject lo > hi even by 5e-13)
    with pytest.raises(val.ValidationError, match="BAD_CI"):
        val._check_ci_pair([1.05 + 5e-13, 1.05], "test_ci")

    # 2. Negative / non-positive / >100 speedup CI bounds rejected
    for bad_ci in ([-999.0, 999.0], [0.0, 2.0], [1.0, 100.5]):
        d_bad = copy.deepcopy(e47_base)
        d_bad["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"][
            "attn"
        ]["32k"]["M1"]["comparisons"]["k3v2_vs_k2v3_speedup"]["ci95"] = bad_ci
        with pytest.raises(val.ValidationError, match="BAD_CI"):
            val.validate_e47_receipt(_reseal(d_bad))

    # 3. Exact 1.0/1.0 median tie with ratio_median=1.000009 cannot spoof a win
    d_tie = copy.deepcopy(e47_base)
    cell = d_tie["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"][
        "attn"
    ]["32k"]["M1"]
    k32_arm = cell["arms"]["e47_k3v2_pack"]
    k23_arm = cell["arms"]["e41_k2v3_pack"]
    k23_arm["median_ms"] = k32_arm["median_ms"]
    k23_arm["min_ms"] = min(k23_arm["min_ms"], k23_arm["median_ms"])
    k23_arm["p25_ms"] = min(k23_arm["p25_ms"], k23_arm["median_ms"])
    k23_arm["p75_ms"] = max(k23_arm["p75_ms"], k23_arm["median_ms"])
    k23_arm["p95_ms"] = max(k23_arm["p95_ms"], k23_arm["p75_ms"])
    k23_arm["max_ms"] = max(k23_arm["max_ms"], k23_arm["p95_ms"])
    k23_arm["iqr_ms"] = k23_arm["p75_ms"] - k23_arm["p25_ms"]
    k23_arm["tok_s_1L_x32_projected_median"] = 1.0 / (
        32.0 * k23_arm["median_ms"] / 1000.0
    )
    lbytes = val.logical_bytes_1l("attn", 32768, "e41_k2v3_pack")
    k23_arm["effective_bw_gb_s"] = float(lbytes) / 1e9 / (k23_arm["median_ms"] / 1000.0)
    k23_arm["pct_t4_peak_bw"] = 100.0 * k23_arm["effective_bw_gb_s"] / 320.0
    cell["comparisons"]["k3v2_vs_k2v3_speedup"] = {
        "ratio_median": 1.000009,
        "ci95": [1.000001, 1.000010],
    }
    rep_tie = val.validate_e47_receipt(_reseal(d_tie))
    assert rep_tie["verdict"] == "HOLD"
    assert "E47_SUITE2A_K3V2_VS_K2V3_NOT_16_OF_16" in rep_tie["holds"]
    assert rep_tie["metrics"]["suite2a_k3v2_vs_k2v3_wins"] == 15


def test_suite1_and_suite3_tensor_cmp_gates_and_pigeonhole_bounds(
    e47_base: dict[str, Any],
) -> None:
    # 1. mse > max_abs_err**2 + 1e-12 rejected in _validate_tensor_cmp
    d_mse = copy.deepcopy(e47_base)
    d_mse["suite1_exactness_and_negative_controls"]["hardware_probes"][
        "sign_fwht_1warp_q_rot"
    ]["mse"] = 0.01
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_mse))

    # 2. hardware_probes max_abs_err=999 / rel_l2_err=999 rejected
    for field in ("max_abs_err", "rel_l2_err"):
        d_hp = copy.deepcopy(e47_base)
        d_hp["suite1_exactness_and_negative_controls"]["hardware_probes"][
            "k3_uip_cuda_vs_pytorch_ref"
        ][field] = 999.0
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_e47_receipt(_reseal(d_hp))

    # 3. exactness_grid rel_l2_err=999 on deq_fp32_ref & cosine=-1/max_abs=999 on unquant_fp32 rejected
    d_deq = copy.deepcopy(e47_base)
    d_deq["suite1_exactness_and_negative_controls"]["exactness_grid"]["L1024_M1"][
        "e47_k3v2_vs_deq_fp32_ref"
    ]["rel_l2_err"] = 999.0
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_deq))

    d_unq = copy.deepcopy(e47_base)
    d_unq["suite1_exactness_and_negative_controls"]["exactness_grid"]["L1024_M1"][
        "e47_k3v2_vs_unquant_fp32"
    ] = {
        "finite": True,
        "cosine": -1.0,
        "max_abs_err": 999.0,
        "mse": 1.0,
        "rel_l2_err": 999.0,
    }
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_unq))

    # 4. 0/6 finite cells in Suite 1 exactness_grid -> None (not sentinel 1.0/0.0) and "n/a" in renders
    d_zero_fin = copy.deepcopy(e47_base)
    s1_zf = d_zero_fin["suite1_exactness_and_negative_controls"]
    for cobj in s1_zf["exactness_grid"].values():
        cobj["e47_k3v2_vs_deq_fp32_ref"] = {
            "finite": False,
            "cosine": None,
            "max_abs_err": None,
            "mse": None,
            "rel_l2_err": None,
        }
        cobj["pass"] = False
    s1_zf["pass"] = False
    rep_zf = val.validate_e47_receipt(_reseal(d_zero_fin))
    assert rep_zf["verdict"] == "HOLD"
    assert "E47_SUITE1_EXACTNESS_GRID_FAILED" in rep_zf["holds"]
    assert rep_zf["metrics"]["suite1_k3v2_deq_min_cosine"] is None
    assert rep_zf["metrics"]["suite1_k3v2_deq_max_abs_err"] is None
    summ = val.render_summary(rep_zf)
    md = val.render_markdown(rep_zf)
    assert "min cos=n/a, max abs=n/a" in summ
    assert "min cos `n/a`" in md

    # 5. Spoofed finite=False negative control -> BAD_CONTROL
    d_neg = copy.deepcopy(e47_base)
    d_neg["suite1_exactness_and_negative_controls"]["negative_controls"][0][
        "metrics_vs_ref"
    ] = {
        "finite": False,
        "cosine": None,
        "max_abs_err": None,
        "mse": None,
        "rel_l2_err": None,
    }
    with pytest.raises(val.ValidationError, match="BAD_CONTROL"):
        val.validate_e47_receipt(_reseal(d_neg))

    # 6. Suite 3 capture_verification_window0 mse>max_abs^2 & max_abs=999/rel_l2=999
    d_cap_mse = copy.deepcopy(e47_base)
    d_cap_mse["suite3_real_llm_compiled_kernel_quality"][
        "capture_verification_window0"
    ]["per_layer"][0]["mse"] = 0.01
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_cap_mse))

    for field in ("max_abs_err", "rel_l2_err"):
        d_cap = copy.deepcopy(e47_base)
        d_cap["suite3_real_llm_compiled_kernel_quality"][
            "capture_verification_window0"
        ]["per_layer"][0][field] = 999.0
        rep_cap = val.validate_e47_receipt(_reseal(d_cap))
        assert rep_cap["verdict"] == "HOLD"
        assert "E47_SUITE3_CAPTURE_PARITY_FAILED" in rep_cap["holds"]

    # 7. Suite 3 kernel_vs_pysim & kernel_vs_deq_fp32 max_abs_err=999 / rel_l2=999
    for field in (
        "kernel_vs_deq_fp32_max_abs_err",
        "kernel_vs_pysim_max_abs_err",
        "kernel_vs_pysim_rel_l2",
    ):
        d_s3p = copy.deepcopy(e47_base)
        rg = d_s3p["suite3_real_llm_compiled_kernel_quality"]["regimes"][
            "s0r0_pure_kernel"
        ]
        for lk in ("L0", "L7", "L14", "L21", "L27"):
            rg["per_layer"][lk]["e47_k3v2_pack"][field] = 999.0
        rg["aggregate"]["e47_k3v2_pack"][field] = 999.0
        if field == "kernel_vs_pysim_max_abs_err":
            rg["aggregate"]["e47_k3v2_pack"]["max_kernel_vs_pysim_abs_err"] = 999.0
        rep_s3p = val.validate_e47_receipt(_reseal(d_s3p))
        assert rep_s3p["verdict"] == "HOLD"
        assert "E47_SUITE3_S0R0_PYSIM_PARITY_FAILED" in rep_s3p["holds"]

    # 8. Suite 3 pigeonhole bounds enforced on ALL FOUR win counts
    for hkey, bad_val in (
        ("k3v2_wins_softmax_kl", 4),
        ("k3v2_wins_logit_rmse", 4),
        ("k3v2_wins_attn_out_cosine", 40),
        ("k3v2_wins_attn_out_cosine", 2),
        ("k3v2_wins_attn_out_mse", 40),
        ("k3v2_wins_attn_out_mse", 2),
    ):
        d_ph = copy.deepcopy(e47_base)
        d_ph["suite3_real_llm_compiled_kernel_quality"]["regimes"]["s0r0_pure_kernel"][
            "k3v2_vs_k2v3_head_to_head"
        ][hkey] = bad_val
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_e47_receipt(_reseal(d_ph))


def test_calendar_utc_rademacher_underscores_manifest_crosschecks_and_dynamic_s3_caveat(
    e47_base: dict[str, Any], manifest_base: dict[str, Any]
) -> None:
    # 1. Impossible calendar UTC timestamps rejected
    for bad_ts in (
        "2026-99-99T99:99:99Z",
        "9999-99-99T99:99:99Z",
        "2026-02-29T00:00:00Z",
    ):
        d_ts = copy.deepcopy(e47_base)
        d_ts["started_utc"] = bad_ts
        d_ts["finished_utc"] = bad_ts
        with pytest.raises(val.ValidationError, match="BAD_TIMESTAMP"):
            val.validate_e47_receipt(_reseal(d_ts))

    # 2. Underscore in Rademacher mask rejected
    d_rad = copy.deepcopy(e47_base)
    d_rad["rademacher_mask_u32"] = [
        "0x0fdb_90a4",
        "0xc10ce303",
        "0x9f83877a",
        "0xade3df97",
    ]
    with pytest.raises(val.ValidationError, match="RADEMACHER_MASK_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_rad))

    # 3. Manifest cross-checks on redacted_fields & hardware_and_software
    rep = val.validate_e47_receipt(
        e47_base, receipt_file_sha256=val.EXPECTED_E47_RECEIPT_FILE_SHA256
    )
    for mutator, code in (
        (
            lambda m: m["raw_receipts"][0].__setitem__("redacted_fields", ["host"]),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["hardware_and_software"].__setitem__(
                "rademacher_mask_u32",
                ["0x0fdb_90a4", "0xc10ce303", "0x9f83877a", "0xade3df97"],
            ),
            "RADEMACHER_MASK_MISMATCH",
        ),
        (
            lambda m: m["hardware_and_software"]["quantizer_constants"].__setitem__(
                "total_bytes_per_kv", 68
            ),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["hardware_and_software"]["suite3_model"].__setitem__(
                "revision_sha", "0" * 40
            ),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["hardware_and_software"]["suite3_dataset"].__setitem__(
                "text_sha256", "0" * 64
            ),
            "MANIFEST_MISMATCH",
        ),
        (
            lambda m: m["hardware_and_software"].__setitem__("driver", "999.00.00"),
            "MANIFEST_MISMATCH",
        ),
    ):
        bad_m = copy.deepcopy(manifest_base)
        mutator(bad_m)
        with pytest.raises(val.ValidationError, match=code):
            val.validate_bundle_manifest(bad_m, rep)

    # 4. Dynamic Suite 3 caveat updates when K3V2 wins all per-layer means
    d_all_win = copy.deepcopy(e47_base)
    for rg_key in ("s0r0_pure_kernel", "s4r64_hybrid_kernel"):
        rg = d_all_win["suite3_real_llm_compiled_kernel_quality"]["regimes"][rg_key]
        for lk in ("L0", "L7", "L14", "L21", "L27"):
            rg["per_layer"][lk]["e47_k3v2_pack"]["attn_out_cosine"] = 0.999
            rg["per_layer"][lk]["e41_k2v3_pack"]["attn_out_cosine"] = 0.950
            rg["per_layer"][lk]["e47_k3v2_pack"]["attn_out_mse"] = 0.001
            rg["per_layer"][lk]["e41_k2v3_pack"]["attn_out_mse"] = 0.020
        rg["aggregate"]["e47_k3v2_pack"]["attn_out_cosine"] = 0.999
        rg["aggregate"]["e41_k2v3_pack"]["attn_out_cosine"] = 0.950
        rg["aggregate"]["e47_k3v2_pack"]["attn_out_mse"] = 0.001
        rg["aggregate"]["e41_k2v3_pack"]["attn_out_mse"] = 0.020
        h2h = rg["k3v2_vs_k2v3_head_to_head"]
        h2h["k3v2_wins_attn_out_cosine"] = 40
        h2h["k3v2_wins_attn_out_mse"] = 40
        h2h["mse_reduction_ratio_k2v3_over_k3v2"] = 20.0
        h2h["delta_cosine_k3v2_minus_k2v3"] = 0.049
    rep_aw = val.validate_e47_receipt(_reseal(d_all_win))
    assert rep_aw["verdict"] == "PASS"
    assert "K3V2 leads mean at all layers" in rep_aw["caveats"][5]
    assert "K2V3 leads mean" not in rep_aw["caveats"][5]


@pytest.mark.parametrize(
    "bad_entry",
    [
        f"{'0' * 64}  ../outside.txt\n",
        f"{'0' * 64}  /abs/path.txt\n",
        f"{'0' * 64}  ./README.md\n",
        f"{'0' * 64}  dir//dup.txt\n",
        f"{'0' * 64}  dir\\win.txt\n",
    ],
)
def test_root_sha256sums_rejects_traversal_absolute_alias_and_crlf(
    tmp_path: Path, bad_entry: str
) -> None:
    fake_repo = _copy_fake_archived_repo(tmp_path)
    sums_src = (REPO_ROOT / "SHA256SUMS.txt").read_text(encoding="ascii")
    (fake_repo / "SHA256SUMS.txt").write_bytes((sums_src + bad_entry).encode("ascii"))
    with pytest.raises(val.ValidationError) as exc:
        val.validate_archived_bundle17(fake_repo)
    assert exc.value.code == "MANIFEST_MISMATCH"

    # Also reject CRLF (\r\n) line endings in SHA256SUMS.txt
    (fake_repo / "SHA256SUMS.txt").write_bytes(
        sums_src.replace("\n", "\r\n").encode("ascii")
    )
    with pytest.raises(val.ValidationError) as exc_crlf:
        val.validate_archived_bundle17(fake_repo)
    assert exc_crlf.value.code == "MANIFEST_MISMATCH"


def test_suite3_cauchy_schwarz_logit_mae_gt_rmse_rejected(
    e47_base: dict[str, Any],
) -> None:
    d_cs = copy.deepcopy(e47_base)
    rg = d_cs["suite3_real_llm_compiled_kernel_quality"]["regimes"]["s0r0_pure_kernel"]
    l0 = rg["per_layer"]["L0"]["e47_k3v2_pack"]
    l0["logit_mae"] = l0["logit_rmse"] + 0.01
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_cs))


def test_cli_standalone_self_clobber_protection(
    tmp_path: Path, e47_base_report: dict[str, Any]
) -> None:
    # 1. Standalone `--receipt ... --out <validator.py>` must refuse self-overwrite
    scratch_val = tmp_path / MODULE_PATH.name
    shutil.copyfile(MODULE_PATH, scratch_val)
    before = scratch_val.read_bytes()
    receipt_path = val.default_receipt_path(REPO_ROOT)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            str(scratch_val),
            "--receipt",
            str(receipt_path),
            "--out",
            str(scratch_val),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == val.EXIT_ERROR
    assert json.loads(proc.stdout)["error_code"] == "OUTPUT_CLOBBERS_INPUT"
    assert scratch_val.read_bytes() == before

    # 2. Standalone `--bundle-dir` (without manifest) `--out <validator.py>` also refused
    bdir = _copy_bundle(tmp_path, "b17_no_manifest")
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

    # 3. Direct library `write_report` refuses overwriting the executing validator module
    with pytest.raises(val.ValidationError) as exc:
        val.write_report(MODULE_PATH, e47_base_report)
    assert exc.value.code == "OUTPUT_CLOBBERS_INPUT"


def test_torch_reserved_vram_and_post_free_consistency(
    e47_base: dict[str, Any],
) -> None:
    # 1. stage_6_post_free_all torch_reserved_mib=14204 vs 174.88 CUDA / 622.19 NVML -> BAD_RANGE
    d_res = copy.deepcopy(e47_base)
    d_res["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "stage_6_post_free_all"
    ]["torch_reserved_mib"] = 14204.0
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.validate_e47_receipt(_reseal(d_res))

    # 2. peak_decode_M16 torch_reserved_mib=15360 vs 14336.88 CUDA / 14784.19 NVML -> BAD_RANGE
    d_pk = copy.deepcopy(e47_base)
    d_pk["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"]["arms"][
        "e47_k3v2_pack"
    ]["memory_stages"]["peak_decode_M16"]["torch_reserved_mib"] = 15360.0
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.validate_e47_receipt(_reseal(d_pk))

    # 3. hardware_end.memory torch_reserved_mib exceeding cuda_mem_get_info.used_mib -> BAD_RANGE
    d_end = copy.deepcopy(e47_base)
    d_end["hardware_end"]["memory"]["torch_reserved_mib"] = 500.0
    with pytest.raises(val.ValidationError, match="BAD_RANGE"):
        val.validate_e47_receipt(_reseal(d_end))

    # 4. stage_6_post_free_all torch_reserved_mib=160.0 (consistent with 174.88 CUDA, +118 over baseline) -> HOLD
    d_delta = copy.deepcopy(e47_base)
    d_delta["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "stage_6_post_free_all"
    ]["torch_reserved_mib"] = 160.0
    rep_delta = val.validate_e47_receipt(_reseal(d_delta))
    assert rep_delta["verdict"] == "HOLD"
    assert "E47_SUITE2B_VRAM_LEAK" in rep_delta["holds"]

    # 5. post_free_kv torch_reserved_mib leak (+58 MiB over pre_arm, within CUDA used) -> HOLD
    d_arm_delta = copy.deepcopy(e47_base)
    d_arm_delta["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "arms"
    ]["e47_k3v2_pack"]["memory_stages"]["post_free_kv"]["torch_reserved_mib"] = 3520.0
    rep_arm_delta = val.validate_e47_receipt(_reseal(d_arm_delta))
    assert rep_arm_delta["verdict"] == "HOLD"
    assert "E47_SUITE2B_VRAM_LEAK" in rep_arm_delta["holds"]


def test_suite2a_timing_integrity_ci_geometry_and_symmetric_clocks(
    e47_base: dict[str, Any],
) -> None:
    # 1. CI excluding recomputed median ratio (even when recorded ratio_median is inside CI) -> BAD_CI
    d_cir = copy.deepcopy(e47_base)
    c_cir = d_cir["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
        "sweep"
    ]["attn"]["32k"]["M1"]
    c_cir["comparisons"]["k3v2_vs_k2v3_speedup"].update(
        ratio_median=1.022740, ci95=[1.022739, 1.023290]
    )
    with pytest.raises(val.ValidationError, match="BAD_CI"):
        val.validate_e47_receipt(_reseal(d_cir))

    # 2. Disjoint CI with near-tie recomputed ratio -> BAD_CI
    d_dis = copy.deepcopy(e47_base)
    c_dis = d_dis["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
        "sweep"
    ]["attn"]["32k"]["M1"]
    u_arm = c_dis["arms"]["e47_k3v2_pack"]
    t_arm = c_dis["arms"]["e41_k2v3_pack"]
    m_val = u_arm["median_ms"] * 1.000001
    t_arm["median_ms"] = m_val
    t_arm["min_ms"] = min(t_arm["min_ms"], m_val)
    t_arm["p25_ms"] = min(t_arm["p25_ms"], m_val)
    t_arm["iqr_ms"] = t_arm["p75_ms"] - t_arm["p25_ms"]
    t_arm["tok_s_1L_x32_projected_median"] = 1000.0 / (32.0 * m_val)
    t_arm["effective_bw_gb_s"] = (
        val.logical_bytes_1l("attn", 32768, "e41_k2v3_pack") / 1e6 / m_val
    )
    t_arm["pct_t4_peak_bw"] = t_arm["effective_bw_gb_s"] / 3.2
    c_dis["comparisons"]["k3v2_vs_k2v3_speedup"].update(
        ratio_median=1.000009, ci95=[1.000008, 1.000010]
    )
    with pytest.raises(val.ValidationError, match="BAD_CI"):
        val.validate_e47_receipt(_reseal(d_dis))

    # 3. Impossible bootstrap CI upper/lower bounds outside observed min/max resample ratios -> BAD_CI
    for bad_ci in ([1.02, 99.0], [0.05, 1.03]):
        d_imp = copy.deepcopy(e47_base)
        d_imp["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"][
            "attn"
        ]["32k"]["M1"]["comparisons"]["k3v2_vs_k2v3_speedup"]["ci95"] = bad_ci
        with pytest.raises(val.ValidationError, match="BAD_CI"):
            val.validate_e47_receipt(_reseal(d_imp))

    # 4. Impossible summary-stat geometry: mean == max or mean == min when min < max (Suite 2a & 2b)
    for field in ("max_ms", "min_ms"):
        d_mean = copy.deepcopy(e47_base)
        arm = d_mean["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
            "sweep"
        ]["attn"]["32k"]["M1"]["arms"]["e47_k3v2_pack"]
        arm["mean_ms"] = arm[field]
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_e47_receipt(_reseal(d_mean))

    d_s2b_mean = copy.deepcopy(e47_base)
    ro = d_s2b_mean["suite2_speed_and_live_512k_residency"][
        "live_32layer_512k_residency"
    ]["arms"]["e47_k3v2_pack"]["live_32L_decode_512k"]["M1"]
    ro["mean_ms"] = ro["max_ms"]
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_s2b_mean))

    # 5. Symmetric clock classification: K3V2 at 500 MHz is LOWER-clock, NOT matched or higher
    d_clk_lo = copy.deepcopy(e47_base)
    for grp in d_clk_lo["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
        "sweep"
    ].values():
        for seq_map in grp.values():
            for cell in seq_map.values():
                cell["arms"]["e47_k3v2_pack"]["sm_clock_mhz"] = 500.0
    rep_lo = val.validate_e47_receipt(_reseal(d_clk_lo))
    assert rep_lo["verdict"] == "PASS"
    assert rep_lo["metrics"]["suite2a_clock_matched_wins"] == 0
    assert rep_lo["metrics"]["suite2a_lower_clock_wins"] == 16
    assert rep_lo["metrics"]["suite2a_higher_clock_wins"] == 0
    assert "0 clock-matched" in rep_lo["caveats"][3]
    assert "16 lower-clock" in rep_lo["caveats"][3]
    assert "0 winning cells ran at higher K3V2 SM clocks" in rep_lo["caveats"][3]
    assert "coincide with higher" not in rep_lo["caveats"][3]

    # 6. Symmetric clock classification: all matched within +-10 MHz
    d_clk_eq = copy.deepcopy(e47_base)
    for grp in d_clk_eq["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
        "sweep"
    ].values():
        for seq_map in grp.values():
            for cell in seq_map.values():
                cell["arms"]["e47_k3v2_pack"]["sm_clock_mhz"] = cell["arms"][
                    "e41_k2v3_pack"
                ]["sm_clock_mhz"]
    rep_eq = val.validate_e47_receipt(_reseal(d_clk_eq))
    assert rep_eq["verdict"] == "PASS"
    assert rep_eq["metrics"]["suite2a_clock_matched_wins"] == 16
    assert rep_eq["metrics"]["suite2a_lower_clock_wins"] == 0
    assert rep_eq["metrics"]["suite2a_higher_clock_wins"] == 0
    assert "all 16 winning cells were clock-matched" in rep_eq["caveats"][3]
    assert "coincide with higher" not in rep_eq["caveats"][3]


def test_bundle17_docs_scientific_precision_and_max_abs_err_bound(
    e47_base: dict[str, Any], manifest_base: dict[str, Any]
) -> None:
    s1 = e47_base["suite1_exactness_and_negative_controls"]
    actual_grid_max = max(
        float(cell["e47_k3v2_vs_deq_fp32_ref"]["max_abs_err"])
        for cell in s1["exactness_grid"].values()
    )
    actual_q_rot_err = float(
        s1["hardware_probes"]["sign_fwht_1warp_q_rot"]["max_abs_err"]
    )
    assert actual_grid_max == pytest.approx(0.000616312, abs=1e-9)
    assert actual_q_rot_err == pytest.approx(0.0003824234, abs=1e-10)
    assert float(
        manifest_base["headline_verified_metrics"]["suite1_k3v2_deq_max_abs_err"]
    ) == pytest.approx(actual_grid_max, abs=1e-9)

    bundle_readme = (BUNDLE_DIR / "README.md").read_text(encoding="utf-8")
    assert "bit-exact" not in bundle_readme.lower()
    assert "0.0003824234" in bundle_readme
    assert "0.000616312" in bundle_readme

    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    b17_lines = [
        line
        for line in root_readme.splitlines()
        if "| **17**" in line or "**Bundle 17" in line
    ]
    assert len(b17_lines) >= 2
    for line in b17_lines:
        match = re.search(r"max_abs_err <= ([.0-9]+)", line)
        assert match is not None, line
        assert float(match.group(1)) >= actual_grid_max
        assert "0.000616312" in line

    inv_text = (REPO_ROOT / "STRETCH_F_RESEARCH_INVENTORY.md").read_text(
        encoding="utf-8"
    )
    inv_b17 = next(l for l in inv_text.splitlines() if "| **Bundle 17**" in l)
    inv_match = re.search(r"max_abs_err <= ([.0-9]+)", inv_b17)
    assert inv_match is not None
    assert float(inv_match.group(1)) >= actual_grid_max
    assert "0.000616312" in inv_b17


def test_exact_r7_order_statistic_lp_tightness_and_monte_carlo(
    e47_base: dict[str, Any],
) -> None:
    # 1. Suite 2b K2V3 M16 (n=10): tight R-7 LP rejects impossible means (e.g., 335 ms)
    for bad_mean in (332.0, 335.0, 344.0, 353.0, 369.0):
        d_m = copy.deepcopy(e47_base)
        d_m["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
            "arms"
        ]["e41_k2v3_pack"]["live_32L_decode_512k"]["M16"]["mean_ms"] = bad_mean
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_e47_receipt(_reseal(d_m))

    # 2. Infeasible small-n Type-7 quantile tuple (n=2 with n=10 quantiles) rejected
    d_n2 = copy.deepcopy(e47_base)
    ro_n2 = d_n2["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"][
        "arms"
    ]["e41_k2v3_pack"]["live_32L_decode_512k"]["M16"]
    ro_n2["n"] = 2
    ro_n2["mean_ms"] = float(format((ro_n2["min_ms"] + ro_n2["max_ms"]) / 2.0, ".7g"))
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_n2))

    # 3. n=1 with min_ms < max_ms rejected
    d_n1 = copy.deepcopy(e47_base)
    d_n1["suite2_speed_and_live_512k_residency"]["live_32layer_512k_residency"]["arms"][
        "e41_k2v3_pack"
    ]["live_32L_decode_512k"]["M16"]["n"] = 1
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val.validate_e47_receipt(_reseal(d_n1))

    # 4. Random Monte Carlo across n in 1..100 & extreme scales (%.7g rounded): 0 false failures
    rng = random.Random(20261226)

    def _r7(xs: list[float], q: float) -> float:
        h = q * float(len(xs) - 1)
        k = math.floor(h)
        f = h - float(k)
        return xs[k] if k + 1 >= len(xs) else (1.0 - f) * xs[k] + f * xs[k + 1]

    def _s7(v: float) -> float:
        return float(format(v, ".7g"))

    for trial in range(500):
        n_sz = rng.choice(
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 40, 100, rng.randint(1, 100)]
        )
        scale = rng.choice([1e-4, 1.0, 1e3, 1e6])
        mode = trial % 5
        if mode == 0:
            xs = sorted(scale * rng.uniform(0.5, 1.5) for _ in range(n_sz))
        elif mode == 1:
            xs = sorted(
                scale * (1.0 + math.exp(rng.gauss(-2.0, 1.5)) * 0.01)
                for _ in range(n_sz)
            )
        elif mode == 2:
            xs = sorted(
                [scale] * (n_sz // 2)
                + [
                    scale * (1.0 + rng.uniform(0.0, 0.5))
                    for _ in range(n_sz - n_sz // 2)
                ]
            )
        elif mode == 3:
            xs = [scale] * n_sz
        else:
            xs = sorted(
                scale * rng.choice([1.0, 1.0001, 1.5, 2.0]) for _ in range(n_sz)
            )
        val._check_timing_summary_geometry(
            f"mc_{trial}",
            n_sz,
            _s7(xs[0]),
            _s7(_r7(xs, 0.25)),
            _s7(_r7(xs, 0.50)),
            _s7(_r7(xs, 0.75)),
            _s7(_r7(xs, 0.95)),
            _s7(xs[-1]),
            _s7(sum(xs) / float(n_sz)),
            mono_tol=1e-6,
        )


@pytest.mark.parametrize(
    "k3_clk,k2_clk,exp_triple",
    [
        (1010.0, 1000.0, (16, 0, 0)),
        (1000.0, 1010.0, (16, 0, 0)),
        (1009.999, 1000.0, (16, 0, 0)),
        (1024.005, 1014.005, (16, 0, 0)),
        (1014.005, 1024.005, (16, 0, 0)),
        (1010.001, 1000.0, (0, 0, 16)),
        (1000.0, 1010.001, (0, 16, 0)),
    ],
)
def test_symmetric_clock_boundary_binary64_roundoff(
    e47_base: dict[str, Any],
    k3_clk: float,
    k2_clk: float,
    exp_triple: tuple[int, int, int],
) -> None:
    d_clk = copy.deepcopy(e47_base)
    for grp in d_clk["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
        "sweep"
    ].values():
        for seq_map in grp.values():
            for cell in seq_map.values():
                cell["arms"]["e47_k3v2_pack"]["sm_clock_mhz"] = k3_clk
                cell["arms"]["e41_k2v3_pack"]["sm_clock_mhz"] = k2_clk
    rep = val.validate_e47_receipt(_reseal(d_clk))
    assert rep["verdict"] == "PASS"
    m = rep["metrics"]
    assert (
        m["suite2a_clock_matched_wins"],
        m["suite2a_lower_clock_wins"],
        m["suite2a_higher_clock_wins"],
    ) == exp_triple


def test_markdown_tables_no_unescaped_pipes_in_bundle17_rows() -> None:
    for rel, row_marker, expected_cols in (
        ("README.md", "| **17**", 4),
        ("STRETCH_F_RESEARCH_INVENTORY.md", "| **Bundle 17**", 5),
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "|\u0394clk|" not in text, f"bare pipe in {rel}"
        row = next(line for line in text.splitlines() if row_marker in line)
        # Count unescaped pipes: a valid GFM row with C columns has exactly C + 1 pipes
        unescaped_pipes = len(re.findall(r"(?<!\\)\|", row))
        assert unescaped_pipes == expected_cols + 1, (rel, unescaped_pipes)
        for token in ("13/16", "575.81", "3.72"):
            assert token in row, (rel, token)


def test_r7_lp_no_double_expansion_and_primal_feasibility(
    e47_base: dict[str, Any],
) -> None:
    # 1. Suite 2a layer 512k M1 (n=125): no double-expansion of LP bounds by 2e-6*max_ms
    for bad_mean in (3.913140, 3.913147):
        d_imp = copy.deepcopy(e47_base)
        arm = d_imp["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
            "sweep"
        ]["layer"]["512k"]["M1"]["arms"]["e47_k3v2_pack"]
        arm["max_ms"] = 7.21696
        arm["mean_ms"] = bad_mean
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_e47_receipt(_reseal(d_imp))

    d_feas = copy.deepcopy(e47_base)
    arm_ok = d_feas["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
        "sweep"
    ]["layer"]["512k"]["M1"]["arms"]["e47_k3v2_pack"]
    arm_ok["max_ms"] = 7.21696
    arm_ok["mean_ms"] = 3.913180
    rep_ok = val.validate_e47_receipt(_reseal(d_feas))
    assert rep_ok["verdict"] == "PASS"
    assert rep_ok["holds"] == []
    assert rep_ok["metrics"]["suite2a_mean_wins"] == 13

    # 2. Tight Phase-1 primal feasibility & inverted-bound rejection (n=2, p95=399.7508)
    ok_bad, _, _ = val._exact_r7_mean_bounds(
        2,
        205.0,
        ((0.25, 256.25), (0.50, 307.5), (0.75, 358.75), (0.95, 399.7508)),
        410.0,
        1e-5,
    )
    assert not ok_bad

    ok_good, lo_good, hi_good = val._exact_r7_mean_bounds(
        2,
        205.0,
        ((0.25, 256.25), (0.50, 307.5), (0.75, 358.75), (0.95, 399.75)),
        410.0,
        1e-5,
    )
    assert ok_good
    assert lo_good <= 307.5 <= hi_good

    # Full receipt test for p95=399.7508 (rejected) vs p95=399.75 (accepted)
    for p95_val, expect_pass in ((399.75, True), (399.7508, False), (399.7509, False)):
        d_edge = copy.deepcopy(e47_base)
        ro = d_edge["suite2_speed_and_live_512k_residency"][
            "live_32layer_512k_residency"
        ]["arms"]["e41_k2v3_pack"]["live_32L_decode_512k"]["M16"]
        ro["n"] = 2
        ro["min_ms"] = 205.0
        ro["p25_ms"] = 256.25
        ro["median_ms"] = 307.5
        ro["p75_ms"] = 358.75
        ro["p95_ms"] = p95_val
        ro["max_ms"] = 410.0
        ro["mean_ms"] = 307.5
        ro["iqr_ms"] = 102.5
        ro["tok_s_32L_live_median"] = 16.0 / (307.5 / 1000.0)
        if expect_pass:
            rep_e = val.validate_e47_receipt(_reseal(d_edge))
            assert rep_e["verdict"] == "PASS"
        else:
            with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
                val.validate_e47_receipt(_reseal(d_edge))

    # 3. Direct n=1 quantile consistency inside _exact_r7_mean_bounds
    ok_n1_bad, _, _ = val._exact_r7_mean_bounds(
        1, 10.0, ((0.25, 10.0), (0.50, 11.0), (0.75, 10.0), (0.95, 10.0)), 10.0, 1e-5
    )
    assert not ok_n1_bad
    ok_n1_good, lo1, hi1 = val._exact_r7_mean_bounds(
        1, 10.0, ((0.25, 10.0), (0.50, 10.0), (0.75, 10.0), (0.95, 10.0)), 10.0, 1e-5
    )
    assert ok_n1_good and lo1 <= 10.0 <= hi1


def test_r7_fmt7_eps_decoupling_n1_intersection_and_unbounded_lp(
    e47_base: dict[str, Any],
) -> None:
    # 1. Decoupled %.7g rounding slack rejects sub-microsecond impossible mean reversal at 0.17 ms
    for bad_mean in (0.1739825, 0.1739827):
        d_rev = copy.deepcopy(e47_base)
        b_arm = d_rev["suite2_speed_and_live_512k_residency"]["single_layer_sweep"][
            "sweep"
        ]["attn"]["32k"]["M1"]["arms"]["e41_k2v3_pack"]
        b_arm["min_ms"] = 0.163317
        b_arm["mean_ms"] = bad_mean
        with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
            val.validate_e47_receipt(_reseal(d_rev))

    d_ok = copy.deepcopy(e47_base)
    b_ok = d_ok["suite2_speed_and_live_512k_residency"]["single_layer_sweep"]["sweep"][
        "attn"
    ]["32k"]["M1"]["arms"]["e41_k2v3_pack"]
    b_ok["min_ms"] = 0.163317
    b_ok["mean_ms"] = 0.173984
    rep_ok = val.validate_e47_receipt(_reseal(d_ok))
    assert rep_ok["verdict"] == "PASS"
    assert rep_ok["holds"] == []
    assert rep_ok["metrics"]["suite2a_mean_wins"] == 13

    # 2. n==1 interval intersection rejects disjoint min/max regardless of quantile placement
    for q_val in (10.0, 15.0, 20.0):
        ok_disj, _, _ = val._exact_r7_mean_bounds(
            1,
            10.0,
            ((0.25, q_val), (0.50, q_val), (0.75, q_val), (0.95, q_val)),
            20.0,
            1e-5,
        )
        assert not ok_disj

    # End-to-end n==1 check runs _exact_r7_mean_bounds (no early return bypass)
    with pytest.raises(val.ValidationError, match="ARITHMETIC_MISMATCH"):
        val._check_timing_summary_geometry(
            "n1_drift", 1, 9.0, 9.0, 9.000027, 9.000018, 9.000009, 9.0, 9.0, 1e-5
        )
    for delta, expect_pass in ((0, True), (9, False), (11, False)):
        d_one = copy.deepcopy(e47_base)
        ro = d_one["suite2_speed_and_live_512k_residency"][
            "live_32layer_512k_residency"
        ]["arms"]["e41_k2v3_pack"]["live_32L_decode_512k"]["M1"]
        q_vals = [float(format(9.0 + i * delta / 1e6, ".7g")) for i in (0, 3, 2, 1)]
        ro["n"] = 1
        ro["min_ms"] = 9.0
        ro["p25_ms"] = q_vals[0]
        ro["median_ms"] = q_vals[1]
        ro["p75_ms"] = q_vals[2]
        ro["p95_ms"] = q_vals[3]
        ro["max_ms"] = 9.0
        ro["mean_ms"] = 9.0
        ro["iqr_ms"] = 2.0 * delta / 1e6
        ro["tok_s_32L_live_median"] = float(format(1000.0 / q_vals[1], ".7g"))
        if expect_pass:
            assert val.validate_e47_receipt(_reseal(d_one))["verdict"] == "PASS"
        else:
            with pytest.raises(val.ValidationError):
                val.validate_e47_receipt(_reseal(d_one))

    # 3. Generic unbounded LP returns (False, -inf)
    ok_unb, opt_unb = val._solve_lp_min([-1.0], [[-1.0]], [0.0])
    assert ok_unb is False
    assert math.isinf(opt_unb) and opt_unb < 0.0
