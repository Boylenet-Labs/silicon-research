"""Pure-stdlib OPSEC hygiene, cryptographic integrity, and scientific invariant tests.

Runs under pytest (`PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q`)
or directly via `python3 tests/test_opsec_and_integrity.py`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import statistics

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

APACHE_2_0_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
APACHE_2_0_BYTES = 11358

BUNDLES = [
    "01_turing_flash_attention_sm75",
    "02_arrow_lake_triad_openvino_bugs",
    "03_usbc_blest_v2_mptcp_livelock",
    "04_disconfirmed_triad_soak30",
    "05_colab_t4_sm75_roofline_kv_specdec",
    "06_colab_t4_triton_int4_splitk_energy",
    "07_colab_t4_all_cuda_32k_dual_regime",
    "08_colab_t4_e36_int8_unified_ptx_32k",
    "09_colab_t4_fused_swiglu_qkv_e37_32k",
    "10_colab_t4_fused_rmsnorm_64k_e38",
    "11_colab_t4_signfwht_int4_kv_128k_e39",
    "12_colab_t4_k4v6_kv_256k_e40",
    "13_colab_t4_sub3bit_kv_512k_e41",
    "14_colab_t4_1bit_1m_kv_e42",
]

# Git-ignored tool caches: never committed, so never part of the public tree.
IGNORED_DIR_NAMES = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)

STRIPPED_FACILITY_WATTAGE_KEYS = [
    "circuit_a_metered_watts",
    "circuit_a_watts",
    "circuit_b_watts",
    "compact_node_psu_overhead_factor",
    "compact_node_psys_watts",
    "compact_node_wall_est_watts",
    "virt_host_watts",
    "workstation_est_watts",
    "workstation_gpu_watts",
    "workstation_reserve_watts",
    "workstation_source",
]

# General-purpose structural OPSEC patterns (zero private literals embedded)
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pous]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
]

RFC1918_PATTERN = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")\b"
)

PARTIAL_OCTET_PATTERN = re.compile(
    r"""(?:^|[\s(`"'])\.(?:[1-9]\d{0,2})(?=[\s)`"',;:]|$)"""
)

HOME_AND_CRED_PATH_PATTERNS = [
    re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+", re.IGNORECASE),
    re.compile(r"/mnt/[a-z]/Users\b", re.IGNORECASE),
    re.compile(r"~/\.(?:ssh|aws|config|gnupg)\b"),
    re.compile(r"/\.[a-z0-9_-]+/brain/[0-9a-f-]{8,}", re.IGNORECASE),
]

UUID_PATTERN = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)

REAL_EMAIL_PATTERN = re.compile(
    r"[A-Za-z0-9._%+-]+@(?!boylenet-labs\.example\b|example\.(?:com|org|net)\b)"
    r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

SERIAL_AND_MAC_PATTERNS = [
    re.compile(r"\b[a-z]+_hash\d+:[0-9a-f]+\b", re.IGNORECASE),
    re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b"),
    re.compile(r"\benx[0-9a-fA-F]{12}\b"),
    re.compile(r"\b[a-z]{2}-\d{4}-[a-z0-9]{7}\b", re.IGNORECASE),
]

INTERNAL_ALIAS_AND_HOLD_PATTERNS = [
    re.compile(
        r"\b(?:bm-[a-z0-9-]+|esx[a-z]*\d+|hub-[a-z0-9-]+\d+|"
        r"wrk-[a-z0-9-]+\d+|gpu-t4-[a-z]+\d+|el-browser-\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bPRIVATE_(?:REPRODUCIBILITY|DRAFT|INTERNAL)_[A-Z0-9_]+\b"),
    re.compile(r'"[a-z_]+_permitted"\s*:\s*false'),
]


def _iter_repo_files(*, include_self: bool = True) -> list[pathlib.Path]:
    result: list[pathlib.Path] = []
    self_path = pathlib.Path(__file__).resolve()
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        if IGNORED_DIR_NAMES.intersection(p.relative_to(REPO_ROOT).parts):
            continue
        if not include_self and p.resolve() == self_path:
            continue
        result.append(p)
    return result


def _scan_files(
    patterns: list[re.Pattern[str]],
    *,
    include_self: bool = False,
    skip_jsonl: bool = False,
) -> list[str]:
    hits: list[str] = []
    for path in _iter_repo_files(include_self=include_self):
        if skip_jsonl and path.suffix == ".jsonl":
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            for match in pat.finditer(text):
                hits.append(f"{rel}: {match.group(0)!r}")
                if len(hits) >= 25:
                    return hits
    return hits


def test_required_root_files_and_apache_license() -> None:
    for rel in [
        "LICENSE",
        "NOTICE",
        ".gitignore",
        "README.md",
        "SHA256SUMS.txt",
        "STRETCH_F_RESEARCH_INVENTORY.md",
    ]:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing required root file: {rel}"
    lic_bytes = (REPO_ROOT / "LICENSE").read_bytes()
    assert len(lic_bytes) == APACHE_2_0_BYTES, (
        f"LICENSE byte length mismatch: {len(lic_bytes)} != {APACHE_2_0_BYTES}"
    )
    lic_sha = hashlib.sha256(lic_bytes).hexdigest()
    assert lic_sha == APACHE_2_0_SHA256, (
        f"LICENSE is not verbatim Apache-2.0: {lic_sha} != {APACHE_2_0_SHA256}"
    )
    notice_text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Boylenet Labs — Copyright 2026 Boylenet Labs" in notice_text


def test_zero_secrets_or_private_keys() -> None:
    hits = _scan_files(SECRET_PATTERNS, include_self=False)
    assert not hits, f"Secret/key pattern hits found: {hits}"


def test_zero_rfc1918_ips_or_partial_octets() -> None:
    ip_hits = _scan_files([RFC1918_PATTERN], include_self=True)
    assert not ip_hits, f"RFC1918 IP hits found: {ip_hits}"
    oct_hits = _scan_files([PARTIAL_OCTET_PATTERN], include_self=False, skip_jsonl=True)
    assert not oct_hits, f"Partial host octet hits found: {oct_hits}"


def test_zero_home_paths_or_session_uuids() -> None:
    path_hits = _scan_files(HOME_AND_CRED_PATH_PATTERNS, include_self=False)
    assert not path_hits, f"Home/credential path hits found: {path_hits}"
    uuid_hits = _scan_files([UUID_PATTERN], include_self=True)
    assert not uuid_hits, f"Session UUID hits found: {uuid_hits}"


def test_zero_personal_emails() -> None:
    hits = _scan_files([REAL_EMAIL_PATTERN], include_self=True)
    assert not hits, f"Non-example email hits found: {hits}"


def test_zero_raw_or_reversible_serials_macs_and_internal_aliases() -> None:
    serial_hits = _scan_files(SERIAL_AND_MAC_PATTERNS, include_self=False)
    assert not serial_hits, f"Serial/MAC/reversible-hash hits found: {serial_hits}"
    alias_hits = _scan_files(INTERNAL_ALIAS_AND_HOLD_PATTERNS, include_self=False)
    assert not alias_hits, f"Internal host alias or hold watermark hits: {alias_hits}"


def test_zero_facility_rack_wattage_fields() -> None:
    patterns = [
        re.compile(rf'"{re.escape(key)}"\s*:') for key in STRIPPED_FACILITY_WATTAGE_KEYS
    ]
    hits = _scan_files(patterns, include_self=False, skip_jsonl=True)
    assert not hits, f"Facility/rack wattage fields leaked: {hits}"


def test_all_bundle_manifests_and_bundled_artifacts() -> None:
    for bname in BUNDLES:
        bdir = REPO_ROOT / bname
        manifest_path = bdir / "BUNDLE_MANIFEST.json"
        assert manifest_path.is_file(), f"Missing manifest in {bname}"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["policy"]["classification"] == "PUBLIC_REPRODUCIBILITY_BUNDLE"
        assert manifest["policy"]["license"] == "Apache-2.0"

        for doc in manifest["bundle_documents"]:
            assert (bdir / doc).is_file(), f"Missing doc {doc} in {bname}"

        entries: list[dict] = list(manifest.get("raw_receipts", []))
        entries.extend(manifest.get("companion_1hz_logs", []))
        entries.extend(manifest.get("companion_benchmarks", []))
        for key in ("companion_reproducer", "companion_benchmark"):
            if key in manifest:
                entries.append(manifest[key])

        assert entries, f"No bundled artifacts declared in {bname}"
        for entry in entries:
            rel_path = entry["bundled_path"]
            fpath = bdir / rel_path
            assert fpath.is_file(), f"Missing bundled artifact: {bname}/{rel_path}"
            raw = fpath.read_bytes()
            assert len(raw) == entry["bytes"], (
                f"Size mismatch for {bname}/{rel_path}: {len(raw)} != {entry['bytes']}"
            )
            actual_sha = hashlib.sha256(raw).hexdigest()
            assert actual_sha == entry["sha256"], (
                f"SHA-256 mismatch for {bname}/{rel_path}: "
                f"{actual_sha} != {entry['sha256']}"
            )
            if fpath.suffix == ".json":
                json.loads(raw.decode("utf-8"))


def test_bundle05_cloud_t4_self_digest_and_scientific_proofs() -> None:
    receipt_path = (
        REPO_ROOT
        / "05_colab_t4_sm75_roofline_kv_specdec"
        / "receipts"
        / "receipt_colab_t4_sm75.json"
    )
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert data["provenance"] == "MEASURED_CLOUD_COLAB_HARDWARE"
    assert data["environment"]["gpu_name"] == "Tesla T4"
    assert data["environment"]["compute_capability"] == "7.5"
    assert data["environment"]["sm_count"] == 40

    claimed_digest = data.pop("receipt_sha256")
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_digest = hashlib.sha256(canonical).hexdigest()
    assert claimed_digest == actual_digest
    assert claimed_digest == (
        "72538839669b30152882b1a244fc0a59741c3b1d9ed7d46497638ce193fb946d"
    )

    bw_peak = max(row["effective_gbps"] for row in data["memory_bandwidth"])
    assert bw_peak == 241.54
    fp16_peak = max(
        row["tflops"] for row in data["gemm_roofline"] if row["dtype"] == "float16"
    )
    assert fp16_peak == 36.839

    for row in data["kv_cache_quantization"]:
        assert row["vram_savings_int8_pct"] == 49.22
        assert row["vram_savings_int4_pct"] == 71.88
        assert row["int8_deq_ms"] > 2.5 * row["fp16_ms"]
        assert row["int4_deq_ms"] > 6.0 * row["fp16_ms"]

    sweep = data["speculative_gamma_sweep"]
    best_a70 = max(sweep, key=lambda r: r["speedup_alpha_70"])
    best_a80 = max(sweep, key=lambda r: r["speedup_alpha_80"])
    best_a88 = max(sweep, key=lambda r: r["speedup_alpha_88"])
    assert best_a70["gamma"] == 4
    assert best_a70["speedup_alpha_70"] == 1.906
    assert best_a80["gamma"] == 5
    assert best_a80["speedup_alpha_80"] == 2.353
    assert best_a80["verify_overhead_ratio"] == 1.009
    assert best_a88["gamma"] == 8
    assert best_a88["speedup_alpha_88"] == 2.974


def test_bundle06_cloud_t4_triton_splitk_energy_self_digests_and_proofs() -> None:
    b6 = REPO_ROOT / "06_colab_t4_triton_int4_splitk_energy" / "receipts"

    # 1. Triton INT8 K-dot + GEMM power + MoE Zipf routing receipt
    p_power = json.loads(
        (b6 / "receipt_colab_t4_triton_power.json").read_text(encoding="utf-8")
    )
    assert p_power["provenance"] == "MEASURED_CLOUD_COLAB_HARDWARE"
    assert p_power["environment"]["gpu_name"] == "Tesla T4"
    d_power = p_power.pop("receipt_sha256")
    canon_power = json.dumps(p_power, sort_keys=True, separators=(",", ":")).encode()
    assert d_power == hashlib.sha256(canon_power).hexdigest()
    assert d_power == "0140bf5f0c30f08eb12f88d8159ae1e10f151052f136595940764461e94df078"
    seq_rows = {
        r["seq_len"]: r for r in p_power["kv_fused_triton_vs_unfused"]["seq_results"]
    }
    assert seq_rows[4096]["triton_vs_fp16_speedup"] == 11.46
    assert seq_rows[8192]["triton_effective_gbps"] == 257.76
    pm = p_power["power_and_moe_routing"]
    assert pm["gemm_tflops_per_watt"] == 0.3453
    moe = {r["routing_mode"]: r for r in pm["moe_routing_comparison"]}
    assert (
        round(moe["uniform_all64"]["mean_ms"] / moe["zipf_skewed_hot4"]["mean_ms"], 2)
        == 2.0
    )

    # 2. Packed-INT4 vs INT8 single-K 4K..65K sweep receipt
    p_int4 = json.loads(
        (b6 / "receipt_colab_t4_triton_int4.json").read_text(encoding="utf-8")
    )
    assert p_int4["provenance"] == "MEASURED_CLOUD_COLAB_HARDWARE"
    d_int4 = p_int4.pop("receipt_sha256")
    canon_int4 = json.dumps(p_int4, sort_keys=True, separators=(",", ":")).encode()
    assert d_int4 == hashlib.sha256(canon_int4).hexdigest()
    assert d_int4 == "34cf54d9cfd629ba9e1eac8dd9381cc94579bd378b3bbb0d607a399f60ab4da9"
    sweep4 = {r["seq_len"]: r for r in p_int4["int4_vs_int8_vs_fp16_sweep"]}
    s65 = sweep4[65536]
    assert s65["i4_vs_i8_speedup"] == 1.181
    assert s65["i4_vs_fp16_speedup"] == 5.427
    assert s65["i4_fp16_equiv_gbps"] == 590.9
    assert round((1.0 - s65["vram_i4_mb"] / s65["vram_fp16_mb"]) * 100.0, 2) == 71.88

    # 3. Split-K 8-head MHA (Hq=Hk=Hv=8) FlashDecoding + 65K live board energy receipt
    p_fd = json.loads(
        (b6 / "receipt_colab_t4_flashdecode_energy.json").read_text(encoding="utf-8")
    )
    assert p_fd["provenance"] == "MEASURED_CLOUD_GPU_COLAB_A_T4"
    d_fd = p_fd.pop("receipt_sha256")
    canon_fd = json.dumps(p_fd, sort_keys=True).encode()
    assert d_fd == hashlib.sha256(canon_fd).hexdigest()
    assert d_fd == "3982a46262592464cac7f931b146f85e790c8993bf4ebfdd5378c46329814496"
    mha_sweep = {r["seq_len"]: r for r in p_fd["gqa_splitk_sweep"]}
    assert mha_sweep[16384]["splits"]["8"]["int8_speedup_vs_fp16"] == 15.467
    assert mha_sweep[32768]["splits"]["8"]["int8_speedup_vs_fp16"] == 7.568
    assert mha_sweep[65536]["splits"]["8"]["int8_speedup_vs_fp16"] == 7.802
    assert mha_sweep[65536]["splits"]["8"]["int8_eff_fp16_gbps"] == 523.4
    assert mha_sweep[65536]["splits"]["16"]["int8_ms"] == 0.5275
    assert mha_sweep[65536]["splits"]["16"]["int4_ms"] == 0.6445
    energy = p_fd["energy_65k_gqa8_per_layer"]
    fp16_mj = energy["fp16_sdpa"]["mj_per_call"]
    i8_mj = energy["triton_splitk8_int8"]["mj_per_call"]
    assert round(fp16_mj / i8_mj, 2) == 5.19
    assert round((1.0 - i8_mj / fp16_mj) * 100.0, 1) == 80.7


def test_bundles_01_to_04_key_scientific_numbers_preserved() -> None:
    b1 = json.loads(
        (
            REPO_ROOT / "01_turing_flash_attention_sm75" / "BUNDLE_MANIFEST.json"
        ).read_text(encoding="utf-8")
    )
    therm = b1["headline_verified_metrics"]["t4_s8192_thermal_artifact_correction"]
    assert therm["pre_cool_fake_C_vs_A_x"] == 10.8878
    assert therm["thermal_pure_C_vs_A_x"] == 6.4321
    assert therm["rejected_trials"] == 76
    assert therm["residual_hot"] == 0

    b1_2080 = json.loads(
        (
            REPO_ROOT
            / "01_turing_flash_attention_sm75"
            / "receipts"
            / "p0a_2080ti_3way.json"
        ).read_text(encoding="utf-8")
    )
    b1_t4 = json.loads(
        (
            REPO_ROOT
            / "01_turing_flash_attention_sm75"
            / "receipts"
            / "p0a_t4_3way.json"
        ).read_text(encoding="utf-8")
    )
    assert (
        round(
            statistics.median(
                r["speedup_C_vs_Aeff_x"] for r in b1_2080["kernel_3way"]["rows"]
            ),
            5,
        )
        == 1.39145
    )
    assert (
        round(
            statistics.median(
                r["speedup_C_vs_Aeff_x"] for r in b1_t4["kernel_3way"]["rows"]
            ),
            5,
        )
        == 1.80675
    )

    b2_nan = json.loads(
        (
            REPO_ROOT
            / "02_arrow_lake_triad_openvino_bugs"
            / "receipts"
            / "arc_f16_nan_triage.json"
        ).read_text(encoding="utf-8")
    )
    assert "98304" in json.dumps(b2_nan)
    assert "589824" in json.dumps(b2_nan)

    b3_v2 = json.loads(
        (
            REPO_ROOT
            / "03_usbc_blest_v2_mptcp_livelock"
            / "receipts"
            / "physical_usbc_blest_v2_fixed.json"
        ).read_text(encoding="utf-8")
    )
    b3_txt = json.dumps(b3_v2)
    assert "4.322" in b3_txt
    assert "3.12" in b3_txt

    b4_reg = json.loads(
        (
            REPO_ROOT
            / "04_disconfirmed_triad_soak30"
            / "receipts"
            / "reg_exp_d5a_triad.json"
        ).read_text(encoding="utf-8")
    )
    outcome = b4_reg["statistical_outcome"]
    assert outcome["h_d5_1_verdict"].startswith("QUALIFIED_OR_NOT_SUPPORTED")
    assert outcome["soak_unpaused12_scaling_sent_x"] == 2.6642
    assert outcome["soak_pl1_45w_8bucket_scaling_sent_x"] == 2.5692
    assert outcome["soak_whole_window_30b_scaling_sent_x"] == 1.7849


def test_sha256sums_complete_and_verified() -> None:
    sums_path = REPO_ROOT / "SHA256SUMS.txt"
    lines = [
        line.strip()
        for line in sums_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines, "SHA256SUMS.txt is empty"

    recorded: dict[str, str] = {}
    for line in lines:
        parts = line.split("  ", 1)
        assert len(parts) == 2, f"Malformed SHA256SUMS.txt line: {line!r}"
        digest, rel = parts
        assert re.fullmatch(r"[0-9a-f]{64}", digest), f"Invalid digest: {digest}"
        assert rel not in recorded, f"Duplicate entry in SHA256SUMS.txt: {rel}"
        recorded[rel] = digest

    expected_files = {
        p.relative_to(REPO_ROOT).as_posix()
        for p in _iter_repo_files(include_self=True)
        if p.relative_to(REPO_ROOT).as_posix() != "SHA256SUMS.txt"
    }
    assert set(recorded.keys()) == expected_files, (
        f"SHA256SUMS mismatch. Missing={sorted(expected_files - set(recorded))} "
        f"Extra={sorted(set(recorded) - expected_files)}"
    )

    for rel, expected_digest in sorted(recorded.items()):
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected_digest, (
            f"SHA-256 mismatch for {rel}: {actual} != {expected_digest}"
        )


if __name__ == "__main__":
    tests = [
        obj
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    for fn in tests:
        fn()
    print(f"OK: {len(tests)}/{len(tests)} OPSEC & integrity tests passed.")
