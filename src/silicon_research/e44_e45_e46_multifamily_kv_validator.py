"""SILICON E44 + E45 + E46: Multi-Family Real-LLM KV Quantization validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe, ``mypy --strict`` clean) validator for the three paired
Operation SILICON Tesla T4 (``sm_75``) receipts packaged in Bundle 16
(``16_colab_t4_multifamily_kv_e44_e45_e46/``), completing the 4-model, 2x2 real-LLM
architectural factorial alongside Bundle 15 (``E43``/``E43b`` ``Qwen2.5-1.5B-Instruct``):

  * **E44 (``E44-LLAMA32-3B-KV-T4``):** ``unsloth/Llama-3.2-3B-Instruct``
    (``28L``, ``24Q/8KV``, ``head_dim = 128``, bias-free ``k_proj``,
    ``SILICON-E39-RADEMACHER-128``).
  * **E45 (``E45-QWEN25-3B-KV-T4``):** ``Qwen/Qwen2.5-3B-Instruct``
    (``36L``, ``16Q/2KV``, ``head_dim = 128``, Layer-0 ``k_proj.bias = 245.448``,
    ``SILICON-E39-RADEMACHER-128``).
  * **E46 (``E46-LLAMA32-1B-D64-KV-T4``):** ``unsloth/Llama-3.2-1B-Instruct``
    (``16L``, ``32Q/8KV``, ``head_dim = 64``, bias-free ``k_proj``,
    ``SILICON-E46-RADEMACHER-64``).

All three runs evaluate the ``SignFWHT`` KV-cache quantization family via PyTorch
FP16-simulated KV quantization with bit-exact ``uint8`` pack/unpack (``0`` integer
error across ``u1/u2/u4/u3_2plus1``) on the real ``Salesforce/wikitext``
``wikitext-2-raw-v1`` test split (``b08601e04326c79dfdd32d625aee71d232d685c3``) and
60 paired Passkey NIAH trials (``30`` at ``4,096`` + ``30`` at ``8,192``).

What this module independently verifies:
  * Exact verbatim file SHA-256 digests, internal canonical compact-ASCII
    ``receipt_sha256`` self-seals, and recorded ``script_sha256`` pins for all three
    receipts (``E44``, ``E45``, ``E46``), plus ``BUNDLE_MANIFEST.json`` cross-checks
    and root ``SHA256SUMS.txt`` verification in ``--archived`` / ``--pinned`` mode.
  * Strict JSON admission: bounded size/depth/string length, duplicate-key rejection,
    strict int64 & finite float parsing (rejecting ``NaN``/``Infinity``/overflow),
    unpaired UTF-16 surrogate rejection, bool-as-int/float rejection across all numeric
    checks, structural RFC1918 private-IP scan, and zero watt credit (rejecting any
    non-zero or non-numeric ``*credit*`` fields).
  * Hardware & cross-receipt provenance parity: Tesla T4 (``sm_75``), ``70.0 W +- 0.5 W``
    enforced board power caps, identical software stack and WikiText-2 test pin, and
    exact SHA-256-derived Rademacher masks (128-dim for E44/E45, 64-dim for E46).
  * Bottom-up Suite 0 geometry audit across all layers (bias norm, Layer-0 ``k_proj``
    bias ``245.448`` and ``11.15x`` RMS collapse on E45, kurtosis collapse, and
    empirical ``s_uip / s_l2`` vs Gaussian theory), Suite 1 16-window WikiText-2
    multi-window NLL/PPL/KL & 19 paired bootstrap contrasts (including E45 ``87.84x``
    ``s0r0`` / ``137.69x`` ``s4r64`` uncentered 4-bit KL reduction, byte-iso ``K3V2``
    beating ``K2V3`` across all three models, and E46 ``D=64`` honest 1-bit perplexity
    explosion ``k1v1_uip = 115.965`` / ``k1v1_l2_c = 120.341`` vs ``k1v1_l2 = 19.5786``),
    Suite 2 60-trial Passkey NIAH Wilson 95% CIs & exact two-sided McNemar tests
    (``K3V2_uip`` ``60/60 = 100%`` across all three models, ``neg_ctrl_zero_kv`` and
    ``k1v1_l2`` ``0/60``, and model-dependent 1-bit ``k1v1_uip`` recall ``53/60`` E44,
    ``12/60`` E45, ``3/60`` E46), and ``negative_controls_summary`` cross-checks.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import stat
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, Protocol, TextIO

__all__ = [
    "BUNDLED_DIR_REL",
    "BUNDLED_E44_RECEIPT_REL",
    "BUNDLED_E45_RECEIPT_REL",
    "BUNDLED_E46_RECEIPT_REL",
    "BUNDLED_MANIFEST_REL",
    "BUNDLED_README_REL",
    "COMPANION_ANALYZER_REL",
    "COMPANION_TEST_SUITE_REL",
    "DATASET_ID",
    "DATASET_SHA",
    "DATASET_TEXT_SHA256",
    "E44_EXPERIMENT_ID",
    "E45_EXPERIMENT_ID",
    "E46_EXPERIMENT_ID",
    "EXIT_ERROR",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXPECTED_BUNDLE_ID",
    "EXPECTED_E44_RECEIPT_FILE_SHA256",
    "EXPECTED_E44_RECEIPT_SHA256",
    "EXPECTED_E44_SCRIPT_SHA256",
    "EXPECTED_E45_RECEIPT_FILE_SHA256",
    "EXPECTED_E45_RECEIPT_SHA256",
    "EXPECTED_E45_SCRIPT_SHA256",
    "EXPECTED_E46_RECEIPT_FILE_SHA256",
    "EXPECTED_E46_RECEIPT_SHA256",
    "EXPECTED_E46_SCRIPT_SHA256",
    "EXPECTED_RADEMACHER_MASK_64_HEX",
    "EXPECTED_RADEMACHER_MASK_128_HEX",
    "MANIFEST_SCHEMA",
    "MODE",
    "REPORT_SCHEMA",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "check_regular_directory",
    "default_bundle_dir",
    "default_e44_receipt_path",
    "default_e45_receipt_path",
    "default_e46_receipt_path",
    "default_manifest_path",
    "load_receipt",
    "main",
    "mcnemar_exact_two_sided",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_archived_bundle16",
    "validate_bundle_dir",
    "validate_bundle_manifest",
    "validate_e44_receipt",
    "validate_e45_receipt",
    "validate_e46_receipt",
    "validate_multifamily_bundle",
    "wilson_ci95",
    "write_report",
]

REPORT_SCHEMA = "boylenet.silicon.e44_e45_e46.multifamily_kv_validator_report.v1"
MANIFEST_SCHEMA = "boylenet.silicon.bundle_manifest.v1"
EXPECTED_BUNDLE_ID = "BUNDLE-16-CLOUD-T4-E44-E45-E46-MULTIFAMILY-KV"
MODE = "OFFLINE_RECEIPT_VERIFICATION"

E44_EXPERIMENT_ID = "E44-LLAMA32-3B-KV-T4"
E45_EXPERIMENT_ID = "E45-QWEN25-3B-KV-T4"
E46_EXPERIMENT_ID = "E46-LLAMA32-1B-D64-KV-T4"

BUNDLED_DIR_REL = Path("16_colab_t4_multifamily_kv_e44_e45_e46")
BUNDLED_MANIFEST_NAME = "BUNDLE_MANIFEST.json"
BUNDLED_README_NAME = "README.md"
BUNDLED_E44_RECEIPT_NAME = "e44_llama32_3b_kv_t4_receipt.json"
BUNDLED_E45_RECEIPT_NAME = "e45_qwen25_3b_kv_t4_receipt.json"
BUNDLED_E46_RECEIPT_NAME = "e46_llama32_1b_d64_kv_t4_receipt.json"
BUNDLED_MANIFEST_REL = BUNDLED_DIR_REL / BUNDLED_MANIFEST_NAME
BUNDLED_README_REL = BUNDLED_DIR_REL / BUNDLED_README_NAME
BUNDLED_E44_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E44_RECEIPT_NAME
BUNDLED_E45_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E45_RECEIPT_NAME
BUNDLED_E46_RECEIPT_REL = BUNDLED_DIR_REL / "receipts" / BUNDLED_E46_RECEIPT_NAME
COMPANION_ANALYZER_NAME = "e44_e45_e46_multifamily_kv_validator.py"
COMPANION_ANALYZER_REL = Path("src/silicon_research") / COMPANION_ANALYZER_NAME
COMPANION_TEST_SUITE_NAME = "test_bundle16_e44_e45_e46_validator.py"
COMPANION_TEST_SUITE_REL = Path("tests") / COMPANION_TEST_SUITE_NAME

EXPECTED_E44_SCRIPT_SHA256 = (
    "95e3c82c1178116227e2f17a29c58e9d58757579bd629c874bf13abfb7098331"
)
EXPECTED_E44_RECEIPT_FILE_SHA256 = (
    "8a629bf504163136712c117d62c79696e803f928dfc8d027dbe2dd1882d3b16b"
)
EXPECTED_E44_RECEIPT_SHA256 = (
    "7673536cf7a75e0ef7d0e85f1b4d15b1728a70a05d6d5c272298cf8f773c2f49"
)

EXPECTED_E45_SCRIPT_SHA256 = (
    "90d84ae27dbe6555e22f864c671fce15dbf58f4d47f3c4809a45a8f54e071213"
)
EXPECTED_E45_RECEIPT_FILE_SHA256 = (
    "112685453e165d931cb914628dd8b4b010faf0fc8234a8cb846c2a9413e21133"
)
EXPECTED_E45_RECEIPT_SHA256 = (
    "8d2362c07e50917b9ba48c1701f41673db61f89a3ad4fa55bbed6d016ca9a1fe"
)

EXPECTED_E46_SCRIPT_SHA256 = (
    "ed6f11c8a0497aa2c40e99a83f615124f787b901317639909d188994e0fba6d9"
)
EXPECTED_E46_RECEIPT_FILE_SHA256 = (
    "16dadf613c9c06fd0088ac20c3b02f2aff435c35adaf7b05eb1d4cf14ae3f1a3"
)
EXPECTED_E46_RECEIPT_SHA256 = (
    "a7bacde5beb71159a066cf215e6a9d85fa80f755bd897a2c7fc723d34ebaff39"
)

MAX_BYTES = 4 << 20  # 4 MiB ceiling
MAX_DEPTH = 64
MAX_STRING = 8192
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY: tuple[int, int] = (7, 5)
T4_POWER_LIMIT_W = 70.0
T4_POWER_LIMIT_TOL_W = 0.5

DATASET_ID = "Salesforce/wikitext"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
DATASET_SHA = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_NUM_NONEMPTY_LINES = 2891
DATASET_NUM_CHARS = 1288512
DATASET_TEXT_SHA256 = "430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9"

_RAD128_DIGEST = hashlib.sha256(b"SILICON-E39-RADEMACHER-128").digest()
EXPECTED_RADEMACHER_MASK_128_HEX: tuple[str, ...] = tuple(
    f"0x{int.from_bytes(_RAD128_DIGEST[i : i + 4], 'little'):08X}"
    for i in range(0, 16, 4)
)

_RAD64_DIGEST = hashlib.sha256(b"SILICON-E46-RADEMACHER-64").digest()
EXPECTED_RADEMACHER_MASK_64_HEX: tuple[str, ...] = tuple(
    f"0x{int.from_bytes(_RAD64_DIGEST[i : i + 4], 'little'):08X}"
    for i in range(0, 8, 4)
)

THEORY_UIP_L2_1BIT = 1.5708
THEORY_UIP_L2_2BIT = 1.1348
THEORY_UIP_L2_3BIT = 1.0389
WILSON_Z_95 = 1.959963984540054


@dataclasses.dataclass(frozen=True)
class _ModelSpec:
    tag: str
    experiment_id: str
    filename: str
    model_id: str
    revision_sha: str
    license_id: str
    model_type: str
    num_parameters: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    rad_mask_hex: tuple[str, ...]
    rad_mask_seed: str | None
    has_k_proj_bias: bool
    fp16_bytes: int
    k4v4_bytes: int
    iso_bytes: int
    k2v2_bytes: int
    k1v1_bytes: int
    iso_tag: str
    pack_bytes: Mapping[str, int]
    niah_arms: tuple[str, ...]
    mcnemar_keys: tuple[str, ...]
    is_d64: bool


_COMMON_22_METHODS: tuple[str, ...] = (
    "fp16_ref",
    "unrot_k4v4_asym__s0r0",
    "e39_fwht_k4v4_l2__s0r0",
    "e39_fwht_k4v4_l2_nomc__s0r0",
    "e41_k2v3_mmse__s0r0",
    "e41_k2v3_uip__s0r0",
    "e41_k3v2_uip__s0r0",
    "neg_ctrl_zero_kv",
    "unrot_k4v4_asym",
    "e39_fwht_k4v4_l2",
    "e39_fwht_k4v4_l2_nomc",
    "e41_k3v2_l2",
    "e41_k3v2_uip",
    "e41_k2v3_mmse",
    "e41_k2v3_mmse_c",
    "e41_k2v3_uip",
    "e41_k2v2_mmse",
    "e41_k2v2_mmse_c",
    "e41_k2v2_uip",
    "e42_k1v1_l2",
    "e42_k1v1_l2_c",
    "e42_k1v1_uip",
)

_NIAH_12_ARMS: tuple[str, ...] = (
    "fp16_ref",
    "unrot_k4v4_asym",
    "e39_fwht_k4v4_l2",
    "e41_k3v2_uip",
    "e41_k2v3_uip",
    "e41_k2v3_mmse",
    "e41_k2v3_mmse_c",
    "e41_k2v2_uip",
    "e41_k2v2_mmse",
    "e42_k1v1_l2",
    "e42_k1v1_uip",
    "neg_ctrl_zero_kv",
)

_NIAH_13_ARMS: tuple[str, ...] = (
    "fp16_ref",
    "unrot_k4v4_asym",
    "e39_fwht_k4v4_l2",
    "e41_k3v2_uip",
    "e41_k2v3_uip",
    "e41_k2v3_mmse",
    "e41_k2v3_mmse_c",
    "e41_k2v2_uip",
    "e41_k2v2_mmse",
    "e42_k1v1_l2",
    "e42_k1v1_l2_c",
    "e42_k1v1_uip",
    "neg_ctrl_zero_kv",
)

_MCNEMAR_D128_KEYS: tuple[str, ...] = (
    "rotation_k4v4_fwht_vs_unrot",
    "iso84B_k2v3_uip_vs_k3v2_uip",
    "k2v3_uip_vs_mmse",
    "k2v3_uip_vs_mmse_c",
    "k2v3_mmse_c_vs_mmse",
    "k2v2_uip_vs_mmse",
    "k1v1_uip_vs_l2",
    "vbits_k2v3_uip_vs_k2v2_uip",
)

_MCNEMAR_D64_KEYS: tuple[str, ...] = (
    "rotation_k4v4_fwht_vs_unrot",
    "iso44B_k2v3_uip_vs_k3v2_uip",
    "k2v3_uip_vs_mmse",
    "k2v3_uip_vs_mmse_c",
    "k2v3_mmse_c_vs_mmse",
    "k2v2_uip_vs_mmse",
    "k1v1_uip_vs_l2",
    "k1v1_uip_vs_l2_c",
    "k1v1_l2_c_vs_l2",
    "vbits_k2v3_uip_vs_k2v2_uip",
)

_E44_SPEC = _ModelSpec(
    tag="E44",
    experiment_id=E44_EXPERIMENT_ID,
    filename=BUNDLED_E44_RECEIPT_NAME,
    model_id="unsloth/Llama-3.2-3B-Instruct",
    revision_sha="006f5dcd1393c3add266de40994ba96225e9689d",
    license_id="llama-3.2-community",
    model_type="llama",
    num_parameters=3212749824,
    num_hidden_layers=28,
    num_attention_heads=24,
    num_key_value_heads=8,
    head_dim=128,
    hidden_size=3072,
    intermediate_size=8192,
    vocab_size=128256,
    max_position_embeddings=131072,
    rope_theta=500000.0,
    rad_mask_hex=EXPECTED_RADEMACHER_MASK_128_HEX,
    rad_mask_seed=None,
    has_k_proj_bias=False,
    fp16_bytes=512,
    k4v4_bytes=136,
    iso_bytes=84,
    k2v2_bytes=68,
    k1v1_bytes=36,
    iso_tag="iso84B",
    pack_bytes={"u1": 16, "u2": 32, "u4": 64, "u3_2plus1": 48},
    niah_arms=_NIAH_12_ARMS,
    mcnemar_keys=_MCNEMAR_D128_KEYS,
    is_d64=False,
)

_E45_SPEC = _ModelSpec(
    tag="E45",
    experiment_id=E45_EXPERIMENT_ID,
    filename=BUNDLED_E45_RECEIPT_NAME,
    model_id="Qwen/Qwen2.5-3B-Instruct",
    revision_sha="aa8e72537993ba99e69dfaafa59ed015b17504d1",
    license_id="qwen-research",
    model_type="qwen2",
    num_parameters=3085938688,
    num_hidden_layers=36,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=128,
    hidden_size=2048,
    intermediate_size=11008,
    vocab_size=151936,
    max_position_embeddings=32768,
    rope_theta=1000000.0,
    rad_mask_hex=EXPECTED_RADEMACHER_MASK_128_HEX,
    rad_mask_seed=None,
    has_k_proj_bias=True,
    fp16_bytes=512,
    k4v4_bytes=136,
    iso_bytes=84,
    k2v2_bytes=68,
    k1v1_bytes=36,
    iso_tag="iso84B",
    pack_bytes={"u1": 16, "u2": 32, "u4": 64, "u3_2plus1": 48},
    niah_arms=_NIAH_12_ARMS,
    mcnemar_keys=_MCNEMAR_D128_KEYS,
    is_d64=False,
)

_E46_SPEC = _ModelSpec(
    tag="E46",
    experiment_id=E46_EXPERIMENT_ID,
    filename=BUNDLED_E46_RECEIPT_NAME,
    model_id="unsloth/Llama-3.2-1B-Instruct",
    revision_sha="5a8abab4a5d6f164389b1079fb721cfab8d7126c",
    license_id="llama-3.2-community",
    model_type="llama",
    num_parameters=1235814400,
    num_hidden_layers=16,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=64,
    hidden_size=2048,
    intermediate_size=8192,
    vocab_size=128256,
    max_position_embeddings=131072,
    rope_theta=500000.0,
    rad_mask_hex=EXPECTED_RADEMACHER_MASK_64_HEX,
    rad_mask_seed="SILICON-E46-RADEMACHER-64",
    has_k_proj_bias=False,
    fp16_bytes=256,
    k4v4_bytes=72,
    iso_bytes=44,
    k2v2_bytes=36,
    k1v1_bytes=20,
    iso_tag="iso44B",
    pack_bytes={"u1": 8, "u2": 16, "u4": 32, "u3_2plus1": 24},
    niah_arms=_NIAH_13_ARMS,
    mcnemar_keys=_MCNEMAR_D64_KEYS,
    is_d64=True,
)

_TOP_FIELDS_D128 = frozenset(
    {
        "experiment",
        "timestamp_utc",
        "script_sha256",
        "script_sha256_source",
        "hardware_start",
        "software",
        "method_catalog",
        "bit_exact_verification",
        "dataset",
        "model",
        "suite_0_geometry_audit",
        "runtime_equivalence_check",
        "suite_1_multiwindow_ppl_ci",
        "suite_2_passkey_niah",
        "negative_controls_summary",
        "status",
        "hardware_end",
        "total_wall_s",
        "receipt_sha256",
    }
)
_TOP_FIELDS_D64 = frozenset({*_TOP_FIELDS_D128, "byte_accounting_note"})

_HW_FIELDS = frozenset(
    {
        "gpu_name",
        "driver_version",
        "vram_total_mib",
        "vram_used_mib",
        "power_draw_w",
        "enforced_power_cap_w",
        "power_cap_70w_ok",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)
_SW_FIELDS = frozenset(
    {
        "python_version",
        "torch_version",
        "cuda_version_torch",
        "transformers_version",
        "compute_capability",
    }
)
_DATASET_FIELDS = frozenset(
    {
        "dataset_id",
        "dataset_file",
        "dataset_sha",
        "num_nonempty_lines",
        "num_chars",
        "text_sha256",
    }
)
_MODEL_FIELDS_D128 = frozenset(
    {
        "model_id",
        "revision_sha",
        "license",
        "candidate_fallback_errors",
        "model_type",
        "dtype",
        "attn_implementation",
        "num_parameters",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_size",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
        "rope_theta",
        "rope_scaling",
        "rad_mask_hex",
    }
)
_MODEL_FIELDS_D64 = frozenset({*_MODEL_FIELDS_D128, "rad_mask_seed"})

_CATALOG_FIELDS = frozenset(
    {
        "name",
        "k_fmt",
        "v_fmt",
        "use_fwht",
        "use_mc",
        "sink_tokens",
        "recent_window",
        "bytes_per_kv",
        "bits_per_elem_eff_asymptotic",
        "compression_vs_fp16_asymptotic",
        "effective_bytes_per_kv_at_4096",
        "effective_bytes_per_kv_at_8192",
        "description",
    }
)

_S0_SUMMARY_FIELDS: tuple[str, ...] = (
    "k_mean_vec_norm",
    "k_mean_to_centered_std_ratio",
    "k_channel_var_anisotropy_raw",
    "k_channel_var_anisotropy_rot",
    "k_raw_kurtosis_mean",
    "k_mc_kurtosis_mean",
    "k_mc_rot_kurtosis_mean",
    "k_raw_outlier_mean",
    "k_mc_rot_outlier_mean",
    "v_raw_kurtosis_mean",
    "v_rot_kurtosis_mean",
    "v_raw_outlier_mean",
    "v_rot_outlier_mean",
)
_S0_STAT_KEYS = frozenset(
    {"mean", "median", "min", "max", "layer0", "layer_mid", "layer_last"}
)
_S0_TOP_FIELDS_D128 = frozenset(
    {
        "k_proj_bias_all_none",
        "k_proj_bias_none_layers",
        "num_layers",
        "q_proj_bias_max_norm",
        "k_proj_bias_max_norm",
        "v_proj_bias_max_norm",
        "seq_len_audited",
        "interior_tokens_per_layer",
        "kv_heads",
        *_S0_SUMMARY_FIELDS,
        "pooled_k_mc_rot_scale_ratios",
        "pooled_k_raw_rot_scale_ratios",
        "per_layer",
    }
)
_S0_TOP_FIELDS_D64 = frozenset({*_S0_TOP_FIELDS_D128, "head_dim"})
_S0_TOP_FIELDS_BIAS = frozenset(
    {
        *_S0_TOP_FIELDS_D128,
        "k_mc_outlier_mean",
        "k_mc_softmax_invariance",
        "k_proj_bias_layer0_norm",
        "k_proj_bias_layer0_over_others_median",
        "k_proj_bias_norms_all_layers",
        "k_proj_bias_others_max_norm",
        "k_proj_bias_others_median_norm",
    }
)
_S0_MC_INV_FIELDS = frozenset(
    {
        "prefill_len",
        "eval_queries",
        "per_layer_fp32_kl_mean",
        "per_layer_fp32_kl_max",
        "per_layer_fp32_cos_mean",
        "per_layer_fp32_cos_min",
        "per_layer_fp16_cast_kl_mean",
        "per_layer_fp16_cast_kl_max",
        "per_layer_fp16_cast_cos_mean",
        "per_layer_fp16_cast_cos_min",
        "layer0_fp32",
        "layer0_fp16_cast",
        "e2e_fp16_raw_vs_mc_logits",
    }
)
_COMPANION_ANALYZER_FIELDS = frozenset(
    {
        "filename",
        "repo_relative_path",
        "bytes",
        "sha256",
        "role",
        "evidence_class",
        "test_suite",
        "notes",
    }
)

_IP_FORMATS: tuple[str, ...] = (
    "i4_asym",
    "i3_mmse",
    "i3_uip",
    "i2_l2",
    "i2_l2_const",
    "i2_uip",
    "i1_l2",
    "i1_l2_const",
    "i1_uip",
)

_SHA_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_SHA_PREFIX_RE = re.compile(r"[0-9a-f]{16}", re.ASCII)
_UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_RFC1918_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")\b"
)


def default_bundle_dir(repo_root: str | os.PathLike[str] | None = None) -> Path:
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    return root / BUNDLED_DIR_REL


def default_e44_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E44_RECEIPT_NAME


def default_e45_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E45_RECEIPT_NAME


def default_e46_receipt_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / "receipts" / BUNDLED_E46_RECEIPT_NAME


def default_manifest_path(repo_root: str | os.PathLike[str] | None = None) -> Path:
    return default_bundle_dir(repo_root) / BUNDLED_MANIFEST_NAME


class ValidationError(ValueError):
    """Refused/malformed/tampered/contradictory input or output path (CLI exit 2)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _fail(code: str, detail: str) -> NoReturn:
    raise ValidationError(code, detail)


# ---------------------------------------------------------------- canonical / math
def canonical_json(doc: Mapping[str, Any], exclude_key: str | None = None) -> bytes:
    """Deterministic ASCII JSON representation used for ``receipt_sha256`` self-seals."""
    payload = {k: v for k, v in doc.items() if k != exclude_key}
    try:
        text = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        _fail("BAD_JSON", f"cannot canonically serialize: {exc}")
    return text.encode("ascii")


def canonical_sha256(doc: Mapping[str, Any], exclude_key: str | None = None) -> str:
    return hashlib.sha256(canonical_json(doc, exclude_key=exclude_key)).hexdigest()


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Wilson score interval for k successes in n Bernoulli trials."""
    if n <= 0 or k < 0 or k > n:
        _fail("BAD_RANGE", f"invalid binomial counts k={k}, n={n}")
    p = k / n
    z = WILSON_Z_95
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_two_sided(a_only: int, b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pair counts."""
    if a_only < 0 or b_only < 0:
        _fail("BAD_RANGE", f"negative McNemar counts: {a_only}, {b_only}")
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    denom = float(1 << n) if n < 1024 else math.ldexp(1.0, n)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / denom
    return min(1.0, 2.0 * tail)


# ---------------------------------------------------------------- strict I/O
def _read_regular_file(path: str | os.PathLike[str]) -> tuple[bytes, tuple[int, int]]:
    """Read a regular, non-symlink file up to MAX_BYTES; return (bytes, (st_dev, st_ino))."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                _fail("NOT_REGULAR_FILE", str(path))
            chunks: list[bytes] = []
            size = 0
            while size <= MAX_BYTES and (chunk := os.read(fd, 65536)):
                chunks.append(chunk)
                size += len(chunk)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            _fail("SYMLINK_REFUSED", str(path))
        _fail("UNREADABLE", f"{path}: {exc.strerror}")
    except ValueError as exc:
        if isinstance(exc, ValidationError):
            raise
        _fail("UNREADABLE", f"{path!r}: {exc}")
    raw = b"".join(chunks)
    if len(raw) > MAX_BYTES:
        _fail("TOO_LARGE", f"{path} exceeds {MAX_BYTES} bytes")
    return raw, (info.st_dev, info.st_ino)


def check_regular_directory(path: str | os.PathLike[str]) -> Path:
    """Confirm ``path`` is a real, non-symlink directory."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
        os.close(fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            _fail("SYMLINK_REFUSED", str(path))
        if exc.errno == errno.ENOTDIR:
            try:
                if stat.S_ISLNK(os.lstat(path).st_mode):
                    _fail("SYMLINK_REFUSED", str(path))
            except OSError:
                pass
        _fail("UNREADABLE", f"{path}: {exc.strerror}")
    except ValueError as exc:
        _fail("UNREADABLE", f"{path!r}: {exc}")
    return Path(path)


def _check_depth(text: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                _fail("TOO_DEEP", f"nesting exceeds {MAX_DEPTH}")
        elif char in "]}":
            depth -= 1


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            _fail("DUPLICATE_KEY", repr(key[:MAX_STRING]))
        out[key] = value
    return out


def _parse_int(token: str) -> int:
    if (
        len(token.lstrip("-")) > 19
        or not INT64_MIN <= (value := int(token)) <= INT64_MAX
    ):
        _fail("INT_OUT_OF_RANGE", "integer outside int64")
    return value


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        _fail("NON_FINITE", f"non-finite float token {token!r}")
    return value


def _parse_constant(token: str) -> NoReturn:
    _fail("NON_FINITE", f"{token} is not valid JSON")


def parse_receipt(raw: bytes) -> dict[str, Any]:
    """Parse JSON bytes strictly without admitting NaN/Inf, surrogates, or dup keys."""
    if len(raw) > MAX_BYTES:
        _fail("TOO_LARGE", f"receipt exceeds {MAX_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_UTF8", "receipt is not valid UTF-8")
    _check_depth(text)
    try:
        doc = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_int,
            parse_float=_parse_float,
            parse_constant=_parse_constant,
        )
    except json.JSONDecodeError as exc:
        _fail("BAD_JSON", str(exc))
    if not isinstance(doc, dict):
        _fail("NOT_OBJECT", "top level must be a JSON object")
    return doc


def load_receipt(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], str, int, tuple[int, int]]:
    """Read and strictly parse a JSON file; return (doc, file_sha256, nbytes, (dev, ino))."""
    raw, identity = _read_regular_file(path)
    return parse_receipt(raw), hashlib.sha256(raw).hexdigest(), len(raw), identity


def _hash_archived_file(root: Path, rel: Path) -> tuple[str, Path, tuple[int, int]]:
    """Read and SHA-256 hash a required archived Bundle 16 file under ``root``."""
    fpath = root / rel
    try:
        os.lstat(fpath)
    except FileNotFoundError:
        _fail(
            "MANIFEST_MISMATCH",
            f"missing required archived Bundle 16 file: {rel.as_posix()}",
        )
    except OSError as exc:
        _fail("UNREADABLE", f"{fpath}: {exc.strerror}")
    raw, identity = _read_regular_file(fpath)
    return hashlib.sha256(raw).hexdigest(), fpath, identity


def _verify_root_sha256sums(
    root: Path,
    expected_digests: Mapping[str, str],
) -> bool:
    """Verify root ``SHA256SUMS.txt`` strictly; fail closed if missing or malformed."""
    sums_path = root / "SHA256SUMS.txt"
    try:
        os.lstat(sums_path)
    except FileNotFoundError:
        _fail("MANIFEST_MISMATCH", f"missing required root manifest: {sums_path}")
    except OSError as exc:
        _fail("UNREADABLE", f"{sums_path}: {exc.strerror}")
    raw, _ = _read_regular_file(sums_path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_MANIFEST", "SHA256SUMS.txt is not valid UTF-8")
    found: dict[str, str] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split("  ", 1)
        if len(parts) != 2:
            _fail(
                "MANIFEST_MISMATCH",
                f"SHA256SUMS.txt line {line_no}: malformed entry",
            )
        digest, rel = parts
        if _SHA_RE.fullmatch(digest) is None:
            _fail(
                "MANIFEST_MISMATCH",
                f"SHA256SUMS.txt line {line_no} ({rel}): digest must be 64 lowercase ASCII hex",
            )
        if rel in expected_digests:
            if rel in found:
                _fail("BAD_MANIFEST", f"duplicate entry in SHA256SUMS.txt: {rel}")
            found[rel] = digest
    for rel, digest in found.items():
        exp = expected_digests[rel]
        if _SHA_RE.fullmatch(exp) is None or not hmac.compare_digest(digest, exp):
            _fail(
                "MANIFEST_MISMATCH",
                f"{rel}: SHA256SUMS.txt has {digest}, actual {exp}",
            )
    missing = sorted(set(expected_digests) - set(found))
    if missing:
        _fail(
            "MANIFEST_MISMATCH",
            f"SHA256SUMS.txt missing expected Bundle 16 entries: {', '.join(missing)}",
        )
    return True


def _verify_archived_bundle16_root(
    root: Path,
    *,
    e44_fsha: str,
    e45_fsha: str,
    e46_fsha: str,
    manifest_fsha: str,
) -> tuple[bool, Path, list[Path], list[tuple[int, int]]]:
    """Verify root ``SHA256SUMS.txt`` covers all 7 archived Bundle 16 files."""
    sums_path = root / "SHA256SUMS.txt"
    try:
        sums_info = os.lstat(sums_path)
    except FileNotFoundError:
        _fail("MANIFEST_MISMATCH", f"missing required root manifest: {sums_path}")
    except OSError as exc:
        _fail("UNREADABLE", f"{sums_path}: {exc.strerror}")
    readme_fsha, readme_path, readme_id = _hash_archived_file(root, BUNDLED_README_REL)
    analyzer_fsha, analyzer_path, analyzer_id = _hash_archived_file(
        root, COMPANION_ANALYZER_REL
    )
    test_fsha, test_path, test_id = _hash_archived_file(root, COMPANION_TEST_SUITE_REL)
    root_ok = _verify_root_sha256sums(
        root,
        {
            BUNDLED_E44_RECEIPT_REL.as_posix(): e44_fsha,
            BUNDLED_E45_RECEIPT_REL.as_posix(): e45_fsha,
            BUNDLED_E46_RECEIPT_REL.as_posix(): e46_fsha,
            BUNDLED_MANIFEST_REL.as_posix(): manifest_fsha,
            BUNDLED_README_REL.as_posix(): readme_fsha,
            COMPANION_ANALYZER_REL.as_posix(): analyzer_fsha,
            COMPANION_TEST_SUITE_REL.as_posix(): test_fsha,
        },
    )
    extra_paths = [sums_path, readme_path, analyzer_path, test_path]
    extra_ids = [
        (sums_info.st_dev, sums_info.st_ino),
        readme_id,
        analyzer_id,
        test_id,
    ]
    return root_ok, analyzer_path, extra_paths, extra_ids


# ---------------------------------------------------------------- typed helpers
def _scan_doc(obj: Any, where: str = "$") -> None:
    """Reject non-finite floats, surrogates, depth overflow, RFC1918 IPs, & credits."""
    stack: list[tuple[Any, str, int]] = [(obj, where, 1)]
    while stack:
        cur, path, depth = stack.pop()
        if depth > MAX_DEPTH:
            _fail("TOO_DEEP", f"{path}: nesting exceeds {MAX_DEPTH}")
        if isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    _fail("BAD_TYPE", f"{path}: non-string key")
                if len(k) > MAX_STRING or _SURROGATE_RE.search(k):
                    _fail("BAD_STRING", f"{path}: invalid key {k[:64]!r}")
                if "credit" in k.lower():
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        _fail("UNEXPECTED_CREDIT", f"{path}.{k}: non-numeric credit")
                    fv = float(v)
                    if not math.isfinite(fv) or fv != 0.0:
                        _fail("WATT_CREDIT_NONZERO", f"{path}.{k}={v!r}")
                stack.append((v, f"{path}.{k}", depth + 1))
        elif isinstance(cur, list):
            for idx, item in enumerate(cur):
                stack.append((item, f"{path}[{idx}]", depth + 1))
        elif isinstance(cur, bool) or cur is None:
            continue
        elif isinstance(cur, int):
            if not (INT64_MIN <= cur <= INT64_MAX):
                _fail("INT_OUT_OF_RANGE", f"{path}: {cur}")
        elif isinstance(cur, float):
            if not math.isfinite(cur):
                _fail("NON_FINITE", f"{path}: {cur!r}")
        elif isinstance(cur, str):
            if len(cur) > MAX_STRING or _SURROGATE_RE.search(cur):
                _fail("BAD_STRING", f"{path}: invalid string")
            if _RFC1918_RE.search(cur) is not None:
                _fail("PRIVATE_IP_DETECTED", f"{path}: RFC1918 address detected")
        else:
            _fail("BAD_TYPE", f"{path}: unsupported type {type(cur).__name__}")


def _req_dict(obj: Mapping[str, Any], key: str, where: str) -> dict[str, Any]:
    val = obj.get(key)
    if not isinstance(val, dict):
        _fail("BAD_TYPE", f"{where}.{key}: expected object")
    return val


def _req_exact_keys(
    obj: Mapping[str, Any], expected: frozenset[str], where: str
) -> None:
    keys = set(obj.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        _fail("SCHEMA_KEYS", f"{where}: missing={missing} extra={extra}")


def _req_list(obj: Mapping[str, Any], key: str, where: str) -> list[Any]:
    val = obj.get(key)
    if not isinstance(val, list):
        _fail("BAD_TYPE", f"{where}.{key}: expected list")
    return val


def _req_str(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val:
        _fail("BAD_TYPE", f"{where}.{key}: expected non-empty string")
    return val


def _req_bool(obj: Mapping[str, Any], key: str, where: str) -> bool:
    val = obj.get(key)
    if not isinstance(val, bool):
        _fail("BAD_TYPE", f"{where}.{key}: expected bool")
    return val


def _req_int(
    obj: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: int = INT64_MIN,
    hi: int = INT64_MAX,
) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        _fail("BAD_TYPE", f"{where}.{key}: expected int (not bool/float)")
    if not (lo <= val <= hi):
        _fail("BAD_RANGE", f"{where}.{key}={val} outside [{lo}, {hi}]")
    return val


def _req_float(
    obj: Mapping[str, Any],
    key: str,
    where: str,
    *,
    lo: float = -1e30,
    hi: float = 1e30,
) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        _fail("BAD_TYPE", f"{where}.{key}: expected number (not bool)")
    fv = float(val)
    if not math.isfinite(fv):
        _fail("NON_FINITE", f"{where}.{key}: non-finite")
    if not (lo <= fv <= hi):
        _fail("BAD_RANGE", f"{where}.{key}={fv} outside [{lo}, {hi}]")
    return fv


def _req_sha256(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(obj, key, where)
    if _SHA_RE.fullmatch(val) is None:
        _fail("BAD_DIGEST", f"{where}.{key}: not 64 lowercase hex")
    return val


def _req_utc(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(obj, key, where)
    if _UTC_RE.match(val) is None:
        _fail("BAD_TIMESTAMP", f"{where}.{key}: invalid UTC timestamp {val!r}")
    return val


def _check_pin(label: str, actual: str, expected: str | None) -> None:
    if expected is None:
        return
    if _SHA_RE.fullmatch(expected) is None:
        _fail("BAD_PIN", f"{label}: pin must be 64 lowercase hex")
    if _SHA_RE.fullmatch(actual) is None:
        _fail("BAD_DIGEST", f"{label}: actual digest must be 64 lowercase hex")
    if not hmac.compare_digest(actual, expected):
        _fail("DIGEST_MISMATCH", f"{label}: expected {expected}, got {actual}")


def _check_close(
    label: str, actual: float, expected: float, *, abs_tol: float, rel_tol: float = 0.0
) -> None:
    tol = max(abs_tol, rel_tol * max(abs(actual), abs(expected)))
    if abs(actual - expected) > tol:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{label}: actual={actual} expected={expected} (tol={tol})",
        )


def _check_ci_pair(val: Any, where: str) -> tuple[float, float]:
    if not isinstance(val, list) or len(val) != 2:
        _fail("BAD_TYPE", f"{where}: expected [lo, hi]")
    lo_raw, hi_raw = val[0], val[1]
    if isinstance(lo_raw, bool) or not isinstance(lo_raw, (int, float)):
        _fail("BAD_TYPE", f"{where}[0]: expected number")
    if isinstance(hi_raw, bool) or not isinstance(hi_raw, (int, float)):
        _fail("BAD_TYPE", f"{where}[1]: expected number")
    lo, hi = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        _fail("NON_FINITE", f"{where}: non-finite CI bound")
    if lo > hi + 1e-12:
        _fail("BAD_CI", f"{where}: lo={lo} > hi={hi}")
    return lo, hi


def _expected_bytes_for_method(method_name: str, spec: _ModelSpec) -> int:
    if method_name == "fp16_ref":
        return spec.fp16_bytes
    if method_name == "neg_ctrl_zero_kv":
        return 0
    if "k4v4" in method_name:
        return spec.k4v4_bytes
    if "k3v2" in method_name or "k2v3" in method_name:
        return spec.iso_bytes
    if "k2v2" in method_name:
        return spec.k2v2_bytes
    if "k1v1" in method_name:
        return spec.k1v1_bytes
    _fail("BAD_CATALOG", f"unknown byte layout for method {method_name!r}")


def _effective_bytes(
    base_bytes: int, fp16_bytes: int, sink_tokens: int, recent_window: int, seq_len: int
) -> float:
    if base_bytes == 0:
        return 0.0
    unquant = min(seq_len, sink_tokens + recent_window)
    return (unquant * fp16_bytes + (seq_len - unquant) * base_bytes) / float(seq_len)


def _expected_s1_contrasts(iso_tag: str) -> dict[str, tuple[str, str]]:
    return {
        "s0r0_rot_k4v4_fwht_vs_unrot": (
            "e39_fwht_k4v4_l2__s0r0",
            "unrot_k4v4_asym__s0r0",
        ),
        "s0r0_k4v4_mc_vs_nomc": (
            "e39_fwht_k4v4_l2__s0r0",
            "e39_fwht_k4v4_l2_nomc__s0r0",
        ),
        f"s0r0_{iso_tag}_k2v3_uip_vs_k3v2": (
            "e41_k2v3_uip__s0r0",
            "e41_k3v2_uip__s0r0",
        ),
        "s0r0_k2v3_uip_vs_mmse": ("e41_k2v3_uip__s0r0", "e41_k2v3_mmse__s0r0"),
        "s4r64_rot_k4v4_fwht_vs_unrot": ("e39_fwht_k4v4_l2", "unrot_k4v4_asym"),
        "s4r64_k4v4_mc_vs_nomc": ("e39_fwht_k4v4_l2", "e39_fwht_k4v4_l2_nomc"),
        f"s4r64_{iso_tag}_k2v3_uip_vs_k3v2": ("e41_k2v3_uip", "e41_k3v2_uip"),
        f"s4r64_{iso_tag}_k2v3_mmse_vs_k3v2": ("e41_k2v3_mmse", "e41_k3v2_l2"),
        "s4r64_k3v2_uip_vs_l2": ("e41_k3v2_uip", "e41_k3v2_l2"),
        "s4r64_k2v3_uip_vs_mmse": ("e41_k2v3_uip", "e41_k2v3_mmse"),
        "s4r64_k2v3_uip_vs_mmse_c": ("e41_k2v3_uip", "e41_k2v3_mmse_c"),
        "s4r64_k2v3_mmse_c_vs_mmse": ("e41_k2v3_mmse_c", "e41_k2v3_mmse"),
        "s4r64_k2v2_uip_vs_mmse": ("e41_k2v2_uip", "e41_k2v2_mmse"),
        "s4r64_k2v2_uip_vs_mmse_c": ("e41_k2v2_uip", "e41_k2v2_mmse_c"),
        "s4r64_k2v2_mmse_c_vs_mmse": ("e41_k2v2_mmse_c", "e41_k2v2_mmse"),
        "s4r64_k1v1_uip_vs_l2": ("e42_k1v1_uip", "e42_k1v1_l2"),
        "s4r64_k1v1_uip_vs_l2_c": ("e42_k1v1_uip", "e42_k1v1_l2_c"),
        "s4r64_k1v1_l2_c_vs_l2": ("e42_k1v1_l2_c", "e42_k1v1_l2"),
        "s4r64_vbits_k2v3_uip_vs_k2v2": ("e41_k2v3_uip", "e41_k2v2_uip"),
    }


def _expected_mcnemar_arms(spec: _ModelSpec) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {
        "rotation_k4v4_fwht_vs_unrot": ("e39_fwht_k4v4_l2", "unrot_k4v4_asym"),
        f"{spec.iso_tag}_k2v3_uip_vs_k3v2_uip": ("e41_k2v3_uip", "e41_k3v2_uip"),
        "k2v3_uip_vs_mmse": ("e41_k2v3_uip", "e41_k2v3_mmse"),
        "k2v3_uip_vs_mmse_c": ("e41_k2v3_uip", "e41_k2v3_mmse_c"),
        "k2v3_mmse_c_vs_mmse": ("e41_k2v3_mmse_c", "e41_k2v3_mmse"),
        "k2v2_uip_vs_mmse": ("e41_k2v2_uip", "e41_k2v2_mmse"),
        "k1v1_uip_vs_l2": ("e42_k1v1_uip", "e42_k1v1_l2"),
        "vbits_k2v3_uip_vs_k2v2_uip": ("e41_k2v3_uip", "e41_k2v2_uip"),
    }
    if spec.is_d64:
        out["k1v1_uip_vs_l2_c"] = ("e42_k1v1_uip", "e42_k1v1_l2_c")
        out["k1v1_l2_c_vs_l2"] = ("e42_k1v1_l2_c", "e42_k1v1_l2")
    return out


# ---------------------------------------------------------------- shared sections
def _validate_hw_block(
    hw: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> dict[str, Any]:
    _req_exact_keys(hw, _HW_FIELDS, where)
    gpu_name = _req_str(hw, "gpu_name", where)
    driver = _req_str(hw, "driver_version", where)
    vram_total = _req_float(hw, "vram_total_mib", where, lo=100.0, hi=1e7)
    _req_float(hw, "vram_used_mib", where, lo=0.0, hi=vram_total + 100.0)
    _req_float(hw, "power_draw_w", where, lo=0.0, hi=1000.0)
    enf_cap = _req_float(hw, "enforced_power_cap_w", where, lo=1.0, hi=1000.0)
    cap_ok = _req_bool(hw, "power_cap_70w_ok", where)
    temp_c = _req_float(hw, "temp_c", where, lo=-20.0, hi=150.0)
    _req_float(hw, "sm_clock_mhz", where, lo=1.0, hi=5000.0)
    _req_float(hw, "mem_clock_mhz", where, lo=1.0, hi=20000.0)
    if gpu_name != GPU_NAME:
        holds.append(f"{prefix}_NOT_TESLA_T4")
    if not cap_ok or abs(enf_cap - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.append(f"{prefix}_POWER_LIMIT_NOT_70W")
    return {
        "gpu_name": gpu_name,
        "driver_version": driver,
        "vram_total_mib": vram_total,
        "enforced_power_cap_w": enf_cap,
        "power_cap_70w_ok": cap_ok,
        "temp_c": temp_c,
    }


def _validate_sw_block(
    sw: Mapping[str, Any], where: str, holds: list[str], prefix: str
) -> dict[str, Any]:
    _req_exact_keys(sw, _SW_FIELDS, where)
    py_v = _req_str(sw, "python_version", where)
    torch_v = _req_str(sw, "torch_version", where)
    cuda_v = _req_str(sw, "cuda_version_torch", where)
    tf_v = _req_str(sw, "transformers_version", where)
    cc = _req_list(sw, "compute_capability", where)
    if len(cc) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in cc):
        _fail("BAD_TYPE", f"{where}.compute_capability: expected [int, int]")
    if (cc[0], cc[1]) != COMPUTE_CAPABILITY:
        holds.append(f"{prefix}_NOT_SM75")
    return {
        "python_version": py_v,
        "torch_version": torch_v,
        "cuda_version_torch": cuda_v,
        "transformers_version": tf_v,
        "compute_capability": [cc[0], cc[1]],
    }


def _validate_dataset_block(ds: Mapping[str, Any], where: str) -> dict[str, Any]:
    _req_exact_keys(ds, _DATASET_FIELDS, where)
    ds_id = _req_str(ds, "dataset_id", where)
    ds_file = _req_str(ds, "dataset_file", where)
    ds_sha = _req_str(ds, "dataset_sha", where)
    lines = _req_int(ds, "num_nonempty_lines", where, lo=1)
    chars = _req_int(ds, "num_chars", where, lo=1)
    text_sha = _req_sha256(ds, "text_sha256", where)
    if (
        ds_id != DATASET_ID
        or ds_file != DATASET_FILE
        or ds_sha != DATASET_SHA
        or lines != DATASET_NUM_NONEMPTY_LINES
        or chars != DATASET_NUM_CHARS
        or text_sha != DATASET_TEXT_SHA256
    ):
        _fail("DATASET_MISMATCH", f"{where}: unexpected WikiText-2 pin")
    return {
        "dataset_id": ds_id,
        "dataset_file": ds_file,
        "dataset_sha": ds_sha,
        "num_nonempty_lines": lines,
        "num_chars": chars,
        "text_sha256": text_sha,
    }


def _validate_model_block(
    model: Mapping[str, Any], where: str, spec: _ModelSpec
) -> dict[str, Any]:
    expected_keys = _MODEL_FIELDS_D64 if spec.is_d64 else _MODEL_FIELDS_D128
    _req_exact_keys(model, expected_keys, where)
    model_id = _req_str(model, "model_id", where)
    rev = _req_str(model, "revision_sha", where)
    lic = _req_str(model, "license", where)
    fallback = _req_list(model, "candidate_fallback_errors", where)
    if fallback:
        _fail("MODEL_FALLBACK", f"{where}.candidate_fallback_errors must be empty")
    mtype = _req_str(model, "model_type", where)
    dtype = _req_str(model, "dtype", where)
    attn_impl = _req_str(model, "attn_implementation", where)
    n_params = _req_int(model, "num_parameters", where, lo=1)
    n_layers = _req_int(model, "num_hidden_layers", where, lo=1)
    n_q = _req_int(model, "num_attention_heads", where, lo=1)
    n_kv = _req_int(model, "num_key_value_heads", where, lo=1)
    head_dim = _req_int(model, "head_dim", where, lo=1)
    hidden = _req_int(model, "hidden_size", where, lo=1)
    inter = _req_int(model, "intermediate_size", where, lo=1)
    vocab = _req_int(model, "vocab_size", where, lo=1)
    max_pos = _req_int(model, "max_position_embeddings", where, lo=1)
    rope = _req_float(model, "rope_theta", where, lo=1.0)
    _req_dict(model, "rope_scaling", where)
    rad = _req_list(model, "rad_mask_hex", where)
    if tuple(rad) != spec.rad_mask_hex:
        _fail("RAD_MASK_MISMATCH", f"{where}.rad_mask_hex={rad!r}")
    if spec.rad_mask_seed is not None:
        seed = _req_str(model, "rad_mask_seed", where)
        if seed != spec.rad_mask_seed:
            _fail("RAD_MASK_MISMATCH", f"{where}.rad_mask_seed={seed!r}")
    if (
        model_id != spec.model_id
        or rev != spec.revision_sha
        or lic != spec.license_id
        or mtype != spec.model_type
        or dtype != "torch.float16"
        or attn_impl != "sdpa"
        or n_params != spec.num_parameters
        or n_layers != spec.num_hidden_layers
        or n_q != spec.num_attention_heads
        or n_kv != spec.num_key_value_heads
        or head_dim != spec.head_dim
        or hidden != spec.hidden_size
        or inter != spec.intermediate_size
        or vocab != spec.vocab_size
        or max_pos != spec.max_position_embeddings
        or abs(rope - spec.rope_theta) > 1e-6
    ):
        _fail("MODEL_MISMATCH", f"{where}: model metadata does not match {spec.tag}")
    return {
        "model_id": model_id,
        "revision_sha": rev,
        "license": lic,
        "model_type": mtype,
        "num_parameters": n_params,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rope_theta": rope,
        "rad_mask_hex": list(rad),
    }


def _validate_method_catalog(
    catalog: list[Any], where: str, spec: _ModelSpec
) -> dict[str, dict[str, Any]]:
    if len(catalog) != len(_COMMON_22_METHODS):
        _fail("BAD_CATALOG", f"{where}: expected {len(_COMMON_22_METHODS)} methods")
    by_name: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(catalog):
        ew = f"{where}[{idx}]"
        if not isinstance(entry, dict):
            _fail("BAD_TYPE", f"{ew}: expected object")
        _req_exact_keys(entry, _CATALOG_FIELDS, ew)
        name = _req_str(entry, "name", ew)
        if name in by_name:
            _fail("BAD_CATALOG", f"{ew}: duplicate method {name!r}")
        _req_str(entry, "k_fmt", ew)
        _req_str(entry, "v_fmt", ew)
        _req_bool(entry, "use_fwht", ew)
        _req_bool(entry, "use_mc", ew)
        sink = _req_int(entry, "sink_tokens", ew, lo=0, hi=64)
        recent = _req_int(entry, "recent_window", ew, lo=0, hi=512)
        b_kv = _req_int(entry, "bytes_per_kv", ew, lo=0, hi=spec.fp16_bytes)
        exp_b = _expected_bytes_for_method(name, spec)
        if b_kv != exp_b:
            _fail("BAD_CATALOG", f"{ew} ({name}): bytes_per_kv={b_kv} != {exp_b}")
        bits_eff = _req_float(
            entry, "bits_per_elem_eff_asymptotic", ew, lo=0.0, hi=32.0
        )
        exp_bits = (b_kv * 8.0) / float(2 * spec.head_dim)
        _check_close(
            f"{ew}.bits_per_elem_eff_asymptotic",
            bits_eff,
            exp_bits,
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        if b_kv == 0:
            if entry.get("compression_vs_fp16_asymptotic") is not None:
                _fail(
                    "BAD_CATALOG",
                    f"{ew}.compression_vs_fp16_asymptotic: expected null for 0 B/kv",
                )
        else:
            comp = _req_float(
                entry, "compression_vs_fp16_asymptotic", ew, lo=0.0, hi=1000.0
            )
            _check_close(
                f"{ew}.compression_vs_fp16_asymptotic",
                comp,
                spec.fp16_bytes / float(b_kv),
                abs_tol=1e-3,
                rel_tol=1e-4,
            )
        eff4 = _req_float(
            entry, "effective_bytes_per_kv_at_4096", ew, lo=0.0, hi=1024.0
        )
        eff8 = _req_float(
            entry, "effective_bytes_per_kv_at_8192", ew, lo=0.0, hi=1024.0
        )
        _check_close(
            f"{ew}.effective_bytes_per_kv_at_4096",
            eff4,
            _effective_bytes(b_kv, spec.fp16_bytes, sink, recent, 4096),
            abs_tol=0.05,
        )
        _check_close(
            f"{ew}.effective_bytes_per_kv_at_8192",
            eff8,
            _effective_bytes(b_kv, spec.fp16_bytes, sink, recent, 8192),
            abs_tol=0.05,
        )
        _req_str(entry, "description", ew)
        by_name[name] = entry
    if set(by_name) != set(_COMMON_22_METHODS):
        _fail("BAD_CATALOG", f"{where}: method set mismatch")
    return by_name


def _validate_bit_exact(
    be: Mapping[str, Any], where: str, spec: _ModelSpec, holds: list[str]
) -> dict[str, Any]:
    if spec.is_d64:
        expected_keys = frozenset(
            {
                "head_dim",
                "hadamard_stages",
                "rad_mask_seed",
                "rad_mask_hex",
                "fwht_orthogonality_max_err",
                "pack_unpack_checks",
                "gaussian_ip_preservation",
                "gaussian_d64_scale_ratios",
                "k3v2_k2v3_byte_iso_44B_verified",
                "k1v1_20B_12p8x_verified",
                "all_methods_non_fallback_verified",
                "num_methods_verified",
            }
        )
    else:
        expected_keys = frozenset(
            {
                "rad_mask_hex",
                "fwht_orthogonality_max_err",
                "pack_unpack_checks",
                "gaussian_ip_preservation",
                "k3v2_k2v3_byte_iso_84B_verified",
                "all_methods_non_fallback_verified",
                "num_methods_verified",
            }
        )
    _req_exact_keys(be, expected_keys, where)
    rad = _req_list(be, "rad_mask_hex", where)
    if tuple(rad) != spec.rad_mask_hex:
        _fail("RAD_MASK_MISMATCH", f"{where}.rad_mask_hex mismatch")
    fwht_err = _req_float(be, "fwht_orthogonality_max_err", where, lo=0.0, hi=1.0)
    if fwht_err > 1e-6:
        holds.append(f"{spec.tag}_FWHT_ORTHO_ERR_HIGH")

    packs = _req_dict(be, "pack_unpack_checks", where)
    _req_exact_keys(
        packs, frozenset(spec.pack_bytes.keys()), f"{where}.pack_unpack_checks"
    )
    max_int_err = 0
    for fmt, exp_bytes in spec.pack_bytes.items():
        row = _req_dict(packs, fmt, f"{where}.pack_unpack_checks")
        _req_exact_keys(
            row, frozenset({"packed_bytes_per_row", "max_int_err"}), f"{where}.{fmt}"
        )
        pb = _req_int(row, "packed_bytes_per_row", f"{where}.{fmt}", lo=1)
        ie = _req_int(row, "max_int_err", f"{where}.{fmt}", lo=0)
        if pb != exp_bytes:
            _fail("PACK_BYTES_MISMATCH", f"{where}.{fmt}: {pb} != {exp_bytes}")
        max_int_err = max(max_int_err, ie)
    if max_int_err != 0:
        holds.append(f"{spec.tag}_PACK_UNPACK_NONZERO_ERR")

    gip = _req_dict(be, "gaussian_ip_preservation", where)
    _req_exact_keys(gip, frozenset(_IP_FORMATS), f"{where}.gaussian_ip_preservation")
    for fmt in _IP_FORMATS:
        row = _req_dict(gip, fmt, f"{where}.gaussian_ip_preservation")
        _req_exact_keys(
            row, frozenset({"mean_ip_over_xx", "std_ip_over_xx"}), f"{where}.gip.{fmt}"
        )
        mean_ip = _req_float(
            row, "mean_ip_over_xx", f"{where}.gip.{fmt}", lo=0.0, hi=5.0
        )
        _req_float(row, "std_ip_over_xx", f"{where}.gip.{fmt}", lo=0.0, hi=5.0)
        if fmt.endswith("_uip") and abs(mean_ip - 1.0) > 0.005:
            holds.append(f"{spec.tag}_GAUSSIAN_UIP_BIAS_{fmt.upper()}")

    if spec.is_d64:
        if _req_int(be, "head_dim", where, lo=1) != 64:
            _fail("BAD_SCHEMA", f"{where}.head_dim != 64")
        if _req_int(be, "hadamard_stages", where, lo=1) != 6:
            _fail("BAD_SCHEMA", f"{where}.hadamard_stages != 6")
        if _req_str(be, "rad_mask_seed", where) != spec.rad_mask_seed:
            _fail("RAD_MASK_MISMATCH", f"{where}.rad_mask_seed mismatch")
        if not _req_bool(be, "k3v2_k2v3_byte_iso_44B_verified", where):
            holds.append(f"{spec.tag}_BYTE_ISO_NOT_VERIFIED")
        if not _req_bool(be, "k1v1_20B_12p8x_verified", where):
            holds.append(f"{spec.tag}_K1V1_20B_NOT_VERIFIED")
        gd64 = _req_dict(be, "gaussian_d64_scale_ratios", where)
        _req_exact_keys(gd64, frozenset({"bit1", "bit2", "bit3"}), f"{where}.gd64")
        for bname, theory in (
            ("bit1", THEORY_UIP_L2_1BIT),
            ("bit2", THEORY_UIP_L2_2BIT),
            ("bit3", THEORY_UIP_L2_3BIT),
        ):
            brow = _req_dict(gd64, bname, f"{where}.gd64")
            _check_close(
                f"{where}.gd64.{bname}.theory_ratio",
                _req_float(
                    brow, "theory_ratio", f"{where}.gd64.{bname}", lo=1.0, hi=2.0
                ),
                theory,
                abs_tol=1e-4,
            )
            rm = _req_float(brow, "ratio_mean", f"{where}.gd64.{bname}", lo=1.0, hi=2.0)
            _req_float(brow, "ratio_std", f"{where}.gd64.{bname}", lo=0.0, hi=1.0)
            _req_int(brow, "valid_rows", f"{where}.gd64.{bname}", lo=1)
            if abs(rm - theory) > 0.02:
                holds.append(f"{spec.tag}_GAUSSIAN_D64_RATIO_DRIFT_{bname.upper()}")
    else:
        if not _req_bool(be, "k3v2_k2v3_byte_iso_84B_verified", where):
            holds.append(f"{spec.tag}_BYTE_ISO_NOT_VERIFIED")

    if not _req_bool(be, "all_methods_non_fallback_verified", where):
        holds.append(f"{spec.tag}_FALLBACK_DETECTED")
    if _req_int(be, "num_methods_verified", where, lo=1) != len(_COMMON_22_METHODS):
        _fail("BAD_CATALOG", f"{where}.num_methods_verified != 22")
    return {"fwht_orthogonality_max_err": fwht_err, "max_int_err": max_int_err}


def _validate_runtime_equiv(
    req: Mapping[str, Any], where: str, spec: _ModelSpec, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(
        req,
        frozenset(
            {
                "dual_kv_hook_layer_calls",
                "dual_kv_vs_sequential_q72_k2v3_uip",
                "dual_kv_vs_sequential_q72_k3v2_uip",
                "static_cache_vs_dynamic_10step_max_logit_diff",
                "static_cache_vs_dynamic_10step_exact_token_match",
            }
        ),
        where,
    )
    calls = _req_int(req, "dual_kv_hook_layer_calls", where, lo=1)
    if calls != spec.num_hidden_layers:
        holds.append(f"{spec.tag}_DUAL_KV_HOOK_CALLS_MISMATCH")
    max_kl = 0.0
    min_cos = 1.0
    for key in (
        "dual_kv_vs_sequential_q72_k2v3_uip",
        "dual_kv_vs_sequential_q72_k3v2_uip",
    ):
        blk = _req_dict(req, key, where)
        _req_exact_keys(
            blk, frozenset({"kl", "cos", "top1_pct", "max_abs_diff"}), f"{where}.{key}"
        )
        kl = _req_float(blk, "kl", f"{where}.{key}", lo=0.0, hi=100.0)
        cos = _req_float(blk, "cos", f"{where}.{key}", lo=-1.0, hi=1.0001)
        top1 = _req_float(blk, "top1_pct", f"{where}.{key}", lo=0.0, hi=100.0)
        _req_float(blk, "max_abs_diff", f"{where}.{key}", lo=0.0, hi=100.0)
        max_kl = max(max_kl, kl)
        min_cos = min(min_cos, cos)
        if kl > 1e-3 or cos < 0.9999 or top1 < 100.0:
            holds.append(f"{spec.tag}_DUAL_KV_EQUIV_FAILED")
    static_diff = _req_float(
        req, "static_cache_vs_dynamic_10step_max_logit_diff", where, lo=0.0, hi=100.0
    )
    exact_tok = _req_bool(
        req, "static_cache_vs_dynamic_10step_exact_token_match", where
    )
    if static_diff > 1e-4 or not exact_tok:
        holds.append(f"{spec.tag}_STATIC_CACHE_EQUIV_FAILED")
    return {
        "dual_kv_max_kl": max_kl,
        "dual_kv_min_cos": min_cos,
        "static_cache_max_logit_diff": static_diff,
    }


def _validate_suite0(
    s0: Mapping[str, Any], where: str, spec: _ModelSpec, holds: list[str]
) -> dict[str, Any]:
    if spec.is_d64:
        expected_keys = _S0_TOP_FIELDS_D64
    elif spec.has_k_proj_bias:
        expected_keys = _S0_TOP_FIELDS_BIAS
    else:
        expected_keys = _S0_TOP_FIELDS_D128
    _req_exact_keys(s0, expected_keys, where)
    if spec.is_d64 and _req_int(s0, "head_dim", where, lo=1) != 64:
        _fail("BAD_SCHEMA", f"{where}.head_dim != 64")
    bias_none = _req_bool(s0, "k_proj_bias_all_none", where)
    none_layers = _req_int(s0, "k_proj_bias_none_layers", where, lo=0)
    num_layers = _req_int(s0, "num_layers", where, lo=1)
    q_bias_max = _req_float(s0, "q_proj_bias_max_norm", where, lo=0.0)
    k_bias_max = _req_float(s0, "k_proj_bias_max_norm", where, lo=0.0)
    v_bias_max = _req_float(s0, "v_proj_bias_max_norm", where, lo=0.0)
    seq_len = _req_int(s0, "seq_len_audited", where, lo=1)
    interior = _req_int(s0, "interior_tokens_per_layer", where, lo=1)
    kv_heads = _req_int(s0, "kv_heads", where, lo=1)
    if (
        num_layers != spec.num_hidden_layers
        or kv_heads != spec.num_key_value_heads
        or seq_len != 2048
        or interior != 2044
    ):
        _fail("S0_META_MISMATCH", f"{where}: layer/head/seq metadata mismatch")

    per_layer = _req_list(s0, "per_layer", where)
    if len(per_layer) != num_layers:
        _fail(
            "S0_LAYER_COUNT", f"{where}.per_layer len={len(per_layer)} != {num_layers}"
        )
    layer_dicts: list[dict[str, Any]] = []
    for idx, row in enumerate(per_layer):
        rw = f"{where}.per_layer[{idx}]"
        if not isinstance(row, dict):
            _fail("BAD_TYPE", f"{rw}: expected object")
        if _req_int(row, "layer", rw, lo=0) != idx:
            _fail("S0_LAYER_INDEX", f"{rw}.layer != {idx}")
        _req_float(row, "k_proj_bias_norm", rw, lo=0.0)
        _req_float(row, "k_raw_rms", rw, lo=1e-6)
        _req_float(row, "k_mc_rms", rw, lo=1e-6)
        for sf in _S0_SUMMARY_FIELDS:
            _req_float(row, sf, rw, lo=0.0)
        layer_dicts.append(row)

    # Bottom-up recomputation of all 13 summary blocks from per_layer
    for sf in _S0_SUMMARY_FIELDS:
        blk = _req_dict(s0, sf, where)
        _req_exact_keys(blk, _S0_STAT_KEYS, f"{where}.{sf}")
        vals = [float(r[sf]) for r in layer_dicts]
        _check_close(
            f"{where}.{sf}.mean",
            _req_float(blk, "mean", f"{where}.{sf}"),
            statistics.fmean(vals),
            abs_tol=1e-3,
            rel_tol=1e-3,
        )
        _check_close(
            f"{where}.{sf}.median",
            _req_float(blk, "median", f"{where}.{sf}"),
            statistics.median_high(vals),
            abs_tol=1e-3,
            rel_tol=1e-3,
        )
        _check_close(
            f"{where}.{sf}.min",
            _req_float(blk, "min", f"{where}.{sf}"),
            min(vals),
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
        _check_close(
            f"{where}.{sf}.max",
            _req_float(blk, "max", f"{where}.{sf}"),
            max(vals),
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
        _check_close(
            f"{where}.{sf}.layer0",
            _req_float(blk, "layer0", f"{where}.{sf}"),
            vals[0],
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
        _check_close(
            f"{where}.{sf}.layer_mid",
            _req_float(blk, "layer_mid", f"{where}.{sf}"),
            vals[num_layers // 2],
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
        _check_close(
            f"{where}.{sf}.layer_last",
            _req_float(blk, "layer_last", f"{where}.{sf}"),
            vals[-1],
            abs_tol=1e-4,
            rel_tol=1e-4,
        )

    l0 = layer_dicts[0]
    l0_bias = float(l0["k_proj_bias_norm"])
    l0_raw_rms = float(l0["k_raw_rms"])
    l0_mc_rms = float(l0["k_mc_rms"])
    l0_rms_collapse = l0_raw_rms / l0_mc_rms
    max_layer_bias = max(float(r["k_proj_bias_norm"]) for r in layer_dicts)
    _check_close(
        f"{where}.k_proj_bias_max_norm",
        k_bias_max,
        max_layer_bias,
        abs_tol=1e-3,
        rel_tol=1e-4,
    )

    if spec.has_k_proj_bias:
        if bias_none or none_layers != 0 or k_bias_max < 200.0 or l0_bias < 200.0:
            holds.append(f"{spec.tag}_EXPECTED_L0_K_BIAS_MISSING")
        if l0_rms_collapse < 10.0:
            holds.append(f"{spec.tag}_L0_RMS_COLLAPSE_TOO_SMALL")
        # Validate bias-present extra audit blocks (Qwen2.5-3B E45)
        bias_list_raw = _req_list(s0, "k_proj_bias_norms_all_layers", where)
        if len(bias_list_raw) != num_layers:
            _fail(
                "S0_BIAS_LIST_LEN",
                f"{where}.k_proj_bias_norms_all_layers len != {num_layers}",
            )
        bias_vals = [float(r["k_proj_bias_norm"]) for r in layer_dicts]
        for bidx, bval in enumerate(bias_list_raw):
            if isinstance(bval, bool) or not isinstance(bval, (int, float)):
                _fail("BAD_TYPE", f"{where}.k_proj_bias_norms_all_layers[{bidx}]")
            _check_close(
                f"{where}.k_proj_bias_norms_all_layers[{bidx}]",
                float(bval),
                bias_vals[bidx],
                abs_tol=1e-3,
                rel_tol=1e-4,
            )
        b_l0 = _req_float(s0, "k_proj_bias_layer0_norm", where, lo=0.0)
        b_oth_max = _req_float(s0, "k_proj_bias_others_max_norm", where, lo=0.0)
        b_oth_med = _req_float(s0, "k_proj_bias_others_median_norm", where, lo=1e-6)
        b_ratio = _req_float(s0, "k_proj_bias_layer0_over_others_median", where, lo=0.0)
        _check_close(
            f"{where}.k_proj_bias_layer0_norm",
            b_l0,
            bias_vals[0],
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        _check_close(
            f"{where}.k_proj_bias_others_max_norm",
            b_oth_max,
            max(bias_vals[1:]),
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        _check_close(
            f"{where}.k_proj_bias_others_median_norm",
            b_oth_med,
            statistics.median_high(bias_vals[1:]),
            abs_tol=1e-3,
            rel_tol=1e-4,
        )
        _check_close(
            f"{where}.k_proj_bias_layer0_over_others_median",
            b_ratio,
            b_l0 / b_oth_med,
            abs_tol=1e-2,
            rel_tol=1e-3,
        )
        mc_out_blk = _req_dict(s0, "k_mc_outlier_mean", where)
        _req_exact_keys(mc_out_blk, _S0_STAT_KEYS, f"{where}.k_mc_outlier_mean")
        for sk in _S0_STAT_KEYS:
            _req_float(mc_out_blk, sk, f"{where}.k_mc_outlier_mean", lo=0.0)
        inv = _req_dict(s0, "k_mc_softmax_invariance", where)
        inv_w = f"{where}.k_mc_softmax_invariance"
        _req_exact_keys(inv, _S0_MC_INV_FIELDS, inv_w)
        inv_prefill = _req_int(inv, "prefill_len", inv_w, lo=1)
        inv_queries = _req_int(inv, "eval_queries", inv_w, lo=1)
        if inv_prefill + inv_queries != seq_len:
            _fail(
                "S0_MC_INV_META",
                f"{inv_w}: prefill_len({inv_prefill}) + eval_queries({inv_queries}) != {seq_len}",
            )
        fp32_kl_mean = _req_float(inv, "per_layer_fp32_kl_mean", inv_w, lo=0.0, hi=1e-4)
        fp32_kl_max = _req_float(inv, "per_layer_fp32_kl_max", inv_w, lo=0.0, hi=1e-4)
        if fp32_kl_mean > fp32_kl_max + 1e-12:
            _fail(
                "BAD_RANGE",
                f"{inv_w}: per_layer_fp32_kl_mean={fp32_kl_mean} > max={fp32_kl_max}",
            )
        fp32_cos_mean = _req_float(
            inv, "per_layer_fp32_cos_mean", inv_w, lo=0.9999, hi=1.0001
        )
        fp32_cos_min = _req_float(
            inv, "per_layer_fp32_cos_min", inv_w, lo=0.9999, hi=1.0001
        )
        if fp32_cos_min > fp32_cos_mean + 1e-9:
            _fail(
                "BAD_RANGE",
                f"{inv_w}: per_layer_fp32_cos_min={fp32_cos_min} > mean={fp32_cos_mean}",
            )
        fp16_kl_mean = _req_float(
            inv, "per_layer_fp16_cast_kl_mean", inv_w, lo=0.0, hi=1e-3
        )
        fp16_kl_max = _req_float(
            inv, "per_layer_fp16_cast_kl_max", inv_w, lo=0.0, hi=1e-3
        )
        if fp16_kl_mean > fp16_kl_max + 1e-12:
            _fail(
                "BAD_RANGE",
                f"{inv_w}: per_layer_fp16_cast_kl_mean={fp16_kl_mean} > max={fp16_kl_max}",
            )
        fp16_cos_mean = _req_float(
            inv, "per_layer_fp16_cast_cos_mean", inv_w, lo=0.9999, hi=1.0001
        )
        fp16_cos_min = _req_float(
            inv, "per_layer_fp16_cast_cos_min", inv_w, lo=0.9999, hi=1.0001
        )
        if fp16_cos_min > fp16_cos_mean + 1e-9:
            _fail(
                "BAD_RANGE",
                f"{inv_w}: per_layer_fp16_cast_cos_min={fp16_cos_min} > mean={fp16_cos_mean}",
            )
        l0_fp32 = _req_dict(inv, "layer0_fp32", inv_w)
        _req_exact_keys(l0_fp32, frozenset({"kl", "cos"}), f"{inv_w}.layer0_fp32")
        l0_fp32_kl = _req_float(l0_fp32, "kl", f"{inv_w}.layer0_fp32", lo=0.0, hi=1e-4)
        l0_fp32_cos = _req_float(
            l0_fp32, "cos", f"{inv_w}.layer0_fp32", lo=0.9999, hi=1.0001
        )
        if l0_fp32_kl > fp32_kl_max + 1e-12:
            _fail(
                "BAD_RANGE",
                f"{inv_w}.layer0_fp32.kl={l0_fp32_kl} > per_layer_fp32_kl_max={fp32_kl_max}",
            )
        if l0_fp32_cos < fp32_cos_min - 1e-9:
            _fail(
                "BAD_RANGE",
                f"{inv_w}.layer0_fp32.cos={l0_fp32_cos} < per_layer_fp32_cos_min={fp32_cos_min}",
            )
        l0_fp16 = _req_dict(inv, "layer0_fp16_cast", inv_w)
        _req_exact_keys(l0_fp16, frozenset({"kl", "cos"}), f"{inv_w}.layer0_fp16_cast")
        l0_fp16_kl = _req_float(
            l0_fp16, "kl", f"{inv_w}.layer0_fp16_cast", lo=0.0, hi=1e-3
        )
        l0_fp16_cos = _req_float(
            l0_fp16, "cos", f"{inv_w}.layer0_fp16_cast", lo=0.9999, hi=1.0001
        )
        if l0_fp16_kl > fp16_kl_max + 1e-12:
            _fail(
                "BAD_RANGE",
                f"{inv_w}.layer0_fp16_cast.kl={l0_fp16_kl} > per_layer_fp16_cast_kl_max={fp16_kl_max}",
            )
        if l0_fp16_cos < fp16_cos_min - 1e-9:
            _fail(
                "BAD_RANGE",
                f"{inv_w}.layer0_fp16_cast.cos={l0_fp16_cos} < per_layer_fp16_cast_cos_min={fp16_cos_min}",
            )
        e2e = _req_dict(inv, "e2e_fp16_raw_vs_mc_logits", inv_w)
        _req_exact_keys(
            e2e,
            frozenset({"kl", "cos", "top1_pct", "max_abs_diff"}),
            f"{inv_w}.e2e_fp16_raw_vs_mc_logits",
        )
        e2e_kl = _req_float(e2e, "kl", f"{inv_w}.e2e", lo=0.0, hi=1.0)
        e2e_cos = _req_float(e2e, "cos", f"{inv_w}.e2e", lo=-1.0, hi=1.0001)
        e2e_top1 = _req_float(e2e, "top1_pct", f"{inv_w}.e2e", lo=0.0, hi=100.0)
        _req_float(e2e, "max_abs_diff", f"{inv_w}.e2e", lo=0.0, hi=10.0)
        if e2e_kl > 1e-3 or e2e_cos < 0.9999 or e2e_top1 < 100.0:
            holds.append(f"{spec.tag}_MC_SOFTMAX_INVARIANCE_FAILED")
    else:
        if not bias_none or none_layers != num_layers or k_bias_max != 0.0:
            holds.append(f"{spec.tag}_UNEXPECTED_K_PROJ_BIAS")

    k_raw_kurt = float(s0["k_raw_kurtosis_mean"]["mean"])
    k_mc_kurt = float(s0["k_mc_kurtosis_mean"]["mean"])
    k_rot_kurt = float(s0["k_mc_rot_kurtosis_mean"]["mean"])
    v_raw_kurt = float(s0["v_raw_kurtosis_mean"]["mean"])
    v_rot_kurt = float(s0["v_rot_kurtosis_mean"]["mean"])
    if not (2.7 <= k_rot_kurt <= 3.2 and k_rot_kurt < k_raw_kurt):
        holds.append(f"{spec.tag}_K_KURTOSIS_COLLAPSE_FAILED")
    if not (2.7 <= v_rot_kurt <= 3.2 and v_rot_kurt < v_raw_kurt):
        holds.append(f"{spec.tag}_V_KURTOSIS_COLLAPSE_FAILED")

    expected_rows = num_layers * kv_heads * (interior // 4)
    pooled_mc = _req_dict(s0, "pooled_k_mc_rot_scale_ratios", where)
    pooled_raw = _req_dict(s0, "pooled_k_raw_rot_scale_ratios", where)
    _req_exact_keys(
        pooled_mc, frozenset({"bit1", "bit2", "bit3"}), f"{where}.pooled_mc"
    )
    _req_exact_keys(
        pooled_raw, frozenset({"bit1", "bit2", "bit3"}), f"{where}.pooled_raw"
    )
    mc_ratios: dict[str, float] = {}
    for bname, theory, tol in (
        ("bit1", THEORY_UIP_L2_1BIT, 0.02),
        ("bit2", THEORY_UIP_L2_2BIT, 0.01),
        ("bit3", THEORY_UIP_L2_3BIT, 0.01),
    ):
        brow = _req_dict(pooled_mc, bname, f"{where}.pooled_mc")
        r_mean = _req_float(
            brow, "ratio_mean", f"{where}.pooled_mc.{bname}", lo=1.0, hi=2.0
        )
        _req_float(brow, "ratio_std", f"{where}.pooled_mc.{bname}", lo=0.0, hi=1.0)
        vr = _req_int(brow, "valid_rows", f"{where}.pooled_mc.{bname}", lo=1)
        if vr != expected_rows:
            _fail(
                "S0_POOLED_ROWS_MISMATCH",
                f"{where}.pooled_mc.{bname}.valid_rows={vr} != {expected_rows}",
            )
        if abs(r_mean - theory) > tol:
            holds.append(f"{spec.tag}_POOLED_RATIO_DRIFT_{bname.upper()}")
        mc_ratios[bname] = r_mean
        rrow = _req_dict(pooled_raw, bname, f"{where}.pooled_raw")
        _req_float(rrow, "ratio_mean", f"{where}.pooled_raw.{bname}", lo=1.0, hi=2.5)
        if (
            _req_int(rrow, "valid_rows", f"{where}.pooled_raw.{bname}", lo=1)
            != expected_rows
        ):
            _fail(
                "S0_POOLED_ROWS_MISMATCH", f"{where}.pooled_raw.{bname} rows mismatch"
            )

    return {
        "k_proj_bias_all_none": bias_none,
        "q_proj_bias_max_norm": q_bias_max,
        "k_proj_bias_max_norm": k_bias_max,
        "v_proj_bias_max_norm": v_bias_max,
        "l0_k_proj_bias_norm": l0_bias,
        "l0_k_mean_vec_norm": float(l0["k_mean_vec_norm"]),
        "l0_k_raw_rms": l0_raw_rms,
        "l0_k_mc_rms": l0_mc_rms,
        "l0_rms_collapse_x": l0_rms_collapse,
        "k_raw_kurtosis_mean": k_raw_kurt,
        "k_mc_kurtosis_mean": k_mc_kurt,
        "k_mc_rot_kurtosis_mean": k_rot_kurt,
        "v_raw_kurtosis_mean": v_raw_kurt,
        "v_rot_kurtosis_mean": v_rot_kurt,
        "pooled_k_mc_rot_ratio_bit1": mc_ratios["bit1"],
        "pooled_k_mc_rot_ratio_bit2": mc_ratios["bit2"],
        "pooled_k_mc_rot_ratio_bit3": mc_ratios["bit3"],
    }


def _validate_suite1(
    s1: Mapping[str, Any],
    where: str,
    spec: _ModelSpec,
    catalog: Mapping[str, dict[str, Any]],
    holds: list[str],
) -> dict[str, Any]:
    _req_exact_keys(
        s1,
        frozenset(
            {
                "num_windows",
                "prefill_len",
                "eval_tokens_per_window",
                "total_eval_tokens",
                "non_overlapping_verified",
                "window_stride_tokens",
                "window_starts",
                "window_sha256_prefixes",
                "bootstrap_resamples",
                "elapsed_s",
                "methods",
                "paired_contrasts",
            }
        ),
        where,
    )
    n_win = _req_int(s1, "num_windows", where, lo=1)
    prefill = _req_int(s1, "prefill_len", where, lo=1)
    eval_tok = _req_int(s1, "eval_tokens_per_window", where, lo=1)
    total_tok = _req_int(s1, "total_eval_tokens", where, lo=1)
    non_ov = _req_bool(s1, "non_overlapping_verified", where)
    stride = _req_int(s1, "window_stride_tokens", where, lo=1)
    starts = _req_list(s1, "window_starts", where)
    prefixes = _req_list(s1, "window_sha256_prefixes", where)
    boot = _req_int(s1, "bootstrap_resamples", where, lo=100)
    _req_float(s1, "elapsed_s", where, lo=0.0)

    if (
        n_win != 16
        or prefill != 1792
        or eval_tok != 256
        or total_tok != n_win * eval_tok
        or not non_ov
        or boot != 10000
    ):
        _fail("S1_META_MISMATCH", f"{where}: unexpected window/bootstrap config")
    if len(starts) != n_win or len(prefixes) != n_win:
        _fail("S1_WINDOW_LEN", f"{where}: starts/prefixes length != {n_win}")
    prev_start = -1
    for idx, st in enumerate(starts):
        if isinstance(st, bool) or not isinstance(st, int) or st < 0:
            _fail("BAD_TYPE", f"{where}.window_starts[{idx}]")
        if prev_start >= 0 and st - prev_start < prefill + eval_tok:
            _fail("S1_OVERLAP", f"{where}: windows {idx - 1} and {idx} overlap")
        if prev_start >= 0 and st - prev_start != stride:
            _fail("S1_STRIDE", f"{where}: inconsistent stride at {idx}")
        prev_start = st
    for idx, pfx in enumerate(prefixes):
        if not isinstance(pfx, str) or _SHA_PREFIX_RE.fullmatch(pfx) is None:
            _fail("BAD_DIGEST", f"{where}.window_sha256_prefixes[{idx}]")

    methods = _req_dict(s1, "methods", where)
    _req_exact_keys(methods, frozenset(_COMMON_22_METHODS), f"{where}.methods")
    fp16_row = _req_dict(methods, "fp16_ref", f"{where}.methods")
    fp16_nll = _req_float(
        fp16_row, "nll_mean", f"{where}.methods.fp16_ref", lo=0.1, hi=20.0
    )
    fp16_ppl = _req_float(fp16_row, "ppl", f"{where}.methods.fp16_ref", lo=1.0, hi=1e6)

    per_win_map: dict[str, list[float]] = {}
    parsed_m: dict[str, dict[str, float]] = {}
    method_keys = frozenset(
        {
            "bytes_per_kv",
            "effective_bytes_per_kv_at_1920",
            "use_mc",
            "sink_tokens",
            "recent_window",
            "nll_mean",
            "ppl",
            "delta_ppl_vs_fp16",
            "ppl_ratio_vs_fp16",
            "delta_nll_vs_fp16",
            "kl_div_mean",
            "top1_agree_pct",
            "top5_agree_pct",
            "delta_nll_vs_fp16_window_ci95",
            "delta_nll_vs_fp16_token_ci95",
            "kl_div_window_ci95",
            "top1_agree_window_ci95",
            "per_window_nll",
        }
    )
    for mname in _COMMON_22_METHODS:
        mw = f"{where}.methods.{mname}"
        row = _req_dict(methods, mname, f"{where}.methods")
        _req_exact_keys(row, method_keys, mw)
        cat = catalog[mname]
        b_kv = _req_int(row, "bytes_per_kv", mw, lo=0)
        if b_kv != cat["bytes_per_kv"]:
            _fail("S1_CATALOG_MISMATCH", f"{mw}.bytes_per_kv")
        if _req_bool(row, "use_mc", mw) != cat["use_mc"]:
            _fail("S1_CATALOG_MISMATCH", f"{mw}.use_mc")
        sink = _req_int(row, "sink_tokens", mw, lo=0)
        recent = _req_int(row, "recent_window", mw, lo=0)
        if sink != cat["sink_tokens"] or recent != cat["recent_window"]:
            _fail("S1_CATALOG_MISMATCH", f"{mw}.sink/recent")
        eff1920 = _req_float(
            row, "effective_bytes_per_kv_at_1920", mw, lo=0.0, hi=1024.0
        )
        _check_close(
            f"{mw}.effective_bytes_per_kv_at_1920",
            eff1920,
            _effective_bytes(b_kv, spec.fp16_bytes, sink, recent, 1920),
            abs_tol=0.05,
        )
        pw_raw = _req_list(row, "per_window_nll", mw)
        if len(pw_raw) != n_win:
            _fail("S1_WINDOW_LEN", f"{mw}.per_window_nll len != {n_win}")
        pw: list[float] = []
        for widx, val in enumerate(pw_raw):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                _fail("BAD_TYPE", f"{mw}.per_window_nll[{widx}]")
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.0:
                _fail("BAD_RANGE", f"{mw}.per_window_nll[{widx}]={fv}")
            pw.append(fv)
        per_win_map[mname] = pw

        nll_mean = _req_float(row, "nll_mean", mw, lo=0.0, hi=50.0)
        ppl = _req_float(row, "ppl", mw, lo=1.0, hi=1e12)
        dppl = _req_float(row, "delta_ppl_vs_fp16", mw, lo=-1e6, hi=1e12)
        ppl_ratio = _req_float(row, "ppl_ratio_vs_fp16", mw, lo=0.0, hi=1e9)
        dnll = _req_float(row, "delta_nll_vs_fp16", mw, lo=-10.0, hi=50.0)
        kl = _req_float(row, "kl_div_mean", mw, lo=0.0, hi=100.0)
        top1 = _req_float(row, "top1_agree_pct", mw, lo=0.0, hi=100.0)
        top5 = _req_float(row, "top5_agree_pct", mw, lo=0.0, hi=100.0)
        if top5 + 1e-6 < top1:
            _fail("S1_TOP5_LT_TOP1", f"{mw}: top5={top5} < top1={top1}")
        ci_pairs: dict[str, tuple[float, float]] = {}
        for ci_key in (
            "delta_nll_vs_fp16_window_ci95",
            "delta_nll_vs_fp16_token_ci95",
            "kl_div_window_ci95",
            "top1_agree_window_ci95",
        ):
            ci_pairs[ci_key] = _check_ci_pair(row[ci_key], f"{mw}.{ci_key}")
        if mname == "fp16_ref":
            if dnll != 0.0:
                _fail("S1_FP16_IDENTITY", f"{mw}.delta_nll_vs_fp16={dnll} != 0.0")
            if dppl != 0.0:
                _fail("S1_FP16_IDENTITY", f"{mw}.delta_ppl_vs_fp16={dppl} != 0.0")
            if ppl_ratio != 1.0:
                _fail(
                    "S1_FP16_IDENTITY",
                    f"{mw}.ppl_ratio_vs_fp16={ppl_ratio} != 1.0",
                )
            if kl != 0.0:
                _fail("S1_FP16_IDENTITY", f"{mw}.kl_div_mean={kl} != 0.0")
            if top1 != 100.0:
                _fail("S1_FP16_IDENTITY", f"{mw}.top1_agree_pct={top1} != 100.0")
            if top5 != 100.0:
                _fail("S1_FP16_IDENTITY", f"{mw}.top5_agree_pct={top5} != 100.0")
            if (
                ci_pairs["delta_nll_vs_fp16_window_ci95"] != (0.0, 0.0)
                or ci_pairs["delta_nll_vs_fp16_token_ci95"] != (0.0, 0.0)
                or ci_pairs["kl_div_window_ci95"] != (0.0, 0.0)
                or ci_pairs["top1_agree_window_ci95"] != (100.0, 100.0)
            ):
                _fail(
                    "S1_FP16_IDENTITY",
                    f"{mw}: fp16_ref CI bounds must be exact identity",
                )

        calc_nll = statistics.fmean(pw)
        _check_close(f"{mw}.nll_mean", nll_mean, calc_nll, abs_tol=2e-4, rel_tol=1e-4)
        _check_close(f"{mw}.ppl", ppl, math.exp(calc_nll), abs_tol=5e-3, rel_tol=2e-4)
        _check_close(
            f"{mw}.delta_nll_vs_fp16",
            dnll,
            nll_mean - fp16_nll,
            abs_tol=2e-4,
            rel_tol=1e-3,
        )
        _check_close(
            f"{mw}.delta_ppl_vs_fp16", dppl, ppl - fp16_ppl, abs_tol=5e-2, rel_tol=5e-4
        )
        _check_close(
            f"{mw}.ppl_ratio_vs_fp16",
            ppl_ratio,
            ppl / fp16_ppl,
            abs_tol=1e-3,
            rel_tol=5e-4,
        )
        parsed_m[mname] = {
            "nll_mean": nll_mean,
            "ppl": ppl,
            "kl": kl,
            "top1": top1,
            "top5": top5,
        }

    # Bottom-up verification of all 19 paired contrasts
    contrasts = _req_dict(s1, "paired_contrasts", where)
    expected_c = _expected_s1_contrasts(spec.iso_tag)
    _req_exact_keys(
        contrasts, frozenset(expected_c.keys()), f"{where}.paired_contrasts"
    )
    c_fields = frozenset(
        {
            "arm_a",
            "arm_b",
            "delta_nll_a_minus_b",
            "window_boot_ci95",
            "window_p_boot_two_sided",
            "window_ci95_verdict",
            "window_wins_a_of_16",
            "token_boot_ci95",
            "token_p_boot_two_sided",
            "token_ci95_verdict",
        }
    )
    parsed_c: dict[str, dict[str, Any]] = {}
    for cname, (exp_a, exp_b) in expected_c.items():
        cw = f"{where}.paired_contrasts.{cname}"
        crow = _req_dict(contrasts, cname, f"{where}.paired_contrasts")
        _req_exact_keys(crow, c_fields, cw)
        arm_a = _req_str(crow, "arm_a", cw)
        arm_b = _req_str(crow, "arm_b", cw)
        if arm_a != exp_a or arm_b != exp_b:
            _fail("S1_CONTRAST_ARMS", f"{cw}: ({arm_a}, {arm_b}) != ({exp_a}, {exp_b})")
        dnll_ab = _req_float(crow, "delta_nll_a_minus_b", cw, lo=-50.0, hi=50.0)
        diffs = [
            a - b for a, b in zip(per_win_map[arm_a], per_win_map[arm_b], strict=True)
        ]
        _check_close(
            f"{cw}.delta_nll_a_minus_b",
            dnll_ab,
            statistics.fmean(diffs),
            abs_tol=2e-4,
            rel_tol=1e-3,
        )
        wins = _req_int(crow, "window_wins_a_of_16", cw, lo=0, hi=n_win)
        calc_wins = sum(1 for d in diffs if d < 0.0)
        if wins != calc_wins:
            _fail("S1_WINS_MISMATCH", f"{cw}: recorded={wins} != computed={calc_wins}")
        w_lo, w_hi = _check_ci_pair(crow["window_boot_ci95"], f"{cw}.window_boot_ci95")
        t_lo, t_hi = _check_ci_pair(crow["token_boot_ci95"], f"{cw}.token_boot_ci95")
        w_p = _req_float(crow, "window_p_boot_two_sided", cw, lo=0.0, hi=1.0)
        t_p = _req_float(crow, "token_p_boot_two_sided", cw, lo=0.0, hi=1.0)
        w_v = _req_str(crow, "window_ci95_verdict", cw)
        t_v = _req_str(crow, "token_ci95_verdict", cw)
        diff_min = min(diffs)
        diff_max = max(diffs)
        win_tol = max(1e-5, 1e-5 * max(abs(diff_min), abs(diff_max), abs(dnll_ab)))
        if w_lo < diff_min - win_tol or w_hi > diff_max + win_tol:
            _fail(
                "S1_CI_POINT_MISMATCH",
                f"{cw}.window_boot_ci95=[{w_lo}, {w_hi}] outside per-window range "
                f"[{diff_min}, {diff_max}]",
            )
        ci_tol = 1e-12
        for lbl, lo_v, hi_v, verd in (
            ("window", w_lo, w_hi, w_v),
            ("token", t_lo, t_hi, t_v),
        ):
            if not (lo_v - ci_tol <= dnll_ab <= hi_v + ci_tol):
                _fail(
                    "S1_CI_POINT_MISMATCH",
                    f"{cw}.{lbl}: delta_nll_a_minus_b={dnll_ab} outside CI "
                    f"[{lo_v}, {hi_v}]",
                )
            exp_v = (
                "A_BETTER"
                if hi_v < 0.0
                else ("B_BETTER" if lo_v > 0.0 else "CI_CROSSES_ZERO")
            )
            if verd != exp_v:
                _fail("S1_VERDICT_MISMATCH", f"{cw}.{lbl}: {verd!r} != {exp_v!r}")
            if (verd == "A_BETTER" and dnll_ab >= 0.0) or (
                verd == "B_BETTER" and dnll_ab <= 0.0
            ):
                _fail(
                    "S1_CI_POINT_MISMATCH",
                    f"{cw}.{lbl}: verdict={verd!r} contradicts delta_nll_a_minus_b={dnll_ab}",
                )
        parsed_c[cname] = {
            "delta_nll": dnll_ab,
            "window_wins_a": wins,
            "window_p": w_p,
            "window_verdict": w_v,
            "token_p": t_p,
            "token_verdict": t_v,
        }

    # Scientific gates for Suite 1
    neg_zero_ppl = parsed_m["neg_ctrl_zero_kv"]["ppl"]
    if neg_zero_ppl <= 100.0 * fp16_ppl:
        holds.append(f"{spec.tag}_NEG_CTRL_ZERO_KV_DID_NOT_EXPLODE")

    for denom_arm in (
        "e39_fwht_k4v4_l2__s0r0",
        "e39_fwht_k4v4_l2",
        "e41_k3v2_uip",
        "e41_k3v2_l2",
        "e41_k3v2_uip__s0r0",
    ):
        if parsed_m[denom_arm]["kl"] <= 0.0:
            _fail(
                "BAD_RANGE",
                f"{where}.methods.{denom_arm}.kl_div_mean must be positive",
            )

    rot_s0r0_kl_ratio = (
        parsed_m["unrot_k4v4_asym__s0r0"]["kl"]
        / parsed_m["e39_fwht_k4v4_l2__s0r0"]["kl"]
    )
    if (
        rot_s0r0_kl_ratio <= 1.5
        or parsed_c["s0r0_rot_k4v4_fwht_vs_unrot"]["window_verdict"] != "A_BETTER"
    ):
        holds.append(f"{spec.tag}_ROTATION_4BIT_S0R0_FAILED")

    mc_s0r0_kl_ratio = (
        parsed_m["e39_fwht_k4v4_l2_nomc__s0r0"]["kl"]
        / parsed_m["e39_fwht_k4v4_l2__s0r0"]["kl"]
    )
    mc_s4r64_kl_ratio = (
        parsed_m["e39_fwht_k4v4_l2_nomc"]["kl"] / parsed_m["e39_fwht_k4v4_l2"]["kl"]
    )
    if mc_s0r0_kl_ratio <= 1.0 or mc_s4r64_kl_ratio <= 1.0:
        holds.append(f"{spec.tag}_MC_4BIT_KL_DID_NOT_IMPROVE")
    if spec.has_k_proj_bias:
        if mc_s0r0_kl_ratio < 80.0 or mc_s4r64_kl_ratio < 130.0:
            holds.append(f"{spec.tag}_BIAS_MODEL_MC_KL_RATIO_BELOW_THRESHOLD")
        if parsed_c["s0r0_k4v4_mc_vs_nomc"]["window_wins_a"] != n_win:
            holds.append(f"{spec.tag}_BIAS_MODEL_MC_S0R0_NOT_UNANIMOUS")
        if parsed_c["s4r64_k4v4_mc_vs_nomc"]["window_wins_a"] != n_win:
            holds.append(f"{spec.tag}_BIAS_MODEL_MC_S4R64_NOT_UNANIMOUS")

    k3v2_uip = parsed_m["e41_k3v2_uip"]
    k2v3_uip = parsed_m["e41_k2v3_uip"]
    k3v2_l2 = parsed_m["e41_k3v2_l2"]
    k2v3_mmse = parsed_m["e41_k2v3_mmse"]
    iso_uip_kl_ratio = k2v3_uip["kl"] / k3v2_uip["kl"]
    iso_mmse_kl_ratio = k2v3_mmse["kl"] / k3v2_l2["kl"]
    iso_s0r0_kl_ratio = (
        parsed_m["e41_k2v3_uip__s0r0"]["kl"] / parsed_m["e41_k3v2_uip__s0r0"]["kl"]
    )
    if (
        k3v2_uip["ppl"] >= k2v3_uip["ppl"]
        or k3v2_uip["kl"] >= k2v3_uip["kl"]
        or k3v2_l2["ppl"] >= k2v3_mmse["ppl"]
        or k3v2_l2["kl"] >= k2v3_mmse["kl"]
        or iso_s0r0_kl_ratio <= 1.5
    ):
        holds.append(f"{spec.tag}_K3V2_DID_NOT_BEAT_K2V3")

    k1_l2 = parsed_m["e42_k1v1_l2"]
    k1_l2_c = parsed_m["e42_k1v1_l2_c"]
    k1_uip = parsed_m["e42_k1v1_uip"]
    if spec.is_d64:
        # Honest D=64 1-bit perplexity explosion check (E46 negative result)
        if (
            k1_uip["ppl"] < 100.0
            or k1_l2_c["ppl"] < 100.0
            or k1_uip["ppl"] <= 5.0 * k1_l2["ppl"]
        ):
            holds.append(f"{spec.tag}_D64_1BIT_EXPLOSION_BOUND_FAILED")
        if parsed_c["s4r64_k1v1_uip_vs_l2"]["window_verdict"] != "B_BETTER":
            holds.append(f"{spec.tag}_D64_1BIT_UIP_REGRESSION_EXPECTED")
    else:
        if k1_uip["ppl"] >= k1_l2["ppl"]:
            holds.append(f"{spec.tag}_D128_1BIT_UIP_PPL_DID_NOT_BEAT_L2")

    return {
        "suite1_windows": n_win,
        "suite1_total_eval_tokens": total_tok,
        "k3v2_uip_bytes_per_kv": int(catalog["e41_k3v2_uip"]["bytes_per_kv"]),
        "fp16_ppl": fp16_ppl,
        "neg_zero_ppl": neg_zero_ppl,
        "unrot_k4v4_s0r0_ppl": parsed_m["unrot_k4v4_asym__s0r0"]["ppl"],
        "fwht_k4v4_s0r0_ppl": parsed_m["e39_fwht_k4v4_l2__s0r0"]["ppl"],
        "fwht_k4v4_nomc_s0r0_ppl": parsed_m["e39_fwht_k4v4_l2_nomc__s0r0"]["ppl"],
        "fwht_k4v4_nomc_s4r64_ppl": parsed_m["e39_fwht_k4v4_l2_nomc"]["ppl"],
        "fwht_k4v4_s4r64_ppl": parsed_m["e39_fwht_k4v4_l2"]["ppl"],
        "rot_s0r0_kl_ratio_x": rot_s0r0_kl_ratio,
        "mc_4bit_s0r0_kl_ratio_x": mc_s0r0_kl_ratio,
        "mc_4bit_s4r64_kl_ratio_x": mc_s4r64_kl_ratio,
        "k3v2_uip_ppl": k3v2_uip["ppl"],
        "k3v2_uip_kl": k3v2_uip["kl"],
        "k3v2_uip_top1_pct": k3v2_uip["top1"],
        "k2v3_uip_ppl": k2v3_uip["ppl"],
        "k2v3_uip_kl": k2v3_uip["kl"],
        "k2v3_uip_top1_pct": k2v3_uip["top1"],
        "iso_k2v3_over_k3v2_uip_kl_x": iso_uip_kl_ratio,
        "iso_k2v3_over_k3v2_mmse_kl_x": iso_mmse_kl_ratio,
        "iso_k2v3_over_k3v2_s0r0_uip_kl_x": iso_s0r0_kl_ratio,
        "k2v2_uip_ppl": parsed_m["e41_k2v2_uip"]["ppl"],
        "k2v2_mmse_ppl": parsed_m["e41_k2v2_mmse"]["ppl"],
        "k1v1_l2_ppl": k1_l2["ppl"],
        "k1v1_l2_kl": k1_l2["kl"],
        "k1v1_l2_c_ppl": k1_l2_c["ppl"],
        "k1v1_l2_c_kl": k1_l2_c["kl"],
        "k1v1_uip_ppl": k1_uip["ppl"],
        "k1v1_uip_kl": k1_uip["kl"],
    }


def _validate_suite2(
    s2: Mapping[str, Any],
    where: str,
    spec: _ModelSpec,
    catalog: Mapping[str, dict[str, Any]],
    holds: list[str],
) -> dict[str, Any]:
    _req_exact_keys(
        s2,
        frozenset(
            {
                "profile_single_trial_s",
                "trials_per_length",
                "total_trials_per_arm",
                "max_new_tokens",
                "batch_sizes_by_length",
                "arms",
                "contexts",
                "combined_all_trials",
                "paired_mcnemar_tests",
            }
        ),
        where,
    )
    tpl = _req_int(s2, "trials_per_length", where, lo=1)
    total_arm = _req_int(s2, "total_trials_per_arm", where, lo=1)
    max_tok = _req_int(s2, "max_new_tokens", where, lo=1)
    if tpl != 30 or total_arm != 60 or max_tok != 10:
        _fail("S2_META_MISMATCH", f"{where}: unexpected trials/max_new_tokens")
    _req_dict(s2, "profile_single_trial_s", where)
    _req_dict(s2, "batch_sizes_by_length", where)
    arms_raw = _req_list(s2, "arms", where)
    if tuple(arms_raw) != spec.niah_arms:
        _fail("S2_ARMS_MISMATCH", f"{where}.arms mismatch for {spec.tag}")

    contexts = _req_dict(s2, "contexts", where)
    _req_exact_keys(contexts, frozenset({"4096", "8192"}), f"{where}.contexts")
    ctx_keys = frozenset(
        {
            "seq_len",
            "num_trials",
            "elapsed_s",
            "needle_bounds_verified_all_inside_quant_region",
            "min_needle_start",
            "max_needle_end",
            "min_tokens_after_needle",
            "prompt_sha256_prefixes",
            "methods",
        }
    )
    arm_keys = frozenset(
        {
            "bytes_per_kv",
            "effective_bytes_per_kv",
            "use_mc",
            "sink_tokens",
            "recent_window",
            "exact_matches",
            "total",
            "exact_match_rate",
            "wilson_ci95",
            "substring_matches",
            "per_trial_exact",
            "failed_trials",
        }
    )
    ft_keys = frozenset({"trial_idx", "depth_pct", "passkey", "extracted"})

    per_ctx_exact: dict[str, dict[str, list[int]]] = {}
    per_ctx_counts: dict[str, dict[str, int]] = {}
    for ctx_str in ("4096", "8192"):
        cw = f"{where}.contexts.{ctx_str}"
        cblk = _req_dict(contexts, ctx_str, f"{where}.contexts")
        _req_exact_keys(cblk, ctx_keys, cw)
        seq_len = _req_int(cblk, "seq_len", cw, lo=1)
        nt = _req_int(cblk, "num_trials", cw, lo=1)
        _req_float(cblk, "elapsed_s", cw, lo=0.0)
        bounds_ok = _req_bool(
            cblk, "needle_bounds_verified_all_inside_quant_region", cw
        )
        min_start = _req_int(cblk, "min_needle_start", cw, lo=0)
        max_end = _req_int(cblk, "max_needle_end", cw, lo=1)
        min_after = _req_int(cblk, "min_tokens_after_needle", cw, lo=0)
        pfxs = _req_list(cblk, "prompt_sha256_prefixes", cw)
        if seq_len != int(ctx_str) or nt != tpl or len(pfxs) != tpl:
            _fail("S2_CTX_META", f"{cw}: seq_len/num_trials mismatch")
        if not bounds_ok or min_start < 4 or min_after < 64 or max_end >= seq_len:
            holds.append(f"{spec.tag}_NIAH_{ctx_str}_NEEDLE_OUTSIDE_QUANT_REGION")
        for idx, pfx in enumerate(pfxs):
            if not isinstance(pfx, str) or _SHA_PREFIX_RE.fullmatch(pfx) is None:
                _fail("BAD_DIGEST", f"{cw}.prompt_sha256_prefixes[{idx}]")

        cmethods = _req_dict(cblk, "methods", cw)
        _req_exact_keys(cmethods, frozenset(spec.niah_arms), f"{cw}.methods")
        per_ctx_exact[ctx_str] = {}
        per_ctx_counts[ctx_str] = {}
        for arm in spec.niah_arms:
            aw = f"{cw}.methods.{arm}"
            arow = _req_dict(cmethods, arm, f"{cw}.methods")
            _req_exact_keys(arow, arm_keys, aw)
            cat = catalog[arm]
            b_kv = _req_int(arow, "bytes_per_kv", aw, lo=0)
            sink = _req_int(arow, "sink_tokens", aw, lo=0)
            recent = _req_int(arow, "recent_window", aw, lo=0)
            if (
                b_kv != cat["bytes_per_kv"]
                or _req_bool(arow, "use_mc", aw) != cat["use_mc"]
                or sink != cat["sink_tokens"]
                or recent != cat["recent_window"]
            ):
                _fail("S2_CATALOG_MISMATCH", aw)
            _check_close(
                f"{aw}.effective_bytes_per_kv",
                _req_float(arow, "effective_bytes_per_kv", aw, lo=0.0, hi=1024.0),
                _effective_bytes(b_kv, spec.fp16_bytes, sink, recent, seq_len),
                abs_tol=0.05,
            )
            em = _req_int(arow, "exact_matches", aw, lo=0, hi=tpl)
            tot = _req_int(arow, "total", aw, lo=1)
            if tot != tpl:
                _fail("S2_TOTAL_MISMATCH", f"{aw}.total={tot} != {tpl}")
            rate = _req_float(arow, "exact_match_rate", aw, lo=0.0, hi=1.0)
            _check_close(f"{aw}.exact_match_rate", rate, em / float(tot), abs_tol=1e-4)
            wlo, whi = _check_ci_pair(arow["wilson_ci95"], f"{aw}.wilson_ci95")
            calc_lo, calc_hi = wilson_ci95(em, tot)
            _check_close(f"{aw}.wilson_ci95[0]", wlo, calc_lo, abs_tol=1e-4)
            _check_close(f"{aw}.wilson_ci95[1]", whi, calc_hi, abs_tol=1e-4)
            sub_m = _req_int(arow, "substring_matches", aw, lo=em, hi=tpl)
            _ = sub_m

            pte_raw = _req_list(arow, "per_trial_exact", aw)
            if len(pte_raw) != tpl:
                _fail("S2_PTE_LEN", f"{aw}.per_trial_exact len != {tpl}")
            pte: list[int] = []
            for tidx, val in enumerate(pte_raw):
                if (
                    isinstance(val, bool)
                    or not isinstance(val, int)
                    or val not in (0, 1)
                ):
                    _fail("BAD_TYPE", f"{aw}.per_trial_exact[{tidx}] must be 0 or 1")
                pte.append(val)
            if sum(pte) != em:
                _fail(
                    "S2_EXACT_SUM_MISMATCH",
                    f"{aw}: sum(per_trial_exact)={sum(pte)} != {em}",
                )
            ft_raw = _req_list(arow, "failed_trials", aw)
            if len(ft_raw) != min(15, tpl - em):
                _fail("S2_FAILED_LEN", f"{aw}.failed_trials len={len(ft_raw)}")
            for fidx, ft in enumerate(ft_raw):
                fw = f"{aw}.failed_trials[{fidx}]"
                if not isinstance(ft, dict):
                    _fail("BAD_TYPE", f"{fw}: expected object")
                _req_exact_keys(ft, ft_keys, fw)
                t_i = _req_int(ft, "trial_idx", fw, lo=0, hi=tpl - 1)
                _req_float(ft, "depth_pct", fw, lo=0.0, hi=100.0)
                _req_str(ft, "passkey", fw)
                ext = ft.get("extracted")
                if ext is not None and not isinstance(ext, str):
                    _fail("BAD_TYPE", f"{fw}.extracted: expected str or null")
                if pte[t_i] != 0:
                    _fail(
                        "S2_FAILED_TRIAL_CONTRADICTION",
                        f"{fw}: trial {t_i} marked exact",
                    )
            per_ctx_exact[ctx_str][arm] = pte
            per_ctx_counts[ctx_str][arm] = em

    # Combined all trials bottom-up check
    combined = _req_dict(s2, "combined_all_trials", where)
    _req_exact_keys(combined, frozenset(spec.niah_arms), f"{where}.combined_all_trials")
    comb_keys = frozenset(
        {"bytes_per_kv", "exact_matches", "total", "exact_match_rate", "wilson_ci95"}
    )
    comb_counts: dict[str, int] = {}
    for arm in spec.niah_arms:
        aw = f"{where}.combined_all_trials.{arm}"
        row = _req_dict(combined, arm, f"{where}.combined_all_trials")
        _req_exact_keys(row, comb_keys, aw)
        if _req_int(row, "bytes_per_kv", aw, lo=0) != catalog[arm]["bytes_per_kv"]:
            _fail("S2_COMB_BYTES", aw)
        em = _req_int(row, "exact_matches", aw, lo=0, hi=total_arm)
        tot = _req_int(row, "total", aw, lo=1)
        calc_em = per_ctx_counts["4096"][arm] + per_ctx_counts["8192"][arm]
        if tot != total_arm or em != calc_em:
            _fail("S2_COMB_SUM", f"{aw}: {em}/{tot} != {calc_em}/{total_arm}")
        rate = _req_float(row, "exact_match_rate", aw, lo=0.0, hi=1.0)
        _check_close(f"{aw}.exact_match_rate", rate, em / float(tot), abs_tol=1e-4)
        wlo, whi = _check_ci_pair(row["wilson_ci95"], f"{aw}.wilson_ci95")
        calc_lo, calc_hi = wilson_ci95(em, tot)
        _check_close(f"{aw}.wilson_ci95[0]", wlo, calc_lo, abs_tol=1e-4)
        _check_close(f"{aw}.wilson_ci95[1]", whi, calc_hi, abs_tol=1e-4)
        comb_counts[arm] = em

    # Paired McNemar tests bottom-up check
    mcnemar = _req_dict(s2, "paired_mcnemar_tests", where)
    exp_mc = _expected_mcnemar_arms(spec)
    _req_exact_keys(mcnemar, frozenset(exp_mc.keys()), f"{where}.paired_mcnemar_tests")
    mc_block_keys = frozenset(
        {
            "a_only_wins",
            "b_only_wins",
            "both_pass",
            "both_fail",
            "discordant_total",
            "p_mcnemar_exact_two_sided",
        }
    )
    mcnemar_p: dict[str, float] = {}
    for kname, (exp_a, exp_b) in exp_mc.items():
        mw = f"{where}.paired_mcnemar_tests.{kname}"
        mrow = _req_dict(mcnemar, kname, f"{where}.paired_mcnemar_tests")
        _req_exact_keys(
            mrow, frozenset({"arm_a", "arm_b", "combined", "at_4096", "at_8192"}), mw
        )
        arm_a = _req_str(mrow, "arm_a", mw)
        arm_b = _req_str(mrow, "arm_b", mw)
        if arm_a != exp_a or arm_b != exp_b:
            _fail("S2_MCNEMAR_ARMS", f"{mw}: ({arm_a}, {arm_b}) != ({exp_a}, {exp_b})")
        a4, b4 = per_ctx_exact["4096"][arm_a], per_ctx_exact["4096"][arm_b]
        a8, b8 = per_ctx_exact["8192"][arm_a], per_ctx_exact["8192"][arm_b]
        for lbl, aa, bb in (
            ("at_4096", a4, b4),
            ("at_8192", a8, b8),
            ("combined", a4 + a8, b4 + b8),
        ):
            bw = f"{mw}.{lbl}"
            bblk = _req_dict(mrow, lbl, mw)
            _req_exact_keys(bblk, mc_block_keys, bw)
            a_only = _req_int(bblk, "a_only_wins", bw, lo=0)
            b_only = _req_int(bblk, "b_only_wins", bw, lo=0)
            both_p = _req_int(bblk, "both_pass", bw, lo=0)
            both_f = _req_int(bblk, "both_fail", bw, lo=0)
            disc = _req_int(bblk, "discordant_total", bw, lo=0)
            pval = _req_float(bblk, "p_mcnemar_exact_two_sided", bw, lo=0.0, hi=1.0)
            c_a = sum(1 for x, y in zip(aa, bb, strict=True) if x == 1 and y == 0)
            c_b = sum(1 for x, y in zip(aa, bb, strict=True) if x == 0 and y == 1)
            c_bp = sum(1 for x, y in zip(aa, bb, strict=True) if x == 1 and y == 1)
            c_bf = sum(1 for x, y in zip(aa, bb, strict=True) if x == 0 and y == 0)
            if (a_only, b_only, both_p, both_f, disc) != (
                c_a,
                c_b,
                c_bp,
                c_bf,
                c_a + c_b,
            ):
                _fail("S2_MCNEMAR_COUNTS", bw)
            _check_close(
                f"{bw}.p_mcnemar_exact_two_sided",
                pval,
                mcnemar_exact_two_sided(c_a, c_b),
                abs_tol=1e-6,
                rel_tol=1e-4,
            )
            if lbl == "combined":
                mcnemar_p[kname] = pval

    # Scientific NIAH gates across all 3 models
    for arm in (
        "fp16_ref",
        "unrot_k4v4_asym",
        "e39_fwht_k4v4_l2",
        "e41_k3v2_uip",
        "e41_k2v3_uip",
        "e41_k2v2_uip",
    ):
        if comb_counts[arm] != total_arm:
            holds.append(f"{spec.tag}_NIAH_{arm.upper()}_NOT_100PCT")
    if comb_counts["neg_ctrl_zero_kv"] != 0:
        holds.append(f"{spec.tag}_NIAH_NEG_ZERO_NONZERO")
    if comb_counts["e42_k1v1_l2"] != 0:
        holds.append(f"{spec.tag}_NIAH_K1V1_L2_NONZERO")

    k1_uip_n = comb_counts["e42_k1v1_uip"]
    if spec.tag == "E44":
        if not (40 <= k1_uip_n < total_arm) or mcnemar_p["k1v1_uip_vs_l2"] >= 1e-10:
            holds.append("E44_NIAH_K1V1_UIP_BOUNDS_FAILED")
    elif spec.tag == "E45":
        if not (1 <= k1_uip_n <= 25) or mcnemar_p["k1v1_uip_vs_l2"] >= 1e-2:
            holds.append("E45_NIAH_K1V1_UIP_BOUNDS_FAILED")
    elif spec.tag == "E46" and (k1_uip_n > 10 or mcnemar_p["k1v1_uip_vs_l2"] <= 0.05):
        holds.append("E46_NIAH_K1V1_UIP_COLLAPSE_BOUNDS_FAILED")

    out: dict[str, Any] = {
        "total_trials_per_arm": total_arm,
        "fp16_niah_60": comb_counts["fp16_ref"],
        "k3v2_uip_niah_60": comb_counts["e41_k3v2_uip"],
        "k2v3_uip_niah_60": comb_counts["e41_k2v3_uip"],
        "k2v3_mmse_niah_60": comb_counts["e41_k2v3_mmse"],
        "k2v2_uip_niah_60": comb_counts["e41_k2v2_uip"],
        "k2v2_mmse_niah_60": comb_counts["e41_k2v2_mmse"],
        "k1v1_l2_niah_60": comb_counts["e42_k1v1_l2"],
        "k1v1_uip_niah_60": k1_uip_n,
        "neg_ctrl_zero_kv_niah_60": comb_counts["neg_ctrl_zero_kv"],
        "k1v1_uip_vs_l2_mcnemar_p": mcnemar_p["k1v1_uip_vs_l2"],
        "fp16_4k_exact": per_ctx_counts["4096"]["fp16_ref"],
        "fp16_8k_exact": per_ctx_counts["8192"]["fp16_ref"],
        "neg_zero_4k_exact": per_ctx_counts["4096"]["neg_ctrl_zero_kv"],
        "neg_zero_8k_exact": per_ctx_counts["8192"]["neg_ctrl_zero_kv"],
    }
    if spec.is_d64:
        out["k1v1_l2_c_niah_60"] = comb_counts["e42_k1v1_l2_c"]
    return out


def _validate_experiment_receipt(
    doc: Mapping[str, Any],
    spec: _ModelSpec,
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    where = spec.tag
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", f"{where}: receipt must be a JSON object")
    _scan_doc(doc, where)
    expected_top = _TOP_FIELDS_D64 if spec.is_d64 else _TOP_FIELDS_D128
    _req_exact_keys(doc, expected_top, where)

    exp = _req_str(doc, "experiment", where)
    if exp != spec.experiment_id:
        _fail(
            "EXPERIMENT_MISMATCH",
            f"{where}: got {exp!r}, expected {spec.experiment_id!r}",
        )
    ts = _req_utc(doc, "timestamp_utc", where)
    script_sha = _req_sha256(doc, "script_sha256", where)
    _req_str(doc, "script_sha256_source", where)
    status = _req_str(doc, "status", where)
    wall_s = _req_float(doc, "total_wall_s", where, lo=0.1, hi=86400.0)
    if spec.is_d64:
        _req_str(doc, "byte_accounting_note", where)

    claimed_seal = _req_sha256(doc, "receipt_sha256", where)
    computed_seal = canonical_sha256(doc, exclude_key="receipt_sha256")
    if not hmac.compare_digest(claimed_seal, computed_seal):
        _fail(
            "RECEIPT_SEAL_MISMATCH",
            f"{where}: claimed={claimed_seal} computed={computed_seal}",
        )
    if receipt_file_sha256 is not None:
        if _SHA_RE.fullmatch(receipt_file_sha256) is None:
            _fail("BAD_DIGEST", f"{where}.file_sha256: not 64 lowercase hex")
        _check_pin(
            f"{where}.file_sha256", receipt_file_sha256, expected_receipt_file_sha256
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("MISSING_FILE_SHA256", f"{where}: file sha256 required for pin check")
    _check_pin(f"{where}.receipt_sha256", claimed_seal, expected_receipt_sha256)
    _check_pin(f"{where}.script_sha256", script_sha, expected_script_sha256)

    holds: list[str] = []
    if status != "OK":
        holds.append(f"{spec.tag}_STATUS_NOT_OK")

    hw_start = _validate_hw_block(
        _req_dict(doc, "hardware_start", where),
        f"{where}.hardware_start",
        holds,
        f"{spec.tag}_START",
    )
    hw_end = _validate_hw_block(
        _req_dict(doc, "hardware_end", where),
        f"{where}.hardware_end",
        holds,
        f"{spec.tag}_END",
    )
    sw = _validate_sw_block(
        _req_dict(doc, "software", where), f"{where}.software", holds, spec.tag
    )
    ds = _validate_dataset_block(_req_dict(doc, "dataset", where), f"{where}.dataset")
    model = _validate_model_block(
        _req_dict(doc, "model", where), f"{where}.model", spec
    )
    catalog = _validate_method_catalog(
        _req_list(doc, "method_catalog", where), f"{where}.method_catalog", spec
    )
    be = _validate_bit_exact(
        _req_dict(doc, "bit_exact_verification", where),
        f"{where}.bit_exact_verification",
        spec,
        holds,
    )
    req = _validate_runtime_equiv(
        _req_dict(doc, "runtime_equivalence_check", where),
        f"{where}.runtime_equivalence_check",
        spec,
        holds,
    )
    s0 = _validate_suite0(
        _req_dict(doc, "suite_0_geometry_audit", where),
        f"{where}.suite_0_geometry_audit",
        spec,
        holds,
    )
    s1 = _validate_suite1(
        _req_dict(doc, "suite_1_multiwindow_ppl_ci", where),
        f"{where}.suite_1_multiwindow_ppl_ci",
        spec,
        catalog,
        holds,
    )
    s2 = _validate_suite2(
        _req_dict(doc, "suite_2_passkey_niah", where),
        f"{where}.suite_2_passkey_niah",
        spec,
        catalog,
        holds,
    )

    # negative_controls_summary cross-check
    nc = _req_dict(doc, "negative_controls_summary", where)
    _req_exact_keys(
        nc,
        frozenset(
            {
                "suite_1_fp16_ppl",
                "suite_1_neg_zero_ppl",
                "suite_1_neg_zero_exploded",
                "suite_2_trials_per_length",
                "suite_2_4k_fp16_exact",
                "suite_2_8k_fp16_exact",
                "suite_2_4k_neg_zero_exact",
                "suite_2_8k_neg_zero_exact",
                "suite_2_neg_zero_all_zero",
            }
        ),
        f"{where}.negative_controls_summary",
    )
    _check_close(
        f"{where}.nc.suite_1_fp16_ppl",
        _req_float(nc, "suite_1_fp16_ppl", f"{where}.nc"),
        s1["fp16_ppl"],
        abs_tol=1e-3,
        rel_tol=1e-4,
    )
    _check_close(
        f"{where}.nc.suite_1_neg_zero_ppl",
        _req_float(nc, "suite_1_neg_zero_ppl", f"{where}.nc"),
        s1["neg_zero_ppl"],
        abs_tol=1.0,
        rel_tol=1e-4,
    )
    if not _req_bool(nc, "suite_1_neg_zero_exploded", f"{where}.nc"):
        holds.append(f"{spec.tag}_NC_S1_NOT_EXPLODED")
    if (
        _req_int(nc, "suite_2_trials_per_length", f"{where}.nc", lo=1) != 30
        or _req_int(nc, "suite_2_4k_fp16_exact", f"{where}.nc", lo=0)
        != s2["fp16_4k_exact"]
        or _req_int(nc, "suite_2_8k_fp16_exact", f"{where}.nc", lo=0)
        != s2["fp16_8k_exact"]
        or _req_int(nc, "suite_2_4k_neg_zero_exact", f"{where}.nc", lo=0)
        != s2["neg_zero_4k_exact"]
        or _req_int(nc, "suite_2_8k_neg_zero_exact", f"{where}.nc", lo=0)
        != s2["neg_zero_8k_exact"]
    ):
        _fail("NC_CROSSCHECK_MISMATCH", f"{where}.negative_controls_summary")
    if not _req_bool(nc, "suite_2_neg_zero_all_zero", f"{where}.nc"):
        holds.append(f"{spec.tag}_NC_S2_NOT_ALL_ZERO")

    return {
        "experiment": exp,
        "timestamp_utc": ts,
        "status": status,
        "total_wall_s": wall_s,
        "script_sha256": script_sha,
        "receipt_sha256": claimed_seal,
        "receipt_file_sha256": receipt_file_sha256,
        "hardware_start": hw_start,
        "hardware_end": hw_end,
        "software": sw,
        "dataset": ds,
        "model": model,
        "metrics": {
            "methods_count": len(_COMMON_22_METHODS),
            "bit_exact_pack_max_int_err": be["max_int_err"],
            "fwht_orthogonality_max_err": be["fwht_orthogonality_max_err"],
            "dual_kv_max_kl": req["dual_kv_max_kl"],
            "dual_kv_min_cos": req["dual_kv_min_cos"],
            **s0,
            **s1,
            **s2,
        },
        "holds": sorted(set(holds)),
    }


def validate_e44_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    return _validate_experiment_receipt(
        doc,
        _E44_SPEC,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_script_sha256=expected_script_sha256,
    )


def validate_e45_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    return _validate_experiment_receipt(
        doc,
        _E45_SPEC,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_script_sha256=expected_script_sha256,
    )


def validate_e46_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
) -> dict[str, Any]:
    return _validate_experiment_receipt(
        doc,
        _E46_SPEC,
        receipt_file_sha256=receipt_file_sha256,
        expected_receipt_file_sha256=expected_receipt_file_sha256,
        expected_receipt_sha256=expected_receipt_sha256,
        expected_script_sha256=expected_script_sha256,
    )


# ---------------------------------------------------------------- manifest check
def validate_bundle_manifest(
    manifest: Mapping[str, Any],
    r44: Mapping[str, Any],
    r45: Mapping[str, Any],
    r46: Mapping[str, Any],
    *,
    e44_file_bytes: int | None = None,
    e45_file_bytes: int | None = None,
    e46_file_bytes: int | None = None,
    analyzer_path: str | os.PathLike[str] | None = None,
) -> None:
    """Cross-check ``BUNDLE_MANIFEST.json`` against all three validated receipts."""
    where = "BUNDLE_MANIFEST"
    if not isinstance(manifest, Mapping):
        _fail("BAD_MANIFEST", f"{where}: expected JSON object")
    _scan_doc(manifest, where)
    if _req_str(manifest, "schema", where) != MANIFEST_SCHEMA:
        _fail("BAD_MANIFEST", f"{where}.schema mismatch")
    if _req_str(manifest, "bundle_id", where) != EXPECTED_BUNDLE_ID:
        _fail("BAD_MANIFEST", f"{where}.bundle_id mismatch")
    policy = _req_dict(manifest, "policy", where)
    if (
        _req_str(policy, "classification", f"{where}.policy")
        != "PUBLIC_REPRODUCIBILITY_BUNDLE"
    ):
        _fail("BAD_MANIFEST", f"{where}.policy.classification mismatch")
    if _req_str(policy, "license", f"{where}.policy") != "Apache-2.0":
        _fail("BAD_MANIFEST", f"{where}.policy.license mismatch")

    raw_receipts = _req_list(manifest, "raw_receipts", where)
    if len(raw_receipts) != 3:
        _fail("BAD_MANIFEST", f"{where}.raw_receipts must contain exactly 3 receipts")
    by_fn: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(raw_receipts):
        if not isinstance(entry, dict):
            _fail("BAD_MANIFEST", f"{where}.raw_receipts[{idx}]: expected object")
        fn = _req_str(entry, "filename", f"{where}.raw_receipts[{idx}]")
        by_fn[fn] = entry

    checks: tuple[tuple[str, str, Mapping[str, Any], int | None], ...] = (
        (
            BUNDLED_E44_RECEIPT_NAME,
            f"receipts/{BUNDLED_E44_RECEIPT_NAME}",
            r44,
            e44_file_bytes,
        ),
        (
            BUNDLED_E45_RECEIPT_NAME,
            f"receipts/{BUNDLED_E45_RECEIPT_NAME}",
            r45,
            e45_file_bytes,
        ),
        (
            BUNDLED_E46_RECEIPT_NAME,
            f"receipts/{BUNDLED_E46_RECEIPT_NAME}",
            r46,
            e46_file_bytes,
        ),
    )
    for fn, rel_path, rep, nbytes in checks:
        entry = by_fn.get(fn)
        if entry is None:
            _fail("BAD_MANIFEST", f"{where}: missing raw_receipts entry {fn!r}")
        ew = f"{where}.raw_receipts[{fn}]"
        if _req_str(entry, "bundled_path", ew) != rel_path:
            _fail("MANIFEST_MISMATCH", f"{ew}.bundled_path")
        if nbytes is not None and _req_int(entry, "bytes", ew, lo=1) != nbytes:
            _fail("MANIFEST_MISMATCH", f"{ew}.bytes")
        m_sha = _req_sha256(entry, "sha256", ew)
        m_orig = _req_sha256(entry, "original_verbatim_file_sha256", ew)
        if not hmac.compare_digest(m_orig, m_sha):
            _fail("MANIFEST_MISMATCH", f"{ew}.original_verbatim_file_sha256 != sha256")
        if rep["receipt_file_sha256"] is not None and not hmac.compare_digest(
            m_sha, rep["receipt_file_sha256"]
        ):
            _fail("MANIFEST_MISMATCH", f"{ew}.sha256")
        if not hmac.compare_digest(
            _req_sha256(entry, "embedded_receipt_sha256", ew), rep["receipt_sha256"]
        ):
            _fail("MANIFEST_MISMATCH", f"{ew}.embedded_receipt_sha256")
        if not hmac.compare_digest(
            _req_sha256(entry, "recorded_script_sha256", ew), rep["script_sha256"]
        ):
            _fail("MANIFEST_MISMATCH", f"{ew}.recorded_script_sha256")
        if _req_str(entry, "timestamp_utc", ew) != rep["timestamp_utc"]:
            _fail("MANIFEST_MISMATCH", f"{ew}.timestamp_utc")
        _check_close(
            f"{ew}.total_wall_s",
            _req_float(entry, "total_wall_s", ew, lo=0.0),
            float(rep["total_wall_s"]),
            abs_tol=0.02,
        )

    comp = _req_dict(manifest, "companion_analyzer", where)
    cw = f"{where}.companion_analyzer"
    _req_exact_keys(comp, _COMPANION_ANALYZER_FIELDS, cw)
    if _req_str(comp, "filename", cw) != COMPANION_ANALYZER_NAME:
        _fail("MANIFEST_MISMATCH", f"{cw}.filename mismatch")
    if _req_str(comp, "repo_relative_path", cw) != COMPANION_ANALYZER_REL.as_posix():
        _fail("MANIFEST_MISMATCH", f"{cw}.repo_relative_path mismatch")
    comp_bytes = _req_int(comp, "bytes", cw, lo=1)
    comp_sha = _req_sha256(comp, "sha256", cw)
    _req_str(comp, "role", cw)
    if _req_str(comp, "evidence_class", cw) != "OFFLINE_VALIDATOR":
        _fail("MANIFEST_MISMATCH", f"{cw}.evidence_class mismatch")
    if _req_str(comp, "test_suite", cw) != COMPANION_TEST_SUITE_REL.as_posix():
        _fail("MANIFEST_MISMATCH", f"{cw}.test_suite mismatch")
    _req_str(comp, "notes", cw)
    target_analyzer = (
        Path(analyzer_path) if analyzer_path is not None else Path(__file__).resolve()
    )
    raw_analyzer, _ = _read_regular_file(target_analyzer)
    actual_analyzer_bytes = len(raw_analyzer)
    actual_analyzer_sha = hashlib.sha256(raw_analyzer).hexdigest()
    if comp_bytes != actual_analyzer_bytes:
        _fail(
            "MANIFEST_MISMATCH",
            f"{cw}.bytes={comp_bytes} != actual {actual_analyzer_bytes}",
        )
    if not hmac.compare_digest(comp_sha, actual_analyzer_sha):
        _fail(
            "MANIFEST_MISMATCH",
            f"{cw}.sha256={comp_sha} != actual {actual_analyzer_sha}",
        )

    hm = _req_dict(manifest, "headline_verified_metrics", where)
    m44, m45, m46 = r44["metrics"], r45["metrics"], r46["metrics"]
    exact_int_checks: tuple[tuple[str, int], ...] = (
        ("methods_per_receipt", int(m44["methods_count"])),
        ("suite1_windows", int(m44["suite1_windows"])),
        ("suite1_total_eval_tokens", int(m44["suite1_total_eval_tokens"])),
        ("suite2_total_trials_per_arm", int(m44["total_trials_per_arm"])),
        ("e44_k3v2_uip_bytes_per_kv", int(m44["k3v2_uip_bytes_per_kv"])),
        ("e44_k3v2_uip_niah_60", int(m44["k3v2_uip_niah_60"])),
        ("e44_k2v3_uip_niah_60", int(m44["k2v3_uip_niah_60"])),
        ("e44_k2v2_uip_niah_60", int(m44["k2v2_uip_niah_60"])),
        ("e44_k2v2_mmse_niah_60", int(m44["k2v2_mmse_niah_60"])),
        ("e44_k1v1_uip_niah_60", int(m44["k1v1_uip_niah_60"])),
        ("e44_k1v1_l2_niah_60", int(m44["k1v1_l2_niah_60"])),
        ("e45_k3v2_uip_bytes_per_kv", int(m45["k3v2_uip_bytes_per_kv"])),
        ("e45_k3v2_uip_niah_60", int(m45["k3v2_uip_niah_60"])),
        ("e45_k2v3_uip_niah_60", int(m45["k2v3_uip_niah_60"])),
        ("e45_k2v2_uip_niah_60", int(m45["k2v2_uip_niah_60"])),
        ("e45_k1v1_uip_niah_60", int(m45["k1v1_uip_niah_60"])),
        ("e45_k1v1_l2_niah_60", int(m45["k1v1_l2_niah_60"])),
        ("e46_k3v2_uip_bytes_per_kv", int(m46["k3v2_uip_bytes_per_kv"])),
        ("e46_k3v2_uip_niah_60", int(m46["k3v2_uip_niah_60"])),
        ("e46_k2v3_uip_niah_60", int(m46["k2v3_uip_niah_60"])),
        ("e46_k2v3_mmse_niah_60", int(m46["k2v3_mmse_niah_60"])),
        ("e46_k2v2_uip_niah_60", int(m46["k2v2_uip_niah_60"])),
        ("e46_k2v2_mmse_niah_60", int(m46["k2v2_mmse_niah_60"])),
        ("e46_k1v1_uip_niah_60", int(m46["k1v1_uip_niah_60"])),
        ("e46_k1v1_l2_c_niah_60", int(m46["k1v1_l2_c_niah_60"])),
        ("e46_k1v1_l2_niah_60", int(m46["k1v1_l2_niah_60"])),
    )
    float_checks: tuple[tuple[str, float, float], ...] = (
        ("e44_fp16_ppl", float(m44["fp16_ppl"]), 1e-4),
        ("e44_unrot_k4v4_s0r0_ppl", float(m44["unrot_k4v4_s0r0_ppl"]), 1e-4),
        ("e44_fwht_k4v4_s0r0_ppl", float(m44["fwht_k4v4_s0r0_ppl"]), 1e-4),
        ("e44_mc_4bit_s0r0_kl_ratio_x", float(m44["mc_4bit_s0r0_kl_ratio_x"]), 1e-4),
        ("e44_mc_4bit_s4r64_kl_ratio_x", float(m44["mc_4bit_s4r64_kl_ratio_x"]), 1e-4),
        ("e44_k3v2_uip_ppl", float(m44["k3v2_uip_ppl"]), 1e-4),
        ("e44_k3v2_uip_kl", float(m44["k3v2_uip_kl"]), 1e-6),
        ("e44_k2v3_uip_ppl", float(m44["k2v3_uip_ppl"]), 1e-4),
        ("e44_k2v3_uip_kl", float(m44["k2v3_uip_kl"]), 1e-6),
        (
            "e44_iso_k2v3_over_k3v2_uip_kl_x",
            float(m44["iso_k2v3_over_k3v2_uip_kl_x"]),
            1e-4,
        ),
        (
            "e44_iso_k2v3_over_k3v2_mmse_kl_x",
            float(m44["iso_k2v3_over_k3v2_mmse_kl_x"]),
            1e-4,
        ),
        ("e44_k1v1_uip_ppl", float(m44["k1v1_uip_ppl"]), 1e-3),
        ("e44_k1v1_l2_c_ppl", float(m44["k1v1_l2_c_ppl"]), 1e-3),
        ("e44_k1v1_l2_ppl", float(m44["k1v1_l2_ppl"]), 1e-3),
        ("e44_k1v1_uip_vs_l2_mcnemar_p", float(m44["k1v1_uip_vs_l2_mcnemar_p"]), 1e-18),
        ("e45_l0_k_proj_bias_norm", float(m45["l0_k_proj_bias_norm"]), 1e-3),
        ("e45_l0_k_raw_rms", float(m45["l0_k_raw_rms"]), 1e-4),
        ("e45_l0_k_mc_rms", float(m45["l0_k_mc_rms"]), 1e-5),
        ("e45_l0_rms_collapse_x", float(m45["l0_rms_collapse_x"]), 1e-4),
        ("e45_fp16_ppl", float(m45["fp16_ppl"]), 1e-4),
        ("e45_fwht_k4v4_nomc_s0r0_ppl", float(m45["fwht_k4v4_nomc_s0r0_ppl"]), 1e-3),
        ("e45_fwht_k4v4_s0r0_ppl", float(m45["fwht_k4v4_s0r0_ppl"]), 1e-4),
        ("e45_fwht_k4v4_nomc_s4r64_ppl", float(m45["fwht_k4v4_nomc_s4r64_ppl"]), 1e-4),
        ("e45_fwht_k4v4_s4r64_ppl", float(m45["fwht_k4v4_s4r64_ppl"]), 1e-4),
        ("e45_mc_4bit_s0r0_kl_ratio_x", float(m45["mc_4bit_s0r0_kl_ratio_x"]), 1e-4),
        ("e45_mc_4bit_s4r64_kl_ratio_x", float(m45["mc_4bit_s4r64_kl_ratio_x"]), 1e-4),
        ("e45_k3v2_uip_ppl", float(m45["k3v2_uip_ppl"]), 1e-4),
        ("e45_k3v2_uip_kl", float(m45["k3v2_uip_kl"]), 1e-6),
        ("e45_k2v3_uip_ppl", float(m45["k2v3_uip_ppl"]), 1e-4),
        ("e45_k2v3_uip_kl", float(m45["k2v3_uip_kl"]), 1e-6),
        (
            "e45_iso_k2v3_over_k3v2_uip_kl_x",
            float(m45["iso_k2v3_over_k3v2_uip_kl_x"]),
            1e-4,
        ),
        (
            "e45_iso_k2v3_over_k3v2_mmse_kl_x",
            float(m45["iso_k2v3_over_k3v2_mmse_kl_x"]),
            1e-4,
        ),
        ("e45_k1v1_uip_ppl", float(m45["k1v1_uip_ppl"]), 1e-3),
        ("e45_k1v1_l2_c_ppl", float(m45["k1v1_l2_c_ppl"]), 1e-3),
        ("e45_k1v1_l2_ppl", float(m45["k1v1_l2_ppl"]), 1e-3),
        ("e45_k1v1_uip_vs_l2_mcnemar_p", float(m45["k1v1_uip_vs_l2_mcnemar_p"]), 1e-7),
        ("e46_fp16_ppl", float(m46["fp16_ppl"]), 1e-3),
        ("e46_unrot_k4v4_s0r0_ppl", float(m46["unrot_k4v4_s0r0_ppl"]), 1e-3),
        ("e46_fwht_k4v4_s0r0_ppl", float(m46["fwht_k4v4_s0r0_ppl"]), 1e-3),
        ("e46_mc_4bit_s0r0_kl_ratio_x", float(m46["mc_4bit_s0r0_kl_ratio_x"]), 1e-4),
        ("e46_mc_4bit_s4r64_kl_ratio_x", float(m46["mc_4bit_s4r64_kl_ratio_x"]), 1e-4),
        ("e46_k3v2_uip_ppl", float(m46["k3v2_uip_ppl"]), 1e-3),
        ("e46_k3v2_uip_kl", float(m46["k3v2_uip_kl"]), 1e-6),
        ("e46_k2v3_uip_ppl", float(m46["k2v3_uip_ppl"]), 1e-3),
        ("e46_k2v3_uip_kl", float(m46["k2v3_uip_kl"]), 1e-6),
        (
            "e46_iso_k2v3_over_k3v2_uip_kl_x",
            float(m46["iso_k2v3_over_k3v2_uip_kl_x"]),
            1e-4,
        ),
        (
            "e46_iso_k2v3_over_k3v2_mmse_kl_x",
            float(m46["iso_k2v3_over_k3v2_mmse_kl_x"]),
            1e-4,
        ),
        ("e46_k1v1_l2_ppl", float(m46["k1v1_l2_ppl"]), 1e-3),
        ("e46_k1v1_uip_ppl", float(m46["k1v1_uip_ppl"]), 1e-3),
        ("e46_k1v1_l2_c_ppl", float(m46["k1v1_l2_c_ppl"]), 1e-3),
        ("e46_k1v1_uip_vs_l2_mcnemar_p", float(m46["k1v1_uip_vs_l2_mcnemar_p"]), 1e-6),
    )
    expected_hm_keys = frozenset(
        {
            "status",
            "fleet_watt_credit_w",
            "speculative_watt_credit_w",
            *(k for k, _ in exact_int_checks),
            *(k for k, _, _ in float_checks),
        }
    )
    _req_exact_keys(hm, expected_hm_keys, f"{where}.headline_verified_metrics")

    if (
        _req_str(hm, "status", f"{where}.hm") != "OK"
        or r44["status"] != "OK"
        or r45["status"] != "OK"
        or r46["status"] != "OK"
    ):
        _fail("MANIFEST_MISMATCH", f"{where}.headline_verified_metrics.status != OK")
    if _req_float(hm, "fleet_watt_credit_w", f"{where}.hm") != 0.0:
        _fail("WATT_CREDIT_NONZERO", f"{where}.hm.fleet_watt_credit_w")
    if _req_float(hm, "speculative_watt_credit_w", f"{where}.hm") != 0.0:
        _fail("WATT_CREDIT_NONZERO", f"{where}.hm.speculative_watt_credit_w")

    for shared_k in (
        "methods_count",
        "suite1_windows",
        "suite1_total_eval_tokens",
        "total_trials_per_arm",
    ):
        if not (int(m44[shared_k]) == int(m45[shared_k]) == int(m46[shared_k])):
            _fail("MANIFEST_MISMATCH", f"{where}.hm: cross-receipt {shared_k} mismatch")

    for key, expected_int in exact_int_checks:
        if _req_int(hm, key, f"{where}.hm", lo=0) != expected_int:
            _fail("MANIFEST_MISMATCH", f"{where}.hm.{key} != {expected_int}")

    for key, expected_val, tol in float_checks:
        _check_close(
            f"{where}.hm.{key}",
            _req_float(hm, key, f"{where}.hm"),
            expected_val,
            abs_tol=tol,
        )


# ---------------------------------------------------------------- bundle orchestration
def _ascii_safe(text: str) -> str:
    """Escape any non-ASCII characters so rendered reports and caveats stay pure ASCII."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _build_caveats(
    verdict: str,
    r44: Mapping[str, Any],
    r45: Mapping[str, Any],
    r46: Mapping[str, Any],
    holds: Sequence[str],
) -> list[str]:
    """Build dynamic, pure-ASCII scientific caveats from validated receipt metrics."""
    m44, m45, m46 = r44["metrics"], r45["metrics"], r46["metrics"]
    e44_model = str(r44["model"]["model_id"])
    e45_model = str(r45["model"]["model_id"])
    e46_model = str(r46["model"]["model_id"])
    e44_d = int(r44["model"]["head_dim"])
    e45_d = int(r45["model"]["head_dim"])
    e46_d = int(r46["model"]["head_dim"])
    e44_hkv = int(r44["model"]["num_key_value_heads"])
    e45_hkv = int(r45["model"]["num_key_value_heads"])
    e46_hkv = int(r46["model"]["num_key_value_heads"])

    e44_tot = int(m44["total_trials_per_arm"])
    e45_tot = int(m45["total_trials_per_arm"])
    e46_tot = int(m46["total_trials_per_arm"])
    e44_k3v2_niah = int(m44["k3v2_uip_niah_60"])
    e45_k3v2_niah = int(m45["k3v2_uip_niah_60"])
    e46_k3v2_niah = int(m46["k3v2_uip_niah_60"])

    e45_l0_bias = float(m45["l0_k_proj_bias_norm"])
    e45_mc_s0r0 = float(m45["mc_4bit_s0r0_kl_ratio_x"])
    e45_mc_s4r64 = float(m45["mc_4bit_s4r64_kl_ratio_x"])

    e44_k1_uip_niah = int(m44["k1v1_uip_niah_60"])
    e44_k1_uip_ppl = float(m44["k1v1_uip_ppl"])
    e44_k1_l2_ppl = float(m44["k1v1_l2_ppl"])
    e45_k1_uip_niah = int(m45["k1v1_uip_niah_60"])
    e45_k1_uip_fail = e45_tot - e45_k1_uip_niah
    e46_k1_uip_niah = int(m46["k1v1_uip_niah_60"])
    e46_k1_l2c_niah = int(m46["k1v1_l2_c_niah_60"])
    e46_k1_l2_niah = int(m46["k1v1_l2_niah_60"])
    e46_k1_uip_ppl = float(m46["k1v1_uip_ppl"])
    e46_k1_l2c_ppl = float(m46["k1v1_l2_c_ppl"])
    e46_k1_l2_ppl = float(m46["k1v1_l2_ppl"])
    e46_uip_over_l2 = e46_k1_uip_ppl / e46_k1_l2_ppl if e46_k1_l2_ppl > 0.0 else 0.0
    e46_l2c_over_l2 = e46_k1_l2c_ppl / e46_k1_l2_ppl if e46_k1_l2_ppl > 0.0 else 0.0

    if verdict == "PASS":
        opening = (
            "PASS certifies offline receipt integrity, cross-receipt provenance parity "
            f"across E44 ({e44_model}, D={e44_d}), E45 ({e45_model}, D={e45_d}), "
            f"and E46 ({e46_model}, D={e46_d}), E45 Layer-0 k_proj.bias "
            f"({e45_l0_bias:.3f}) mean-centering {e45_mc_s0r0:.2f}x/"
            f"{e45_mc_s4r64:.2f}x 4-bit KL reduction, K3V2 Passkey NIAH "
            f"({e44_k3v2_niah}/{e44_tot}, {e45_k3v2_niah}/{e45_tot}, "
            f"{e46_k3v2_niah}/{e46_tot}) and byte-iso PPL/KL wins across all three "
            f"models, and honest 1-bit negative results (E45 {e45_k1_uip_niah}/"
            f"{e45_tot} NIAH, E46 D={e46_d} {e46_k1_uip_niah}/{e46_tot} NIAH and PPL "
            f"explosion k1v1_uip={e46_k1_uip_ppl:.3f} / "
            f"k1v1_l2_c={e46_k1_l2c_ppl:.3f} vs k1v1_l2={e46_k1_l2_ppl:.4f}). "
            "It is not a production deployment approval and grants 0.0 W fleet watt "
            "credit."
        )
    else:
        hold_list = ", ".join(holds) if holds else "unknown"
        opening = (
            f"HOLD: validation failed -- {len(holds)} gate(s) not met ({hold_list}). "
            f"Observed metrics: E45 Layer-0 k_proj.bias={e45_l0_bias:.3f} "
            f"(4-bit nomc/mc KL {e45_mc_s0r0:.2f}x/{e45_mc_s4r64:.2f}x), "
            f"K3V2 Passkey NIAH ({e44_k3v2_niah}/{e44_tot}, "
            f"{e45_k3v2_niah}/{e45_tot}, {e46_k3v2_niah}/{e46_tot}), "
            f"E45 k1v1_uip NIAH={e45_k1_uip_niah}/{e45_tot}, and E46 D={e46_d} "
            f"1-bit PPL k1v1_uip={e46_k1_uip_ppl:.3f} / "
            f"k1v1_l2_c={e46_k1_l2c_ppl:.3f} vs k1v1_l2={e46_k1_l2_ppl:.4f} "
            f"({e46_k1_uip_niah}/{e46_tot} NIAH). Offline receipt schema and "
            "self-seals parsed cleanly, but this bundle is NOT certified; it is not "
            "a production deployment approval and grants 0.0 W fleet watt credit."
        )

    k1_holds = [h for h in holds if "1BIT" in h or "K1V1" in h]
    e46_exploded = (
        not any(h.startswith("E46_") for h in k1_holds)
        and e46_k1_uip_ppl >= 100.0
        and e46_k1_l2c_ppl >= 100.0
        and e46_uip_over_l2 > 5.0
    )
    if e46_exploded:
        e46_k1_clause = (
            f"and on E46 ({e46_model}, D={e46_d}, H_kv={e46_hkv}), halving head_dim "
            f"doubles 1-bit orthogonal noise, causing k1v1_uip (PPL "
            f"{e46_k1_uip_ppl:.3f}, {e46_k1_uip_niah}/{e46_tot} NIAH, "
            f"{e46_uip_over_l2:.2f}x vs l2) and k1v1_l2_c (PPL "
            f"{e46_k1_l2c_ppl:.3f}, {e46_k1_l2c_niah}/{e46_tot} NIAH, "
            f"{e46_l2c_over_l2:.2f}x vs l2) to explode vs k1v1_l2 "
            f"(PPL {e46_k1_l2_ppl:.4f}, {e46_k1_l2_niah}/{e46_tot} NIAH)."
        )
    else:
        e46_k1_clause = (
            f"and on E46 ({e46_model}, D={e46_d}, H_kv={e46_hkv}), observed 1-bit "
            f"results are k1v1_uip (PPL {e46_k1_uip_ppl:.3f}, "
            f"{e46_k1_uip_niah}/{e46_tot} NIAH, {e46_uip_over_l2:.2f}x vs l2) and "
            f"k1v1_l2_c (PPL {e46_k1_l2c_ppl:.3f}, {e46_k1_l2c_niah}/{e46_tot} NIAH, "
            f"{e46_l2c_over_l2:.2f}x vs l2) vs k1v1_l2 (PPL {e46_k1_l2_ppl:.4f}, "
            f"{e46_k1_l2_niah}/{e46_tot} NIAH)."
        )
    k1_status = (
        f"verdict={verdict}, 1-bit holds={', '.join(k1_holds)}"
        if k1_holds
        else f"verdict={verdict}"
    )

    e44_int_err = int(m44["bit_exact_pack_max_int_err"])
    e45_int_err = int(m45["bit_exact_pack_max_int_err"])
    e46_int_err = int(m46["bit_exact_pack_max_int_err"])
    pack_holds = [h for h in holds if "PACK_UNPACK_NONZERO_ERR" in h]
    if e44_int_err == 0 and e45_int_err == 0 and e46_int_err == 0 and not pack_holds:
        pack_clause = (
            "bit-exact uint8 pack/unpack (0 integer error across u1/u2/u4/u3_2plus1)"
        )
    else:
        pack_hold_str = f", holds={', '.join(pack_holds)}" if pack_holds else ""
        pack_clause = (
            "uint8 pack/unpack (HOLD: non-zero pack/unpack max_int_err observed: "
            f"E44={e44_int_err}, E45={e45_int_err}, E46={e46_int_err}{pack_hold_str})"
        )

    gpu_names = sorted(
        {
            str(rep[blk]["gpu_name"])
            for rep in (r44, r45, r46)
            for blk in ("hardware_start", "hardware_end")
        }
    )
    gpu_holds = [h for h in holds if "NOT_TESLA_T4" in h]
    if gpu_names == [GPU_NAME] and not gpu_holds:
        gpu_clause = "on live Tesla T4"
    else:
        gpu_desc = ", ".join(_ascii_safe(name) for name in gpu_names)
        gpu_hold_str = ", ".join(gpu_holds) if gpu_holds else "GPU_MISMATCH"
        gpu_clause = f"on non-T4 GPU hold state [{gpu_desc}] ({gpu_hold_str})"

    caveats = [
        opening,
        (
            f"E44, E45, and E46 execute PyTorch FP16-simulated KV quantization via "
            f"{pack_clause} after FP16 prefill {gpu_clause} to measure real-LLM "
            "numerical accuracy, perplexity, KL divergence, and Passkey NIAH recall; "
            "they do not measure custom fused CUDA kernel latency."
        ),
        (
            "The internal receipt_sha256 self-seals prove internal canonical "
            "consistency, not cryptographic GPU hardware execution attestation."
        ),
        (
            f"Honest 1-bit K1V1 trade-off across architectures ({k1_status}): "
            f"on E44 ({e44_model}, D={e44_d}, H_kv={e44_hkv}), k1v1_uip reaches "
            f"{e44_k1_uip_niah}/{e44_tot} NIAH (PPL {e44_k1_uip_ppl:.4f} vs l2 "
            f"{e44_k1_l2_ppl:.4f}); on E45 ({e45_model}, D={e45_d}, H_kv={e45_hkv}), "
            f"k1v1_uip reaches {e45_k1_uip_niah}/{e45_tot} NIAH "
            f"(failing {e45_k1_uip_fail}/{e45_tot}); {e46_k1_clause}"
        ),
        (
            "Receipt floats are serialized at 6 significant digits (%.6g), so bottom-up "
            "arithmetic re-verification uses tight rounding tolerances."
        ),
    ]

    power_holds = [h for h in holds if "POWER_LIMIT_NOT_70W" in h]
    if power_holds:
        caps = sorted(
            {
                float(r44["hardware_start"]["enforced_power_cap_w"]),
                float(r44["hardware_end"]["enforced_power_cap_w"]),
                float(r45["hardware_start"]["enforced_power_cap_w"]),
                float(r45["hardware_end"]["enforced_power_cap_w"]),
                float(r46["hardware_start"]["enforced_power_cap_w"]),
                float(r46["hardware_end"]["enforced_power_cap_w"]),
            }
        )
        cap_desc = ", ".join(f"{c:.1f} W" for c in caps)
        out_of_spec = [
            c for c in caps if abs(c - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W
        ]
        if out_of_spec:
            bad_desc = ", ".join(f"{c:.1f} W" for c in out_of_spec)
            caveats.append(
                f"Telemetry power-cap anomaly detected ({', '.join(power_holds)}): "
                f"observed enforced power cap(s) [{cap_desc}] include reading(s) "
                f"[{bad_desc}] outside the pinned Tesla T4 {T4_POWER_LIMIT_W:.1f} W "
                f"+- {T4_POWER_LIMIT_TOL_W:.1f} W board limit."
            )
        else:
            caveats.append(
                f"Telemetry power-cap anomaly detected ({', '.join(power_holds)}): "
                f"receipt power_cap_70w_ok flag is false while observed enforced "
                f"power cap(s) remain [{cap_desc}] within the pinned Tesla T4 "
                f"{T4_POWER_LIMIT_W:.1f} W +- {T4_POWER_LIMIT_TOL_W:.1f} W board limit."
            )
    return caveats


def validate_multifamily_bundle(
    e44_doc: Mapping[str, Any],
    e45_doc: Mapping[str, Any],
    e46_doc: Mapping[str, Any],
    *,
    e44_receipt_file_sha256: str | None = None,
    e45_receipt_file_sha256: str | None = None,
    e46_receipt_file_sha256: str | None = None,
    e44_file_bytes: int | None = None,
    e45_file_bytes: int | None = None,
    e46_file_bytes: int | None = None,
    expected_e44_receipt_file_sha256: str | None = None,
    expected_e44_receipt_sha256: str | None = None,
    expected_e44_script_sha256: str | None = None,
    expected_e45_receipt_file_sha256: str | None = None,
    expected_e45_receipt_sha256: str | None = None,
    expected_e45_script_sha256: str | None = None,
    expected_e46_receipt_file_sha256: str | None = None,
    expected_e46_receipt_sha256: str | None = None,
    expected_e46_script_sha256: str | None = None,
    manifest_doc: Mapping[str, Any] | None = None,
    root_sha256sums_verified: bool = False,
    analyzer_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate paired E44 + E45 + E46 receipts and optional ``BUNDLE_MANIFEST.json``."""
    r44 = validate_e44_receipt(
        e44_doc,
        receipt_file_sha256=e44_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e44_receipt_file_sha256,
        expected_receipt_sha256=expected_e44_receipt_sha256,
        expected_script_sha256=expected_e44_script_sha256,
    )
    r45 = validate_e45_receipt(
        e45_doc,
        receipt_file_sha256=e45_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e45_receipt_file_sha256,
        expected_receipt_sha256=expected_e45_receipt_sha256,
        expected_script_sha256=expected_e45_script_sha256,
    )
    r46 = validate_e46_receipt(
        e46_doc,
        receipt_file_sha256=e46_receipt_file_sha256,
        expected_receipt_file_sha256=expected_e46_receipt_file_sha256,
        expected_receipt_sha256=expected_e46_receipt_sha256,
        expected_script_sha256=expected_e46_script_sha256,
    )

    holds: list[str] = [*r44["holds"], *r45["holds"], *r46["holds"]]
    if not (r44["software"] == r45["software"] == r46["software"]):
        holds.append("CROSS_RECEIPT_SOFTWARE_MISMATCH")
    if not (r44["dataset"] == r45["dataset"] == r46["dataset"]):
        holds.append("CROSS_RECEIPT_DATASET_MISMATCH")

    manifest_verified = False
    if manifest_doc is not None:
        validate_bundle_manifest(
            manifest_doc,
            r44,
            r45,
            r46,
            e44_file_bytes=e44_file_bytes,
            e45_file_bytes=e45_file_bytes,
            e46_file_bytes=e46_file_bytes,
            analyzer_path=analyzer_path,
        )
        manifest_verified = True

    unique_holds = sorted(set(holds))
    verdict = "PASS" if not unique_holds else "HOLD"
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "bundle_id": EXPECTED_BUNDLE_ID,
        "mode": MODE,
        "verdict": verdict,
        "holds": unique_holds,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "manifest_verified": manifest_verified,
        "root_sha256sums_verified": bool(root_sha256sums_verified),
        "e44": r44,
        "e45": r45,
        "e46": r46,
        "caveats": _build_caveats(verdict, r44, r45, r46, unique_holds),
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def validate_bundle_dir(
    bundle_dir: str | os.PathLike[str],
    *,
    expected_e44_receipt_file_sha256: str | None = None,
    expected_e44_receipt_sha256: str | None = None,
    expected_e44_script_sha256: str | None = None,
    expected_e45_receipt_file_sha256: str | None = None,
    expected_e45_receipt_sha256: str | None = None,
    expected_e45_script_sha256: str | None = None,
    expected_e46_receipt_file_sha256: str | None = None,
    expected_e46_receipt_sha256: str | None = None,
    expected_e46_script_sha256: str | None = None,
) -> dict[str, Any]:
    bdir = check_regular_directory(bundle_dir)
    rdir = check_regular_directory(bdir / "receipts")
    e44_doc, e44_fsha, e44_bytes, _ = load_receipt(rdir / BUNDLED_E44_RECEIPT_NAME)
    e45_doc, e45_fsha, e45_bytes, _ = load_receipt(rdir / BUNDLED_E45_RECEIPT_NAME)
    e46_doc, e46_fsha, e46_bytes, _ = load_receipt(rdir / BUNDLED_E46_RECEIPT_NAME)
    manifest_doc: dict[str, Any] | None = None
    manifest_path = bdir / BUNDLED_MANIFEST_NAME
    try:
        os.lstat(manifest_path)
    except FileNotFoundError:
        manifest_doc = None
    except OSError as exc:
        _fail("UNREADABLE", f"{manifest_path}: {exc.strerror}")
    else:
        manifest_doc, _, _, _ = load_receipt(manifest_path)
    return validate_multifamily_bundle(
        e44_doc,
        e45_doc,
        e46_doc,
        e44_receipt_file_sha256=e44_fsha,
        e45_receipt_file_sha256=e45_fsha,
        e46_receipt_file_sha256=e46_fsha,
        e44_file_bytes=e44_bytes,
        e45_file_bytes=e45_bytes,
        e46_file_bytes=e46_bytes,
        expected_e44_receipt_file_sha256=expected_e44_receipt_file_sha256,
        expected_e44_receipt_sha256=expected_e44_receipt_sha256,
        expected_e44_script_sha256=expected_e44_script_sha256,
        expected_e45_receipt_file_sha256=expected_e45_receipt_file_sha256,
        expected_e45_receipt_sha256=expected_e45_receipt_sha256,
        expected_e45_script_sha256=expected_e45_script_sha256,
        expected_e46_receipt_file_sha256=expected_e46_receipt_file_sha256,
        expected_e46_receipt_sha256=expected_e46_receipt_sha256,
        expected_e46_script_sha256=expected_e46_script_sha256,
        manifest_doc=manifest_doc,
    )


def validate_archived_bundle16(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate bundled Bundle 16 receipts, manifest, and root SHA256SUMS with locked pins."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    e44_doc, e44_fsha, e44_bytes, _ = load_receipt(default_e44_receipt_path(root))
    e45_doc, e45_fsha, e45_bytes, _ = load_receipt(default_e45_receipt_path(root))
    e46_doc, e46_fsha, e46_bytes, _ = load_receipt(default_e46_receipt_path(root))
    manifest_doc, manifest_fsha, _, _ = load_receipt(default_manifest_path(root))
    root_ok, analyzer_path, _, _ = _verify_archived_bundle16_root(
        root,
        e44_fsha=e44_fsha,
        e45_fsha=e45_fsha,
        e46_fsha=e46_fsha,
        manifest_fsha=manifest_fsha,
    )
    return validate_multifamily_bundle(
        e44_doc,
        e45_doc,
        e46_doc,
        e44_receipt_file_sha256=e44_fsha,
        e45_receipt_file_sha256=e45_fsha,
        e46_receipt_file_sha256=e46_fsha,
        e44_file_bytes=e44_bytes,
        e45_file_bytes=e45_bytes,
        e46_file_bytes=e46_bytes,
        expected_e44_receipt_file_sha256=EXPECTED_E44_RECEIPT_FILE_SHA256,
        expected_e44_receipt_sha256=EXPECTED_E44_RECEIPT_SHA256,
        expected_e44_script_sha256=EXPECTED_E44_SCRIPT_SHA256,
        expected_e45_receipt_file_sha256=EXPECTED_E45_RECEIPT_FILE_SHA256,
        expected_e45_receipt_sha256=EXPECTED_E45_RECEIPT_SHA256,
        expected_e45_script_sha256=EXPECTED_E45_SCRIPT_SHA256,
        expected_e46_receipt_file_sha256=EXPECTED_E46_RECEIPT_FILE_SHA256,
        expected_e46_receipt_sha256=EXPECTED_E46_RECEIPT_SHA256,
        expected_e46_script_sha256=EXPECTED_E46_SCRIPT_SHA256,
        manifest_doc=manifest_doc,
        root_sha256sums_verified=root_ok,
        analyzer_path=analyzer_path,
    )


# ---------------------------------------------------------------- rendering
def render_summary(report: Mapping[str, Any]) -> str:
    """Pure-ASCII compact summary of a Bundle 16 E44 + E45 + E46 validation report."""
    r44, r45, r46 = report["e44"], report["e45"], report["e46"]
    m44, m45, m46 = r44["metrics"], r45["metrics"], r46["metrics"]
    lines = [
        f"SILICON E44 + E45 + E46 Multi-Family KV Validator: {report['verdict']}",
        (
            f"  mode={report['mode']} holds={len(report['holds'])} "
            f"manifest_verified={report['manifest_verified']} "
            f"root_sha256sums_verified={report['root_sha256sums_verified']}"
        ),
        (
            f"  watt_credit: fleet={report['fleet_watt_credit_w']} W "
            f"speculative={report['speculative_watt_credit_w']} W"
        ),
        (
            f"  E44 ({r44['model']['model_id']}, D=128, H_kv=8, bias-free): "
            f"FP16 PPL={m44['fp16_ppl']:.5f}, "
            f"K3V2_uip PPL={m44['k3v2_uip_ppl']:.5f} (KL={m44['k3v2_uip_kl']:.5f}, "
            f"NIAH={m44['k3v2_uip_niah_60']}/60), "
            f"K1V1_uip={m44['k1v1_uip_niah_60']}/60 (PPL={m44['k1v1_uip_ppl']:.4f}), "
            f"K1V1_l2={m44['k1v1_l2_niah_60']}/60 (PPL={m44['k1v1_l2_ppl']:.4f})"
        ),
        (
            f"  E45 ({r45['model']['model_id']}, D=128, H_kv=2, L0_bias={m45['l0_k_proj_bias_norm']:.3f}): "
            f"4-bit nomc/mc KL={m45['mc_4bit_s0r0_kl_ratio_x']:.2f}x (s0r0) / "
            f"{m45['mc_4bit_s4r64_kl_ratio_x']:.2f}x (s4r64), "
            f"K3V2_uip PPL={m45['k3v2_uip_ppl']:.5f} (KL={m45['k3v2_uip_kl']:.5f}, "
            f"NIAH={m45['k3v2_uip_niah_60']}/60), "
            f"K1V1_uip={m45['k1v1_uip_niah_60']}/60 (PPL={m45['k1v1_uip_ppl']:.4f}), "
            f"K1V1_l2={m45['k1v1_l2_niah_60']}/60"
        ),
        (
            f"  E46 ({r46['model']['model_id']}, D=64, H_kv=8, bias-free): "
            f"FP16 PPL={m46['fp16_ppl']:.4f}, "
            f"K3V2_uip PPL={m46['k3v2_uip_ppl']:.4f} (KL={m46['k3v2_uip_kl']:.5f}, "
            f"NIAH={m46['k3v2_uip_niah_60']}/60), "
            f"1-bit collapse: K1V1_uip PPL={m46['k1v1_uip_ppl']:.3f} "
            f"({m46['k1v1_uip_niah_60']}/60), "
            f"K1V1_l2_c PPL={m46['k1v1_l2_c_ppl']:.3f} ({m46['k1v1_l2_c_niah_60']}/60) "
            f"vs K1V1_l2 PPL={m46['k1v1_l2_ppl']:.4f} ({m46['k1v1_l2_niah_60']}/60)"
        ),
        f"  holds_list={', '.join(report['holds']) or 'none'}",
        f"  report_sha256={report['report_sha256']}",
    ]
    return "\n".join(lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Pure-ASCII Markdown summary of a Bundle 16 E44 + E45 + E46 validation report."""
    r44, r45, r46 = report["e44"], report["e45"], report["e46"]
    m44, m45, m46 = r44["metrics"], r45["metrics"], r46["metrics"]
    lines = [
        f"# SILICON E44 + E45 + E46 Multi-Family Real-LLM KV Validation ({report['verdict']})",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Dataset:** `{r44['dataset']['dataset_id']}` (`{r44['dataset']['dataset_sha']}`)",
        (
            f"- **Hardware:** `{_ascii_safe(str(r44['hardware_start']['gpu_name']))}` "
            f"(`{r44['hardware_start']['enforced_power_cap_w']} W` cap)"
        ),
        f"- **Holds:** `{', '.join(report['holds']) or 'none'}`",
        (
            f"- **Watt Credit:** `fleet_watt_credit_w = {report['fleet_watt_credit_w']}`, "
            f"`speculative_watt_credit_w = {report['speculative_watt_credit_w']}`"
        ),
        "",
        "| Run | Model | `H_kv` / `D` | L0 `k_proj.bias` | 4-bit `nomc/mc` KL (`s0r0`/`s4r64`) | `K3V2_uip` PPL (`KL`) | `K3V2_uip` NIAH | `K1V1_uip` PPL (`NIAH`) | `K1V1_l2` PPL (`NIAH`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| E44 | `{r44['model']['model_id']}` | `8` / `128` | `0.0` | "
            f"`{m44['mc_4bit_s0r0_kl_ratio_x']:.2f}x` / `{m44['mc_4bit_s4r64_kl_ratio_x']:.2f}x` | "
            f"`{m44['k3v2_uip_ppl']:.5f}` (`{m44['k3v2_uip_kl']:.5f}`) | "
            f"`{m44['k3v2_uip_niah_60']}/60` | "
            f"`{m44['k1v1_uip_ppl']:.4f}` (`{m44['k1v1_uip_niah_60']}/60`) | "
            f"`{m44['k1v1_l2_ppl']:.4f}` (`{m44['k1v1_l2_niah_60']}/60`) |"
        ),
        (
            f"| E45 | `{r45['model']['model_id']}` | `2` / `128` | `{m45['l0_k_proj_bias_norm']:.3f}` | "
            f"`{m45['mc_4bit_s0r0_kl_ratio_x']:.2f}x` / `{m45['mc_4bit_s4r64_kl_ratio_x']:.2f}x` | "
            f"`{m45['k3v2_uip_ppl']:.5f}` (`{m45['k3v2_uip_kl']:.5f}`) | "
            f"`{m45['k3v2_uip_niah_60']}/60` | "
            f"`{m45['k1v1_uip_ppl']:.4f}` (`{m45['k1v1_uip_niah_60']}/60`) | "
            f"`{m45['k1v1_l2_ppl']:.4f}` (`{m45['k1v1_l2_niah_60']}/60`) |"
        ),
        (
            f"| E46 | `{r46['model']['model_id']}` | `8` / `64` | `0.0` | "
            f"`{m46['mc_4bit_s0r0_kl_ratio_x']:.2f}x` / `{m46['mc_4bit_s4r64_kl_ratio_x']:.2f}x` | "
            f"`{m46['k3v2_uip_ppl']:.4f}` (`{m46['k3v2_uip_kl']:.5f}`) | "
            f"`{m46['k3v2_uip_niah_60']}/60` | "
            f"`{m46['k1v1_uip_ppl']:.3f}` (`{m46['k1v1_uip_niah_60']}/60`) | "
            f"`{m46['k1v1_l2_ppl']:.4f}` (`{m46['k1v1_l2_niah_60']}/60`) |"
        ),
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {text}" for text in report["caveats"])
    lines.append("")
    lines.append(f"Report SHA-256: `{report['report_sha256']}`")
    return "\n".join(lines)


# ---------------------------------------------------------------- atomic output
def write_report(
    path: str | os.PathLike[str],
    report: Mapping[str, Any],
    inputs: Sequence[str | os.PathLike[str]] = (),
    input_ids: Sequence[tuple[int, int]] = (),
) -> tuple[int, int]:
    """Atomically replace ``path``; refuse symlinks, non-files, and any input file."""
    if os.path.basename(os.fspath(path)) in ("", ".", ".."):
        _fail("BAD_OUTPUT", f"not a file path: {path}")
    target = Path(path)
    temp = f".silicon-e44-e45-e46-{secrets.token_hex(12)}.tmp"
    try:
        payload = (
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode(
                "ascii"
            )
            + b"\n"
        )
        protected = set(input_ids)
        for source in inputs:
            info = os.stat(source)
            protected.add((info.st_dev, info.st_ino))
        dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            try:
                current = os.stat(target.name, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(current.st_mode):
                    _fail(
                        "BAD_OUTPUT",
                        f"output is a symlink or not a regular file: {path}",
                    )
                if (current.st_dev, current.st_ino) in protected:
                    _fail("OUTPUT_CLOBBERS_INPUT", str(path))
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(temp, flags, 0o644, dir_fd=dir_fd)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                    written = os.fstat(handle.fileno())
                os.replace(temp, target.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            except BaseException:
                os.unlink(temp, dir_fd=dir_fd)
                raise
            with contextlib.suppress(OSError):
                os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except (OSError, TypeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        _fail("WRITE_FAILED", f"{path}: {exc}")
    return (written.st_dev, written.st_ino)


def retract_report(path: str | os.PathLike[str], identity: tuple[int, int]) -> bool:
    """Unlink ``path`` only if it is still the file ``write_report`` published."""
    try:
        current = os.lstat(path)
        if (current.st_dev, current.st_ino) != identity:
            return False
        os.unlink(path)
    except OSError:
        return False
    return True


# ---------------------------------------------------------------- strict CLI I/O
EXIT_PASS = 0
EXIT_HOLD = 1
EXIT_ERROR = 2


class _ByteWritable(Protocol):
    def write(self, b: memoryview, /) -> int | None: ...
    def flush(self) -> None: ...


def _discard(stream: TextIO) -> None:
    try:
        fd = stream.fileno()
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            if null != fd:
                os.dup2(null, fd)
        finally:
            if null != fd:
                os.close(null)
    except (OSError, ValueError):
        pass


def _write_all_bytes(stream: _ByteWritable, encoded: bytes) -> None:
    view = memoryview(encoded)
    offset = 0
    try:
        while offset < len(view):
            written = stream.write(view[offset:])
            if type(written) is not int or written <= 0:
                raise OSError("stdout write failed or would block")
            offset += written
        stream.flush()
    except (BlockingIOError, OSError, ValueError) as exc:
        raise OSError("stdout write failed or would block") from exc
    finally:
        view.release()


def _write(stream: TextIO | None, text: str) -> bool:
    if stream is None:
        return False
    try:
        raw: _ByteWritable | None = getattr(stream, "buffer", None)
        if raw is not None:
            stream.flush()
            encoding = getattr(stream, "encoding", None) or "utf-8"
            errors = getattr(stream, "errors", None) or "strict"
            _write_all_bytes(raw, text.encode(encoding, errors))
            stream.flush()
        else:
            offset = 0
            while offset < len(text):
                written = stream.write(text[offset:])
                if type(written) is not int or written <= 0:
                    raise OSError("stdout write failed or would block")
                offset += written
            stream.flush()
    except (OSError, ValueError):
        _discard(stream)
        return False
    return True


def _refuse(code: str, detail: str, as_json: bool) -> int:
    _write(sys.stderr, f"ERROR {code}: {detail}\n")
    if as_json:
        failure = {
            "schema_version": REPORT_SCHEMA,
            "verdict": "FAIL",
            "mode": MODE,
            "live_gpu_activation": False,
            "fleet_watt_credit_w": 0.0,
            "speculative_watt_credit_w": 0.0,
            "error_code": code,
            "detail": detail,
        }
        _write(sys.stdout, json.dumps(failure, indent=2, sort_keys=True) + "\n")
    return EXIT_ERROR


def _run_cli(argv: Sequence[str] | None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate SILICON E44 (Llama-3.2-3B), E45 (Qwen2.5-3B), and E46 "
            "(Llama-3.2-1B D=64) multi-family real-LLM KV quantization receipts offline."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help=(
            "validate bundled Bundle 16 E44/E45/E46 receipts and BUNDLE_MANIFEST.json "
            "with all canonical SHA-256 digests immutably locked"
        ),
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="path to a Bundle 16 directory containing receipts/ and BUNDLE_MANIFEST.json",
    )
    parser.add_argument("--e44-receipt", type=Path, default=None)
    parser.add_argument("--e45-receipt", type=Path, default=None)
    parser.add_argument("--e46-receipt", type=Path, default=None)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="optional BUNDLE_MANIFEST.json path (for --e44/--e45/--e46-receipt mode)",
    )
    parser.add_argument("--expected-e44-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e44-receipt-sha256", default=None)
    parser.add_argument("--expected-e44-script-sha256", default=None)
    parser.add_argument("--expected-e45-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e45-receipt-sha256", default=None)
    parser.add_argument("--expected-e45-script-sha256", default=None)
    parser.add_argument("--expected-e46-receipt-file-sha256", default=None)
    parser.add_argument("--expected-e46-receipt-sha256", default=None)
    parser.add_argument("--expected-e46-script-sha256", default=None)
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("summary", "markdown", "json"),
        default="summary",
        help="stdout output format (default: summary)",
    )
    parser.add_argument(
        "--json",
        dest="json_flag",
        action="store_true",
        help="shorthand for --format json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="atomically write the JSON report to this path",
    )
    args = parser.parse_args(argv)
    if args.json_flag and args.fmt not in ("summary", "json"):
        parser.error("--json cannot be combined with --format " + str(args.fmt))
    fmt = "json" if args.json_flag else str(args.fmt)

    triple_flags = (args.e44_receipt, args.e45_receipt, args.e46_receipt)
    triple_mode = any(f is not None for f in triple_flags)
    if triple_mode and any(f is None for f in triple_flags):
        parser.error(
            "--e44-receipt, --e45-receipt, and --e46-receipt must be provided together"
        )
    modes_selected = (
        int(bool(args.archived)) + int(args.bundle_dir is not None) + int(triple_mode)
    )
    if modes_selected == 0:
        parser.error(
            "give one of --archived/--pinned, --bundle-dir DIR, or "
            "--e44-receipt PATH --e45-receipt PATH --e46-receipt PATH"
        )
    if modes_selected > 1:
        parser.error(
            "--archived/--pinned, --bundle-dir, and --e44/--e45/--e46-receipt "
            "are mutually exclusive"
        )
    if not triple_mode and args.manifest is not None:
        parser.error("--manifest can only be used with --e44/--e45/--e46-receipt")
    expected_flags = (
        args.expected_e44_receipt_file_sha256,
        args.expected_e44_receipt_sha256,
        args.expected_e44_script_sha256,
        args.expected_e45_receipt_file_sha256,
        args.expected_e45_receipt_sha256,
        args.expected_e45_script_sha256,
        args.expected_e46_receipt_file_sha256,
        args.expected_e46_receipt_sha256,
        args.expected_e46_script_sha256,
    )
    if args.archived and any(flag is not None for flag in expected_flags):
        parser.error(
            "--expected-* digest flags cannot be combined with --archived/--pinned "
            "(canonical archive digests are immutably locked)"
        )

    as_json = fmt == "json"
    published: tuple[int, int] | None = None
    repo_root = Path(__file__).resolve().parents[2]

    try:
        input_paths: list[Path] = []
        input_ids: list[tuple[int, int]] = []
        manifest_path: Path | None = None
        check_root_manifest = False

        if args.archived:
            e44_path = default_e44_receipt_path(repo_root)
            e45_path = default_e45_receipt_path(repo_root)
            e46_path = default_e46_receipt_path(repo_root)
            manifest_path = default_manifest_path(repo_root)
            exp_e44_file: str | None = EXPECTED_E44_RECEIPT_FILE_SHA256
            exp_e44_seal: str | None = EXPECTED_E44_RECEIPT_SHA256
            exp_e44_script: str | None = EXPECTED_E44_SCRIPT_SHA256
            exp_e45_file: str | None = EXPECTED_E45_RECEIPT_FILE_SHA256
            exp_e45_seal: str | None = EXPECTED_E45_RECEIPT_SHA256
            exp_e45_script: str | None = EXPECTED_E45_SCRIPT_SHA256
            exp_e46_file: str | None = EXPECTED_E46_RECEIPT_FILE_SHA256
            exp_e46_seal: str | None = EXPECTED_E46_RECEIPT_SHA256
            exp_e46_script: str | None = EXPECTED_E46_SCRIPT_SHA256
            check_root_manifest = True
        elif args.bundle_dir is not None:
            bdir = check_regular_directory(args.bundle_dir)
            rdir = check_regular_directory(bdir / "receipts")
            e44_path = rdir / BUNDLED_E44_RECEIPT_NAME
            e45_path = rdir / BUNDLED_E45_RECEIPT_NAME
            e46_path = rdir / BUNDLED_E46_RECEIPT_NAME
            cand = bdir / BUNDLED_MANIFEST_NAME
            try:
                os.lstat(cand)
            except FileNotFoundError:
                manifest_path = None
            except OSError as exc:
                raise ValidationError("UNREADABLE", f"{cand}: {exc.strerror}") from exc
            else:
                manifest_path = cand
            exp_e44_file = args.expected_e44_receipt_file_sha256
            exp_e44_seal = args.expected_e44_receipt_sha256
            exp_e44_script = args.expected_e44_script_sha256
            exp_e45_file = args.expected_e45_receipt_file_sha256
            exp_e45_seal = args.expected_e45_receipt_sha256
            exp_e45_script = args.expected_e45_script_sha256
            exp_e46_file = args.expected_e46_receipt_file_sha256
            exp_e46_seal = args.expected_e46_receipt_sha256
            exp_e46_script = args.expected_e46_script_sha256
        else:
            e44_path = Path(args.e44_receipt)
            e45_path = Path(args.e45_receipt)
            e46_path = Path(args.e46_receipt)
            manifest_path = Path(args.manifest) if args.manifest is not None else None
            exp_e44_file = args.expected_e44_receipt_file_sha256
            exp_e44_seal = args.expected_e44_receipt_sha256
            exp_e44_script = args.expected_e44_script_sha256
            exp_e45_file = args.expected_e45_receipt_file_sha256
            exp_e45_seal = args.expected_e45_receipt_sha256
            exp_e45_script = args.expected_e45_script_sha256
            exp_e46_file = args.expected_e46_receipt_file_sha256
            exp_e46_seal = args.expected_e46_receipt_sha256
            exp_e46_script = args.expected_e46_script_sha256

        input_paths.extend((e44_path, e45_path, e46_path))
        e44_doc, e44_fsha, e44_bytes, e44_id = load_receipt(e44_path)
        e45_doc, e45_fsha, e45_bytes, e45_id = load_receipt(e45_path)
        e46_doc, e46_fsha, e46_bytes, e46_id = load_receipt(e46_path)
        input_ids.extend((e44_id, e45_id, e46_id))

        manifest_doc: dict[str, Any] | None = None
        manifest_fsha: str | None = None
        if manifest_path is not None:
            input_paths.append(manifest_path)
            manifest_doc, manifest_fsha, _, m_id = load_receipt(manifest_path)
            input_ids.append(m_id)

        root_sums_ok = False
        archived_analyzer_path: Path | None = None
        if check_root_manifest:
            if manifest_fsha is None:
                _fail(
                    "MANIFEST_MISMATCH", "archived mode requires BUNDLE_MANIFEST.json"
                )
            (
                root_sums_ok,
                archived_analyzer_path,
                extra_paths,
                extra_ids,
            ) = _verify_archived_bundle16_root(
                repo_root,
                e44_fsha=e44_fsha,
                e45_fsha=e45_fsha,
                e46_fsha=e46_fsha,
                manifest_fsha=manifest_fsha,
            )
            input_paths.extend(extra_paths)
            input_ids.extend(extra_ids)

        report = validate_multifamily_bundle(
            e44_doc,
            e45_doc,
            e46_doc,
            e44_receipt_file_sha256=e44_fsha,
            e45_receipt_file_sha256=e45_fsha,
            e46_receipt_file_sha256=e46_fsha,
            e44_file_bytes=e44_bytes,
            e45_file_bytes=e45_bytes,
            e46_file_bytes=e46_bytes,
            expected_e44_receipt_file_sha256=exp_e44_file,
            expected_e44_receipt_sha256=exp_e44_seal,
            expected_e44_script_sha256=exp_e44_script,
            expected_e45_receipt_file_sha256=exp_e45_file,
            expected_e45_receipt_sha256=exp_e45_seal,
            expected_e45_script_sha256=exp_e45_script,
            expected_e46_receipt_file_sha256=exp_e46_file,
            expected_e46_receipt_sha256=exp_e46_seal,
            expected_e46_script_sha256=exp_e46_script,
            manifest_doc=manifest_doc,
            root_sha256sums_verified=root_sums_ok,
            analyzer_path=archived_analyzer_path,
        )
        if fmt == "markdown":
            text = render_markdown(report)
        elif fmt == "summary":
            text = render_summary(report)
        else:
            text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if args.out is not None:
            published = write_report(args.out, report, input_paths, input_ids)
    except ValidationError as exc:
        return _refuse(exc.code, exc.detail, as_json)
    except Exception as exc:  # noqa: BLE001 — fail closed on unexpected fault
        return _refuse("INTERNAL", f"{type(exc).__name__}: {exc}", as_json)

    payload = text if text.endswith("\n") else text + "\n"
    if not _write(sys.stdout, payload):
        if published is not None:
            retract_report(args.out, published)
        _write(sys.stderr, "ERROR STDOUT: the report could not be written to stdout\n")
        return EXIT_ERROR
    return EXIT_PASS if report["verdict"] == "PASS" else EXIT_HOLD


def main(argv: Sequence[str] | None = None) -> int:
    try:
        code = _run_cli(argv)
    except SystemExit as exc:
        code = exc.code if type(exc.code) is int else EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 — fail closed on unexpected fault
        _write(sys.stderr, f"ERROR INTERNAL: {type(exc).__name__}: {exc}\n")
        code = EXIT_ERROR
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.flush()
        except (OSError, ValueError):
            _discard(stream)
            if stream is sys.stdout:
                code = EXIT_ERROR
    return code


if __name__ == "__main__":
    sys.exit(main())
