"""SILICON E42: 1-Bit SignFWHT128 Unbiased-IP & Live 1M-Token 32L Llama-3-8B validator.

Offline, read-only (apart from atomic ``write_report``), pure-stdlib, zero-assert
(``python3 -B -O``-safe, ``mypy --strict`` clean) validator for the Operation SILICON E42
Tesla T4 (``sm_75``) receipt verifying:
  * Pillar A: Simultaneous physical residency and live 32-layer synthetic-residency
    decode of all 32 Llama-3-8B GQA layers x 1,048,576 packed 1-bit KV tokens
    (``36 B/kv`` SoA = ``9,216.0 MiB``) + 4K FP16 hot window (``512.0 MiB``) + 32L
    W4-g128 linear weights & RMSNorm (``3,536.51 MiB``) + W4-g128 ``embed_tokens`` /
    ``lm_head`` (``532.31 MiB``) + scratch (``15.61 MiB``) on a single 16 GB Tesla T4
    (``13,820.6 MiB`` PyTorch allocated, ``13,973.0 / 15,360.0 MiB`` nvidia-smi,
    ``14,420.2 / 15,360.0 MiB`` NVML with ``939.8 MiB`` free matching ``cudaMemGetInfo``
    against ``14,912.7 MiB`` usable pool and ``447.3 MiB`` driver/ECC reserve; explicit
    FP16 untied ``embed_tokens``/``lm_head`` ``+1,471.69 MiB`` disclosure), live 1M
    Layer-0 FP32 checksums, ``M=1,4,8,16`` 32L latencies, and resident 32L W4-g128 GEMV.
  * Pillar B1: 20-seed isotropic and heavy-tail 10x hybrid cold-1-bit + hot-FP16 proofs
    (including ``SignFWHT128`` rotation ablation) and live 1M CUDA needle rescue proof
    (``cold_mass 0.9941 vs 0.0169``).
  * Pillar B2: Honest real ``Qwen/Qwen2.5-1.5B-Instruct`` hybrid WikiText-2 PPL (1-bit
    noise floor / orthogonal logit variance inflation) and 4K cold-tier Passkey NIAH
    (``6/20 vs 0/20`` L2 collapse) with zero-cold negative controls.
  * Pillar C: ``20/20`` zero-spill ``sm_75`` PTXAS counts, bit-exact pack/unpack and
    numerical accuracy bounds, and single-layer ``M=1`` roofline bandwidth verification
    (explicitly separated from live 32-layer synthetic-residency decode rates).

Strict JSON admission rejects NaN/Inf/overflow floats, duplicate keys, unpaired UTF-16
surrogates, bool-as-int/float across data and metadata, RFC1918 private addresses, and
non-zero ``*credit*`` fields. Supports immutably locked ``--archived`` / ``--pinned``
verification (pinning receipt file SHA-256, canonical ``receipt_sha256`` self-seal,
frozen script SHA-256, and statically AST-extracted ``CUDA_KERNEL_SRC`` SHA-256),
``--format summary|markdown|json``, dynamic ``_build_caveats`` on HOLD receipts, and
atomic ``--out`` with retraction on stdout failure.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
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
    "BUNDLED_RECEIPT_NAME",
    "BUNDLED_RECEIPT_REL",
    "BUNDLED_SCRIPT_NAME",
    "BUNDLED_SCRIPT_REL",
    "DATASET_ID",
    "DATASET_SHA",
    "EXIT_ERROR",
    "EXIT_HOLD",
    "EXIT_PASS",
    "EXPECTED_CUDA_SOURCE_SHA256",
    "EXPECTED_PTXAS_KERNELS",
    "EXPECTED_RECEIPT_FILE_SHA256",
    "EXPECTED_RECEIPT_SHA256",
    "EXPECTED_SCRIPT_SHA256",
    "EXPERIMENT_ID",
    "MODE",
    "MODEL_ID",
    "MODEL_REVISION_SHA",
    "REPORT_SCHEMA",
    "T4_POWER_LIMIT_TOL_W",
    "T4_POWER_LIMIT_W",
    "ValidationError",
    "canonical_json",
    "canonical_sha256",
    "check_regular_directory",
    "default_bundle_dir",
    "default_receipt_path",
    "default_script_path",
    "load_receipt",
    "load_script_digests",
    "load_script_sha256",
    "main",
    "parse_receipt",
    "render_markdown",
    "render_summary",
    "retract_report",
    "validate_archived_e42",
    "validate_bundled_e42",
    "validate_e42_receipt",
    "validate_evidence_dir",
    "verify_sha256sums_manifest",
    "wilson_ci95",
    "write_report",
]

REPORT_SCHEMA = "boylenet.silicon.e42.1bit_1m_t4_validator_report.v1"
MODE = "OFFLINE_RECEIPT_VERIFICATION"
EXPERIMENT_ID = "E42-1BIT-UNBIASED-1M-T4"

BUNDLED_DIR_REL = Path("14_colab_t4_1bit_1m_kv_e42")
BUNDLED_SCRIPT_NAME = "e42_1bit_unbiased_1m_t4.py"
BUNDLED_RECEIPT_NAME = "e42_1bit_unbiased_1m_t4_receipt.json"
BUNDLED_SCRIPT_REL = BUNDLED_DIR_REL / BUNDLED_SCRIPT_NAME
BUNDLED_RECEIPT_REL = BUNDLED_DIR_REL / BUNDLED_RECEIPT_NAME

EXPECTED_SCRIPT_SHA256 = (
    "972424b02447bfa60166d41395769eb0db4806caece62c3aba882fde3b273692"
)
EXPECTED_RECEIPT_FILE_SHA256 = (
    "20ccfb623cb3db46a886aa067ce461e3e7bf266696967d1ec4be62286ae7d328"
)
EXPECTED_RECEIPT_SHA256 = (
    "1a14b3ad7ed6e2a469b0ebf59c30475c8ee0ec33cf33d8d62fd2b738cb32e79b"
)
EXPECTED_CUDA_SOURCE_SHA256 = (
    "a16b53f3ee5d68d8d189f1b96e3be2e954e20484c3ce8af0ac19d0a029dfcfa6"
)

EXPECTED_ARCHIVE_FILES: frozenset[str] = frozenset(
    {BUNDLED_SCRIPT_NAME, BUNDLED_RECEIPT_NAME}
)

MAX_BYTES = 4 << 20  # 4 MiB ceiling
MAX_DEPTH = 64
MAX_STRING = 4096
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

GPU_NAME = "Tesla T4"
COMPUTE_CAPABILITY: tuple[int, int] = (7, 5)
T4_POWER_LIMIT_W = 70.0
T4_POWER_LIMIT_TOL_W = 0.5
T4_PEAK_BW_GB_S = 320.0
T4_FP16_HEADROOM_RESERVE_MIB = 250.0

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION_SHA = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DATASET_ID = "Salesforce/wikitext"
DATASET_SHA = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_NUM_CHARS = 1288512
WILSON_Z_95 = 1.959963984540054

# Llama-3-8B physical geometry & exact buffer sizes
LLAMA3_NUM_LAYERS = 32
LLAMA3_NUM_Q_HEADS = 32
LLAMA3_NUM_KV_HEADS = 8
LLAMA3_GQA_RATIO = 4
LLAMA3_HEAD_DIM = 128
LLAMA3_HIDDEN_SIZE = 4096
LLAMA3_INTERMEDIATE_SIZE = 14336
LLAMA3_VOCAB_SIZE = 128256
LLAMA3_N_TOKENS_1M = 1048576
LLAMA3_N_HOT_4K = 4096
LLAMA3_BYTES_PER_KV_1BIT = 36
LLAMA3_BYTES_PER_KV_FP16 = 512

_W4_PARAMS_PER_LAYER = (
    LLAMA3_HIDDEN_SIZE * LLAMA3_HIDDEN_SIZE
    + (LLAMA3_NUM_KV_HEADS * LLAMA3_HEAD_DIM) * LLAMA3_HIDDEN_SIZE
    + (LLAMA3_NUM_KV_HEADS * LLAMA3_HEAD_DIM) * LLAMA3_HIDDEN_SIZE
    + LLAMA3_HIDDEN_SIZE * LLAMA3_HIDDEN_SIZE
    + LLAMA3_INTERMEDIATE_SIZE * LLAMA3_HIDDEN_SIZE
    + LLAMA3_INTERMEDIATE_SIZE * LLAMA3_HIDDEN_SIZE
    + LLAMA3_HIDDEN_SIZE * LLAMA3_INTERMEDIATE_SIZE
)
_W4_32L_WEIGHTS_ONLY_BYTES = LLAMA3_NUM_LAYERS * (
    (_W4_PARAMS_PER_LAYER // 8) * 4 + (_W4_PARAMS_PER_LAYER // 128) * 4
)
_W4_32L_LINEAR_PLUS_NORM_BYTES = (
    _W4_32L_WEIGHTS_ONLY_BYTES + (LLAMA3_NUM_LAYERS * 2 + 1) * LLAMA3_HIDDEN_SIZE * 2
)
_EMB_LM_PARAMS = 2 * LLAMA3_VOCAB_SIZE * LLAMA3_HIDDEN_SIZE
_W4_EMB_LM_BYTES = (_EMB_LM_PARAMS // 8) * 4 + (_EMB_LM_PARAMS // 128) * 4
_KV_COLD_1M_32L_BYTES = (
    LLAMA3_NUM_LAYERS
    * LLAMA3_NUM_KV_HEADS
    * LLAMA3_N_TOKENS_1M
    * LLAMA3_BYTES_PER_KV_1BIT
)
_KV_HOT_4K_32L_BYTES = (
    LLAMA3_NUM_LAYERS * LLAMA3_NUM_KV_HEADS * LLAMA3_N_HOT_4K * LLAMA3_BYTES_PER_KV_FP16
)
_SPLITK_SCRATCH_BYTES = (
    (16 * LLAMA3_NUM_Q_HEADS * 60 * 4) * 2
    + 16 * LLAMA3_NUM_Q_HEADS * 60 * LLAMA3_HEAD_DIM * 4
    + 16 * LLAMA3_NUM_Q_HEADS * LLAMA3_HEAD_DIM * 4
    + 16 * LLAMA3_NUM_Q_HEADS * 4
    + (LLAMA3_HIDDEN_SIZE + LLAMA3_INTERMEDIATE_SIZE + LLAMA3_INTERMEDIATE_SIZE) * 4
)
_TOTAL_RESIDENT_BYTES = (
    _KV_COLD_1M_32L_BYTES
    + _KV_HOT_4K_32L_BYTES
    + _W4_32L_LINEAR_PLUS_NORM_BYTES
    + _W4_EMB_LM_BYTES
    + _SPLITK_SCRATCH_BYTES
)
_FP16_EMB_LM_MIB = (_EMB_LM_PARAMS * 2) / (1024.0 * 1024.0)

EXPECTED_PTXAS_KERNELS: frozenset[str] = frozenset(
    {
        "_Z20k_fused_popc_q1_k1v1ILi16EEvPK5uint4PKfS2_PK6__halfS2_S7_PfS8_S8_iiiiiiif",
        "_Z20k_fused_popc_q1_k1v1ILi8EEvPK5uint4PKfS2_PK6__halfS2_S7_PfS8_S8_iiiiiiif",
        "_Z20k_fused_popc_q1_k1v1ILi4EEvPK5uint4PKfS2_PK6__halfS2_S7_PfS8_S8_iiiiiiif",
        "_Z20k_fused_popc_q1_k1v1ILi1EEvPK5uint4PKfS2_PK6__halfS2_S7_PfS8_S8_iiiiiiif",
        "_Z23k_fused_wmma_qfp16_k1v1ILi16EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z23k_fused_wmma_qfp16_k1v1ILi8EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z23k_fused_wmma_qfp16_k1v1ILi4EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z23k_fused_wmma_qfp16_k1v1ILi1EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z22k_fused_lut_qfp16_k1v1ILi16EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z22k_fused_lut_qfp16_k1v1ILi8EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z22k_fused_lut_qfp16_k1v1ILi4EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z22k_fused_lut_qfp16_k1v1ILi1EEvPKfPK5uint4PK6__halfS4_S7_PfS8_S8_iiiiiiif",
        "_Z14k_w4_g128_gemvPK5uint4PK7__half2PKfPfii",
        "_Z15k_splitk_reducePKfS0_S0_PfS1_iii",
        "_Z17k_hot_fp16_splitkPKfPK6__halfS3_PfS4_S4_iiiiiiif",
        "_Z25k_naive_unpack_qfp16_k1v1PKfPK5uint4PK6__halfS3_S6_PfS7_S7_iiiiiiif",
        "_Z22k_fill_w4_scales_zerosP7__half2lj",
        "_Z27k_fill_half_gaussian_approxP6__halfljf",
        "_Z18k_fill_u32_patternPjlj",
        "_Z14k_fill_kv_1bitP5uint4P6__halfS0_S2_ljff",
    }
)

# Exact legacy field key present in the verbatim self-sealed receipt JSON.
_GROUNDING_KEY = "e43b_context_honest_grounding"

_TOP_FIELDS = frozenset(
    {
        "experiment",
        "timestamp_utc",
        "script_sha256",
        "script_sha256_source",
        "hardware_start",
        "software",
        _GROUNDING_KEY,
        "cuda_build",
        "pillar_c_correctness_and_roofline",
        "pillar_a_live_1m_32layer_llama3",
        "pillar_b1_hybrid_tiered_proof",
        "pillar_b2_real_llm_hybrid_qwen25",
        "status",
        "hardware_end",
        "total_wall_s",
        "receipt_sha256",
    }
)
_TELEM_PAIR_FIELDS = frozenset({"nvml", "nvidia_smi"})
_NVML_FIELDS = frozenset(
    {
        "gpu_name",
        "driver_version",
        "nvml_vram_total_mib",
        "nvml_vram_used_mib",
        "nvml_vram_free_mib",
        "cuda_mem_get_info_total_mib",
        "cuda_mem_get_info_free_mib",
        "torch_allocated_mib",
        "torch_reserved_mib",
        "torch_max_allocated_mib",
        "power_draw_w",
        "enforced_power_cap_w",
        "mgmt_power_cap_w",
        "power_cap_70w_ok",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)
_SMI_FIELDS = frozenset(
    {
        "raw_csv",
        "name",
        "driver_version",
        "memory_total_mib",
        "memory_used_mib",
        "memory_free_mib",
        "power_draw_w",
        "power_limit_w",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
    }
)
_SW_FIELDS = frozenset(
    {"python_version", "torch_version", "cuda_version_torch", "compute_capability"}
)
_GROUNDING_FIELDS = frozenset({"prior_result", "e42_hypothesis"})
_CUDA_BUILD_FIELDS = frozenset(
    {"compile_wall_s", "nvcc_version", "nvcc_cmd", "cuda_src_sha256", "ptxas_kernels"}
)
_PTXAS_REQ_FIELDS = frozenset({"spill_stores_b", "spill_loads_b", "registers"})
_PTXAS_ALL_FIELDS = _PTXAS_REQ_FIELDS | {"smem_bytes"}

_PILLAR_C_FIELDS = frozenset(
    {"bit_exact_and_numerical_verification", "single_layer_roofline_m1"}
)
_PILLAR_C_BIT_FIELDS = frozenset(
    {
        "u32_pack_unpack_bit_errors",
        "n_cold",
        "n_hot",
        "cases",
        "w4_g128_gemv_max_abs_err",
    }
)
_PILLAR_C_CASES: tuple[str, ...] = ("M=1", "M=4", "M=8", "M=16")
_PILLAR_C_CASE_FIELDS = frozenset(
    {
        "naive_max_abs_err",
        "fused_lut_simt_max_abs_err",
        "fused_wmma_max_abs_err",
        "fused_wmma_rel_l2_err",
        "fused_popc_wmma_max_abs_err",
        "hybrid_cold1bit_hotfp16_max_abs_err",
        "hybrid_cold_mass_max_abs_err",
        "pass",
    }
)
_ROOFLINE_NS: tuple[tuple[str, int], ...] = (
    ("N=4096", 4096),
    ("N=32768", 32768),
    ("N=131072", 131072),
    ("N=1048576", 1048576),
)
_ROOFLINE_NODE_FIELDS = frozenset(
    {
        "n_tokens",
        "split_k",
        "kv_bytes_1layer",
        "kernels",
        "speedup_lut_simt_vs_naive",
        "speedup_wmma_vs_naive",
        "speedup_popc_wmma_vs_naive",
    }
)
_ROOFLINE_KERNELS: tuple[str, ...] = (
    "naive_unpack_qfp16",
    "fused_lut_simt_qfp16",
    "fused_wmma_qfp16",
    "fused_popc_wmma_q1",
)
_ROOFLINE_ENTRY_FIELDS = frozenset(
    {"median_ms", "min_ms", "p90_ms", "dram_gb_s", "pct_t4_320gbs_peak"}
)

_PILLAR_A_FIELDS = frozenset(
    {
        "llama3_8b_geometry",
        "vram_accounting",
        "telemetry_pre_alloc",
        "telemetry_post_alloc",
        "telemetry_mid_1m_decode",
        "telemetry_peak_end",
        "live_1m_layer0_checksums",
        "decode_benchmarks_32layer",
        "resident_w4_g128_gemv_32layer",
    }
)
_GEOM_FIELDS = frozenset(
    {
        "num_layers",
        "num_q_heads",
        "num_kv_heads",
        "gqa_ratio",
        "head_dim",
        "hidden_size",
        "intermediate_size",
        "vocab_size",
        "n_tokens_1m",
        "n_hot_fp16",
    }
)
_VRAM_FIELDS = frozenset(
    {
        "t4_usable_vram_mib",
        "kv_cold_1m_32l_bytes",
        "kv_cold_1m_32l_mib",
        "kv_cold_1m_32l_gib",
        "kv_cold_bytes_per_kv",
        "kv_cold_aligned_40b_hypothetical_gib",
        "kv_hot_4k_32l_bytes",
        "kv_hot_4k_32l_mib",
        "w4_32l_linear_plus_norm_bytes",
        "w4_32l_linear_plus_norm_mib",
        "w4_32l_linear_plus_norm_gib",
        "w4_embed_plus_lm_head_bytes",
        "w4_embed_plus_lm_head_mib",
        "splitk_scratch_mib",
        "total_resident_tensors_bytes",
        "total_resident_tensors_mib",
        "total_resident_tensors_gib",
        "torch_memory_allocated_mib",
        "torch_max_memory_allocated_mib",
        "torch_memory_reserved_mib",
        "cuda_mem_get_info_free_mib",
        "nvidia_smi_used_mib",
        "nvidia_smi_free_mib",
        "nvidia_smi_total_mib",
        "zero_host_swap_verified",
        "in_place_gpu_fill_ms",
        "fp16_embed_lm_head_disclosure",
    }
)
_DISC_FIELDS = frozenset(
    {
        "embed_tokens_fp16_mib",
        "lm_head_fp16_mib",
        "combined_fp16_embed_lm_head_mib",
        "combined_w4_g128_embed_lm_head_mib",
        "delta_fp16_minus_w4_mib",
        "projected_total_with_fp16_embed_lm_head_mib",
        "would_exceed_t4_usable_vram",
        "honest_note",
    }
)
_CHECKSUMS_FIELDS = frozenset(
    {
        "layer_verified",
        "n_tokens_verified",
        "pure_1m_fused_wmma",
        "pure_1m_fused_popc_wmma",
        "hybrid_1m_cold1bit_hot4kfp16",
        "pass",
    }
)
_CSUM_WMMA_FIELDS = frozenset(
    {
        "max_abs_err_vs_fp32_pytorch",
        "rel_l2_err",
        "cuda_output_sha256",
        "pytorch_ref_sha256",
        "output_l2_norm",
    }
)
_CSUM_POPC_FIELDS = frozenset(
    {
        "max_abs_err_vs_fp32_pytorch",
        "cuda_output_sha256",
        "pytorch_ref_sha256",
        "output_l2_norm",
    }
)
_CSUM_HYBRID_FIELDS = frozenset(
    {
        "n_cold",
        "n_hot",
        "max_abs_err_vs_fp32_pytorch",
        "cold_mass_max_abs_err",
        "cuda_output_sha256",
        "output_l2_norm",
    }
)
_DECODE_PATHS: tuple[str, ...] = (
    "pure_1m_fused_wmma_qfp16",
    "pure_1m_fused_popc_wmma_q1",
    "hybrid_1m_cold1bit_hot4kfp16",
)
_DECODE_MS: tuple[tuple[str, int], ...] = (
    ("M=1", 1),
    ("M=4", 4),
    ("M=8", 8),
    ("M=16", 16),
)
_DECODE_ENTRY_FIELDS = frozenset(
    {
        "M",
        "total_32l_median_ms",
        "total_32l_min_ms",
        "total_32l_max_ms",
        "per_layer_ms",
        "kv_attn_tok_per_s",
        "bytes_read_32l_gb",
        "achieved_dram_gb_s",
        "pct_t4_320gbs_peak",
        "last_layer_out_sha256",
    }
)
_W4_GEMV_FIELDS = frozenset(
    {
        "m",
        "w4_32l_bytes_read_gb",
        "total_32l_w4_gemv_median_ms",
        "per_layer_w4_gemv_ms",
        "achieved_dram_gb_s",
        "combined_m1_pure_1m_wmma_plus_w4_ms",
        "combined_m1_pure_1m_wmma_plus_w4_tok_s",
        "combined_m1_hybrid_1m_wmma_plus_w4_ms",
        "combined_m1_hybrid_1m_wmma_plus_w4_tok_s",
        "combined_m1_pure_1m_popc_plus_w4_ms",
        "combined_m1_pure_1m_popc_plus_w4_tok_s",
        "note",
    }
)

_PILLAR_B1_FIELDS = frozenset(
    {"multi_seed_hybrid_tiered_proof", "live_1m_cuda_hybrid_needle_proof"}
)
_B1_MS_FIELDS = frozenset(
    {"num_seeds", "n_cold", "n_hot_fp16", "hot_distractor_cos", "norm_scale", "regimes"}
)
_B1_REGIMES: tuple[str, ...] = ("isotropic_gaussian", "heavy_tail_outliers_10x")
_B1_COS_KEYS: tuple[str, ...] = ("cos=1.00", "cos=0.90", "cos=0.85", "cos=0.80")
_B1_METHODS: tuple[str, ...] = (
    "fp16_exact",
    "hybrid_cold_k1_l2__hot_fp16",
    "hybrid_cold_k1_const_pi2__hot_fp16",
    "hybrid_cold_k1_uip__hot_fp16",
    "hybrid_cold_k1_unrot_uip__hot_fp16",
    "uniform_all_k1_l2",
    "uniform_all_k1_uip",
)
_B1_METRICS: tuple[str, ...] = (
    "needle_logit_bias",
    "cold_mass_ratio",
    "needle_mass",
    "top1_acc",
    "attn_l2_err",
    "attn_cos",
)
_STAT_FIELDS = frozenset({"mean", "std", "ci95"})
_B1_LIVE_FIELDS = frozenset(
    {"n_cold", "n_hot_fp16", "n_total", "needle_depth", "num_trials", "methods"}
)
_B1_LIVE_METHODS: tuple[str, ...] = ("cold_k1_l2__hot_fp16", "cold_k1_uip__hot_fp16")
_B1_LIVE_METRICS: tuple[str, ...] = (
    "cold_mass",
    "needle_v_cos",
    "hot_distractor_v_cos",
)

_PILLAR_B2_FIELDS = frozenset(
    {
        "model_id",
        "model_revision_sha",
        "dataset",
        "elapsed_s",
        "wikitext2_hybrid_ppl",
        "cold_tier_4k_niah",
    }
)
_B2_DATASET_FIELDS = frozenset({"dataset_id", "dataset_sha", "num_chars"})
_B2_WT_FIELDS = frozenset(
    {
        "num_windows",
        "prefill_len",
        "eval_tokens_per_window",
        "total_eval_predictions",
        "hot_window",
        "methods",
        "uip_minus_l2_delta_nll",
    }
)
_B2_HOT_FIELDS = frozenset({"sinks", "recent_fp16", "cold_fraction"})
_B2_METHODS: tuple[str, ...] = (
    "fp16_ref",
    "hybrid_cold_k1v1_l2__hot_fp16",
    "hybrid_cold_k1v1_const__hot_fp16",
    "hybrid_cold_k1v1_uip__hot_fp16",
    "neg_ctrl_zero_cold__hot_fp16",
)
_B2_WT_METHOD_FIELDS = frozenset(
    {"ppl", "mean_nll", "delta_nll_vs_fp16", "per_window_nll"}
)
_B2_NIAH_FIELDS = frozenset(
    {
        "seq_len",
        "num_trials",
        "hot_window",
        "needle_strictly_in_cold_tier_verified",
        "neg_ctrl_zero_cold_exact_zero",
        "methods",
    }
)
_B2_NIAH_METHOD_FIELDS = frozenset(
    {"exact_matches", "total_trials", "accuracy", "wilson_ci95"}
)

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_MANIFEST_LINE_RE = re.compile(r"^([0-9a-f]{64})  ([^/\x00]+)$")
_RFC1918_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r")\b"
)


class ValidationError(ValueError):
    """Refused/malformed/tampered/contradictory input or output path (CLI exit 2)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _fail(code: str, detail: str) -> NoReturn:
    raise ValidationError(code, detail)


def _cmp_op(lhs: float, rhs: float) -> str:
    if lhs < rhs:
        return "<"
    if lhs > rhs:
        return ">"
    return "=="


def default_bundle_dir() -> Path:
    """Return the path to the bundled Bundle 14 directory in this repository."""
    return Path(__file__).resolve().parents[2] / BUNDLED_DIR_REL


def default_receipt_path() -> Path:
    """Return the path to the bundled verbatim E42 Tesla T4 receipt JSON."""
    return Path(__file__).resolve().parents[2] / BUNDLED_RECEIPT_REL


def default_script_path() -> Path:
    """Return the path to the bundled verbatim E42 benchmark script."""
    return Path(__file__).resolve().parents[2] / BUNDLED_SCRIPT_REL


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
    """Parse receipt bytes strictly without admitting NaN/Inf, surrogates, or dup keys."""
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
) -> tuple[dict[str, Any], str, tuple[int, int]]:
    """Read and strictly parse a receipt; return (doc, file_sha256, (st_dev, st_ino))."""
    raw, identity = _read_regular_file(path)
    return parse_receipt(raw), hashlib.sha256(raw).hexdigest(), identity


def load_script_sha256(
    path: str | os.PathLike[str],
) -> tuple[str, tuple[int, int]]:
    """Read a regular script file and return (file_sha256, (st_dev, st_ino))."""
    raw, identity = _read_regular_file(path)
    return hashlib.sha256(raw).hexdigest(), identity


def _extract_cuda_kernel_src(tree: ast.Module, path: str | os.PathLike[str]) -> str:
    """Statically extract the unique module-level ``CUDA_KERNEL_SRC`` string literal."""
    found: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "CUDA_KERNEL_SRC":
                    if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str
                    ):
                        found.append(node.value.value)
                    else:
                        _fail(
                            "BAD_CUDA_SRC",
                            f"{path}: CUDA_KERNEL_SRC must be a static string literal",
                        )
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "CUDA_KERNEL_SRC"
        ):
            if isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, str
            ):
                found.append(node.value.value)
            else:
                _fail(
                    "BAD_CUDA_SRC",
                    f"{path}: CUDA_KERNEL_SRC must be a static string literal",
                )
    if len(found) != 1:
        _fail(
            "BAD_CUDA_SRC",
            f"{path}: expected exactly 1 top-level CUDA_KERNEL_SRC, found {len(found)}",
        )
    # Reject any non-Load reference (Store/Del) to CUDA_KERNEL_SRC outside the single assignment.
    store_count = 0
    for walk_node in ast.walk(tree):
        if (
            isinstance(walk_node, ast.Name)
            and walk_node.id == "CUDA_KERNEL_SRC"
            and isinstance(walk_node.ctx, (ast.Store, ast.Del))
        ):
            store_count += 1
        elif (
            isinstance(walk_node, ast.Attribute)
            and walk_node.attr == "CUDA_KERNEL_SRC"
            and isinstance(walk_node.ctx, (ast.Store, ast.Del))
        ):
            _fail("BAD_CUDA_SRC", f"{path}: attribute mutation of CUDA_KERNEL_SRC")
    if store_count != 1:
        _fail(
            "BAD_CUDA_SRC",
            f"{path}: CUDA_KERNEL_SRC is rebound or deleted ({store_count} writes)",
        )
    return found[0]


def load_script_digests(
    path: str | os.PathLike[str],
) -> tuple[str, str, tuple[int, int]]:
    """Read frozen E42 script and return ``(script_sha256, cuda_src_sha256, (dev, ino))``."""
    raw, identity = _read_regular_file(path)
    file_sha = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_SCRIPT_UTF8", f"{path} is not valid UTF-8")
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        _fail("BAD_SCRIPT_SYNTAX", f"{path}: {exc}")
    cuda_src = _extract_cuda_kernel_src(tree, path)
    cuda_sha = hashlib.sha256(cuda_src.encode("utf-8")).hexdigest()
    return file_sha, cuda_sha, identity


def verify_sha256sums_manifest(
    evidence_dir: str | os.PathLike[str],
    *,
    required_files: frozenset[str] | None = None,
) -> dict[str, str]:
    """Verify ``SHA256SUMS.txt`` inside ``evidence_dir`` safely (no symlinks/traversal)."""
    base = check_regular_directory(evidence_dir)
    manifest_path = base / "SHA256SUMS.txt"
    raw, _ = _read_regular_file(manifest_path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_MANIFEST", "SHA256SUMS.txt is not valid UTF-8")
    entries: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _MANIFEST_LINE_RE.match(line)
        if match is None:
            _fail("BAD_MANIFEST", f"line {lineno}: invalid SHA256SUMS format")
        digest, fname = match.group(1), match.group(2)
        if fname in ("", ".", "..", "SHA256SUMS.txt") or "\\" in fname:
            _fail("BAD_MANIFEST", f"line {lineno}: unsafe filename {fname!r}")
        if fname in entries:
            _fail("BAD_MANIFEST", f"line {lineno}: duplicate entry {fname!r}")
        file_raw, _ = _read_regular_file(base / fname)
        actual = hashlib.sha256(file_raw).hexdigest()
        if not hmac.compare_digest(actual, digest):
            _fail("MANIFEST_MISMATCH", f"{fname}: expected {digest}, got {actual}")
        entries[fname] = digest
    if not entries:
        _fail("BAD_MANIFEST", "SHA256SUMS.txt is empty")
    if required_files is not None:
        missing = sorted(required_files - set(entries))
        if missing:
            _fail("MANIFEST_MISSING_ENTRY", f"missing entries: {missing}")
    return entries


def _verify_root_sha256sums(
    root: Path,
    receipt_rel: Path,
    receipt_sha: str,
    script_rel: Path,
    script_sha: str,
) -> bool:
    """Verify root ``SHA256SUMS.txt`` entries for Bundle 14 when the root manifest exists."""
    sums_path = root / "SHA256SUMS.txt"
    try:
        os.lstat(sums_path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        _fail("UNREADABLE", f"{sums_path}: {exc.strerror}")
    raw, _ = _read_regular_file(sums_path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("BAD_MANIFEST", "SHA256SUMS.txt is not valid UTF-8")
    want = {
        receipt_rel.as_posix(): receipt_sha,
        script_rel.as_posix(): script_sha,
    }
    found: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split("  ", 1)
        if len(parts) == 2 and parts[1] in want:
            if parts[1] in found:
                _fail("BAD_MANIFEST", f"duplicate entry in SHA256SUMS.txt: {parts[1]}")
            found[parts[1]] = parts[0]
    if len(found) != len(want):
        return False
    for rel, exp in want.items():
        if not hmac.compare_digest(found[rel], exp):
            _fail(
                "MANIFEST_MISMATCH",
                f"{rel}: SHA256SUMS.txt has {found[rel]}, actual {exp}",
            )
    return True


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
                _fail("PRIVATE_IP_DETECTED", f"{path}: RFC1918 address in receipt")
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


def _req_sha256(obj: Mapping[str, Any], key: str, where: str) -> str:
    val = _req_str(obj, key, where)
    if _SHA_RE.match(val) is None:
        _fail("BAD_SHA256", f"{where}.{key}: invalid lowercase sha256 {val!r}")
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
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        _fail("BAD_TYPE", f"{where}.{key}: expected finite number (not bool)")
    fv = float(val)
    if not math.isfinite(fv):
        _fail("NON_FINITE", f"{where}.{key}: non-finite value {val!r}")
    if lo is not None and fv < lo:
        _fail("BAD_RANGE", f"{where}.{key}={fv} < {lo}")
    if hi is not None and fv > hi:
        _fail("BAD_RANGE", f"{where}.{key}={fv} > {hi}")
    return fv


def _check_close(
    label: str,
    actual: float,
    expected: float,
    *,
    abs_tol: float = 1e-4,
    rel_tol: float = 0.0,
) -> None:
    tol = max(abs_tol, rel_tol * max(abs(actual), abs(expected)))
    if not math.isfinite(actual) or not math.isfinite(expected):
        _fail("NON_FINITE", f"{label}: non-finite comparison")
    if abs(actual - expected) > tol:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{label}: actual={actual!r} expected={expected!r} tol={tol!r}",
        )


def _check_pin(label: str, actual: str, expected: str | None) -> None:
    if expected is None:
        return
    if _SHA_RE.match(expected) is None:
        _fail("BAD_PIN", f"{label}: expected pin is not 64-hex sha256")
    if not hmac.compare_digest(actual, expected):
        _fail("DIGEST_MISMATCH", f"{label}: actual={actual} expected={expected}")


def _check_stat_block(
    obj: Mapping[str, Any],
    where: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    ci_tol: float = 1e-3,
) -> tuple[float, float, float, float]:
    _req_exact_keys(obj, _STAT_FIELDS, where)
    mean = _req_float(obj, "mean", where, lo=lo, hi=hi)
    std = _req_float(obj, "std", where, lo=0.0)
    ci_raw = _req_list(obj, "ci95", where)
    if len(ci_raw) != 2:
        _fail("BAD_CI", f"{where}.ci95: expected length 2")
    ci_vals: list[float] = []
    for idx, elem in enumerate(ci_raw):
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            _fail("BAD_TYPE", f"{where}.ci95[{idx}]: expected finite number")
        fe = float(elem)
        if not math.isfinite(fe):
            _fail("NON_FINITE", f"{where}.ci95[{idx}]: non-finite")
        ci_vals.append(fe)
    clo, chi = ci_vals
    if clo > chi + 1e-12:
        _fail("BAD_CI", f"{where}.ci95: inverted interval [{clo}, {chi}]")
    if not (clo - ci_tol <= mean <= chi + ci_tol):
        _fail("BAD_CI", f"{where}: mean={mean} outside ci95=[{clo}, {chi}]")
    return mean, std, clo, chi


def _check_wilson_pair(raw: list[Any], where: str) -> tuple[float, float]:
    if len(raw) != 2:
        _fail("BAD_CI", f"{where}: expected length 2")
    vals: list[float] = []
    for idx, elem in enumerate(raw):
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            _fail("BAD_TYPE", f"{where}[{idx}]: expected finite number")
        fv = float(elem)
        if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
            _fail("BAD_RANGE", f"{where}[{idx}]={fv} outside [0, 1]")
        vals.append(fv)
    if vals[0] > vals[1]:
        _fail("BAD_CI", f"{where}: inverted Wilson interval {vals}")
    return vals[0], vals[1]


# ---------------------------------------------------------------- telemetry checks
def _parse_smi_csv(raw_csv: str, where: str) -> list[str]:
    parts = [p.strip() for p in raw_csv.split(",")]
    if len(parts) != 10:
        _fail("BAD_TELEMETRY", f"{where}.raw_csv: expected 10 fields, got {len(parts)}")
    return parts


def _validate_nvml(
    nvml: Mapping[str, Any], where: str, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(nvml, _NVML_FIELDS, where)
    gpu_name = _req_str(nvml, "gpu_name", where)
    driver = _req_str(nvml, "driver_version", where)
    tot = _req_float(nvml, "nvml_vram_total_mib", where, lo=1.0)
    used = _req_float(nvml, "nvml_vram_used_mib", where, lo=0.0)
    free = _req_float(nvml, "nvml_vram_free_mib", where, lo=0.0)
    c_tot = _req_float(nvml, "cuda_mem_get_info_total_mib", where, lo=1.0)
    c_free = _req_float(nvml, "cuda_mem_get_info_free_mib", where, lo=0.0)
    t_alloc = _req_float(nvml, "torch_allocated_mib", where, lo=0.0)
    t_res = _req_float(nvml, "torch_reserved_mib", where, lo=0.0)
    t_max = _req_float(nvml, "torch_max_allocated_mib", where, lo=0.0)
    pwr = _req_float(nvml, "power_draw_w", where, lo=0.0, hi=500.0)
    enf = _req_float(nvml, "enforced_power_cap_w", where, lo=1.0, hi=1000.0)
    mgmt = _req_float(nvml, "mgmt_power_cap_w", where, lo=1.0, hi=1000.0)
    ok_70 = _req_bool(nvml, "power_cap_70w_ok", where)
    temp = _req_int(nvml, "temp_c", where, lo=0, hi=130)
    sm_clk = _req_int(nvml, "sm_clock_mhz", where, lo=0, hi=4000)
    mem_clk = _req_int(nvml, "mem_clock_mhz", where, lo=0, hi=20000)

    _check_close(f"{where}.nvml_vram_sum", used + free, tot, abs_tol=0.6)
    if c_tot > tot + 0.6:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: cuda_mem_get_info_total_mib {c_tot} > nvml_vram_total_mib {tot}",
        )
    if c_free > c_tot + 0.6:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: cuda_mem_get_info_free_mib {c_free} > total {c_tot}",
        )
    if t_alloc > t_res + 0.6:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: torch_allocated_mib {t_alloc} > reserved {t_res}",
        )
    if t_alloc > t_max + 0.6:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: torch_allocated_mib {t_alloc} > max_allocated {t_max}",
        )

    caps_ok = (
        abs(enf - T4_POWER_LIMIT_W) <= T4_POWER_LIMIT_TOL_W
        and abs(mgmt - T4_POWER_LIMIT_W) <= T4_POWER_LIMIT_TOL_W
    )
    if ok_70 != caps_ok:
        _fail(
            "INCONSISTENT_POWER_FLAG",
            f"{where}: power_cap_70w_ok={ok_70} disagrees with "
            f"enforced={enf} W, mgmt={mgmt} W",
        )
    if gpu_name != GPU_NAME:
        holds.append("NON_T4_GPU")
    if not ok_70:
        holds.append("NON_70W_POWER_LIMIT")
    return {
        "gpu_name": gpu_name,
        "driver_version": driver,
        "nvml_vram_total_mib": tot,
        "nvml_vram_used_mib": used,
        "nvml_vram_free_mib": free,
        "cuda_mem_get_info_total_mib": c_tot,
        "cuda_mem_get_info_free_mib": c_free,
        "torch_allocated_mib": t_alloc,
        "torch_reserved_mib": t_res,
        "torch_max_allocated_mib": t_max,
        "power_draw_w": pwr,
        "enforced_power_cap_w": enf,
        "mgmt_power_cap_w": mgmt,
        "power_cap_70w_ok": ok_70,
        "temp_c": temp,
        "sm_clock_mhz": sm_clk,
        "mem_clock_mhz": mem_clk,
    }


def _validate_smi(
    smi: Mapping[str, Any], where: str, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(smi, _SMI_FIELDS, where)
    raw_csv = _req_str(smi, "raw_csv", where)
    name = _req_str(smi, "name", where)
    driver = _req_str(smi, "driver_version", where)
    mem_tot = _req_float(smi, "memory_total_mib", where, lo=1.0)
    mem_used = _req_float(smi, "memory_used_mib", where, lo=0.0)
    mem_free = _req_float(smi, "memory_free_mib", where, lo=0.0)
    pwr = _req_float(smi, "power_draw_w", where, lo=0.0, hi=500.0)
    plim = _req_float(smi, "power_limit_w", where, lo=1.0, hi=1000.0)
    temp = _req_int(smi, "temp_c", where, lo=0, hi=130)
    sm_clk = _req_int(smi, "sm_clock_mhz", where, lo=0, hi=4000)
    mem_clk = _req_int(smi, "mem_clock_mhz", where, lo=0, hi=20000)

    parts = _parse_smi_csv(raw_csv, where)
    if parts[0] != name:
        _fail(
            "BAD_TELEMETRY", f"{where}.raw_csv name mismatch: {parts[0]!r} vs {name!r}"
        )
    if parts[1] != driver:
        _fail(
            "BAD_TELEMETRY",
            f"{where}.raw_csv driver mismatch: {parts[1]!r} vs {driver!r}",
        )
    try:
        csv_vals = [float(p) for p in parts[2:]]
    except ValueError as exc:
        _fail("BAD_TELEMETRY", f"{where}.raw_csv non-numeric field: {exc}")
    if not all(math.isfinite(v) for v in csv_vals):
        _fail("NON_FINITE", f"{where}.raw_csv contains non-finite value")
    _check_close(f"{where}.csv.mem_total", csv_vals[0], mem_tot, abs_tol=0.1)
    _check_close(f"{where}.csv.mem_used", csv_vals[1], mem_used, abs_tol=0.1)
    _check_close(f"{where}.csv.mem_free", csv_vals[2], mem_free, abs_tol=0.1)
    _check_close(f"{where}.csv.power_draw", csv_vals[3], pwr, abs_tol=0.05)
    _check_close(f"{where}.csv.power_limit", csv_vals[4], plim, abs_tol=0.05)
    _check_close(f"{where}.csv.temp", csv_vals[5], float(temp), abs_tol=0.1)
    _check_close(f"{where}.csv.sm_clk", csv_vals[6], float(sm_clk), abs_tol=0.1)
    _check_close(f"{where}.csv.mem_clk", csv_vals[7], float(mem_clk), abs_tol=0.1)

    if mem_used + mem_free > mem_tot + 1.0:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"{where}: memory_used_mib ({mem_used}) + free ({mem_free}) > total ({mem_tot})",
        )
    if name != GPU_NAME:
        holds.append("NON_T4_GPU")
    if abs(plim - T4_POWER_LIMIT_W) > T4_POWER_LIMIT_TOL_W:
        holds.append("NON_70W_POWER_LIMIT")
    return {
        "name": name,
        "driver_version": driver,
        "memory_total_mib": mem_tot,
        "memory_used_mib": mem_used,
        "memory_free_mib": mem_free,
        "power_draw_w": pwr,
        "power_limit_w": plim,
        "temp_c": temp,
        "sm_clock_mhz": sm_clk,
        "mem_clock_mhz": mem_clk,
    }


def _validate_telem_pair(
    pair: Mapping[str, Any], where: str, holds: list[str]
) -> dict[str, Any]:
    _req_exact_keys(pair, _TELEM_PAIR_FIELDS, where)
    nvml = _validate_nvml(_req_dict(pair, "nvml", where), f"{where}.nvml", holds)
    smi = _validate_smi(
        _req_dict(pair, "nvidia_smi", where), f"{where}.nvidia_smi", holds
    )
    if nvml["gpu_name"] != smi["name"]:
        _fail(
            "TELEMETRY_MISMATCH",
            f"{where}: nvml gpu_name {nvml['gpu_name']!r} != nvidia_smi {smi['name']!r}",
        )
    if nvml["driver_version"] != smi["driver_version"]:
        _fail(
            "TELEMETRY_MISMATCH",
            f"{where}: driver mismatch {nvml['driver_version']!r} vs {smi['driver_version']!r}",
        )
    _check_close(
        f"{where}.vram_total_pair",
        nvml["nvml_vram_total_mib"],
        smi["memory_total_mib"],
        abs_tol=1.0,
    )
    _check_close(
        f"{where}.power_cap_pair",
        nvml["enforced_power_cap_w"],
        smi["power_limit_w"],
        abs_tol=0.5,
    )
    return {"nvml": nvml, "nvidia_smi": smi}


# ---------------------------------------------------------------- caveats
def _build_caveats(
    verdict: str,
    summary: Mapping[str, Any],
    holds: Sequence[str],
) -> list[str]:
    """Build dynamic pure-ASCII scientific caveats directly from validated metrics."""
    hold_set = set(holds)
    if verdict == "PASS":
        opening = (
            "PASS certifies offline receipt integrity, 20/20 zero-spill SM75 PTXAS "
            "counts, live physical 32-layer x 1,048,576-token Llama-3-8B VRAM residency "
            "(with W4-g128 embed/lm_head and explicit FP16 disclosure), exact 1M Layer-0 "
            "checksums, hybrid cold/hot calibration proofs (synthetic + live 1M CUDA), "
            "and honest real Qwen2.5-1.5B-Instruct hybrid results (cold collapse and "
            "1-bit PPL noise floor). It is not a production deployment approval and "
            "grants 0.0 W fleet watt credit."
        )
    else:
        hold_list = ", ".join(holds) if holds else "unknown"
        opening = (
            f"HOLD: validation failed -- {len(holds)} gate(s) not met ({hold_list}). "
            "Offline receipt schema and self-seal parsed cleanly, but this receipt is "
            "NOT certified; it is not a production deployment approval and grants "
            "0.0 W fleet watt credit."
        )

    pwr_min = float(summary["power_cap_min_w"])
    pwr_max = float(summary["power_cap_max_w"])
    pwr_str = (
        f"{pwr_min:.2f} W" if pwr_min == pwr_max else f"{pwr_min:.2f}-{pwr_max:.2f} W"
    )
    gpu_names = ", ".join(summary["gpu_names_observed"])
    if "NON_70W_POWER_LIMIT" in hold_set:
        pwr_note = (
            f"Telemetry power cap FAILED the 70.0 +/- 0.5 W gate (observed {pwr_str} "
            f"across snapshots; GPU(s): {gpu_names})."
        )
    elif "NON_T4_GPU" in hold_set:
        pwr_note = (
            f"GPU gate FAILED expected {GPU_NAME} (observed {gpu_names} at {pwr_str})."
        )
    else:
        pwr_note = (
            f"All 6 telemetry snapshots report {gpu_names} at {pwr_str} "
            f"(peak draw {summary['peak_power_draw_w']:.2f} W, "
            f"peak temp {summary['peak_temp_c']} C)."
        )

    zero_spill = int(summary["ptxas_zero_spill_count"])
    total_k = int(summary["ptxas_kernel_count"])
    spill_k = total_k - zero_spill
    if spill_k > 0 or total_k != len(EXPECTED_PTXAS_KERNELS):
        ptxas_note = (
            f"PTXAS gate NOT fully met: {zero_spill}/{total_k} kernels zero-spill "
            f"({spill_k} spilling; expected {len(EXPECTED_PTXAS_KERNELS)} kernels)."
        )
    else:
        ptxas_note = f"PTXAS verified {zero_spill}/{total_k} kernels with 0 B spills."

    script_note = (
        f"Archived script SHA-256 ({summary['script_sha256'][:16]}...) and "
        f"CUDA_KERNEL_SRC SHA-256 ({summary['cuda_src_sha256'][:16]}...) verified on disk."
        if summary["script_verified_on_disk"]
        else "Script SHA-256 was not verified against an on-disk script file."
    )

    b2_uip_ppl = float(summary["b2_uip_ppl"])
    b2_l2_ppl = float(summary["b2_l2_ppl"])
    ppl_verb = (
        "raises"
        if b2_uip_ppl > b2_l2_ppl
        else ("lowers" if b2_uip_ppl < b2_l2_ppl else "matches")
    )
    b2_uip_niah = int(summary["b2_uip_niah"])
    b2_l2_niah = int(summary["b2_l2_niah"])
    niah_verb = (
        "while rescuing" if b2_uip_niah > b2_l2_niah else "without outperforming L2 on"
    )
    b2_trials = int(summary["b2_niah_trials"])
    reserve_mib = float(summary["nvml_total_mib"]) - float(
        summary["t4_usable_vram_mib"]
    )

    return [
        opening,
        pwr_note,
        ptxas_note,
        (
            "Pillar A VRAM accounting: resident tensors="
            f"{summary['total_resident_mib']:.2f} MiB "
            f"(torch_alloc={summary['torch_alloc_mib']:.1f} MiB, "
            f"nvidia-smi={summary['nvidia_smi_used_mib']:.1f} / "
            f"{summary['nvml_total_mib']:.1f} MiB, "
            f"NVML post-alloc={summary['post_nvml_used_mib']:.1f} MiB / "
            f"peak={summary['peak_nvml_used_mib']:.1f} MiB, "
            f"free={summary['cuda_free_mib']:.1f} MiB matching cudaMemGetInfo vs "
            f"usable pool={summary['t4_usable_vram_mib']:.1f} MiB and "
            f"{reserve_mib:.1f} MiB driver/ECC reserve); keeping untied Llama-3-8B "
            "embed_tokens + lm_head in FP16 adds "
            f"+{summary['fp16_embed_delta_mib']:.2f} MiB "
            f"(projected {summary['fp16_projected_mib']:.1f} MiB)."
        ),
        (
            "Scope & roofline: 1-bit KV decode on Turing sm_75 indicates "
            "non-DRAM-bandwidth-bound execution (no hardware profiler counters "
            f"collected) at {summary['decode_32l_popc_gb_s']:.2f} GB/s live 32L "
            f"synthetic-residency ({summary['decode_32l_popc_pct']:.2f}% of 320 GB/s "
            f"peak) and {summary['single_1m_lut_gb_s']:.2f} GB/s single-layer M=1 "
            f"({summary['single_1m_lut_pct']:.2f}%), with max 1M Layer-0 checksum "
            f"error {summary['max_1m_checksum_err']:.6g}. Live 32L M=4/8/16 rates "
            "measure M shared-prefix queries reading one shared 1M KV cache."
        ),
        (
            f"Real Qwen2.5-1.5B-Instruct hybrid result (honest 1-bit noise floor): "
            f"UIP {ppl_verb} WikiText-2 PPL ({b2_uip_ppl:.4f} vs L2 {b2_l2_ppl:.4f}, "
            f"FP16 {summary['b2_fp16_ppl']:.4f}) {niah_verb} 4K cold Passkey NIAH "
            f"({b2_uip_niah}/{b2_trials} vs L2 {b2_l2_niah}/{b2_trials}, "
            f"neg_ctrl {summary['b2_neg_niah']}/{b2_trials}, "
            f"FP16 {summary['b2_fp16_niah']}/{b2_trials}). "
            "Pillar A uses GPU-filled synthetic Llama-3-8B buffers for physical 1M "
            "residency and timing, not 1M-token Llama-3-8B perplexity."
        ),
        (
            "Prior-art context: randomized Hadamard rotation and unbiased inner-product "
            "scale calibration build on EDEN (ICML 2022), RaBitQ (SIGMOD 2024), "
            "RaBitQCache (Li et al., ICML 2026), and TurboQuant (Zandieh et al., 2025)."
        ),
        (
            "Frozen script header docstring cited pre-run estimates "
            "(15,095.1 MiB usable, 13,796.8 MiB resident, 2,048 eval tokens); "
            f"measured receipt values are {summary['t4_usable_vram_mib']:.1f} MiB "
            f"usable, {summary['total_resident_mib']:.2f} MiB resident tensors, and "
            f"{summary['b2_total_eval_preds']} shifted causal predictions."
        ),
        (
            "The internal receipt_sha256 self-seal proves canonical internal "
            "consistency, not cryptographic GPU hardware execution attestation. "
            f"{script_note}"
        ),
    ]


# ---------------------------------------------------------------- core validator
def validate_e42_receipt(
    doc: Mapping[str, Any],
    *,
    receipt_file_sha256: str | None = None,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    script_sha256_actual: str | None = None,
    expected_script_sha256: str | None = None,
    cuda_source_sha256_actual: str | None = None,
    expected_cuda_source_sha256: str | None = None,
    manifest_verified: bool = False,
) -> dict[str, Any]:
    """Validate one parsed E42 receipt dict completely and return a self-sealed report."""
    if not isinstance(doc, Mapping):
        _fail("NOT_OBJECT", "receipt must be a JSON object")
    _scan_doc(doc, "$")
    _req_exact_keys(doc, _TOP_FIELDS, "$")

    experiment = _req_str(doc, "experiment", "$")
    if experiment != EXPERIMENT_ID:
        _fail("BAD_EXPERIMENT", f"expected {EXPERIMENT_ID!r}, got {experiment!r}")
    ts = _req_str(doc, "timestamp_utc", "$")
    if _UTC_RE.match(ts) is None:
        _fail("BAD_TIMESTAMP", f"invalid UTC timestamp {ts!r}")
    script_sha = _req_sha256(doc, "script_sha256", "$")
    _req_str(doc, "script_sha256_source", "$")
    status = _req_str(doc, "status", "$")
    total_wall_s = _req_float(doc, "total_wall_s", "$", lo=0.01)
    seal = _req_sha256(doc, "receipt_sha256", "$")

    recomputed_seal = canonical_sha256(doc, exclude_key="receipt_sha256")
    if not hmac.compare_digest(recomputed_seal, seal):
        _fail(
            "SEAL_MISMATCH",
            f"receipt_sha256 mismatch: stored={seal} recomputed={recomputed_seal}",
        )
    if receipt_file_sha256 is not None:
        if _SHA_RE.match(receipt_file_sha256) is None:
            _fail("BAD_SHA256", "receipt_file_sha256 is not 64-hex")
        _check_pin(
            "receipt_file_sha256", receipt_file_sha256, expected_receipt_file_sha256
        )
    elif expected_receipt_file_sha256 is not None:
        _fail("BAD_PIN", "expected_receipt_file_sha256 set without actual file digest")
    _check_pin("receipt_sha256", seal, expected_receipt_sha256)
    _check_pin("script_sha256", script_sha, expected_script_sha256)
    if script_sha256_actual is not None:
        if _SHA_RE.match(script_sha256_actual) is None:
            _fail("BAD_SHA256", "script_sha256_actual is not 64-hex")
        if not hmac.compare_digest(script_sha256_actual, script_sha):
            _fail(
                "SCRIPT_SHA_MISMATCH",
                f"on-disk script={script_sha256_actual} receipt={script_sha}",
            )

    holds: list[str] = []
    if status != "OK":
        holds.append("STATUS_NOT_OK")

    # Grounding metadata (strict type check only)
    grounding = _req_dict(doc, _GROUNDING_KEY, "$")
    _req_exact_keys(grounding, _GROUNDING_FIELDS, f"$.{_GROUNDING_KEY}")
    _req_str(grounding, "prior_result", f"$.{_GROUNDING_KEY}")
    _req_str(grounding, "e42_hypothesis", f"$.{_GROUNDING_KEY}")

    # Software metadata
    sw = _req_dict(doc, "software", "$")
    _req_exact_keys(sw, _SW_FIELDS, "$.software")
    _req_str(sw, "python_version", "$.software")
    _req_str(sw, "torch_version", "$.software")
    _req_str(sw, "cuda_version_torch", "$.software")
    cc_raw = _req_list(sw, "compute_capability", "$.software")
    if len(cc_raw) != 2 or any(
        isinstance(x, bool) or not isinstance(x, int) for x in cc_raw
    ):
        _fail("BAD_TYPE", "$.software.compute_capability: expected [int, int]")
    cc = (int(cc_raw[0]), int(cc_raw[1]))
    if cc != COMPUTE_CAPABILITY:
        holds.append("NON_SM75_COMPUTE_CAPABILITY")

    # Top-level telemetry start & end
    hw_start = _validate_telem_pair(
        _req_dict(doc, "hardware_start", "$"), "$.hardware_start", holds
    )
    hw_end = _validate_telem_pair(
        _req_dict(doc, "hardware_end", "$"), "$.hardware_end", holds
    )

    # CUDA build & PTXAS
    cbuild = _req_dict(doc, "cuda_build", "$")
    _req_exact_keys(cbuild, _CUDA_BUILD_FIELDS, "$.cuda_build")
    _req_float(cbuild, "compile_wall_s", "$.cuda_build", lo=0.01)
    _req_str(cbuild, "nvcc_version", "$.cuda_build")
    _req_str(cbuild, "nvcc_cmd", "$.cuda_build")
    cuda_src_sha = _req_sha256(cbuild, "cuda_src_sha256", "$.cuda_build")
    _check_pin("cuda_src_sha256", cuda_src_sha, expected_cuda_source_sha256)
    if cuda_source_sha256_actual is not None:
        if _SHA_RE.match(cuda_source_sha256_actual) is None:
            _fail("BAD_SHA256", "cuda_source_sha256_actual is not 64-hex")
        if not hmac.compare_digest(cuda_source_sha256_actual, cuda_src_sha):
            _fail(
                "CUDA_SRC_SHA_MISMATCH",
                f"AST CUDA_KERNEL_SRC={cuda_source_sha256_actual} receipt={cuda_src_sha}",
            )

    ptxas = _req_dict(cbuild, "ptxas_kernels", "$.cuda_build")
    if not ptxas:
        _fail("BAD_SCHEMA", "$.cuda_build.ptxas_kernels is empty")
    zero_spill_count = 0
    max_regs = 0
    max_smem = 0
    for kname, kinfo_raw in ptxas.items():
        if not isinstance(kinfo_raw, dict):
            _fail("BAD_TYPE", f"$.cuda_build.ptxas_kernels.{kname}: expected object")
        kkeys = set(kinfo_raw.keys())
        if not (_PTXAS_REQ_FIELDS <= kkeys <= _PTXAS_ALL_FIELDS):
            _fail(
                "SCHEMA_KEYS",
                f"$.cuda_build.ptxas_kernels.{kname}: unexpected keys {sorted(kkeys)}",
            )
        st_b = _req_int(
            kinfo_raw, "spill_stores_b", f"$.cuda_build.ptxas_kernels.{kname}", lo=0
        )
        ld_b = _req_int(
            kinfo_raw, "spill_loads_b", f"$.cuda_build.ptxas_kernels.{kname}", lo=0
        )
        regs = _req_int(
            kinfo_raw, "registers", f"$.cuda_build.ptxas_kernels.{kname}", lo=1, hi=255
        )
        smem = (
            _req_int(
                kinfo_raw,
                "smem_bytes",
                f"$.cuda_build.ptxas_kernels.{kname}",
                lo=0,
                hi=262144,
            )
            if "smem_bytes" in kinfo_raw
            else 0
        )
        max_regs = max(max_regs, regs)
        max_smem = max(max_smem, smem)
        if st_b == 0 and ld_b == 0:
            zero_spill_count += 1
        else:
            holds.append("PTXAS_SPILL_DETECTED")
    if len(ptxas) != len(EXPECTED_PTXAS_KERNELS) or (
        set(ptxas.keys()) != EXPECTED_PTXAS_KERNELS
    ):
        holds.append("PTXAS_KERNEL_SET_MISMATCH")

    # Pillar C: correctness & roofline
    pc = _req_dict(doc, "pillar_c_correctness_and_roofline", "$")
    _req_exact_keys(pc, _PILLAR_C_FIELDS, "$.pillar_c")
    pc_bit = _req_dict(pc, "bit_exact_and_numerical_verification", "$.pillar_c")
    _req_exact_keys(pc_bit, _PILLAR_C_BIT_FIELDS, "$.pillar_c.bit_exact")
    u32_errs = _req_int(
        pc_bit, "u32_pack_unpack_bit_errors", "$.pillar_c.bit_exact", lo=0
    )
    if u32_errs != 0:
        holds.append("PILLAR_C_BIT_ERROR")
    pc_n_cold = _req_int(pc_bit, "n_cold", "$.pillar_c.bit_exact", lo=1)
    pc_n_hot = _req_int(pc_bit, "n_hot", "$.pillar_c.bit_exact", lo=1)
    if pc_n_cold != 4096 or pc_n_hot != 512:
        holds.append("PILLAR_C_UNEXPECTED_DIMS")
    w4_gemv_err = _req_float(
        pc_bit, "w4_g128_gemv_max_abs_err", "$.pillar_c.bit_exact", lo=0.0
    )
    if w4_gemv_err > 1e-4:
        holds.append("PILLAR_C_W4_GEMV_ERR_HIGH")
    pc_cases = _req_dict(pc_bit, "cases", "$.pillar_c.bit_exact")
    _req_exact_keys(pc_cases, frozenset(_PILLAR_C_CASES), "$.pillar_c.bit_exact.cases")
    for cname in _PILLAR_C_CASES:
        cw = f"$.pillar_c.bit_exact.cases.{cname}"
        cv = _req_dict(pc_cases, cname, "$.pillar_c.bit_exact.cases")
        _req_exact_keys(cv, _PILLAR_C_CASE_FIELDS, cw)
        naive_e = _req_float(cv, "naive_max_abs_err", cw, lo=0.0)
        lut_e = _req_float(cv, "fused_lut_simt_max_abs_err", cw, lo=0.0)
        wmma_e = _req_float(cv, "fused_wmma_max_abs_err", cw, lo=0.0)
        wmma_r = _req_float(cv, "fused_wmma_rel_l2_err", cw, lo=0.0)
        popc_e = _req_float(cv, "fused_popc_wmma_max_abs_err", cw, lo=0.0)
        hyb_e = _req_float(cv, "hybrid_cold1bit_hotfp16_max_abs_err", cw, lo=0.0)
        hyb_cm = _req_float(cv, "hybrid_cold_mass_max_abs_err", cw, lo=0.0)
        cpass = _req_bool(cv, "pass", cw)
        if not cpass:
            holds.append("PILLAR_C_CASE_FAILED")
        if (
            naive_e > 1e-5
            or lut_e > 1e-5
            or wmma_e > 1e-3
            or wmma_r > 1e-2
            or popc_e > 1e-3
            or hyb_e > 1e-3
            or hyb_cm > 1e-3
        ):
            holds.append("PILLAR_C_NUMERICAL_ERR_HIGH")

    roof = _req_dict(pc, "single_layer_roofline_m1", "$.pillar_c")
    _req_exact_keys(roof, frozenset(k for k, _ in _ROOFLINE_NS), "$.pillar_c.roofline")
    single_1m_lut_gb_s = 0.0
    single_1m_lut_pct = 0.0
    single_1m_popc_gb_s = 0.0
    roofline_rows: list[dict[str, Any]] = []
    for rkey, exp_n in _ROOFLINE_NS:
        rw = f"$.pillar_c.roofline.{rkey}"
        rv = _req_dict(roof, rkey, "$.pillar_c.roofline")
        _req_exact_keys(rv, _ROOFLINE_NODE_FIELDS, rw)
        n_tok = _req_int(rv, "n_tokens", rw, lo=1)
        if n_tok != exp_n:
            _fail("BAD_GEOMETRY", f"{rw}.n_tokens={n_tok} != {exp_n}")
        split_k = _req_int(rv, "split_k", rw, lo=1, hi=1024)
        kb = _req_int(rv, "kv_bytes_1layer", rw, lo=1)
        exp_kb = exp_n * LLAMA3_NUM_KV_HEADS * LLAMA3_BYTES_PER_KV_1BIT
        if kb != exp_kb:
            _fail("ARITHMETIC_MISMATCH", f"{rw}.kv_bytes_1layer={kb} != {exp_kb}")
        rk = _req_dict(rv, "kernels", rw)
        _req_exact_keys(rk, frozenset(_ROOFLINE_KERNELS), f"{rw}.kernels")
        meds: dict[str, float] = {}
        bws: dict[str, float] = {}
        for kname in _ROOFLINE_KERNELS:
            kw = f"{rw}.kernels.{kname}"
            kv = _req_dict(rk, kname, f"{rw}.kernels")
            _req_exact_keys(kv, _ROOFLINE_ENTRY_FIELDS, kw)
            med_ms = _req_float(kv, "median_ms", kw, lo=1e-6)
            min_ms = _req_float(kv, "min_ms", kw, lo=1e-6)
            p90_ms = _req_float(kv, "p90_ms", kw, lo=1e-6)
            bw = _req_float(kv, "dram_gb_s", kw, lo=0.0)
            pct = _req_float(kv, "pct_t4_320gbs_peak", kw, lo=0.0, hi=1000.0)
            if not (min_ms <= med_ms + 1e-6 and med_ms <= p90_ms + 1e-6):
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{kw}: ordering violated min={min_ms} med={med_ms} p90={p90_ms}",
                )
            _check_close(
                f"{kw}.dram_gb_s",
                bw,
                kb / (med_ms * 1e6),
                abs_tol=0.05,
                rel_tol=0.005,
            )
            _check_close(
                f"{kw}.pct",
                pct,
                bw / T4_PEAK_BW_GB_S * 100.0,
                abs_tol=0.05,
                rel_tol=0.005,
            )
            meds[kname] = med_ms
            bws[kname] = bw
            if rkey == "N=1048576" and kname == "fused_lut_simt_qfp16":
                single_1m_lut_gb_s = bw
                single_1m_lut_pct = pct
            if rkey == "N=1048576" and kname == "fused_popc_wmma_q1":
                single_1m_popc_gb_s = bw
        naive_ms = meds["naive_unpack_qfp16"]
        speedups: dict[str, float] = {}
        for skey, kname in (
            ("speedup_lut_simt_vs_naive", "fused_lut_simt_qfp16"),
            ("speedup_wmma_vs_naive", "fused_wmma_qfp16"),
            ("speedup_popc_wmma_vs_naive", "fused_popc_wmma_q1"),
        ):
            sp = _req_float(rv, skey, rw, lo=0.0)
            _check_close(
                f"{rw}.{skey}",
                sp,
                naive_ms / meds[kname],
                abs_tol=0.01,
                rel_tol=0.005,
            )
            speedups[skey] = sp
        roofline_rows.append(
            {
                "n_tokens": n_tok,
                "split_k": split_k,
                "kv_bytes_1layer": kb,
                "naive_ms": meds["naive_unpack_qfp16"],
                "naive_gb_s": bws["naive_unpack_qfp16"],
                "lut_ms": meds["fused_lut_simt_qfp16"],
                "lut_gb_s": bws["fused_lut_simt_qfp16"],
                "lut_vs_naive": speedups["speedup_lut_simt_vs_naive"],
                "wmma_ms": meds["fused_wmma_qfp16"],
                "wmma_gb_s": bws["fused_wmma_qfp16"],
                "wmma_vs_naive": speedups["speedup_wmma_vs_naive"],
                "popc_ms": meds["fused_popc_wmma_q1"],
                "popc_gb_s": bws["fused_popc_wmma_q1"],
                "popc_vs_naive": speedups["speedup_popc_wmma_vs_naive"],
            }
        )

    # Pillar A: live 1M 32L Llama-3-8B
    pa = _req_dict(doc, "pillar_a_live_1m_32layer_llama3", "$")
    _req_exact_keys(pa, _PILLAR_A_FIELDS, "$.pillar_a")
    geom = _req_dict(pa, "llama3_8b_geometry", "$.pillar_a")
    _req_exact_keys(geom, _GEOM_FIELDS, "$.pillar_a.geom")
    expected_geom = {
        "num_layers": LLAMA3_NUM_LAYERS,
        "num_q_heads": LLAMA3_NUM_Q_HEADS,
        "num_kv_heads": LLAMA3_NUM_KV_HEADS,
        "gqa_ratio": LLAMA3_GQA_RATIO,
        "head_dim": LLAMA3_HEAD_DIM,
        "hidden_size": LLAMA3_HIDDEN_SIZE,
        "intermediate_size": LLAMA3_INTERMEDIATE_SIZE,
        "vocab_size": LLAMA3_VOCAB_SIZE,
        "n_tokens_1m": LLAMA3_N_TOKENS_1M,
        "n_hot_fp16": LLAMA3_N_HOT_4K,
    }
    for gk, gv in expected_geom.items():
        actual_g = _req_int(geom, gk, "$.pillar_a.geom", lo=1)
        if actual_g != gv:
            _fail("BAD_GEOMETRY", f"$.pillar_a.geom.{gk}={actual_g} != {gv}")

    pre_alloc = _validate_telem_pair(
        _req_dict(pa, "telemetry_pre_alloc", "$.pillar_a"),
        "$.pillar_a.telemetry_pre_alloc",
        holds,
    )
    post_alloc = _validate_telem_pair(
        _req_dict(pa, "telemetry_post_alloc", "$.pillar_a"),
        "$.pillar_a.telemetry_post_alloc",
        holds,
    )
    mid_nvml = _validate_nvml(
        _req_dict(pa, "telemetry_mid_1m_decode", "$.pillar_a"),
        "$.pillar_a.telemetry_mid_1m_decode",
        holds,
    )
    peak_end = _validate_telem_pair(
        _req_dict(pa, "telemetry_peak_end", "$.pillar_a"),
        "$.pillar_a.telemetry_peak_end",
        holds,
    )

    all_nvml = (
        hw_start["nvml"],
        pre_alloc["nvml"],
        post_alloc["nvml"],
        mid_nvml,
        peak_end["nvml"],
        hw_end["nvml"],
    )
    all_smi = (
        hw_start["nvidia_smi"],
        pre_alloc["nvidia_smi"],
        post_alloc["nvidia_smi"],
        peak_end["nvidia_smi"],
        hw_end["nvidia_smi"],
    )
    drivers = {s["driver_version"] for s in all_nvml}
    if len(drivers) > 1:
        holds.append("DRIVER_VERSION_DRIFT")
    gpu_names_observed = sorted({str(s["gpu_name"]) for s in all_nvml})
    all_caps = (
        [float(s["enforced_power_cap_w"]) for s in all_nvml]
        + [float(s["mgmt_power_cap_w"]) for s in all_nvml]
        + [float(s["power_limit_w"]) for s in all_smi]
    )
    power_cap_min_w = min(all_caps)
    power_cap_max_w = max(all_caps)
    peak_power_draw_w = max(
        max(float(s["power_draw_w"]) for s in all_nvml),
        max(float(s["power_draw_w"]) for s in all_smi),
    )
    peak_temp_c = max(
        max(int(s["temp_c"]) for s in all_nvml),
        max(int(s["temp_c"]) for s in all_smi),
    )

    va = _req_dict(pa, "vram_accounting", "$.pillar_a")
    _req_exact_keys(va, _VRAM_FIELDS, "$.pillar_a.vram")
    usable_mib = _req_float(va, "t4_usable_vram_mib", "$.pillar_a.vram", lo=1.0)
    kv_cold_b = _req_int(va, "kv_cold_1m_32l_bytes", "$.pillar_a.vram", lo=1)
    kv_cold_mib = _req_float(va, "kv_cold_1m_32l_mib", "$.pillar_a.vram", lo=1.0)
    kv_cold_gib = _req_float(va, "kv_cold_1m_32l_gib", "$.pillar_a.vram", lo=0.1)
    bp_kv = _req_int(va, "kv_cold_bytes_per_kv", "$.pillar_a.vram", lo=1)
    hyp_gib = _req_float(
        va, "kv_cold_aligned_40b_hypothetical_gib", "$.pillar_a.vram", lo=0.1
    )
    kv_hot_b = _req_int(va, "kv_hot_4k_32l_bytes", "$.pillar_a.vram", lo=1)
    kv_hot_mib = _req_float(va, "kv_hot_4k_32l_mib", "$.pillar_a.vram", lo=1.0)
    w4_b = _req_int(va, "w4_32l_linear_plus_norm_bytes", "$.pillar_a.vram", lo=1)
    w4_mib = _req_float(va, "w4_32l_linear_plus_norm_mib", "$.pillar_a.vram", lo=1.0)
    w4_gib = _req_float(va, "w4_32l_linear_plus_norm_gib", "$.pillar_a.vram", lo=0.1)
    emb_b = _req_int(va, "w4_embed_plus_lm_head_bytes", "$.pillar_a.vram", lo=1)
    emb_mib = _req_float(va, "w4_embed_plus_lm_head_mib", "$.pillar_a.vram", lo=1.0)
    scr_mib = _req_float(va, "splitk_scratch_mib", "$.pillar_a.vram", lo=0.0)
    tot_res_b = _req_int(va, "total_resident_tensors_bytes", "$.pillar_a.vram", lo=1)
    tot_res_mib = _req_float(
        va, "total_resident_tensors_mib", "$.pillar_a.vram", lo=1.0
    )
    tot_res_gib = _req_float(
        va, "total_resident_tensors_gib", "$.pillar_a.vram", lo=0.1
    )
    t_alloc_mib = _req_float(
        va, "torch_memory_allocated_mib", "$.pillar_a.vram", lo=0.0
    )
    t_max_mib = _req_float(
        va, "torch_max_memory_allocated_mib", "$.pillar_a.vram", lo=0.0
    )
    t_res_mib = _req_float(va, "torch_memory_reserved_mib", "$.pillar_a.vram", lo=0.0)
    c_free_mib = _req_float(va, "cuda_mem_get_info_free_mib", "$.pillar_a.vram", lo=0.0)
    smi_used_mib = _req_float(va, "nvidia_smi_used_mib", "$.pillar_a.vram", lo=0.0)
    smi_free_mib = _req_float(va, "nvidia_smi_free_mib", "$.pillar_a.vram", lo=0.0)
    smi_tot_mib = _req_float(va, "nvidia_smi_total_mib", "$.pillar_a.vram", lo=1.0)
    zero_swap = _req_bool(va, "zero_host_swap_verified", "$.pillar_a.vram")
    _req_float(va, "in_place_gpu_fill_ms", "$.pillar_a.vram", lo=0.01)

    if bp_kv != LLAMA3_BYTES_PER_KV_1BIT:
        _fail("ARITHMETIC_MISMATCH", f"kv_cold_bytes_per_kv={bp_kv} != 36")
    if kv_cold_b != _KV_COLD_1M_32L_BYTES:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"kv_cold_1m_32l_bytes={kv_cold_b} != {_KV_COLD_1M_32L_BYTES}",
        )
    if kv_hot_b != _KV_HOT_4K_32L_BYTES:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"kv_hot_4k_32l_bytes={kv_hot_b} != {_KV_HOT_4K_32L_BYTES}",
        )
    if w4_b != _W4_32L_LINEAR_PLUS_NORM_BYTES:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"w4_32l_linear_plus_norm_bytes={w4_b} != {_W4_32L_LINEAR_PLUS_NORM_BYTES}",
        )
    if emb_b != _W4_EMB_LM_BYTES:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"w4_embed_plus_lm_head_bytes={emb_b} != {_W4_EMB_LM_BYTES}",
        )
    if tot_res_b != _TOTAL_RESIDENT_BYTES:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"total_resident_tensors_bytes={tot_res_b} != {_TOTAL_RESIDENT_BYTES}",
        )
    mib_div = 1024.0 * 1024.0
    gib_div = 1024.0**3
    _check_close("vram.kv_cold_mib", kv_cold_mib, kv_cold_b / mib_div, abs_tol=0.05)
    _check_close("vram.kv_cold_gib", kv_cold_gib, kv_cold_b / gib_div, abs_tol=0.001)
    _check_close(
        "vram.hyp_40b_gib", hyp_gib, (kv_cold_b * 40 / 36) / gib_div, abs_tol=0.01
    )
    _check_close("vram.kv_hot_mib", kv_hot_mib, kv_hot_b / mib_div, abs_tol=0.05)
    _check_close("vram.w4_mib", w4_mib, w4_b / mib_div, abs_tol=0.05)
    _check_close("vram.w4_gib", w4_gib, w4_b / gib_div, abs_tol=0.001)
    _check_close("vram.emb_mib", emb_mib, emb_b / mib_div, abs_tol=0.05)
    _check_close(
        "vram.scratch_mib", scr_mib, _SPLITK_SCRATCH_BYTES / mib_div, abs_tol=0.05
    )
    _check_close("vram.tot_res_mib", tot_res_mib, tot_res_b / mib_div, abs_tol=0.1)
    _check_close("vram.tot_res_gib", tot_res_gib, tot_res_b / gib_div, abs_tol=0.001)
    _check_close(
        "vram.usable_vs_post",
        usable_mib,
        post_alloc["nvml"]["cuda_mem_get_info_total_mib"],
        abs_tol=0.1,
    )
    _check_close(
        "vram.alloc_vs_post",
        t_alloc_mib,
        post_alloc["nvml"]["torch_allocated_mib"],
        abs_tol=0.1,
    )
    _check_close(
        "vram.max_alloc_vs_post",
        t_max_mib,
        post_alloc["nvml"]["torch_max_allocated_mib"],
        abs_tol=0.1,
    )
    _check_close(
        "vram.reserved_vs_post",
        t_res_mib,
        post_alloc["nvml"]["torch_reserved_mib"],
        abs_tol=0.1,
    )
    _check_close(
        "vram.free_vs_post",
        c_free_mib,
        post_alloc["nvml"]["cuda_mem_get_info_free_mib"],
        abs_tol=0.1,
    )
    _check_close(
        "vram.smi_used_vs_post",
        smi_used_mib,
        post_alloc["nvidia_smi"]["memory_used_mib"],
        abs_tol=0.1,
    )
    _check_close(
        "vram.smi_free_vs_post",
        smi_free_mib,
        post_alloc["nvidia_smi"]["memory_free_mib"],
        abs_tol=0.1,
    )
    _check_close(
        "vram.smi_tot_vs_post",
        smi_tot_mib,
        post_alloc["nvidia_smi"]["memory_total_mib"],
        abs_tol=0.1,
    )

    disc = _req_dict(va, "fp16_embed_lm_head_disclosure", "$.pillar_a.vram")
    _req_exact_keys(disc, _DISC_FIELDS, "$.pillar_a.vram.disclosure")
    emb_fp16 = _req_float(
        disc, "embed_tokens_fp16_mib", "$.pillar_a.vram.disclosure", lo=1.0
    )
    lm_fp16 = _req_float(disc, "lm_head_fp16_mib", "$.pillar_a.vram.disclosure", lo=1.0)
    comb_fp16 = _req_float(
        disc, "combined_fp16_embed_lm_head_mib", "$.pillar_a.vram.disclosure", lo=1.0
    )
    comb_w4 = _req_float(
        disc, "combined_w4_g128_embed_lm_head_mib", "$.pillar_a.vram.disclosure", lo=1.0
    )
    delta_fp16 = _req_float(
        disc, "delta_fp16_minus_w4_mib", "$.pillar_a.vram.disclosure", lo=0.0
    )
    proj_fp16 = _req_float(
        disc,
        "projected_total_with_fp16_embed_lm_head_mib",
        "$.pillar_a.vram.disclosure",
        lo=1.0,
    )
    would_exceed = _req_bool(
        disc, "would_exceed_t4_usable_vram", "$.pillar_a.vram.disclosure"
    )
    _req_str(disc, "honest_note", "$.pillar_a.vram.disclosure")
    _check_close("disc.emb_fp16", emb_fp16, _FP16_EMB_LM_MIB / 2.0, abs_tol=0.05)
    _check_close("disc.lm_fp16", lm_fp16, _FP16_EMB_LM_MIB / 2.0, abs_tol=0.05)
    _check_close("disc.comb_fp16", comb_fp16, _FP16_EMB_LM_MIB, abs_tol=0.05)
    _check_close("disc.comb_w4", comb_w4, emb_mib, abs_tol=0.05)
    _check_close("disc.delta", delta_fp16, comb_fp16 - comb_w4, abs_tol=0.05)
    _check_close("disc.projected", proj_fp16, t_alloc_mib + delta_fp16, abs_tol=0.2)
    exp_exceed = proj_fp16 > (usable_mib - T4_FP16_HEADROOM_RESERVE_MIB)
    if would_exceed != exp_exceed:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"would_exceed_t4_usable_vram={would_exceed} != {exp_exceed}",
        )

    post_nvml_used = float(post_alloc["nvml"]["nvml_vram_used_mib"])
    nvml_total_mib = float(post_alloc["nvml"]["nvml_vram_total_mib"])
    peak_nvml_used = max(
        post_nvml_used,
        float(mid_nvml["nvml_vram_used_mib"]),
        float(peak_end["nvml"]["nvml_vram_used_mib"]),
    )
    peak_torch_max = max(
        t_max_mib,
        float(mid_nvml["torch_max_allocated_mib"]),
        float(peak_end["nvml"]["torch_max_allocated_mib"]),
        float(hw_end["nvml"]["torch_max_allocated_mib"]),
    )
    if not zero_swap:
        holds.append("PILLAR_A_HOST_SWAP_NOT_DISPROVEN")
    if (
        peak_torch_max >= usable_mib
        or t_alloc_mib >= usable_mib
        or peak_nvml_used >= nvml_total_mib
        or smi_used_mib >= smi_tot_mib
        or float(peak_end["nvidia_smi"]["memory_used_mib"]) >= smi_tot_mib
    ):
        holds.append("PILLAR_A_VRAM_EXCEEDED")

    # Live 1M Layer-0 checksums
    csum = _req_dict(pa, "live_1m_layer0_checksums", "$.pillar_a")
    _req_exact_keys(csum, _CHECKSUMS_FIELDS, "$.pillar_a.checksums")
    if _req_int(csum, "layer_verified", "$.pillar_a.checksums", lo=0) != 0:
        holds.append("PILLAR_A_LAYER0_NOT_VERIFIED")
    if (
        _req_int(csum, "n_tokens_verified", "$.pillar_a.checksums", lo=1)
        != LLAMA3_N_TOKENS_1M
    ):
        _fail("BAD_GEOMETRY", "$.pillar_a.checksums.n_tokens_verified != 1048576")
    csum_pass = _req_bool(csum, "pass", "$.pillar_a.checksums")
    cs_wmma = _req_dict(csum, "pure_1m_fused_wmma", "$.pillar_a.checksums")
    _req_exact_keys(cs_wmma, _CSUM_WMMA_FIELDS, "$.pillar_a.checksums.wmma")
    e_wmma = _req_float(
        cs_wmma, "max_abs_err_vs_fp32_pytorch", "$.pillar_a.checksums.wmma", lo=0.0
    )
    r_wmma = _req_float(cs_wmma, "rel_l2_err", "$.pillar_a.checksums.wmma", lo=0.0)
    sha_wmma = _req_sha256(cs_wmma, "cuda_output_sha256", "$.pillar_a.checksums.wmma")
    _req_sha256(cs_wmma, "pytorch_ref_sha256", "$.pillar_a.checksums.wmma")
    l2_wmma = _req_float(cs_wmma, "output_l2_norm", "$.pillar_a.checksums.wmma", lo=0.0)

    cp = _req_dict(csum, "pure_1m_fused_popc_wmma", "$.pillar_a.checksums")
    _req_exact_keys(cp, _CSUM_POPC_FIELDS, "$.pillar_a.checksums.popc")
    e_popc = _req_float(
        cp, "max_abs_err_vs_fp32_pytorch", "$.pillar_a.checksums.popc", lo=0.0
    )
    sha_popc = _req_sha256(cp, "cuda_output_sha256", "$.pillar_a.checksums.popc")
    _req_sha256(cp, "pytorch_ref_sha256", "$.pillar_a.checksums.popc")
    l2_popc = _req_float(cp, "output_l2_norm", "$.pillar_a.checksums.popc", lo=0.0)

    ch = _req_dict(csum, "hybrid_1m_cold1bit_hot4kfp16", "$.pillar_a.checksums")
    _req_exact_keys(ch, _CSUM_HYBRID_FIELDS, "$.pillar_a.checksums.hybrid")
    hn_cold = _req_int(ch, "n_cold", "$.pillar_a.checksums.hybrid", lo=1)
    hn_hot = _req_int(ch, "n_hot", "$.pillar_a.checksums.hybrid", lo=1)
    if hn_hot != LLAMA3_N_HOT_4K or hn_cold + hn_hot != LLAMA3_N_TOKENS_1M:
        _fail("BAD_GEOMETRY", f"checksums.hybrid split mismatch: {hn_cold}+{hn_hot}")
    e_hyb = _req_float(
        ch, "max_abs_err_vs_fp32_pytorch", "$.pillar_a.checksums.hybrid", lo=0.0
    )
    cm_hyb = _req_float(
        ch, "cold_mass_max_abs_err", "$.pillar_a.checksums.hybrid", lo=0.0
    )
    sha_hyb = _req_sha256(ch, "cuda_output_sha256", "$.pillar_a.checksums.hybrid")
    l2_hyb = _req_float(ch, "output_l2_norm", "$.pillar_a.checksums.hybrid", lo=0.0)

    max_1m_checksum_err = max(e_wmma, e_popc, e_hyb)
    if not csum_pass:
        holds.append("PILLAR_A_1M_CHECKSUM_FAILED")
    if max_1m_checksum_err > 1e-6 or cm_hyb > 1e-5 or r_wmma > 1e-3:
        holds.append("PILLAR_A_1M_CHECKSUM_ERR_HIGH")

    # 32-layer decode benchmarks
    dec = _req_dict(pa, "decode_benchmarks_32layer", "$.pillar_a")
    _req_exact_keys(dec, frozenset(_DECODE_PATHS), "$.pillar_a.decode")
    pure_bytes_gb = _KV_COLD_1M_32L_BYTES / 1e9
    hybrid_bytes_gb = (
        LLAMA3_NUM_LAYERS
        * LLAMA3_NUM_KV_HEADS
        * (LLAMA3_N_TOKENS_1M - LLAMA3_N_HOT_4K)
        * LLAMA3_BYTES_PER_KV_1BIT
        + _KV_HOT_4K_32L_BYTES
    ) / 1e9
    dec_m1_ms: dict[str, float] = {}
    decode_matrix: dict[str, dict[str, dict[str, float]]] = {}
    decode_32l_popc_gb_s = 0.0
    decode_32l_popc_pct = 0.0
    for pname in _DECODE_PATHS:
        pw = f"$.pillar_a.decode.{pname}"
        pv = _req_dict(dec, pname, "$.pillar_a.decode")
        _req_exact_keys(pv, frozenset(k for k, _ in _DECODE_MS), pw)
        exp_gb = hybrid_bytes_gb if pname.startswith("hybrid_") else pure_bytes_gb
        decode_matrix[pname] = {}
        for mkey, exp_m in _DECODE_MS:
            mw = f"{pw}.{mkey}"
            mv = _req_dict(pv, mkey, pw)
            _req_exact_keys(mv, _DECODE_ENTRY_FIELDS, mw)
            if _req_int(mv, "M", mw, lo=1) != exp_m:
                _fail("BAD_GEOMETRY", f"{mw}.M != {exp_m}")
            med_ms = _req_float(mv, "total_32l_median_ms", mw, lo=1e-4)
            min_ms = _req_float(mv, "total_32l_min_ms", mw, lo=1e-4)
            max_ms = _req_float(mv, "total_32l_max_ms", mw, lo=1e-4)
            pl_ms = _req_float(mv, "per_layer_ms", mw, lo=1e-6)
            tps = _req_float(mv, "kv_attn_tok_per_s", mw, lo=0.0)
            br_gb = _req_float(mv, "bytes_read_32l_gb", mw, lo=0.1)
            bw = _req_float(mv, "achieved_dram_gb_s", mw, lo=0.0)
            pct = _req_float(mv, "pct_t4_320gbs_peak", mw, lo=0.0, hi=1000.0)
            _req_sha256(mv, "last_layer_out_sha256", mw)
            if not (min_ms <= med_ms + 1e-3 and med_ms <= max_ms + 1e-3):
                _fail(
                    "ARITHMETIC_MISMATCH",
                    f"{mw}: ordering violated min={min_ms} med={med_ms} max={max_ms}",
                )
            _check_close(f"{mw}.per_layer_ms", pl_ms, med_ms / 32.0, abs_tol=0.01)
            _check_close(
                f"{mw}.tok_s", tps, exp_m * 1000.0 / med_ms, abs_tol=0.02, rel_tol=0.005
            )
            _check_close(f"{mw}.bytes_gb", br_gb, exp_gb, abs_tol=0.001)
            _check_close(
                f"{mw}.bw", bw, br_gb * 1000.0 / med_ms, abs_tol=0.05, rel_tol=0.005
            )
            _check_close(
                f"{mw}.pct",
                pct,
                bw / T4_PEAK_BW_GB_S * 100.0,
                abs_tol=0.05,
                rel_tol=0.005,
            )
            decode_matrix[pname][mkey] = {
                "median_ms": med_ms,
                "tok_s": tps,
                "gb_s": bw,
                "bytes_gb": br_gb,
            }
            if exp_m == 1:
                dec_m1_ms[pname] = med_ms
                if pname == "pure_1m_fused_popc_wmma_q1":
                    decode_32l_popc_gb_s = bw
                    decode_32l_popc_pct = pct

    # Resident W4-g128 GEMV
    gemv = _req_dict(pa, "resident_w4_g128_gemv_32layer", "$.pillar_a")
    _req_exact_keys(gemv, _W4_GEMV_FIELDS, "$.pillar_a.w4_gemv")
    if _req_int(gemv, "m", "$.pillar_a.w4_gemv", lo=1) != 1:
        _fail("BAD_GEOMETRY", "$.pillar_a.w4_gemv.m != 1")
    w4_gb = _req_float(gemv, "w4_32l_bytes_read_gb", "$.pillar_a.w4_gemv", lo=0.1)
    w4_ms = _req_float(
        gemv, "total_32l_w4_gemv_median_ms", "$.pillar_a.w4_gemv", lo=0.01
    )
    w4_pl = _req_float(gemv, "per_layer_w4_gemv_ms", "$.pillar_a.w4_gemv", lo=1e-4)
    w4_bw = _req_float(gemv, "achieved_dram_gb_s", "$.pillar_a.w4_gemv", lo=0.0)
    _req_str(gemv, "note", "$.pillar_a.w4_gemv")
    _check_close(
        "w4_gemv.bytes_gb", w4_gb, _W4_32L_WEIGHTS_ONLY_BYTES / 1e9, abs_tol=0.001
    )
    _check_close("w4_gemv.per_layer", w4_pl, w4_ms / 32.0, abs_tol=0.01)
    _check_close(
        "w4_gemv.bw", w4_bw, w4_gb * 1000.0 / w4_ms, abs_tol=0.05, rel_tol=0.005
    )
    combined_m1: dict[str, dict[str, float]] = {}
    for ms_key, tps_key, pkey in (
        (
            "combined_m1_pure_1m_wmma_plus_w4_ms",
            "combined_m1_pure_1m_wmma_plus_w4_tok_s",
            "pure_1m_fused_wmma_qfp16",
        ),
        (
            "combined_m1_hybrid_1m_wmma_plus_w4_ms",
            "combined_m1_hybrid_1m_wmma_plus_w4_tok_s",
            "hybrid_1m_cold1bit_hot4kfp16",
        ),
        (
            "combined_m1_pure_1m_popc_plus_w4_ms",
            "combined_m1_pure_1m_popc_plus_w4_tok_s",
            "pure_1m_fused_popc_wmma_q1",
        ),
    ):
        c_ms = _req_float(gemv, ms_key, "$.pillar_a.w4_gemv", lo=0.01)
        c_tps = _req_float(gemv, tps_key, "$.pillar_a.w4_gemv", lo=0.0)
        _check_close(f"w4_gemv.{ms_key}", c_ms, dec_m1_ms[pkey] + w4_ms, abs_tol=0.02)
        _check_close(
            f"w4_gemv.{tps_key}", c_tps, 1000.0 / c_ms, abs_tol=0.02, rel_tol=0.005
        )
        combined_m1[pkey] = {"ms": c_ms, "tok_s": c_tps}

    # Pillar B1: hybrid tiered proofs
    b1 = _req_dict(doc, "pillar_b1_hybrid_tiered_proof", "$")
    _req_exact_keys(b1, _PILLAR_B1_FIELDS, "$.pillar_b1")
    b1_ms = _req_dict(b1, "multi_seed_hybrid_tiered_proof", "$.pillar_b1")
    _req_exact_keys(b1_ms, _B1_MS_FIELDS, "$.pillar_b1.multi_seed")
    if _req_int(b1_ms, "num_seeds", "$.pillar_b1.multi_seed", lo=1) != 20:
        holds.append("PILLAR_B1_UNEXPECTED_SEEDS")
    _req_int(b1_ms, "n_cold", "$.pillar_b1.multi_seed", lo=1)
    _req_int(b1_ms, "n_hot_fp16", "$.pillar_b1.multi_seed", lo=1)
    _req_float(b1_ms, "hot_distractor_cos", "$.pillar_b1.multi_seed", lo=-1.0, hi=1.0)
    _req_float(b1_ms, "norm_scale", "$.pillar_b1.multi_seed", lo=0.01)
    regimes = _req_dict(b1_ms, "regimes", "$.pillar_b1.multi_seed")
    _req_exact_keys(regimes, frozenset(_B1_REGIMES), "$.pillar_b1.multi_seed.regimes")
    b1_means: dict[tuple[str, str, str, str], float] = {}
    for rname in _B1_REGIMES:
        rv = _req_dict(regimes, rname, "$.pillar_b1.multi_seed.regimes")
        _req_exact_keys(rv, frozenset(_B1_COS_KEYS), f"$.pillar_b1.regimes.{rname}")
        for ckey in _B1_COS_KEYS:
            cv = _req_dict(rv, ckey, f"$.pillar_b1.regimes.{rname}")
            _req_exact_keys(
                cv, frozenset(_B1_METHODS), f"$.pillar_b1.regimes.{rname}.{ckey}"
            )
            for mname in _B1_METHODS:
                mw = f"$.pillar_b1.regimes.{rname}.{ckey}.{mname}"
                mv = _req_dict(cv, mname, f"$.pillar_b1.regimes.{rname}.{ckey}")
                _req_exact_keys(mv, frozenset(_B1_METRICS), mw)
                for met in _B1_METRICS:
                    bounds: tuple[float | None, float | None] = (None, None)
                    if met == "cold_mass_ratio":
                        bounds = (0.0, 10.0)
                    elif met in ("needle_mass", "top1_acc"):
                        bounds = (0.0, 1.0)
                    elif met == "attn_l2_err":
                        bounds = (0.0, 100.0)
                    elif met == "attn_cos":
                        bounds = (-1.0001, 1.0001)
                    mean_v, _, _, _ = _check_stat_block(
                        _req_dict(mv, met, mw),
                        f"{mw}.{met}",
                        lo=bounds[0],
                        hi=bounds[1],
                    )
                    b1_means[(rname, ckey, mname, met)] = mean_v

    for rname in _B1_REGIMES:
        l2_cm = b1_means[
            (rname, "cos=1.00", "hybrid_cold_k1_l2__hot_fp16", "cold_mass_ratio")
        ]
        uip_cm = b1_means[
            (rname, "cos=1.00", "hybrid_cold_k1_uip__hot_fp16", "cold_mass_ratio")
        ]
        l2_bias = b1_means[
            (rname, "cos=1.00", "hybrid_cold_k1_l2__hot_fp16", "needle_logit_bias")
        ]
        uip_bias = b1_means[
            (rname, "cos=1.00", "hybrid_cold_k1_uip__hot_fp16", "needle_logit_bias")
        ]
        if not (
            l2_cm < 0.5 and uip_cm > 0.9 and abs(uip_bias) < 0.05 and abs(l2_bias) > 3.0
        ):
            holds.append("PILLAR_B1_SYNTHETIC_CALIBRATION_NOT_CONFIRMED")
    ht_rot_cm = b1_means[
        (
            "heavy_tail_outliers_10x",
            "cos=0.90",
            "hybrid_cold_k1_uip__hot_fp16",
            "cold_mass_ratio",
        )
    ]
    ht_unrot_cm = b1_means[
        (
            "heavy_tail_outliers_10x",
            "cos=0.90",
            "hybrid_cold_k1_unrot_uip__hot_fp16",
            "cold_mass_ratio",
        )
    ]
    ht_rot_t1 = b1_means[
        (
            "heavy_tail_outliers_10x",
            "cos=0.90",
            "hybrid_cold_k1_uip__hot_fp16",
            "top1_acc",
        )
    ]
    ht_unrot_t1 = b1_means[
        (
            "heavy_tail_outliers_10x",
            "cos=0.90",
            "hybrid_cold_k1_unrot_uip__hot_fp16",
            "top1_acc",
        )
    ]
    if not (ht_rot_cm > ht_unrot_cm and ht_rot_t1 > ht_unrot_t1):
        holds.append("PILLAR_B1_ROTATION_ABLATION_NOT_CONFIRMED")

    b1_live = _req_dict(b1, "live_1m_cuda_hybrid_needle_proof", "$.pillar_b1")
    _req_exact_keys(b1_live, _B1_LIVE_FIELDS, "$.pillar_b1.live_1m")
    bl_cold = _req_int(b1_live, "n_cold", "$.pillar_b1.live_1m", lo=1)
    bl_hot = _req_int(b1_live, "n_hot_fp16", "$.pillar_b1.live_1m", lo=1)
    bl_tot = _req_int(b1_live, "n_total", "$.pillar_b1.live_1m", lo=1)
    bl_depth = _req_int(b1_live, "needle_depth", "$.pillar_b1.live_1m", lo=0)
    bl_trials = _req_int(b1_live, "num_trials", "$.pillar_b1.live_1m", lo=1)
    if (
        bl_cold + bl_hot != bl_tot
        or bl_tot != LLAMA3_N_TOKENS_1M
        or bl_hot != LLAMA3_N_HOT_4K
    ):
        _fail(
            "BAD_GEOMETRY",
            f"live_1m_needle split mismatch: {bl_cold}+{bl_hot}!={bl_tot}",
        )
    if bl_depth >= bl_cold:
        _fail(
            "BAD_GEOMETRY",
            f"live_1m_needle depth {bl_depth} not inside cold tier < {bl_cold}",
        )
    if bl_trials != 16:
        holds.append("PILLAR_B1_LIVE_UNEXPECTED_TRIALS")
    bl_methods = _req_dict(b1_live, "methods", "$.pillar_b1.live_1m")
    _req_exact_keys(
        bl_methods, frozenset(_B1_LIVE_METHODS), "$.pillar_b1.live_1m.methods"
    )
    bl_means: dict[tuple[str, str], float] = {}
    for mname in _B1_LIVE_METHODS:
        mw = f"$.pillar_b1.live_1m.methods.{mname}"
        mv = _req_dict(bl_methods, mname, "$.pillar_b1.live_1m.methods")
        _req_exact_keys(mv, frozenset(_B1_LIVE_METRICS), mw)
        for met in _B1_LIVE_METRICS:
            lo_b, hi_b = (0.0, 1.0) if met == "cold_mass" else (-1.0001, 1.0001)
            mean_v, _, _, _ = _check_stat_block(
                _req_dict(mv, met, mw), f"{mw}.{met}", lo=lo_b, hi=hi_b
            )
            bl_means[(mname, met)] = mean_v

    live_l2_cm = bl_means[("cold_k1_l2__hot_fp16", "cold_mass")]
    live_uip_cm = bl_means[("cold_k1_uip__hot_fp16", "cold_mass")]
    live_l2_vcos = bl_means[("cold_k1_l2__hot_fp16", "needle_v_cos")]
    live_uip_vcos = bl_means[("cold_k1_uip__hot_fp16", "needle_v_cos")]
    live_l2_hcos = bl_means[("cold_k1_l2__hot_fp16", "hot_distractor_v_cos")]
    live_uip_hcos = bl_means[("cold_k1_uip__hot_fp16", "hot_distractor_v_cos")]
    if not (
        live_uip_cm > 0.9
        and live_l2_cm < 0.1
        and live_uip_vcos > 0.7
        and live_l2_vcos < 0.1
        and live_l2_hcos > 0.9
        and live_uip_hcos < 0.1
    ):
        holds.append("PILLAR_B1_LIVE_1M_NEEDLE_NOT_CONFIRMED")

    # Pillar B2: real Qwen2.5-1.5B-Instruct hybrid validation
    b2 = _req_dict(doc, "pillar_b2_real_llm_hybrid_qwen25", "$")
    _req_exact_keys(b2, _PILLAR_B2_FIELDS, "$.pillar_b2")
    model_id = _req_str(b2, "model_id", "$.pillar_b2")
    model_rev = _req_str(b2, "model_revision_sha", "$.pillar_b2")
    b2_ds = _req_dict(b2, "dataset", "$.pillar_b2")
    _req_exact_keys(b2_ds, _B2_DATASET_FIELDS, "$.pillar_b2.dataset")
    ds_id = _req_str(b2_ds, "dataset_id", "$.pillar_b2.dataset")
    ds_sha = _req_str(b2_ds, "dataset_sha", "$.pillar_b2.dataset")
    ds_chars = _req_int(b2_ds, "num_chars", "$.pillar_b2.dataset", lo=1)
    _req_float(b2, "elapsed_s", "$.pillar_b2", lo=0.01)
    if (
        model_id != MODEL_ID
        or model_rev != MODEL_REVISION_SHA
        or ds_id != DATASET_ID
        or ds_sha != DATASET_SHA
        or ds_chars != DATASET_NUM_CHARS
    ):
        holds.append("PILLAR_B2_PROVENANCE_MISMATCH")

    wt = _req_dict(b2, "wikitext2_hybrid_ppl", "$.pillar_b2")
    _req_exact_keys(wt, _B2_WT_FIELDS, "$.pillar_b2.wt")
    num_win = _req_int(wt, "num_windows", "$.pillar_b2.wt", lo=2)
    prefill = _req_int(wt, "prefill_len", "$.pillar_b2.wt", lo=1)
    eval_pw = _req_int(wt, "eval_tokens_per_window", "$.pillar_b2.wt", lo=1)
    tot_preds = _req_int(wt, "total_eval_predictions", "$.pillar_b2.wt", lo=1)
    if tot_preds != num_win * eval_pw:
        _fail(
            "ARITHMETIC_MISMATCH",
            f"total_eval_predictions={tot_preds} != {num_win}*{eval_pw}",
        )
    wt_hot = _req_dict(wt, "hot_window", "$.pillar_b2.wt")
    _req_exact_keys(wt_hot, _B2_HOT_FIELDS, "$.pillar_b2.wt.hot")
    wt_sinks = _req_int(wt_hot, "sinks", "$.pillar_b2.wt.hot", lo=0)
    wt_rec = _req_int(wt_hot, "recent_fp16", "$.pillar_b2.wt.hot", lo=0)
    wt_cf = _req_float(wt_hot, "cold_fraction", "$.pillar_b2.wt.hot", lo=0.0, hi=1.0)
    _check_close(
        "b2.wt.cold_fraction",
        wt_cf,
        (prefill - wt_sinks - wt_rec) / prefill,
        abs_tol=0.001,
    )
    wt_methods = _req_dict(wt, "methods", "$.pillar_b2.wt")
    _req_exact_keys(wt_methods, frozenset(_B2_METHODS), "$.pillar_b2.wt.methods")
    win_nlls: dict[str, list[float]] = {}
    wt_ppls: dict[str, float] = {}
    wt_summary_rows: dict[str, dict[str, Any]] = {}
    for mname in _B2_METHODS:
        mw = f"$.pillar_b2.wt.methods.{mname}"
        mv = _req_dict(wt_methods, mname, "$.pillar_b2.wt.methods")
        _req_exact_keys(mv, _B2_WT_METHOD_FIELDS, mw)
        ppl = _req_float(mv, "ppl", mw, lo=1.0)
        mnll = _req_float(mv, "mean_nll", mw, lo=0.0)
        d_mean, _, d_lo, d_hi = _check_stat_block(
            _req_dict(mv, "delta_nll_vs_fp16", mw), f"{mw}.delta_nll_vs_fp16"
        )
        raw_list = _req_list(mv, "per_window_nll", mw)
        if len(raw_list) != num_win:
            _fail("BAD_LEN", f"{mw}.per_window_nll len={len(raw_list)} != {num_win}")
        vals: list[float] = []
        for idx, item in enumerate(raw_list):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                _fail("BAD_TYPE", f"{mw}.per_window_nll[{idx}]: expected number")
            fv = float(item)
            if not math.isfinite(fv) or fv < 0.0:
                _fail("BAD_RANGE", f"{mw}.per_window_nll[{idx}]={fv}")
            vals.append(fv)
        calc_mean = statistics.fmean(vals)
        _check_close(f"{mw}.mean_nll", mnll, calc_mean, abs_tol=1e-4, rel_tol=1e-4)
        _check_close(f"{mw}.ppl", ppl, math.exp(calc_mean), abs_tol=1e-3, rel_tol=2e-4)
        win_nlls[mname] = vals
        wt_ppls[mname] = ppl
        wt_summary_rows[mname] = {
            "ppl": ppl,
            "mean_nll": mnll,
            "delta_mean": d_mean,
            "delta_ci95": [d_lo, d_hi],
        }
    fp_nlls = win_nlls["fp16_ref"]
    for mname in _B2_METHODS:
        mv = wt_methods[mname]
        diffs = [a - b for a, b in zip(win_nlls[mname], fp_nlls, strict=True)]
        d_blk = mv["delta_nll_vs_fp16"]
        exp_std = 0.0 if mname == "fp16_ref" else statistics.stdev(diffs)
        _check_close(
            f"b2.wt.{mname}.dnll_mean",
            float(d_blk["mean"]),
            statistics.fmean(diffs),
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
        _check_close(
            f"b2.wt.{mname}.dnll_std",
            float(d_blk["std"]),
            exp_std,
            abs_tol=1e-4,
            rel_tol=1e-4,
        )
    uip_minus_l2 = _req_dict(wt, "uip_minus_l2_delta_nll", "$.pillar_b2.wt")
    um_mean, um_std, um_lo, um_hi = _check_stat_block(
        uip_minus_l2, "$.pillar_b2.wt.uip_minus_l2_delta_nll"
    )
    udiffs = [
        a - b
        for a, b in zip(
            win_nlls["hybrid_cold_k1v1_uip__hot_fp16"],
            win_nlls["hybrid_cold_k1v1_l2__hot_fp16"],
            strict=True,
        )
    ]
    _check_close("b2.wt.uip_l2_mean", um_mean, statistics.fmean(udiffs), abs_tol=1e-4)
    _check_close("b2.wt.uip_l2_std", um_std, statistics.stdev(udiffs), abs_tol=1e-4)

    niah = _req_dict(b2, "cold_tier_4k_niah", "$.pillar_b2")
    _req_exact_keys(niah, _B2_NIAH_FIELDS, "$.pillar_b2.niah")
    n_seq = _req_int(niah, "seq_len", "$.pillar_b2.niah", lo=1)
    n_trials = _req_int(niah, "num_trials", "$.pillar_b2.niah", lo=1)
    nh = _req_dict(niah, "hot_window", "$.pillar_b2.niah")
    _req_exact_keys(nh, _B2_HOT_FIELDS, "$.pillar_b2.niah.hot")
    nh_sinks = _req_int(nh, "sinks", "$.pillar_b2.niah.hot", lo=0)
    nh_rec = _req_int(nh, "recent_fp16", "$.pillar_b2.niah.hot", lo=0)
    nh_cf = _req_float(nh, "cold_fraction", "$.pillar_b2.niah.hot", lo=0.0, hi=1.0)
    _check_close(
        "b2.niah.cold_fraction",
        nh_cf,
        (n_seq - nh_sinks - nh_rec) / n_seq,
        abs_tol=0.001,
    )
    needle_ok = _req_bool(
        niah, "needle_strictly_in_cold_tier_verified", "$.pillar_b2.niah"
    )
    neg_zero_flag = _req_bool(niah, "neg_ctrl_zero_cold_exact_zero", "$.pillar_b2.niah")
    nm = _req_dict(niah, "methods", "$.pillar_b2.niah")
    _req_exact_keys(nm, frozenset(_B2_METHODS), "$.pillar_b2.niah.methods")
    niah_hits: dict[str, int] = {}
    niah_rows: dict[str, dict[str, Any]] = {}
    for mname in _B2_METHODS:
        mw = f"$.pillar_b2.niah.methods.{mname}"
        mv = _req_dict(nm, mname, "$.pillar_b2.niah.methods")
        _req_exact_keys(mv, _B2_NIAH_METHOD_FIELDS, mw)
        hits = _req_int(mv, "exact_matches", mw, lo=0, hi=n_trials)
        tot_t = _req_int(mv, "total_trials", mw, lo=1)
        if tot_t != n_trials:
            _fail("BAD_RANGE", f"{mw}.total_trials={tot_t} != {n_trials}")
        acc = _req_float(mv, "accuracy", mw, lo=0.0, hi=1.0)
        _check_close(f"{mw}.accuracy", acc, hits / tot_t, abs_tol=1e-4)
        wlo, whi = _check_wilson_pair(
            _req_list(mv, "wilson_ci95", mw), f"{mw}.wilson_ci95"
        )
        elo, ehi = wilson_ci95(hits, tot_t)
        _check_close(f"{mw}.wilson_lo", wlo, elo, abs_tol=2e-4)
        _check_close(f"{mw}.wilson_hi", whi, ehi, abs_tol=2e-4)
        niah_hits[mname] = hits
        niah_rows[mname] = {
            "exact_matches": hits,
            "total_trials": tot_t,
            "accuracy": acc,
            "wilson_ci95": [wlo, whi],
        }

    if not needle_ok:
        holds.append("PILLAR_B2_NEEDLE_NOT_IN_COLD_TIER")
    if not neg_zero_flag or niah_hits["neg_ctrl_zero_cold__hot_fp16"] != 0:
        holds.append("PILLAR_B2_NEG_CTRL_NOT_ZERO")
    if wt_ppls["neg_ctrl_zero_cold__hot_fp16"] <= 100.0:
        holds.append("PILLAR_B2_NEG_CTRL_PPL_NOT_EXPLODED")
    if niah_hits["fp16_ref"] < math.ceil(0.9 * n_trials):
        holds.append("PILLAR_B2_FP16_NIAH_TOO_LOW")
    if (
        niah_hits["hybrid_cold_k1v1_uip__hot_fp16"]
        <= niah_hits["hybrid_cold_k1v1_l2__hot_fp16"]
    ):
        holds.append("PILLAR_B2_UIP_NIAH_DID_NOT_BEAT_L2")
    if (
        wt_ppls["hybrid_cold_k1v1_uip__hot_fp16"]
        <= wt_ppls["hybrid_cold_k1v1_l2__hot_fp16"]
    ):
        holds.append("PILLAR_B2_HONEST_PPL_REGRESSION_UNEXPECTED")

    unique_holds = sorted(set(holds))
    verdict = "PASS" if not unique_holds else "HOLD"

    summary: dict[str, Any] = {
        "experiment": experiment,
        "timestamp_utc": ts,
        "status": status,
        "total_wall_s": total_wall_s,
        "receipt_file_sha256": receipt_file_sha256,
        "receipt_sha256": seal,
        "script_sha256": script_sha,
        "script_verified_on_disk": script_sha256_actual is not None,
        "cuda_src_sha256": cuda_src_sha,
        "cuda_src_verified_on_disk": cuda_source_sha256_actual is not None,
        "gpu_name": hw_start["nvml"]["gpu_name"],
        "gpu_names_observed": gpu_names_observed,
        "driver_version": hw_start["nvml"]["driver_version"],
        "compute_capability": list(cc),
        "power_cap_min_w": power_cap_min_w,
        "power_cap_max_w": power_cap_max_w,
        "peak_power_draw_w": peak_power_draw_w,
        "peak_temp_c": peak_temp_c,
        "ptxas_kernel_count": len(ptxas),
        "ptxas_zero_spill_count": zero_spill_count,
        "ptxas_max_registers": max_regs,
        "ptxas_max_smem_bytes": max_smem,
        "kv_cold_1m_32l_bytes": kv_cold_b,
        "kv_cold_1m_32l_mib": kv_cold_mib,
        "kv_hot_4k_32l_bytes": kv_hot_b,
        "kv_hot_4k_32l_mib": kv_hot_mib,
        "w4_32l_bytes": w4_b,
        "w4_32l_mib": w4_mib,
        "w4_embed_lm_bytes": emb_b,
        "w4_embed_lm_mib": emb_mib,
        "splitk_scratch_mib": scr_mib,
        "total_resident_bytes": tot_res_b,
        "total_resident_mib": round(tot_res_b / mib_div, 2),
        "torch_alloc_mib": t_alloc_mib,
        "torch_reserved_mib": t_res_mib,
        "torch_peak_alloc_mib": peak_torch_max,
        "nvidia_smi_used_mib": smi_used_mib,
        "nvidia_smi_free_mib": smi_free_mib,
        "post_nvml_used_mib": post_nvml_used,
        "peak_nvml_used_mib": peak_nvml_used,
        "nvml_total_mib": nvml_total_mib,
        "cuda_free_mib": c_free_mib,
        "t4_usable_vram_mib": usable_mib,
        "driver_reserve_mib": round(nvml_total_mib - usable_mib, 2),
        "fp16_embed_delta_mib": delta_fp16,
        "fp16_projected_mib": proj_fp16,
        "max_1m_checksum_err": max_1m_checksum_err,
        "checksums_1m_l0": {
            "pure_1m_fused_wmma": {
                "max_abs_err": e_wmma,
                "rel_l2_err": r_wmma,
                "output_l2_norm": l2_wmma,
                "cuda_output_sha256": sha_wmma,
            },
            "pure_1m_fused_popc_wmma": {
                "max_abs_err": e_popc,
                "output_l2_norm": l2_popc,
                "cuda_output_sha256": sha_popc,
            },
            "hybrid_1m_cold1bit_hot4kfp16": {
                "max_abs_err": e_hyb,
                "cold_mass_max_abs_err": cm_hyb,
                "output_l2_norm": l2_hyb,
                "cuda_output_sha256": sha_hyb,
            },
        },
        "single_1m_lut_gb_s": single_1m_lut_gb_s,
        "single_1m_lut_pct": single_1m_lut_pct,
        "single_1m_popc_gb_s": single_1m_popc_gb_s,
        "roofline_m1_rows": roofline_rows,
        "decode_32l_matrix": decode_matrix,
        "decode_32l_popc_gb_s": decode_32l_popc_gb_s,
        "decode_32l_popc_pct": decode_32l_popc_pct,
        "decode_32l_m1_popc_ms": dec_m1_ms["pure_1m_fused_popc_wmma_q1"],
        "decode_32l_m1_wmma_ms": dec_m1_ms["pure_1m_fused_wmma_qfp16"],
        "decode_32l_m1_hybrid_ms": dec_m1_ms["hybrid_1m_cold1bit_hot4kfp16"],
        "w4_gemv_32l_ms": w4_ms,
        "w4_gemv_32l_gb_s": w4_bw,
        "combined_m1_with_w4": combined_m1,
        "live_1m_uip_cold_mass": live_uip_cm,
        "live_1m_l2_cold_mass": live_l2_cm,
        "live_1m_uip_v_cos": live_uip_vcos,
        "live_1m_l2_v_cos": live_l2_vcos,
        "live_1m_uip_hot_v_cos": live_uip_hcos,
        "live_1m_l2_hot_v_cos": live_l2_hcos,
        "b1_synthetic_cos1_summary": {
            rname: {
                mname: {
                    met: b1_means[(rname, "cos=1.00", mname, met)]
                    for met in (
                        "needle_logit_bias",
                        "cold_mass_ratio",
                        "needle_mass",
                        "top1_acc",
                        "attn_cos",
                    )
                }
                for mname in (
                    "fp16_exact",
                    "hybrid_cold_k1_l2__hot_fp16",
                    "hybrid_cold_k1_const_pi2__hot_fp16",
                    "hybrid_cold_k1_uip__hot_fp16",
                )
            }
            for rname in _B1_REGIMES
        },
        "b2_total_eval_preds": tot_preds,
        "b2_fp16_ppl": wt_ppls["fp16_ref"],
        "b2_l2_ppl": wt_ppls["hybrid_cold_k1v1_l2__hot_fp16"],
        "b2_uip_ppl": wt_ppls["hybrid_cold_k1v1_uip__hot_fp16"],
        "b2_neg_ppl": wt_ppls["neg_ctrl_zero_cold__hot_fp16"],
        "b2_uip_minus_l2_dnll": {
            "mean": um_mean,
            "std": um_std,
            "ci95": [um_lo, um_hi],
        },
        "b2_wt_methods": wt_summary_rows,
        "b2_fp16_niah": niah_hits["fp16_ref"],
        "b2_l2_niah": niah_hits["hybrid_cold_k1v1_l2__hot_fp16"],
        "b2_uip_niah": niah_hits["hybrid_cold_k1v1_uip__hot_fp16"],
        "b2_neg_niah": niah_hits["neg_ctrl_zero_cold__hot_fp16"],
        "b2_niah_trials": n_trials,
        "b2_niah_methods": niah_rows,
    }

    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "verdict": verdict,
        "mode": MODE,
        "live_gpu_activation": False,
        "fleet_watt_credit_w": 0.0,
        "speculative_watt_credit_w": 0.0,
        "manifest_verified": manifest_verified,
        "holds": unique_holds,
        "summary": summary,
        "caveats": _build_caveats(verdict, summary, unique_holds),
    }
    report["report_sha256"] = canonical_sha256(report, "report_sha256")
    return report


def validate_evidence_dir(
    evidence_dir: str | os.PathLike[str],
    *,
    pin_archived: bool = False,
    require_manifest: bool = False,
    expected_receipt_file_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
    expected_script_sha256: str | None = None,
    expected_cuda_source_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate an E42 evidence directory containing script, receipt, and optional manifest."""
    if pin_archived and any(
        val is not None
        for val in (
            expected_receipt_file_sha256,
            expected_receipt_sha256,
            expected_script_sha256,
            expected_cuda_source_sha256,
        )
    ):
        _fail(
            "CONFLICTING_PINS",
            "expected_* digest overrides cannot be combined with pin_archived=True",
        )
    base = check_regular_directory(evidence_dir)
    manifest_path = base / "SHA256SUMS.txt"
    manifest_exists = True
    try:
        os.lstat(manifest_path)
    except FileNotFoundError:
        manifest_exists = False
    except OSError as exc:
        _fail("UNREADABLE", f"{manifest_path}: {exc.strerror}")

    manifest_verified = False
    if manifest_exists:
        verify_sha256sums_manifest(
            base,
            required_files=EXPECTED_ARCHIVE_FILES if pin_archived else None,
        )
        manifest_verified = True
    elif require_manifest:
        _fail("MANIFEST_MISSING", f"{manifest_path} not found")

    doc, fsha, _ = load_receipt(base / BUNDLED_RECEIPT_NAME)
    ssha, csha, _ = load_script_digests(base / BUNDLED_SCRIPT_NAME)

    return validate_e42_receipt(
        doc,
        receipt_file_sha256=fsha,
        expected_receipt_file_sha256=(
            EXPECTED_RECEIPT_FILE_SHA256
            if pin_archived
            else expected_receipt_file_sha256
        ),
        expected_receipt_sha256=(
            EXPECTED_RECEIPT_SHA256 if pin_archived else expected_receipt_sha256
        ),
        script_sha256_actual=ssha,
        expected_script_sha256=(
            EXPECTED_SCRIPT_SHA256 if pin_archived else expected_script_sha256
        ),
        cuda_source_sha256_actual=csha,
        expected_cuda_source_sha256=(
            EXPECTED_CUDA_SOURCE_SHA256 if pin_archived else expected_cuda_source_sha256
        ),
        manifest_verified=manifest_verified,
    )


def validate_bundled_e42(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate bundled Bundle 14 E42 receipt & script with all 4 digests pinned."""
    root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    receipt_path = root / BUNDLED_RECEIPT_REL
    script_path = root / BUNDLED_SCRIPT_REL
    doc, fsha, _ = load_receipt(receipt_path)
    ssha, csha, _ = load_script_digests(script_path)
    manifest_verified = _verify_root_sha256sums(
        root, BUNDLED_RECEIPT_REL, fsha, BUNDLED_SCRIPT_REL, ssha
    )
    return validate_e42_receipt(
        doc,
        receipt_file_sha256=fsha,
        expected_receipt_file_sha256=EXPECTED_RECEIPT_FILE_SHA256,
        expected_receipt_sha256=EXPECTED_RECEIPT_SHA256,
        script_sha256_actual=ssha,
        expected_script_sha256=EXPECTED_SCRIPT_SHA256,
        cuda_source_sha256_actual=csha,
        expected_cuda_source_sha256=EXPECTED_CUDA_SOURCE_SHA256,
        manifest_verified=manifest_verified,
    )


def validate_archived_e42(
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Alias for ``validate_bundled_e42`` pinning all 4 canonical Bundle 14 digests."""
    return validate_bundled_e42(repo_root)


# ---------------------------------------------------------------- rendering
def render_summary(report: Mapping[str, Any]) -> str:
    """Compact pure-ASCII human-readable summary of an E42 validation report."""
    s = report["summary"]
    ppl_op = _cmp_op(float(s["b2_uip_ppl"]), float(s["b2_l2_ppl"]))
    niah_op = _cmp_op(float(s["b2_uip_niah"]), float(s["b2_l2_niah"]))
    cm_op = _cmp_op(float(s["live_1m_uip_cold_mass"]), float(s["live_1m_l2_cold_mass"]))
    vcos_op = _cmp_op(float(s["live_1m_uip_v_cos"]), float(s["live_1m_l2_v_cos"]))
    proj_op = _cmp_op(float(s["fp16_projected_mib"]), float(s["t4_usable_vram_mib"]))
    pwr_str = (
        f"{s['power_cap_min_w']:.1f} W"
        if s["power_cap_min_w"] == s["power_cap_max_w"]
        else f"{s['power_cap_min_w']:.1f}-{s['power_cap_max_w']:.1f} W"
    )
    lines = [
        f"SILICON E42 1-BIT-1M-T4 {report['verdict']} [{report['mode']}]",
        (
            f"GPU: {s['gpu_name']} cc={s['compute_capability']} "
            f"drv={s['driver_version']} cap={pwr_str} | "
            f"PTXAS: {s['ptxas_zero_spill_count']}/{s['ptxas_kernel_count']} zero-spill "
            f"(max {s['ptxas_max_registers']} regs, {s['ptxas_max_smem_bytes']} B smem)"
        ),
        (
            f"Pillar A (32L x 1M): cold={s['kv_cold_1m_32l_mib']:.1f} + "
            f"hot4K={s['kv_hot_4k_32l_mib']:.1f} + w4={s['w4_32l_mib']:.2f} + "
            f"emb={s['w4_embed_lm_mib']:.2f} MiB -> torch_alloc={s['torch_alloc_mib']:.1f} / "
            f"smi={s['nvidia_smi_used_mib']:.1f} / nvml_post={s['post_nvml_used_mib']:.1f} / "
            f"nvml_peak={s['peak_nvml_used_mib']:.1f} / free={s['cuda_free_mib']:.1f} / "
            f"usable={s['t4_usable_vram_mib']:.1f} MiB "
            f"(driver_reserve={s['driver_reserve_mib']:.1f} MiB) | "
            f"FP16 emb+lm={s['fp16_projected_mib']:.1f} {proj_op} "
            f"{s['t4_usable_vram_mib']:.1f} MiB (+{s['fp16_embed_delta_mib']:.2f})"
        ),
        (
            f"Checksums & Decode: max_1m_err={s['max_1m_checksum_err']:.6g} | "
            f"live 32L M=1 popc={s['decode_32l_m1_popc_ms']:.3f}ms "
            f"({s['decode_32l_popc_gb_s']:.2f} GB/s), "
            f"wmma={s['decode_32l_m1_wmma_ms']:.3f}ms, "
            f"hybrid={s['decode_32l_m1_hybrid_ms']:.3f}ms, "
            f"W4_GEMV={s['w4_gemv_32l_ms']:.3f}ms ({s['w4_gemv_32l_gb_s']:.2f} GB/s) | "
            f"1L_1M lut={s['single_1m_lut_gb_s']:.2f} GB/s"
        ),
        (
            f"Pillar B1 (live 1M needle): cold_mass {s['live_1m_uip_cold_mass']:.4f} "
            f"{cm_op} {s['live_1m_l2_cold_mass']:.4f}, "
            f"v_cos {s['live_1m_uip_v_cos']:.4f} {vcos_op} {s['live_1m_l2_v_cos']:.4f}"
        ),
        (
            f"Pillar B2 (Qwen2.5-1.5B hybrid): PPL UIP {s['b2_uip_ppl']:.4f} {ppl_op} "
            f"L2 {s['b2_l2_ppl']:.4f} (FP16 {s['b2_fp16_ppl']:.4f}, "
            f"neg {s['b2_neg_ppl']:.1f}) | 4K NIAH UIP {s['b2_uip_niah']}/{s['b2_niah_trials']} "
            f"{niah_op} L2 {s['b2_l2_niah']}/{s['b2_niah_trials']} "
            f"(neg {s['b2_neg_niah']}/{s['b2_niah_trials']}, "
            f"FP16 {s['b2_fp16_niah']}/{s['b2_niah_trials']})"
        ),
        (
            f"Digests: seal={s['receipt_sha256']} script={s['script_sha256'][:16]}... "
            f"cuda_src={s['cuda_src_sha256'][:16]}... "
            f"(on_disk={s['script_verified_on_disk']}, manifest={report['manifest_verified']})"
        ),
        f"Holds: {', '.join(report['holds']) or 'none'}",
        (
            f"Watt credit: fleet {report['fleet_watt_credit_w']} W, "
            f"speculative {report['speculative_watt_credit_w']} W; live GPU activation: none"
        ),
    ]
    lines.extend(f"Caveat: {text}" for text in report["caveats"])
    lines.append(f"Report SHA-256: {report['report_sha256']}")
    return "\n".join(lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render validator-derived E42 Markdown tables for public reproducibility docs."""
    s = report["summary"]
    dec = s["decode_32l_matrix"]
    cs = s["checksums_1m_l0"]
    comb = s["combined_m1_with_w4"]
    lines: list[str] = [
        "#### Pillar A — Physical 1,048,576-Token 32-Layer Llama-3-8B VRAM Accounting",
        "",
        "| Component | Exact Bytes | MiB | GiB | Notes |",
        "|---|---:|---:|---:|---|",
        (
            f"| Cold 1M 32L 1-bit `K1V1` (`36 B/kv` SoA) | `{s['kv_cold_1m_32l_bytes']:,}` | "
            f"`{s['kv_cold_1m_32l_mib']:,.2f}` | `{s['kv_cold_1m_32l_bytes'] / (1024**3):.4f}` | "
            "Packed bits + FP16 scales, zero padding |"
        ),
        (
            f"| Hot 4K 32L FP16 (`512 B/kv`) | `{s['kv_hot_4k_32l_bytes']:,}` | "
            f"`{s['kv_hot_4k_32l_mib']:,.2f}` | `{s['kv_hot_4k_32l_bytes'] / (1024**3):.4f}` | "
            "Exact FP16 recent/sink tier |"
        ),
        (
            f"| W4-g128 32L linear + RMSNorm | `{s['w4_32l_bytes']:,}` | "
            f"`{s['w4_32l_mib']:,.2f}` | `{s['w4_32l_bytes'] / (1024**3):.4f}` | "
            "All 32 layers resident simultaneously |"
        ),
        (
            f"| W4-g128 `embed_tokens` + `lm_head` | `{s['w4_embed_lm_bytes']:,}` | "
            f"`{s['w4_embed_lm_mib']:,.2f}` | `{s['w4_embed_lm_bytes'] / (1024**3):.4f}` | "
            f"Untied FP16 (`2,004.0 MiB`) adds `+{s['fp16_embed_delta_mib']:.2f} MiB` |"
        ),
        (
            f"| Split-K & GEMV scratch buffers | `{_SPLITK_SCRATCH_BYTES:,}` | "
            f"`{s['splitk_scratch_mib']:.2f}` | `{_SPLITK_SCRATCH_BYTES / (1024**3):.4f}` | "
            "`M_max = 16`, `S_cold = 40`, `S_hot = 20` |"
        ),
        (
            f"| **Total resident tensors** | **`{s['total_resident_bytes']:,}`** | "
            f"**`{s['total_resident_bytes'] / (1024**2):,.2f}`** | **`{s['total_resident_bytes'] / (1024**3):.4f}`** | "
            f"`torch_alloc={s['torch_alloc_mib']:,.1f} MiB`, `nvidia-smi={s['nvidia_smi_used_mib']:,.1f} / "
            f"{s['nvml_total_mib']:,.1f} MiB`, `free={s['cuda_free_mib']:.1f} MiB` vs "
            f"`cudaMemGetInfo` `{s['t4_usable_vram_mib']:,.1f} MiB` (`{s['driver_reserve_mib']:.1f} MiB` reserve) |"
        ),
        "",
        "#### Pillar A — Live 1M Layer-0 Checksums (`N = 1,048,576`, vs Chunked FP32 PyTorch)",
        "",
        "| Kernel | `max_abs_err` | Extra Metric | `output_l2_norm` | `cuda_output_sha256` (prefix) |",
        "|---|---:|---|---:|---|",
        (
            f"| `pure_1m_fused_wmma` | `{cs['pure_1m_fused_wmma']['max_abs_err']:g}` | "
            f"`rel_l2_err = {cs['pure_1m_fused_wmma']['rel_l2_err']:g}` | "
            f"`{cs['pure_1m_fused_wmma']['output_l2_norm']:g}` | "
            f"`{cs['pure_1m_fused_wmma']['cuda_output_sha256'][:16]}` |"
        ),
        (
            f"| `pure_1m_fused_popc_wmma` | `{cs['pure_1m_fused_popc_wmma']['max_abs_err']:g}` | "
            f"— | `{cs['pure_1m_fused_popc_wmma']['output_l2_norm']:g}` | "
            f"`{cs['pure_1m_fused_popc_wmma']['cuda_output_sha256'][:16]}` |"
        ),
        (
            f"| `hybrid_1m_cold1bit_hot4kfp16` | `{cs['hybrid_1m_cold1bit_hot4kfp16']['max_abs_err']:g}` | "
            f"`cold_mass_max_abs_err = {cs['hybrid_1m_cold1bit_hot4kfp16']['cold_mass_max_abs_err']:g}` | "
            f"`{cs['hybrid_1m_cold1bit_hot4kfp16']['output_l2_norm']:g}` | "
            f"`{cs['hybrid_1m_cold1bit_hot4kfp16']['cuda_output_sha256'][:16]}` |"
        ),
        "",
        "#### Pillar A — Live 32-Layer Synthetic-Residency 1M Decode (`M=1` Single-Stream; `M=4,8,16` Shared-Prefix)",
        "",
        "| Path (`bytes_read_32l_gb`) | `M=1` ms (tok/s, GB/s) | `M=4` ms (tok/s, GB/s) | `M=8` ms (tok/s, GB/s) | `M=16` ms (tok/s, GB/s) |",
        "|---|---|---|---|---|",
    ]
    for pname in _DECODE_PATHS:
        row_m = dec[pname]
        gb_val = row_m["M=1"]["bytes_gb"]
        cells = [
            f"`{row_m[mk]['median_ms']:g}` (`{row_m[mk]['tok_s']:.2f}`, `{row_m[mk]['gb_s']:.2f}`)"
            for mk, _ in _DECODE_MS
        ]
        lines.append(f"| `{pname}` (`{gb_val:.4f} GB`) | {' | '.join(cells)} |")
    lines.extend(
        [
            "",
            (
                f"Resident 32L W4-g128 GEMV (`M=1`, `3.7078 GB`): **`{s['w4_gemv_32l_ms']:.3f} ms`** "
                f"(`{s['w4_gemv_32l_gb_s']:.2f} GB/s`). Measured 32L attention + W4 GEMV combined totals "
                "(excluding `~1-2 ms` RMSNorm/RoPE/SwiGLU/`lm_head` and KV append): "
                f"`pure_1m_popc + W4 = {comb['pure_1m_fused_popc_wmma_q1']['ms']:.3f} ms` "
                f"(`{comb['pure_1m_fused_popc_wmma_q1']['tok_s']:.2f} tok/s`), "
                f"`pure_1m_wmma + W4 = {comb['pure_1m_fused_wmma_qfp16']['ms']:.3f} ms` "
                f"(`{comb['pure_1m_fused_wmma_qfp16']['tok_s']:.2f} tok/s`), "
                f"`hybrid_1m_wmma + W4 = {comb['hybrid_1m_cold1bit_hot4kfp16']['ms']:.3f} ms` "
                f"(`{comb['hybrid_1m_cold1bit_hot4kfp16']['tok_s']:.2f} tok/s`)."
            ),
            "",
            "#### Pillar C — Single-Layer `M=1` Roofline (Projected `1-layer x 32` Attention-Only Rates Shown Explicitly)",
            "",
            "| `N` (`split_k`, bytes) | `naive_unpack` ms (GB/s) | `fused_lut_simt` ms (GB/s, x naive) | `fused_wmma` ms (GB/s, x naive) | `fused_popc_wmma` ms (GB/s, x naive) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in s["roofline_m1_rows"]:
        mb_str = f"{r['kv_bytes_1layer'] / 1e6:.2f} MB"
        lines.append(
            f"| `{r['n_tokens']:,}` (`{r['split_k']}`, `{mb_str}`) | "
            f"`{r['naive_ms']:g}` (`{r['naive_gb_s']:.2f}`) | "
            f"`{r['lut_ms']:g}` (`{r['lut_gb_s']:.2f}`, `{r['lut_vs_naive']:g}x`) | "
            f"`{r['wmma_ms']:g}` (`{r['wmma_gb_s']:.2f}`, `{r['wmma_vs_naive']:g}x`) | "
            f"`{r['popc_ms']:g}` (`{r['popc_gb_s']:.2f}`, `{r['popc_vs_naive']:g}x`) |"
        )
    r1m = s["roofline_m1_rows"][-1]
    lut_proj_ms = float(r1m["lut_ms"]) * 32.0
    popc_proj_ms = float(r1m["popc_ms"]) * 32.0
    wmma_proj_ms = float(r1m["wmma_ms"]) * 32.0
    lines.extend(
        [
            "",
            (
                "Projected `1-layer x 32` attention-only `M=1` rates at `N=1,048,576` "
                "(extrapolated from single-layer roofline, without W4 GEMV/RoPE/KV append): "
                f"`fused_lut_simt = {lut_proj_ms:.2f} ms` (`{1000.0 / lut_proj_ms:.2f} tok/s`), "
                f"`fused_popc_wmma = {popc_proj_ms:.2f} ms` (`{1000.0 / popc_proj_ms:.2f} tok/s`), "
                f"`fused_wmma = {wmma_proj_ms:.2f} ms` (`{1000.0 / wmma_proj_ms:.2f} tok/s`) — "
                "compare against live 32-layer synthetic-residency `M=1` above "
                f"(`popc = {s['decode_32l_m1_popc_ms']:.3f} ms`, "
                f"`wmma = {s['decode_32l_m1_wmma_ms']:.3f} ms`, "
                f"`hybrid = {s['decode_32l_m1_hybrid_ms']:.3f} ms`)."
            ),
        ]
    )
    lines.extend(
        [
            "",
            "#### Pillar B1 — 20-Seed Cross-Tier Calibration (`cos = 1.00`) & Live 1M CUDA Needle",
            "",
            "| Regime | Method | `needle_logit_bias` | `cold_mass_ratio` | `needle_mass` | `top1_acc` | `attn_cos` |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rname in _B1_REGIMES:
        for mname, mv in s["b1_synthetic_cos1_summary"][rname].items():
            lines.append(
                f"| `{rname}` | `{mname}` | `{mv['needle_logit_bias']:g}` | "
                f"`{mv['cold_mass_ratio']:g}` | `{mv['needle_mass']:g}` | "
                f"`{mv['top1_acc']:g}` | `{mv['attn_cos']:g}` |"
            )
    lines.extend(
        [
            "",
            (
                "Live 1M CUDA hybrid needle (`1,044,480` cold + `4,096` hot, depth `524,288`, `16` trials): "
                f"`cold_k1_uip__hot_fp16` achieves `cold_mass = {s['live_1m_uip_cold_mass']:.6f}`, "
                f"`needle_v_cos = {s['live_1m_uip_v_cos']:.6f}`, "
                f"`hot_distractor_v_cos = {s['live_1m_uip_hot_v_cos']:g}` vs "
                f"`cold_k1_l2__hot_fp16` `cold_mass = {s['live_1m_l2_cold_mass']:g}`, "
                f"`needle_v_cos = {s['live_1m_l2_v_cos']:g}`, "
                f"`hot_distractor_v_cos = {s['live_1m_l2_hot_v_cos']:.6f}`."
            ),
            "",
            "#### Pillar B2 — Honest Real `Qwen/Qwen2.5-1.5B-Instruct` Hybrid Validation",
            "",
            "| Method | WikiText-2 PPL (`mean_nll`, `delta_nll` [95% CI]) | 4K Cold Passkey NIAH (Wilson 95% CI) |",
            "|---|---|---|",
        ]
    )
    for mname in _B2_METHODS:
        wt_r = s["b2_wt_methods"][mname]
        ni_r = s["b2_niah_methods"][mname]
        lines.append(
            f"| `{mname}` | `{wt_r['ppl']:g}` (`{wt_r['mean_nll']:g}`, "
            f"`{wt_r['delta_mean']:+g}` `[{wt_r['delta_ci95'][0]:g}, {wt_r['delta_ci95'][1]:g}]`) | "
            f"`{ni_r['exact_matches']}/{ni_r['total_trials']}` (`{ni_r['accuracy']:g}`, "
            f"`[{ni_r['wilson_ci95'][0]:g}, {ni_r['wilson_ci95'][1]:g}]`) |"
        )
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
    temp = f".silicon-e42-report-{secrets.token_hex(12)}.tmp"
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
    """Point the stream's descriptor at /dev/null so a pending flush cannot fail at exit."""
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
    """Write every byte of ``encoded`` and flush; fail closed on None/short/blocked writes."""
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
    """Write and flush ``text``; False if the stream is missing, closed, full, or blocked."""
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
            "Validate a SILICON E42 1-Bit SignFWHT128 Unbiased-IP & Live 1M-Token "
            "32-Layer Llama-3-8B Tesla T4 (sm_75) receipt offline."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--archived",
        "--pinned",
        dest="archived",
        action="store_true",
        help=(
            "validate bundled Bundle 14 receipt & script with all four canonical "
            "SHA-256 digests immutably locked"
        ),
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="path to an E42 evidence directory containing script and receipt",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="path to an E42 receipt JSON",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="optional path to E42 script (for --receipt mode)",
    )
    parser.add_argument(
        "--no-script",
        action="store_true",
        help="skip on-disk script and CUDA_KERNEL_SRC verification",
    )
    parser.add_argument("--expected-receipt-file-sha256", default=None)
    parser.add_argument("--expected-receipt-sha256", default=None)
    parser.add_argument("--expected-script-sha256", default=None)
    parser.add_argument("--expected-cuda-source-sha256", default=None)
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

    modes_selected = (
        int(bool(args.archived))
        + int(args.evidence_dir is not None)
        + int(args.receipt is not None)
    )
    if modes_selected == 0:
        parser.error(
            "give one of --archived/--pinned, --evidence-dir DIR, or --receipt PATH"
        )
    if modes_selected > 1:
        parser.error(
            "--archived/--pinned, --evidence-dir, and --receipt are mutually exclusive"
        )
    if (args.archived or args.evidence_dir is not None) and (
        args.script is not None or args.no_script
    ):
        parser.error(
            "--script/--no-script cannot be combined with --archived or --evidence-dir"
        )
    if args.receipt is not None and args.script is not None and args.no_script:
        parser.error("--script and --no-script are mutually exclusive")
    expected_flags = (
        args.expected_receipt_file_sha256,
        args.expected_receipt_sha256,
        args.expected_script_sha256,
        args.expected_cuda_source_sha256,
    )
    if args.archived and any(flag is not None for flag in expected_flags):
        parser.error(
            "--expected-* digest flags cannot be combined with --archived/--pinned "
            "(canonical archive digests are immutably locked)"
        )

    evidence_dir: Path | None = None
    script_path: Path | None
    repo_root = Path(__file__).resolve().parents[2]
    check_root_manifest = False

    if args.archived:
        receipt_path = default_receipt_path()
        script_path = default_script_path()
        exp_file: str | None = EXPECTED_RECEIPT_FILE_SHA256
        exp_seal: str | None = EXPECTED_RECEIPT_SHA256
        exp_script: str | None = EXPECTED_SCRIPT_SHA256
        exp_cuda: str | None = EXPECTED_CUDA_SOURCE_SHA256
        check_root_manifest = True
    elif args.evidence_dir is not None:
        evidence_dir = Path(args.evidence_dir)
        receipt_path = evidence_dir / BUNDLED_RECEIPT_NAME
        script_path = evidence_dir / BUNDLED_SCRIPT_NAME
        exp_file = args.expected_receipt_file_sha256
        exp_seal = args.expected_receipt_sha256
        exp_script = args.expected_script_sha256
        exp_cuda = args.expected_cuda_source_sha256
    else:
        receipt_path = Path(args.receipt)
        script_path = (
            None
            if args.no_script
            else (Path(args.script) if args.script is not None else None)
        )
        exp_file = args.expected_receipt_file_sha256
        exp_seal = args.expected_receipt_sha256
        exp_script = args.expected_script_sha256
        exp_cuda = args.expected_cuda_source_sha256

    as_json = fmt == "json"
    published: tuple[int, int] | None = None

    try:
        input_paths: list[Path] = []
        input_ids: list[tuple[int, int]] = []
        manifest_verified = False

        if evidence_dir is not None:
            check_regular_directory(evidence_dir)
            manifest_path = evidence_dir / "SHA256SUMS.txt"
            manifest_exists = True
            try:
                mstat = os.lstat(manifest_path)
            except FileNotFoundError:
                manifest_exists = False
                mstat = None
            except OSError as exc:
                raise ValidationError(
                    "UNREADABLE", f"{manifest_path}: {exc.strerror}"
                ) from exc

            if manifest_exists:
                manifest_entries = verify_sha256sums_manifest(evidence_dir)
                manifest_verified = True
                input_paths.append(manifest_path)
                if mstat is not None:
                    input_ids.append((mstat.st_dev, mstat.st_ino))
                for fname in manifest_entries:
                    input_paths.append(evidence_dir / fname)

        input_paths.append(receipt_path)
        doc, file_sha, rec_id = load_receipt(receipt_path)
        input_ids.append(rec_id)

        script_sha: str | None = None
        cuda_sha: str | None = None
        if script_path is not None:
            input_paths.append(script_path)
            script_sha, cuda_sha, sid = load_script_digests(script_path)
            input_ids.append(sid)

        if check_root_manifest and script_sha is not None:
            manifest_verified = _verify_root_sha256sums(
                repo_root,
                BUNDLED_RECEIPT_REL,
                file_sha,
                BUNDLED_SCRIPT_REL,
                script_sha,
            )

        report = validate_e42_receipt(
            doc,
            receipt_file_sha256=file_sha,
            expected_receipt_file_sha256=exp_file,
            expected_receipt_sha256=exp_seal,
            script_sha256_actual=script_sha,
            expected_script_sha256=exp_script,
            cuda_source_sha256_actual=cuda_sha,
            expected_cuda_source_sha256=exp_cuda,
            manifest_verified=manifest_verified,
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
