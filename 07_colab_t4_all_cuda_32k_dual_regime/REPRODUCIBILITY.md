# Bundle 07 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) 32K-Context Dual-Regime W4A16 + INT8-KV Decoder Layer (E31–E34), Clock-Normalized Speedups & Disclosed `M = 16` Regressions

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Analyzer & Roofline Calculator:** [`../src/silicon_research/sm75_32k_roofline.py`](../src/silicon_research/sm75_32k_roofline.py) (pure standard library; tests in [`../tests/test_sm75_32k_roofline.py`](../tests/test_sm75_32k_roofline.py))  
> **Hardware Ceilings Used by the Roofline Model:** [`../05_colab_t4_sm75_roofline_kv_specdec/`](../05_colab_t4_sm75_roofline_kv_specdec/REPRODUCIBILITY.md)  
> **Provenance:** Four verbatim, byte-identical cloud Tesla T4 JSON receipts (`simulation_only: false`), each with a self-verifying embedded SHA-256 digest. Only the file names were shortened for publication; no field was edited, added, or removed.  
> **No-Cherry-Picking Notice:** Every row of every receipt (`20` full-layer rows + `5` attention-only rows) is tabulated in §4, including the rows where the candidate engine is **slower** than the baseline (E31 `M = 16`, E32 `M = 16`, E34 attention-only `M = 8` and `M = 16`).  
> **Power Boundary Notice:** All power (`W`) and energy (`mJ/tok`) numbers come from GPU board telemetry (`nvidia-smi`), **not** an external calibrated AC wall meter.  
> **Harness Disclosure:** The E31–E34 benchmark harness sources are **not** part of this bundle, so the receipts cannot be regenerated from this repository alone. §3 separates what the receipts themselves prove from protocol details that are documented only by the private successor harness.

---

## 1. Bundled Hardware Receipts & Analyzer

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/receipt_colab_t4_e31_32k_fused_epilogue_pareto.json` | `3,716` | `485550f482cbf8f755d3698c068fb46ac9b6b8379933bdac61401df20cce5fcf` | E31 fused-epilogue engine, `M = 1..16` (`embedded`: `7d60011d...`, compact JSON). **Regresses to `0.6077×` at `M = 16`.** |
| `receipts/receipt_colab_t4_e32_mshared_gqa_32k_pareto.json` | `3,898` | `0245906e8faed127187d62d15f5ad785f8ec320a0d9f0cc6d259b4dfab7fa5cb` | E32 M-shared GQA tensor-core attention, `M = 1..16` (`embedded`: `11819633...`, compact JSON). **Collapses to `0.1483×` at `M = 16`.** |
| `receipts/receipt_colab_t4_e33_all_cuda_wmma_int8kv_32k.json` | `4,368` | `62d663982d64a8f9cc72fab66bade02c2b7cf9e5ea6026ceaf1796e2652697b8` | E33 all-CUDA engine, `M = 1..16` (`embedded`: `2e13a8f4...`, compact JSON). Raw speedups only; no clock-adjusted field. |
| `receipts/receipt_colab_t4_e34_clock_normalized_hybrid_32k.json` | `5,864` | `4e3feb408f0349effc3957ad04912ca64fa872f6e94774fd5ee2da9ddf3c6919` | E34 hybrid engine with recorded clock-adjusted speedups **and** the isolated attention-only ablation (`embedded`: `a6736e09...`, compact JSON). |
| `../src/silicon_research/sm75_32k_roofline.py` | see manifest | see manifest (`companion_analyzer.sha256`) | Standalone analyzer: verifies digests, re-derives every dependent field, lists regressions, evaluates the roofline model. |

The four experiments ran back-to-back in one cloud session: `2026-12-25T09:15:37Z` (E31), `09:18:42Z` (E32), `09:21:20Z` (E33), `09:23:57Z` (E34).

---

## 2. Hardware & Software Conditions

### 2.1 Recorded in every receipt (`hardware` and `model_config` blocks)

| Item | Recorded value |
|---|---|
| GPU | NVIDIA `Tesla T4`, compute capability `[7, 5]` (Turing `sm_75`) |
| PyTorch | PyTorch `2.14.1+cu130` |
| Triton | Triton `3.8.0` |
| CUDA | CUDA `13.0` (`torch.version.cuda`) |
| Native kernel build time (`nvcc_compile_s`) | `4.196 s` (E31), `3.312 s` (E32), `3.549 s` (E33), `3.799 s` (E34) |
| Model shape | `Llama-3-8B-layer-32K-ctx`: `d_model = 4096`, `h_q = 32`, `h_kv = 8` (4:1 GQA), `head_dim = 128`, `d_ff = 14336`, `seq_len = 32768` |
| Split count | `num_splits = 32` (E31, E32 `model_config`); E33 per row: `32 / 32 / 32 / 16 / 16` with `mg_tiles = 1 / 1 / 1 / 2 / 4` for `M = 1 / 2 / 4 / 8 / 16`; not recorded in E34 |
| Draft-token counts | `M ∈ {1, 2, 4, 8, 16}` |
| `simulation_only` | `false` in all four receipts |
| `fleet_watt_credit_w` | `0.0` in all four receipts (harness bookkeeping constant; no offset or credit is applied to any measured wattage) |

### 2.2 Not recorded in these receipts

Python version, NVIDIA driver version, `nvcc` flags, GPU temperature, memory clock, VRAM use, and host CPU are **not** recorded in the E31–E34 receipts. Bundles 05 and 06 recorded Python `3.13.18` and driver `580.82.07` on the same cloud GPU class earlier the same day; that is context, not a recorded condition of this bundle. The T4's `70 W` board power limit, `40` SMs, `1590 MHz` maximum SM clock and `320 GB/s` GDDR6 specification are taken from Bundle 05.

### 2.3 Kernel labels

The receipts name the active kernels per row. The labels are reproduced verbatim; the kernel sources and the earlier receipts that introduced them (E17, E28, E29) are not part of this public release.

| Label (verbatim) | Where used | Meaning stated by the label and receipt fields |
|---|---|---|
| `E28_LDG128_SIMT` | linear stack, `M = 1` | Native CUDA 4-bit-weight / FP16-activation (W4A16) linear kernel without tensor cores |
| `E29_WMMA_TC_SK2` | linear stack, `M ≥ 2` | Native CUDA W4A16 tensor-core (`wmma`) linear kernel, Split-K `2` |
| `E17_SPLITK_SIMT_M1` | attention, `M = 1` (E32, E34) | Per-query-head Split-K INT8-KV attention kernel |
| `E32_MSHARED_GQA_TC_BMG16/32/64` | attention, `M ≥ 2` (E32) | M-shared GQA tensor-core INT8-KV attention; tile parameter `16 / 32 / 64` |
| `E33_CUDA_LDG128_WMMA_INT8KV[_BMG16_BS64]` | attention (E33 all `M`; E34 `M ≥ 2`) | Native CUDA tensor-core INT8-KV attention kernel. E34's label omits the `_BMG16_BS64` suffix; the receipts cannot prove the two are the same binary. |

The **dispatch rule** (`M == 1` → SIMT linear kernel, `M ≥ 2` → tensor-core linear kernel) is visible in the `active_linear_kernel` field of all `20` full-layer rows. That rule is the "dual regime" of this bundle's title.

---

## 3. Measurement Protocol

### 3.1 Proven by the receipts (checked by the analyzer and test suite)

Each derived field in each of the `25` rows is recomputed from the primary fields and agrees within rounding (`0` discrepancies):

| Recorded field | Re-derivation from primary fields |
|---|---|
| `speedup_x` / `raw_speedup_x` | `eager_layer_ms / unified_layer_ms` |
| `*_32L_tok_s` | `M / (32 × layer_ms / 1000)` |
| `*_mj_per_tok_32L` | `avg_w × 32 × layer_ms / M` |
| `energy_delta_pct` | `(unified_mj − eager_mj) / eager_mj × 100` |
| `clock_adj_speedup_x` (E34 only) | `raw_speedup_x × (baseline_sm_mhz / candidate_sm_mhz)` |
| `clock_conservative` | `unified_sm_mhz_avg ≤ eager_sm_mhz_avg + 5.0` |
| `eff_kv_bw_gb_s` (E34 attention-only) | logical INT8 KV bytes `/ ours_int8kv_ms`, where logical bytes `= 2 × h_kv × seq_len × head_dim × passes`; `passes = 4` at `M = 1` (one pass per query head of a GQA group) and `passes = ceil(4M / 16)` at `M ≥ 2` (one pass per 16-row query tile) |

Consequences that follow directly from those formulas:

- **`32L` numbers are projections.** One layer was timed; throughput and energy are that single-layer time multiplied by `32`. No 32-layer model was run.
- **`tok/s` is verification throughput.** It counts all `M` draft tokens per pass. Realized speculative-decoding throughput is lower whenever fewer than `M` tokens are accepted, and it excludes the draft model.
- **`eff_kv_bw_gb_s` is a logical byte rate**, not a hardware memory-counter reading.

### 3.2 Documented only by the private successor harness (not provable from the receipts)

The archive this bundle was cut from contains no E31–E34 harness source. The only harness available is the direct successor (E35), which emits the same receipt schema and was **never executed** (no E35 receipt exists). The details below come from reading that successor source. Treat them as the best available description of the E34 protocol, not as receipt-verified facts, and do not assume they hold for E31–E33.

- **Timing:** `3` warm-up calls per arm, then `5` rounds; each round times `10` consecutive calls with CUDA events between `torch.cuda.synchronize()` barriers. The arm order alternates each round (baseline first on even rounds, candidate first on odd rounds). The reported latency is the **median of the 5 round means**.
- **Clock and power sampling:** one `nvidia-smi` query (`power.draw`, `clocks.sm`) immediately before and after each round. The reported SM clock and board power are the mean over the `5` rounds of those two-snapshot averages, so each figure rests on `10` instantaneous samples.
- **Eager baseline:** PyTorch FP16 `F.linear` ×4, `F.scaled_dot_product_attention` over a KV cache expanded from `8` to `32` heads with `repeat_interleave`, SiLU-gated MLP, two residual adds.
- **Layer scope (both arms):** QKV / O / gate+up / down projections, attention, SwiGLU, two residual adds. **Excluded:** RMSNorm, RoPE, token embedding, LM head, sampling, KV-cache growth and paging, the draft model.
- **Synthetic tensors:** weights, activations and KV caches are seeded random tensors, not trained weights or real activations. The baseline's FP16 KV cache and the candidate's INT8 KV cache are generated independently, so the two arms do not compute the same function. The comparison is a **latency and energy comparison only**.
- **Numerical positive controls** run on a reduced problem (`S = 2048`, `8` splits) against an FP32 reference, not at the timed `S = 32768`.

### 3.3 Numerical positive controls (recorded in the receipts)

| Receipt | Control | Value |
|---|---|---|
| E31 | `w4_m1_cos` / `w4_m4_wmma_cos` | `0.993213` / `0.993329` |
| E31 | `fused_swiglu_max_abs_err` / `fused_splitk_attn_reduce_max_abs_err` | `0.007812` / `0.000244` |
| E32 | `mshared_gqa_attn_m4_cos` / `mshared_gqa_attn_m4_max_abs_err` | `1.0` / `2.7e-05` |
| E33, E34 | `cuda_mshared_attn_m1_cos` / `_m4_cos` / `_m16_cos` | `1.0` / `1.0` / `1.0` |
| E33, E34 | `cuda_mshared_attn_m1_max_abs_err` / `_m4_` / `_m16_` | `2.3e-05` / `2.4e-05` / `2.7e-05` |

These confirm the kernels compute what they are meant to compute. They are **not** model-quality results: the `0.9932` cosine is 4-bit weight quantization error on random weights, and no perplexity, accuracy, or end-to-end generation test was run.

---

## 4. Complete Measured Results (All Rows, Generated by the Analyzer)

The tables in this section are the unedited output of:

```bash
python3 src/silicon_research/sm75_32k_roofline.py --format markdown
```

`tests/test_sm75_32k_roofline.py` fails if any generated row is missing from this file. Column notes:

- **Raw ×** is `eager ms / unified ms` as recorded.
- **Clock-adj × (receipt)** is the value recorded in the receipt; only E34 records one (`n/a` otherwise).
- **Clock-adj × (derived sym. / cons.)** is computed by the analyzer from the recorded speedup and clocks (§5). For E31–E33 these are **derived values, not receipt fields**. For E34 the symmetric value reproduces the receipt field to within `0.0001` (inputs are rounded).
- **Verdict** is `REGRESSION` when the raw or the conservative clock-adjusted speedup is below `1.0`.

#### E31 full layer (`SILICON-E31-32K-FUSED-EPILOGUE-DUAL-REGIME-CUDA-FWHT-INT8KV-M1-TO-M16`)

| `M` | Linear / attention kernel | Eager ms | Unified ms | Raw × | Clock-adj × (receipt) | Clock-adj × (derived sym. / cons.) | SM MHz eager → unified | 32L tok/s eager → unified | mJ/tok eager → unified | Energy Δ | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| `1` | `E28_LDG128_SIMT` | `11.2568` | `1.7906` | `6.2866` | `n/a` | `5.8074` / `5.8074` | `927.0` → `1003.5` | `2.78` → `17.45` | `15810.36` → `2333.98` | `-85.24%` | faster |
| `2` | `E29_WMMA_TC_SK2` | `9.2091` | `2.3179` | `3.9730` | `n/a` | `3.8305` / `3.8305` | `1452.0` → `1506.0` | `6.79` → `26.96` | `9050.10` → `1721.32` | `-80.98%` | faster |
| `4` | `E29_WMMA_TC_SK2` | `9.2288` | `3.8341` | `2.4070` | `n/a` | `2.4172` / `2.4070` | `1426.5` → `1420.5` | `13.54` → `32.60` | `4755.42` → `1806.02` | `-62.02%` | faster |
| `8` | `E29_WMMA_TC_SK2` | `9.4300` | `7.3231` | `1.2877` | `n/a` | `1.3999` / `1.2877` | `1366.5` → `1257.0` | `26.51` → `34.14` | `2463.88` → `2101.34` | `-14.71%` | faster |
| `16` | `E29_WMMA_TC_SK2` | `9.3837` | `15.4419` | `0.6077` | `n/a` | `0.6635` / `0.6077` | `1356.0` → `1242.0` | `53.28` → `32.38` | `1082.43` → `2053.93` | `+89.75%` | **REGRESSION (slower than eager)** |

#### E32 full layer (`SILICON-E32-MSHARED-GQA-TC-INT8KV-32K-M1-TO-M16`)

| `M` | Linear / attention kernel | Eager ms | Unified ms | Raw × | Clock-adj × (receipt) | Clock-adj × (derived sym. / cons.) | SM MHz eager → unified | 32L tok/s eager → unified | mJ/tok eager → unified | Energy Δ | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| `1` | `E28_LDG128_SIMT` / `E17_SPLITK_SIMT_M1` | `10.3850` | `1.3335` | `7.7877` | `n/a` | `6.9512` / `6.9512` | `1084.5` → `1215.0` | `3.01` → `23.43` | `17204.83` → `1681.24` | `-90.23%` | faster |
| `2` | `E29_WMMA_TC_SK2` / `E32_MSHARED_GQA_TC_BMG16` | `9.2736` | `4.0319` | `2.3001` | `n/a` | `2.1079` / `2.1079` | `1431.0` → `1561.5` | `6.74` → `15.50` | `7680.91` → `3226.79` | `-57.99%` | faster |
| `4` | `E29_WMMA_TC_SK2` / `E32_MSHARED_GQA_TC_BMG16` | `9.3060` | `4.1223` | `2.2575` | `n/a` | `2.0726` / `2.0726` | `1429.5` → `1557.0` | `13.43` → `30.32` | `4817.11` → `1566.36` | `-67.48%` | faster |
| `8` | `E29_WMMA_TC_SK2` / `E32_MSHARED_GQA_TC_BMG32` | `9.3862` | `5.4841` | `1.7115` | `n/a` | `1.6788` / `1.6788` | `1233.0` → `1257.0` | `26.63` → `45.59` | `2092.51` → `1157.57` | `-44.68%` | faster |
| `16` | `E29_WMMA_TC_SK2` / `E32_MSHARED_GQA_TC_BMG64` | `9.4999` | `64.0643` | `0.1483` | `n/a` | `0.1316` / `0.1316` | `1348.5` → `1519.5` | `52.63` → `7.80` | `1075.01` → `8194.72` | `+662.29%` | **REGRESSION (slower than eager)** |

#### E33 full layer (`SILICON-E33-ALL-CUDA-LDG128-WMMA-INT8KV-W4A16-32K-M1-TO-M16`)

| `M` | Linear / attention kernel | Eager ms | Unified ms | Raw × | Clock-adj × (receipt) | Clock-adj × (derived sym. / cons.) | SM MHz eager → unified | 32L tok/s eager → unified | mJ/tok eager → unified | Energy Δ | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| `1` | `E28_LDG128_SIMT` / `E33_CUDA_LDG128_WMMA_INT8KV_BMG16_BS64` | `9.3364` | `1.8536` | `5.0368` | `n/a` | `4.7589` / `4.7589` | `1207.5` → `1278.0` | `3.35` → `16.86` | `15815.95` → `2866.36` | `-81.88%` | faster |
| `2` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV_BMG16_BS64` | `9.4439` | `2.2401` | `4.2159` | `n/a` | `3.9694` / `3.9694` | `1425.0` → `1513.5` | `6.62` → `27.90` | `9891.96` → `1926.77` | `-80.52%` | faster |
| `4` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV_BMG16_BS64` | `9.4886` | `2.2643` | `4.1905` | `n/a` | `3.8032` / `3.8032` | `1384.5` → `1525.5` | `13.17` → `55.20` | `4570.68` → `987.06` | `-78.40%` | faster |
| `8` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV_BMG16_BS64` | `9.5545` | `3.5148` | `2.7184` | `n/a` | `2.4338` / `2.4338` | `1372.5` → `1533.0` | `26.17` → `71.13` | `2296.64` → `720.30` | `-68.64%` | faster |
| `16` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV_BMG16_BS64` | `9.6764` | `5.7821` | `1.6735` | `n/a` | `1.5338` / `1.5338` | `1383.0` → `1509.0` | `51.67` → `86.47` | `1261.66` → `813.64` | `-35.51%` | faster |

#### E34 full layer (`SILICON-E34-CLOCK-NORMALIZED-HYBRID-DUAL-REGIME-32K-M1-TO-M16`)

| `M` | Linear / attention kernel | Eager ms | Unified ms | Raw × | Clock-adj × (receipt) | Clock-adj × (derived sym. / cons.) | SM MHz eager → unified | 32L tok/s eager → unified | mJ/tok eager → unified | Energy Δ | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| `1` | `E28_LDG128_SIMT` / `E17_SPLITK_SIMT_M1` | `9.9706` | `1.2816` | `7.7796` | `6.5682` | `6.5682` / `6.5682` | `1098.0` → `1300.5` | `3.13` → `24.38` | `19562.77` → `1927.38` | `-90.15%` | faster |
| `2` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV` | `9.9742` | `2.2615` | `4.4104` | `3.8727` | `3.8727` / `3.8727` | `1285.5` → `1464.0` | `6.27` → `27.64` | `10335.00` → `2050.01` | `-80.16%` | faster |
| `4` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV` | `10.0415` | `2.2979` | `4.3699` | `3.8303` | `3.8303` / `3.8303` | `1299.0` → `1482.0` | `12.45` → `54.40` | `5281.58` → `1060.89` | `-79.91%` | faster |
| `8` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV` | `10.1155` | `3.5664` | `2.8363` | `2.5189` | `2.5189` / `2.5189` | `1309.5` → `1474.5` | `24.71` → `70.10` | `2451.63` → `814.21` | `-66.79%` | faster |
| `16` | `E29_WMMA_TC_SK2` / `E33_CUDA_LDG128_WMMA_INT8KV` | `10.2366` | `5.8536` | `1.7488` | `1.5995` | `1.5996` / `1.5996` | `1366.5` → `1494.0` | `48.84` → `85.42` | `1334.49` → `722.50` | `-45.86%` | faster |

#### E34 attention only (FP16 SDPA vs INT8-KV kernel)

| `M` | Attention kernel | SDPA FP16 ms | INT8-KV ms | Raw × | Clock-adj × (receipt) | SM MHz SDPA → ours | Logical KV GB/s | % of measured copy BW | Verdict |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| `1` | `E17_SPLITK_SIMT_M1` | `4.4515` | `1.2413` | `3.5862` | `3.5862` | `585.0` → `585.0` | `216.25` | `89.5%` | faster |
| `2` | `E33_CUDA_LDG128_WMMA_INT8KV` | `4.1085` | `2.6379` | `1.5575` | `1.5575` | `645.0` → `645.0` | `25.44` | `10.5%` | faster |
| `4` | `E33_CUDA_LDG128_WMMA_INT8KV` | `3.5799` | `2.3124` | `1.5481` | `1.5031` | `751.5` → `774.0` | `29.02` | `12.0%` | faster |
| `8` | `E33_CUDA_LDG128_WMMA_INT8KV` | `3.2184` | `3.9780` | `0.8090` | `0.8050` | `897.0` → `901.5` | `33.74` | `14.0%` | **REGRESSION (slower than SDPA)** |
| `16` | `E33_CUDA_LDG128_WMMA_INT8KV` | `2.1600` | `4.6602` | `0.4635` | `0.4590` | `1366.5` → `1380.0` | `57.60` | `23.8%` | **REGRESSION (slower than SDPA)** |

### 4.1 Reading the full-layer tables

- **E34 (hybrid, clock-normalized).** Raw speedup falls from `7.7796×` (`M = 1`) to `1.7488×` (`M = 16`); the receipt's clock-adjusted speedup falls from **`6.5682×`** to **`1.5995×`**. Unified throughput rises `24.38 → 85.42 tok/s` (`3.50×`) across `M = 1 → 16` while the eager baseline rises `3.13 → 48.84 tok/s` (`15.60×`), because eager latency is nearly flat in `M` (`9.9706 → 10.2366 ms`) and unified latency grows `4.57×` (`1.2816 → 5.8536 ms`). The advantage therefore **shrinks with every doubling of `M`**. At `M = 16`: `85.42 tok/s`, `722.50 mJ/tok`, `-45.86%` energy.
- **E33 (all-CUDA).** Raw `5.0368×` (`M = 1`) to `1.6735×` (`M = 16`). The unified arm ran at a higher SM clock than the baseline in all five rows (`clock_conservative: false`), and E33 recorded no clock-adjusted field; the analyzer's derived values are `4.7589×` to `1.5338×`. E33 holds both cross-receipt extremes: **peak unified throughput `86.47 tok/s`** (`M = 16`) and **lowest unified energy `720.30 mJ/tok`** (`M = 8`).
- **E33 vs E34 at `M ≥ 2` is a near-replicate.** Both use `E29_WMMA_TC_SK2` linears and an `E33_CUDA_LDG128_WMMA_INT8KV*` attention label. Unified latency agrees within `1.0%–1.5%` (`2.2401 / 2.2643 / 3.5148 / 5.7821 ms` vs `2.2615 / 2.2979 / 3.5664 / 5.8536 ms`), but the eager baseline was `5.6%–5.9%` slower in E34 at lower SM clocks. E34's higher raw speedups at `M ≥ 2` are therefore **baseline drift, not an engine improvement**.
- **E33 vs E34 at `M = 1`** differ by kernel choice: E33 uses the tensor-core attention kernel (`1.8536 ms`); E34 uses `E17_SPLITK_SIMT_M1` (`1.2816 ms`, `1.45×` faster).
- **E31 and E32** are the predecessors that E33/E34 replaced. Both lose to the eager baseline at `M = 16` (§6).

### 4.2 Reading the attention-only table (E34 `attn_only_ablation`)

- The tensor-core INT8-KV attention kernel is faster than FP16 SDPA at `M = 2` and `M = 4` (`1.5575×`, `1.5031×` clock-adjusted) and **slower at `M = 8` (`0.8050×`) and `M = 16` (`0.4590×`)**.
- Its logical KV byte rate is **`25.44–57.60 GB/s`**, i.e. `10.5%–23.8%` of the `241.54 GB/s` copy bandwidth measured in Bundle 05, against `216.25 GB/s` (`89.5%`) for the `M = 1` SIMT kernel. This is the **attention ceiling** that limits the full layer at large `M`.
- **Cause: UNTESTED.** The successor experiment (E35) was designed to test two hypotheses for this ceiling — the cost of INT8→FP16 conversion (`I2F`) instructions on the tensor-core operand path, and low CTA occupancy — by replacing the conversion with a bit-exact `0x6400` magic-bias trick and doubling occupancy. **E35 was never executed and has no receipt.** No profiler, disassembly, or occupancy measurement in this bundle isolates the cause, so "I2F / occupancy ceiling" is a hypothesis label, not a finding.
- **Compare within a row, not across rows.** The ablation ran while the GPU's SM clock ramped from `585.0 MHz` (`M = 1`) to `1366.5–1380.0 MHz` (`M = 16`), a `2.3×` change. Within each row the two arms were interleaved at near-identical clocks (≤ `3.0%` apart), so each row's ratio is sound; the apparent fall in SDPA latency across rows (`4.4515 → 2.1600 ms`) is mostly the clock ramp. The same ramp inflates the rise in `eff_kv_bw_gb_s` across rows.
- The attention-only loop and the full-layer loop are separate measurements at different clocks. The `M = 16` attention time (`4.6602 ms`) and unified layer time (`5.8536 ms`) cannot be subtracted from one another; they show only that attention is the dominant cost at `M = 16`.

---

## 5. Clock-Normalization Methodology

A cloud T4 does not hold a fixed SM clock: across these receipts the per-arm average ranged from `585.0` to `1561.5 MHz` (maximum `1590 MHz`). The candidate arm ran at a higher average clock than the baseline in all ten E33 and E34 full-layer rows, which inflates its raw speedup; the receipts do not record why the clocks differ.

**Formula (as recorded by E34 and reproduced by the analyzer):**

```
clock_adj_speedup_x = raw_speedup_x × (baseline_sm_mhz / candidate_sm_mhz)
```

- **Symmetric mode** applies the ratio in both directions. It is what the E34 receipt records. When the candidate ran at a *lower* clock it *raises* the speedup.
- **Conservative mode** (`min(raw, symmetric)`) never raises a speedup. The analyzer reports both; the regression verdict uses the conservative value.
- **It is a bound, not a calibration.** The correction assumes latency scales inversely with SM clock. That holds for compute-bound code. This workload is largely memory-bound (§7), and GDDR6 bandwidth does not scale with SM clock, so the full-ratio correction **over-corrects**: the true clock-matched speedup lies between the adjusted and the raw value whenever the candidate ran faster-clocked.
- **`clock_conservative`** in the receipts marks rows where the candidate's clock was at most `5.0 MHz` above the baseline's.

**Effect on E34 (receipt fields):**

| `M` | Baseline → candidate SM MHz | Raw × | Clock-adjusted × | Change |
|---:|---|---:|---:|---:|
| `1` | `1098.0` → `1300.5` | `7.7796` | **`6.5682`** | `-15.6%` |
| `2` | `1285.5` → `1464.0` | `4.4104` | **`3.8727`** | `-12.2%` |
| `4` | `1299.0` → `1482.0` | `4.3699` | **`3.8303`** | `-12.3%` |
| `8` | `1309.5` → `1474.5` | `2.8363` | **`2.5189`** | `-11.2%` |
| `16` | `1366.5` → `1494.0` | `1.7488` | **`1.5995`** | `-8.5%` |

**Effect on E31–E33 (derived by the analyzer; not receipt fields):** see the "derived sym. / cons." column in §4. Notably, E31's `M = 4 / 8 / 16` rows ran the candidate at a *lower* clock (`clock_conservative: true`), so the symmetric formula would raise them (`0.6077× → 0.6635×` at `M = 16`). The conservative view leaves them at their raw values, and E31 `M = 16` is a regression under both.

**What clock normalization does not fix:** power and energy figures are not clock-adjusted; memory clock was not logged; and two-snapshot clock sampling per round cannot see clock changes inside a round.

---

## 6. Negative Controls & Disconfirmations

Each item states the expectation that failed and the receipt values that show it.

1. **E31 fused-epilogue engine does not stay ahead at `M = 16` — DISCONFIRMED.** Unified latency nearly doubles with each doubling of `M` (`3.8341 → 7.3231 → 15.4419 ms`, `1.91×` then `2.11×`), while eager stays between `9.21` and `9.43 ms` for `M ≥ 2`. At `M = 16` the engine is **`0.6077×`** (slower than eager), throughput *falls* from `34.14` (`M = 8`) to `32.38 tok/s`, and energy per token is **`+89.75%`** (`1082.43 → 2053.93 mJ/tok`).
2. **E32 M-shared GQA tensor-core attention does not fix `M` scaling — DISCONFIRMED at `M = 2`, `M = 4` and `M = 16`.** At `M = 16` (`BMG64` tile) the layer takes `64.0643 ms`, **`0.1483×`** of eager, `11.68×` slower than its own `M = 8`, with **`+662.29%`** energy (`7.80 tok/s`). At `M = 2` it is `1.74×` slower than E31 (`4.0319` vs `2.3179 ms`) and its throughput (`15.50 tok/s`) is below its own `M = 1` (`23.43 tok/s`). At `M = 4` it is `7.5%` slower than E31. It beats E31 only at `M = 8` (`5.4841` vs `7.3231 ms`) and at `M = 1`, where it uses a different attention kernel.
3. **The INT8-KV tensor-core attention kernel is not faster than FP16 SDPA at large `M` — DISCONFIRMED.** E34 attention-only: `0.8050×` at `M = 8`, `0.4590×` at `M = 16` (clock-adjusted; raw `0.8090×`, `0.4635×`). The full layer's remaining `1.60×` at `M = 16` therefore does not come from attention. By elimination it comes from the W4A16 linear stack and fused epilogue; that attribution was **not separately ablated** in these receipts.
4. **Raw speedups are not clock-neutral — CONFIRMED CONFOUND.** `8.5%–15.6%` of every E34 raw speedup disappears under clock adjustment (§5). The `7.78×` raw figure at `M = 1` should not be quoted without the `6.57×` adjusted figure.
5. **The eager baseline is not stable across receipts — CONFIRMED CONFOUND.** The identical eager `M = 1` workload measured `9.3364`, `9.9706`, `10.3850` and `11.2568 ms` in the four receipts (`20.6%` spread), at eager SM clocks of `1207.5`, `1098.0`, `1084.5` and `927.0 MHz`. Raw `M = 1` speedups across receipts (`6.29×`, `7.79×`, `5.04×`, `7.78×`) are not comparable; the clock-adjusted values are `5.81×` (E31, derived), `6.95×` (E32, derived), `4.76×` (E33, derived) and `6.57×` (E34, receipt).
6. **Board-energy figures are not tight — CONFIRMED LIMITATION.** E33 and E34 measured the same `M = 16` engine `1.2%` apart in latency (`5.7821` vs `5.8536 ms`) but `12.6%` apart in energy (`813.64` vs `722.50 mJ/tok`), because average board power differed (`70.36 W` vs `61.71 W`). Energy values rest on ten instantaneous power samples per arm and carry at least that much run-to-run uncertainty. E33's `70.36 W` reading is at the T4's `70 W` board limit.
7. **The engine is far from the hardware bound at large `M` — CONFIRMED HEADROOM.** Under the roofline model in §7 the E34 unified layer reaches `58.4%` of the bandwidth bound at `M = 1` but only `12.8%` at `M = 16`.

Statistical limits common to all rows: one GPU, one cloud session, `5` timing rounds per arm, medians without confidence intervals, no repeated sessions. Where two receipts measured the same configuration (E33 and E34 at `M ≥ 2`), unified latency reproduced within `1.5%`.

---

## 7. Dual-Regime Roofline (ANALYTICAL MODEL — Not a Measurement)

`sm75_32k_roofline.py` computes a lower bound on single-layer latency:

```
bound_ms = max(streamed_bytes / memory_bandwidth, flops / peak_arithmetic_throughput)
```

**Inputs (from the receipts' `model_config`):**

| Quantity | Unified engine (W4A16 + INT8 KV) | Ideal FP16 engine |
|---|---:|---:|
| Linear weights (`218,103,808` parameters) | `112.460 MB` (4-bit packed + one FP16 scale per `128` inputs per row) | `436.208 MB` |
| KV cache (`8` heads × `32768` × `128`, K and V) | `68.157 MB` (INT8 + one FP16 scale per head per token) | `134.218 MB` |
| **Bytes streamed once per layer pass** | **`180.617 MB`** | **`570.425 MB`** |
| FLOPs per draft token (linears + `QK^T` + `PV`) | `0.9731 GFLOP` | `0.9731 GFLOP` |

**Hardware ceilings (measured on the same GPU model in Bundle 05):** copy bandwidth `241.54 GB/s`; FP16 tensor-core GEMM `36.839 TFLOPS` peak, `23.898 TFLOPS` sustained at `4096³`; FP32 GEMM `6.275 TFLOPS` peak. Vendor GDDR6 specification `320 GB/s`.

**The two regimes** mirror the receipts' dispatch rule: `M = 1` is evaluated against the non-tensor-core (SIMT) arithmetic ceiling, `M ≥ 2` against the tensor-core ceiling.

#### Roofline model (analytical lower bound, not a measurement)

| `M` | Regime | Streamed MB (unified / eager) | GFLOP | Memory bound ms (measured BW / spec BW) | Compute bound ms | Binding | Bound ms | Bound 32L tok/s | Eager FP16 bound ms |
|---:|---|---|---:|---|---:|---|---:|---:|---:|
| `1` | `simt` | `180.617` / `570.425` | `0.9731` | `0.7478` / `0.5644` | `0.1551` | memory | `0.7478` | `41.79` | `2.3616` |
| `2` | `tensor_core` | `180.617` / `570.425` | `1.9462` | `0.7478` / `0.5644` | `0.0528` | memory | `0.7478` | `83.58` | `2.3616` |
| `4` | `tensor_core` | `180.617` / `570.425` | `3.8923` | `0.7478` / `0.5644` | `0.1057` | memory | `0.7478` | `167.16` | `2.3616` |
| `8` | `tensor_core` | `180.617` / `570.425` | `7.7846` | `0.7478` / `0.5644` | `0.2113` | memory | `0.7478` | `334.33` | `2.3616` |
| `16` | `tensor_core` | `180.617` / `570.425` | `15.5693` | `0.7478` / `0.5644` | `0.4226` | memory | `0.7478` | `668.65` | `2.3616` |

**What the model says:**

- Every measured point (`M ≤ 16`) is **memory-bound**: the bound is flat at `0.7478 ms` (`0.5644 ms` against the `320 GB/s` specification) because all `M` tokens can share one pass over the weights and KV cache.
- Crossover to compute-bound: `M ≈ 4.82` on the SIMT ceiling, `M ≈ 28.31` on the tensor-core peak, `M ≈ 18.36` on the sustained tensor-core figure. A SIMT kernel stops being bandwidth-limited before `M = 5`, which is consistent with the receipts switching to tensor cores at `M ≥ 2`.
- **Measured E34 unified layer vs the bound:** `58.4% / 33.1% / 32.5% / 21.0% / 12.8%` at `M = 1 / 2 / 4 / 8 / 16` (against the specification bound: `44.0% / 25.0% / 24.6% / 15.8% / 9.6%`). The measured eager baseline sits at `21.0%–25.6%` of the ideal FP16 bound in all `20` rows.
- The `3.16×` reduction in streamed bytes (`570.425 → 180.617 MB`) is the model's ceiling on a pure bandwidth-driven speedup between two ideal engines. E34's measured `M = 1` speedup exceeds that only because the eager baseline is itself at about a quarter of its own bound.

**Model assumptions and limits:**

- It is a lower bound for an idealized single pass, not a prediction. It ignores activations, softmax, SwiGLU, FWHT, residual adds, kernel-launch overhead and Split-K reductions.
- The `241.54 GB/s` figure counts read plus write bytes of a copy and is a practical reference, not a hard limit: a read-only fused kernel in Bundle 06 reached `257.76 GB/s`. The `320 GB/s` column is the strict bound.
- The SIMT ceiling uses the measured **FP32** GEMM peak as a proxy for non-tensor-core FP16 arithmetic. That proxy is an assumption.
- The "ideal FP16 engine" reads the 8-head KV cache once. The benchmarked eager baseline instead expands KV to `32` heads (§3.2), so it streams more than the model's `570.425 MB`.
- The ceilings come from Bundle 05's session, not from the E31–E34 session, and assume the maximum SM clock; the receipts' clocks were lower.

---

## 8. Offline Verification Commands

Run from the repository root (standard library only; no GPU, no network):

```bash
# 1. Checksums of every file in the repository
sha256sum -c SHA256SUMS.txt

# 2. Re-derive every receipt field, list regressions, print the roofline model
python3 src/silicon_research/sm75_32k_roofline.py --format markdown
python3 src/silicon_research/sm75_32k_roofline.py --format json

# 3. Full test suite, with and without assertions stripped from non-test code
PYTHONDONTWRITEBYTECODE=1 pytest -q
python3 -O -m pytest -q
```

The analyzer exits `0` when every recorded field re-derives, `1` if any field disagrees with its re-derivation, and `2` if a receipt is missing, malformed, or fails its embedded digest.

Manifest-only check, run from inside `07_colab_t4_all_cuda_32k_dual_regime/`:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib

expected_receipts = {
    "receipt_colab_t4_e31_32k_fused_epilogue_pareto.json",
    "receipt_colab_t4_e32_mshared_gqa_32k_pareto.json",
    "receipt_colab_t4_e33_all_cuda_wmma_int8kv_32k.json",
    "receipt_colab_t4_e34_clock_normalized_hybrid_32k.json",
}

m = json.loads(pathlib.Path("BUNDLE_MANIFEST.json").read_text())
raw_receipts = m.get("raw_receipts")
if not isinstance(raw_receipts, list):
    raise SystemExit("manifest raw_receipts must be a list")
filenames = []
for rec in raw_receipts:
    if not isinstance(rec, dict) or not isinstance(rec.get("filename"), str):
        raise SystemExit("invalid raw_receipts entry")
    name = rec["filename"]
    if rec.get("bundled_path") != f"receipts/{name}":
        raise SystemExit(
            f"unexpected bundled_path for {name}: {rec.get('bundled_path')!r}"
        )
    filenames.append(name)
if len(filenames) != len(set(filenames)):
    raise SystemExit(f"duplicate receipt entries in manifest: {sorted(filenames)}")
if len(filenames) != len(expected_receipts) or set(filenames) != expected_receipts:
    missing = sorted(expected_receipts - set(filenames))
    extra = sorted(set(filenames) - expected_receipts)
    raise SystemExit(f"receipt inventory mismatch: missing={missing} extra={extra}")
for rec in raw_receipts:
    raw = pathlib.Path(rec["bundled_path"]).read_bytes()
    if len(raw) != rec["bytes"]:
        raise SystemExit(f"size mismatch: {rec['filename']}")
    if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
        raise SystemExit(f"sha256 mismatch: {rec['filename']}")
    data = json.loads(raw)
    claimed = data.pop("receipt_sha256")
    canon = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    actual = hashlib.sha256(canon).hexdigest()
    if not (claimed == actual == rec["embedded_receipt_sha256"]):
        raise SystemExit(f"embedded receipt_sha256 mismatch: {rec['filename']}")
a = m["companion_analyzer"]
raw = (pathlib.Path("..") / a["repo_relative_path"]).read_bytes()
if len(raw) != a["bytes"] or hashlib.sha256(raw).hexdigest() != a["sha256"]:
    raise SystemExit(f"analyzer mismatch: {a['repo_relative_path']}")
print("OK: Bundle 07 (4/4 receipts + 4/4 self-digests + analyzer) verified.")
EOF
```
