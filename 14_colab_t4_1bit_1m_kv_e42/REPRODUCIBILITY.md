# Bundle 14 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) SILICON E42 Physical Live 1,048,576-Token (`1M`) 32-Layer Llama-3-8B GQA Cache & Hybrid Cold-1-Bit Unbiased-IP Calibration

- **Evidence class:** `MEASURED_CLOUD_HARDWARE` (self-verifying SHA-256 JSON receipt + verbatim CUDA/PyTorch benchmark harness + pure-stdlib zero-assert validator)
- **Headline status:** `status: OK` (`fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false` during offline validation)
- **Measured timestamp (UTC):** `2026-12-25T20:57:03Z` (`total_wall_s: 251.33`)
- **Experimental scope:** Three live Tesla T4 (`sm_75`) pillars executed in one process:
  - **Pillar A:** Simultaneous physical GPU allocation and live 32-layer synthetic-residency decode of all 32 Llama-3-8B GQA layers × `1,048,576` tokens (`1M`) packed 1-bit `K1V1` + `4,096` FP16 hot window + 32L W4-g128 linear/RMSNorm weights + W4-g128 `embed_tokens`/`lm_head`, exact Layer-0 1M FP32 checksums, `M ∈ {1, 4, 8, 16}` 32L decode timing, and resident 32L W4-g128 GEMV (`M = 1`).
  - **Pillar B1:** 20-seed isotropic and heavy-tail `10×` cross-tier calibration proofs (including `SignFWHT128` rotation ablation) + live 1M CUDA cross-tier needle proof (`1,044,480` cold + `4,096` hot, depth `524,288`, `16` trials).
  - **Pillar B2:** Real pretrained `Qwen/Qwen2.5-1.5B-Instruct` hybrid cold-1-bit + hot-FP16 validation on WikiText-2 PPL (`8` windows = `2,040` shifted causal predictions) and 4,096-token Cold-Tier Passkey NIAH (`20` trials) with zero-cold negative controls.
  - **Pillar C:** `20/20` zero-spill `sm_75` PTXAS telemetry, bit-exact pack/unpack and `M ∈ {1, 4, 8, 16}` numerical error bounds (`n_cold = 4,096`, `n_hot = 512`), and single-layer `M = 1` roofline sweep across `N ∈ {4096, 32768, 131072, 1048576}`.

> **Scope note:** No production deployment approval and **0.0 W** fleet watt credit are claimed. Offline validation verifies internal canonical receipt consistency (`receipt_sha256`), AST-extracted `CUDA_KERNEL_SRC` pinning, `20/20` zero-spill PTXAS facts, VRAM accounting, and bottom-up arithmetic consistency — not cryptographic GPU hardware execution attestation.

---

## 1. Bundled Hardware Receipt, Benchmark Script & Validator

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| [`e42_1bit_unbiased_1m_t4_receipt.json`](./e42_1bit_unbiased_1m_t4_receipt.json) | `108,337` | `20ccfb623cb3db46a886aa067ce461e3e7bf266696967d1ec4be62286ae7d328` | Verbatim live Tesla T4 receipt (`receipt_sha256`: `1a14b3ad7ed6e2a469b0ebf59c30475c8ee0ec33cf33d8d62fd2b738cb32e79b`) |
| [`e42_1bit_unbiased_1m_t4.py`](./e42_1bit_unbiased_1m_t4.py) | `159,686` | `972424b02447bfa60166d41395769eb0db4806caece62c3aba882fde3b273692` | Verbatim CUDA/PyTorch benchmark harness (`CUDA_KERNEL_SRC` SHA-256: `a16b53f3ee5d68d8d189f1b96e3be2e954e20484c3ce8af0ac19d0a029dfcfa6`) + CPU PyTorch `--self-test` |
| [`../src/silicon_research/e42_1bit_1m_t4_validator.py`](../src/silicon_research/e42_1bit_1m_t4_validator.py) | `135,902` | `dffab1fe9224b7acdc9b2551a5c687a03940d0c9e51c2379095ce08c015f26d6` | Pure-stdlib, `mypy --strict`, zero-`assert` offline validator with dynamic telemetry caveats & locked `--archived`/`--pinned` CLI |

Both the receipt and benchmark script are preserved **byte-for-byte** (not reformatted post-capture) so `script_sha256`, `CUDA_KERNEL_SRC` SHA-256, and `receipt_sha256` match cleanly.

---

## 2. Hardware, Software, VRAM Reconciliation & Prior-Art Context

### 2.1 Recorded Hardware, Software & Telemetry Snapshots

- **GPU & Power Cap:** NVIDIA Tesla T4 (Turing `sm_75`, `compute_capability: [7, 5]`, driver `580.82.07`, enforced and management power cap `70.0 W`, `power_cap_70w_ok: true` across all 6 snapshots).
- **Software & CUDA Build:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, `nvcc Build cuda_13.0.r13.0/compiler.36424714_0` (`-O3 -arch=sm_75 --shared -Xcompiler -fPIC -Xptxas=-v`, compile wall `11.71 s`).
- **PTXAS (`20/20` zero-spill):** `k_fused_popc_q1_k1v1<1,4,8,16>` (`64–85` regs, `31,040–39,680 B` smem), `k_fused_wmma_qfp16_k1v1<1,4,8,16>` (`64–85` regs, `30,976–38,656 B` smem), `k_fused_lut_qfp16_k1v1<1,4,8,16>` (`46–139` regs, `17,968–18,448 B` smem), `k_w4_g128_gemv` (`63` regs), `k_splitk_reduce` (`42` regs), `k_hot_fp16_splitk` (`49` regs, `64 B` smem), `k_naive_unpack_qfp16_k1v1` (`154` regs, `8,752 B` smem), plus 4 GPU in-place fill kernels (`14–22` regs) — all `spill_stores_b = 0` and `spill_loads_b = 0`.
- **Telemetry Snapshots (all `70.0 W` cap, `15,360.0 MiB` total / `14,912.7 MiB` `cudaMemGetInfo` usable / `447.3 MiB` driver/ECC reserve):**

| Snapshot | `nvidia-smi` Used / Free (MiB) | `pynvml` Used / Free (MiB) | `cudaMemGetInfo` Free / Total (MiB) | PyTorch Alloc / Res / Max (MiB) | Power (W) / Temp (°C) | SM / Mem Clk (MHz) |
|---|---:|---:|---:|---:|---:|---:|
| `hardware_start` | `105.0 / 14,808.0` | `450.2 / 14,909.8` | `14,807.8 / 14,912.7` | `0.0 / 0.0 / 0.0` | `14.30` / `35` | `300 / 405` |
| `pre_alloc` | `153.0 / 14,760.0` | `600.2 / 14,759.8` | `14,759.8 / 14,912.7` | `8.2 / 22.0 / 8.2` | `34.65` / `42` | `1590 / 5000` |
| **`post_alloc`** | **`13,973.0 / 940.0`** | **`14,420.2 / 939.8`** | **`939.8 / 14,912.7`** | **`13,820.6 / 13,842.0 / 13,820.6`** | `45.85` / `43` | `1305 / 5000` |
| `mid_1m_decode` | — | `14,650.2 / 709.8` | `709.8 / 14,912.7` | `13,821.0 / 14,072.0 / 14,019.5` | `68.85` / `48` | `1470 / 5000` |
| **`peak_end`** | **`14,203.0 / 710.0`** | **`14,650.2 / 709.8`** | **`709.8 / 14,912.7`** | **`13,821.0 / 14,072.0 / 14,019.5`** | `67.97` / `71` | `1410 / 5000` |
| `hardware_end` | `1,003.0 / 13,910.0` | `1,450.2 / 13,909.8` | `13,909.8 / 14,912.7` | `8.2 / 866.0 / 14,019.5` | `45.53` / `68` | `1590 / 5000` |

**Exact VRAM reconciliation:** `nvml_vram_total_mib = 15,360.0 MiB` minus `cuda_mem_get_info_total_mib = 14,912.7 MiB` equals a **`447.3 MiB` driver/ECC reserve**. `pynvml` (`14,420.2 MiB` post-alloc) counts that `447.3 MiB` reserve inside `used`, whereas `nvidia-smi` (`13,973.0 MiB` post-alloc) reports allocatable VRAM used (`13,973 + 940 = 14,913 MiB ≈ 14,912.7 MiB`). Both `pynvml` and `cudaMemGetInfo` report the identical **`939.8 MiB` free** post-allocation (`940.0 MiB` integer-rounded in `nvidia-smi`) and **`709.8 MiB` free** at peak decode (`710.0 MiB` in `nvidia-smi`). Resident tensors total `14,483,384,320 B` (`13,812.43 MiB`; receipt rounds to `13812.4` at 6 sig figs); adding the `8.19 MiB` pre-alloc PyTorch baseline yields **`13,820.6 MiB`** `torch.cuda.memory_allocated()`.

### 2.2 Explicit FP16 Untied `embed_tokens` + `lm_head` Disclosure

Keeping both untied Llama-3-8B `embed_tokens` (`128,256 × 4,096 × 2 B = 1,002.0 MiB`) and `lm_head` (`1,002.0 MiB`) in FP16 (`2,004.0 MiB` total) adds **`+1,471.69 MiB`** over W4-g128 (`532.31 MiB`), pushing projected footprint to **`15,292.3 MiB`** (`+ ~300 MiB` CUDA context) **`>` `14,912.7 MiB`** usable VRAM (`would_exceed_t4_usable_vram: true`). Physical 1M-token 32-layer residency on one 16 GB Tesla T4 therefore requires W4-quantized `embed_tokens`/`lm_head` (demonstrated live here) or CPU-resident `embed_tokens` lookup (`8 KB/step`).

### 2.3 Prior-Art Context

E42 builds directly on randomized orthogonal/Hadamard rotation and unbiased inner-product calibration prior art:
- **EDEN:** Vargaftik et al., *"EDEN: Communication-Efficient and Robust Distributed Mean Estimation for Federated Learning"*, ICML 2022 — randomized Hadamard transform and unbiased scale calibration for compressed inner products.
- **RaBitQ:** Gao & Long, *"RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search"*, SIGMOD 2024 — random orthogonal rotation paired with the unbiased inner-product estimator `||k||^2 / <k, u>`.
- **RaBitQCache:** Li et al., *"RaBitQCache"* (ICML 2026) — KV-cache adaptation extending RaBitQ-style unbiased inner-product key quantization to LLM attention caches.
- **TurboQuant:** Zandieh et al., *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"* (2025) — online random orthogonal rotation paired with scalar Lloyd-Max MSE quantization and unbiased inner-product correction.

---

## 3. Complete Measured Results (Validator-Generated Tables & Hand-Authored Receipt Commentary)

> **Attribution note:** The six Markdown tables below (together with the combined W4 GEMV and projected `1-layer × 32` summary lines) match `e42_1bit_1m_t4_validator.py --archived --format markdown`. Supplemental prose paragraphs (Pillar C worst-case numerical errors, `SignFWHT128` rotation ablation, live 1M needle 95% CIs, Pillar B2 model/dataset/mean-centering setup, and `uip_minus_l2_delta_nll` commentary) are hand-authored summaries drawn directly from `e42_1bit_unbiased_1m_t4_receipt.json` and `e42_1bit_unbiased_1m_t4.py`.

#### Pillar A — Physical 1,048,576-Token 32-Layer Llama-3-8B VRAM Accounting

| Component | Exact Bytes | MiB | GiB | Notes |
|---|---:|---:|---:|---|
| Cold 1M 32L 1-bit `K1V1` (`36 B/kv` SoA) | `9,663,676,416` | `9,216.00` | `9.0000` | Packed bits + FP16 scales, zero padding |
| Hot 4K 32L FP16 (`512 B/kv`) | `536,870,912` | `512.00` | `0.5000` | Exact FP16 recent/sink tier |
| W4-g128 32L linear + RMSNorm | `3,708,297,216` | `3,536.51` | `3.4536` | All 32 layers resident simultaneously |
| W4-g128 `embed_tokens` + `lm_head` | `558,170,112` | `532.31` | `0.5198` | Untied FP16 (`2,004.0 MiB`) adds `+1471.69 MiB` |
| Split-K & GEMV scratch buffers | `16,369,664` | `15.61` | `0.0152` | `M_max = 16`, `S_cold = 40`, `S_hot = 20` |
| **Total resident tensors** | **`14,483,384,320`** | **`13,812.43`** | **`13.4887`** | `torch_alloc=13,820.6 MiB`, `nvidia-smi=13,973.0 / 15,360.0 MiB`, `free=939.8 MiB` vs `cudaMemGetInfo` `14,912.7 MiB` (`447.3 MiB` reserve) |

#### Pillar A — Live 1M Layer-0 Checksums (`N = 1,048,576`, vs Chunked FP32 PyTorch)

| Kernel | `max_abs_err` | Extra Metric | `output_l2_norm` | `cuda_output_sha256` (prefix) |
|---|---:|---|---:|---|
| `pure_1m_fused_wmma` | `7.27145e-08` | `rel_l2_err = 4.26386e-05` | `0.0293014` | `fbd065a395a70570` |
| `pure_1m_fused_popc_wmma` | `7.2534e-08` | — | `0.0292951` | `7ca30d332f2f3fbf` |
| `hybrid_1m_cold1bit_hot4kfp16` | `7.57791e-08` | `cold_mass_max_abs_err = 2.38419e-07` | `0.0404875` | `122cc0b652a941d1` |

#### Pillar A — Live 32-Layer Synthetic-Residency 1M Decode (`M=1` Single-Stream; `M=4,8,16` Shared-Prefix)

| Path (`bytes_read_32l_gb`) | `M=1` ms (tok/s, GB/s) | `M=4` ms (tok/s, GB/s) | `M=8` ms (tok/s, GB/s) | `M=16` ms (tok/s, GB/s) |
|---|---|---|---|---|
| `pure_1m_fused_wmma_qfp16` (`9.6637 GB`) | `355.149` (`2.82`, `27.21`) | `440.728` (`9.08`, `21.93`) | `884.778` (`9.04`, `10.92`) | `1662.56` (`9.62`, `5.81`) |
| `pure_1m_fused_popc_wmma_q1` (`9.6637 GB`) | `247.638` (`4.04`, `39.02`) | `301.873` (`13.25`, `32.01`) | `654.752` (`12.22`, `14.76`) | `1196.97` (`13.37`, `8.07`) |
| `hybrid_1m_cold1bit_hot4kfp16` (`10.1628 GB`) | `384.114` (`2.60`, `26.46`) | `500.34` (`7.99`, `20.31`) | `1006.27` (`7.95`, `10.10`) | `1910.13` (`8.38`, `5.32`) |

Resident 32L W4-g128 GEMV (`M=1`, `3.7078 GB`): **`65.634 ms`** (`56.49 GB/s`). Measured 32L attention + W4 GEMV combined totals (excluding `~1-2 ms` RMSNorm/RoPE/SwiGLU/`lm_head` and KV append): `pure_1m_popc + W4 = 313.272 ms` (`3.19 tok/s`), `pure_1m_wmma + W4 = 420.783 ms` (`2.38 tok/s`), `hybrid_1m_wmma + W4 = 449.748 ms` (`2.22 tok/s`).

#### Pillar C — Single-Layer `M=1` Roofline (Projected `1-layer x 32` Attention-Only Rates Shown Explicitly)

| `N` (`split_k`, bytes) | `naive_unpack` ms (GB/s) | `fused_lut_simt` ms (GB/s, x naive) | `fused_wmma` ms (GB/s, x naive) | `fused_popc_wmma` ms (GB/s, x naive) |
|---|---:|---:|---:|---:|
| `4,096` (`8`, `1.18 MB`) | `0.106` (`11.13`) | `0.0895` (`13.18`, `1.184x`) | `0.1577` (`7.48`, `0.672x`) | `0.113` (`10.44`, `0.938x`) |
| `32,768` (`20`, `9.44 MB`) | `0.5716` (`16.51`) | `0.5184` (`18.21`, `1.103x`) | `0.913` (`10.34`, `0.626x`) | `0.625` (`15.10`, `0.915x`) |
| `131,072` (`40`, `37.75 MB`) | `2.1281` (`17.74`) | `1.0517` (`35.89`, `2.023x`) | `2.0919` (`18.04`, `1.017x`) | `1.4235` (`26.52`, `1.495x`) |
| `1,048,576` (`40`, `301.99 MB`) | `9.6337` (`31.35`) | `6.5882` (`45.84`, `1.462x`) | `11.038` (`27.36`, `0.873x`) | `7.3564` (`41.05`, `1.31x`) |

Projected `1-layer x 32` attention-only `M=1` rates at `N=1,048,576` (extrapolated from single-layer roofline, without W4 GEMV/RoPE/KV append): `fused_lut_simt = 210.82 ms` (`4.74 tok/s`), `fused_popc_wmma = 235.40 ms` (`4.25 tok/s`), `fused_wmma = 353.22 ms` (`2.83 tok/s`) — compare against live 32-layer synthetic-residency `M=1` above (`popc = 247.638 ms`, `wmma = 355.149 ms`, `hybrid = 384.114 ms`).

Worst-case Pillar C numerical errors across `M ∈ {1, 4, 8, 16}` at `n_cold = 4,096`, `n_hot = 512` (where naive, LUT-SIMT — which produces the headline projected `4.74 tok/s` — and `u32_pack_unpack_bit_errors = 0` are verified; `4/4` `pass: true`; live `1,048,576`-token Layer-0 checksums above cover fused WMMA, fused POPC-WMMA, and hybrid, while `w4_g128_gemv_max_abs_err = 2.86102e-06` is verified on a separate `512×4096` random matrix): `naive_max_abs_err <= 3.57628e-07`, `fused_lut_simt_max_abs_err <= 4.54485e-07`, `fused_wmma_max_abs_err <= 5.10626e-05` (`rel_l2 <= 0.000291743`), `fused_popc_wmma_max_abs_err <= 1.63037e-05`, `hybrid_cold1bit_hotfp16_max_abs_err <= 4.78113e-05`, `hybrid_cold_mass_max_abs_err <= 1.4782e-05`.

#### Pillar B1 — 20-Seed Cross-Tier Calibration (`cos = 1.00`) & Live 1M CUDA Needle

| Regime | Method | `needle_logit_bias` | `cold_mass_ratio` | `needle_mass` | `top1_acc` | `attn_cos` |
|---|---|---:|---:|---:|---:|---:|
| `isotropic_gaussian` | `fp16_exact` | `0` | `1` | `0.985588` | `1` | `1` |
| `isotropic_gaussian` | `hybrid_cold_k1_l2__hot_fp16` | `-6.37614` | `0.139265` | `0.114335` | `0.0625` | `0.168172` |
| `isotropic_gaussian` | `hybrid_cold_k1_const_pi2__hot_fp16` | `0.0749343` | `0.996507` | `0.981296` | `1` | `0.798351` |
| `isotropic_gaussian` | `hybrid_cold_k1_uip__hot_fp16` | `-2.02656e-05` | `1.00001` | `0.985038` | `1` | `0.798359` |
| `heavy_tail_outliers_10x` | `fp16_exact` | `0` | `1` | `0.437407` | `1` | `1` |
| `heavy_tail_outliers_10x` | `hybrid_cold_k1_l2__hot_fp16` | `-5.69993` | `0.337912` | `0.0233155` | `0.08125` | `0.153673` |
| `heavy_tail_outliers_10x` | `hybrid_cold_k1_const_pi2__hot_fp16` | `1.13649` | `1.05812` | `0.260124` | `0.76875` | `0.620512` |
| `heavy_tail_outliers_10x` | `hybrid_cold_k1_uip__hot_fp16` | `-0.000117147` | `1.02886` | `0.322728` | `0.98125` | `0.750292` |

Under `heavy_tail_outliers_10x` at `cos = 0.90`, `SignFWHT128` rotation is essential: unrotated `hybrid_cold_k1_unrot_uip__hot_fp16` drops to `cold_mass_ratio = 0.225389`, `top1_acc = 0.28125`, `attn_cos = 0.385583`, whereas rotated `hybrid_cold_k1_uip__hot_fp16` holds `cold_mass_ratio = 1.05684`, `top1_acc = 0.85`, `attn_cos = 0.699021`.

Live 1M CUDA hybrid needle (`1,044,480` cold + `4,096` hot, depth `524,288`, `16` trials): `cold_k1_uip__hot_fp16` achieves **`cold_mass = 0.994091`** (95% CI `[0.993217, 0.994914]`), `needle_v_cos = 0.801802`, `hot_distractor_v_cos = 0.00235474` vs `cold_k1_l2__hot_fp16` **`cold_mass = 0.0168762`** (95% CI `[0.0138698, 0.0203162]`), `needle_v_cos = 0.0109848`, `hot_distractor_v_cos = 0.999784`.

#### Pillar B2 — Honest Real `Qwen/Qwen2.5-1.5B-Instruct` Hybrid Validation

Model `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), dataset `Salesforce/wikitext` (`b08601e04326c79dfdd32d625aee71d232d685c3`, `1,288,512` chars), `elapsed_s: 101.56`. WikiText-2 uses `8` windows (`prefill_len = 1,792`, `255` shifted causal predictions/window = `2,040` total, `s4+r256` FP16 hot, `cold_fraction = 0.8549`); 4K Cold Passkey NIAH uses `20` trials (`s4+r512` FP16 hot, `cold_fraction = 0.874`, needle strictly inside cold tier). In both real-LLM tasks, the quantized L2, const, and UIP arms subtract a per-head key mean (`use_mc=True`) across both cold and hot keys (`fp16_ref` and `neg_ctrl_zero_cold` use `use_mc=False`).

| Method | WikiText-2 PPL (`mean_nll`, `delta_nll` [95% CI]) | 4K Cold Passkey NIAH (Wilson 95% CI) |
|---|---|---|
| `fp16_ref` | `8.3287` (`2.1197`, `+0` `[0, 0]`) | `20/20` (`1`, `[0.8389, 1]`) |
| `hybrid_cold_k1v1_l2__hot_fp16` | `10.3296` (`2.33502`, `+0.215316` `[0.110912, 0.33122]`) | `0/20` (`0`, `[0, 0.1611]`) |
| `hybrid_cold_k1v1_const__hot_fp16` | `12.3207` (`2.51128`, `+0.391578` `[0.33187, 0.453435]`) | `7/20` (`0.35`, `[0.1812, 0.5671]`) |
| `hybrid_cold_k1v1_uip__hot_fp16` | `12.071` (`2.49081`, `+0.371105` `[0.306887, 0.437914]`) | `6/20` (`0.3`, `[0.1455, 0.519]`) |
| `neg_ctrl_zero_cold__hot_fp16` | `868.981` (`6.76732`, `+4.64762` `[4.35659, 4.96813]`) | `0/20` (`0`, `[0, 0.1611]`) |

`uip_minus_l2_delta_nll`: mean **`+0.155789`**, std `0.0962838`, 95% CI `[0.0938289, 0.216675]`. These results honestly demonstrate both effects: (1) L2 `2/π` cold-tier shrinkage collapses cold Passkey retrieval to `0/20` (`neg_ctrl_zero_cold` parity), which UIP/const rescues to `6/20–7/20`; and (2) pure 1-bit `K1V1` remains bounded by the 1-bit quantization noise floor and `(π/2)^2 ≈ 2.467×` orthogonal logit variance inflation relative to L2 (`π/2` relative to FP16 with FP16 queries; `12.071` vs L2 `10.3296` PPL, and `6/20` vs FP16 `20/20`), so 1-bit cold tiers are **not** a lossless replacement for 2–4 bit KV caches on quality-sensitive workloads.

---

## 4. Scientific Qualifications & Scope Disclosures

1. **Zero Watt Credit & Synthetic Pillar A Residency Scope:** `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`. Pillar A physically allocates and decodes real non-zero GPU buffers across all 32 Llama-3-8B layers × `1,048,576` tokens (`in_place_gpu_fill_ms: 67.25`, `zero_host_swap_verified: true`) to prove physical VRAM residency, exact Layer-0 FP32 checksums, and kernel latency — it is not a 1M-token Llama-3-8B perplexity evaluation (real-LLM quality is measured directly on `Qwen/Qwen2.5-1.5B-Instruct` in Pillar B2).
2. **Projected `1-layer × 32` vs Live 32-Layer Synthetic-Residency, Non-DRAM-Bound Roofline & Shared-Prefix `M`:** Single-layer `M = 1` roofline latencies (`6.5882 ms/L` LUT-SIMT, `7.3564 ms/L` POPC-WMMA, `11.038 ms/L` WMMA) extrapolate to `210.82 / 235.40 / 353.22 ms` projected `1-layer × 32` attention-only (`4.74 / 4.25 / 2.83 tok/s`), distinct from live 32-layer synthetic-residency measurements (`247.638 / 355.149 / 384.114 ms` attention-only; `313.272 / 420.783 / 449.748 ms` including 32L W4-g128 GEMV). Measured effective DRAM bandwidth (`12.19%–14.32%` of T4 `320 GB/s` peak) indicates non-DRAM-bandwidth-bound execution (no hardware profiler counters were collected). Live 32L `M = 4, 8, 16` rates measure `M` shared-prefix / speculative-verification queries reading one shared 1M KV cache.
3. **Frozen Script Header Docstring vs Measured Receipt Values:** The frozen script header docstring cited pre-run estimates (`15,095.1 MiB` usable VRAM, `13,796.8 MiB` resident excluding scratch, `2,048` eval tokens). Measured receipt values are **`14,912.7 MiB`** `cudaMemGetInfo` usable VRAM, **`13,812.43 MiB`** resident tensors (`14,483,384,320 B / 2^20`; receipt rounds to `13812.4` at 6 sig figs; `13,820.6 MiB` `torch_alloc`), and **`2,040`** shifted causal predictions (`8 × 255`).
4. **Offline Validation & Dynamic Telemetry Caveats:** `receipt_sha256` proves canonical internal consistency, not cryptographic GPU hardware attestation. The validator enforces dynamic telemetry caveats on non-70 W HOLD receipts (tested on resealed `65 W`, `60 W`, `55 W`, and `250 W` receipts).

---

## 5. Offline Verification Commands

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Independently validate the bundled E42 receipt, script, AST CUDA_KERNEL_SRC, and all 4 pillars (with -O)
PYTHONPATH=src python3 -B -O -m silicon_research.e42_1bit_1m_t4_validator --archived --format summary

# 3. Render validator-generated Markdown tables
PYTHONPATH=src python3 -B -O -m silicon_research.e42_1bit_1m_t4_validator --archived --format markdown

# 4. Run Bundle 14 + OPSEC/integrity tests with and without assertions stripped
TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider --capture=sys -q tests/test_bundle14_e42_validator.py tests/test_opsec_and_integrity.py
TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 python3 -B -O -m pytest -p no:cacheprovider --capture=sys -q tests/test_bundle14_e42_validator.py tests/test_opsec_and_integrity.py

# 5. Optional: run the frozen script's CPU-only PyTorch self-test (requires CPU torch; no GPU required)
python3 -B 14_colab_t4_1bit_1m_kv_e42/e42_1bit_unbiased_1m_t4.py --self-test
```
