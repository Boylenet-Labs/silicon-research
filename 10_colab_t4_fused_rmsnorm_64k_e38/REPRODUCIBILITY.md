# Bundle 10 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) SILICON E38 Zero-Spill Fused RMSNorm + W4A16 QKV/SwiGLU & 64K Context Scaling (`75/75` Rival Wins, `0` Losses vs E37)

> - **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)
> - **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) | **Overview:** [`README.md`](./README.md)
> - **Benchmark Script (verbatim):** [`scripts/e38_fused_rmsnorm_e37_and_64k.py`](./scripts/e38_fused_rmsnorm_e37_and_64k.py) (includes offline CPU `--self-test` & `--emit-cuda`)
> - **Companion Validator:** [`../src/silicon_research/sm75_e38_rmsnorm_64k_validator.py`](../src/silicon_research/sm75_e38_rmsnorm_64k_validator.py) (pure standard library, zero `assert` statements; tests in [`../tests/test_sm75_e38_rmsnorm_64k_validator.py`](../tests/test_sm75_e38_rmsnorm_64k_validator.py))
> - **Predecessor Bundles:** [`05_colab_t4_sm75_roofline_kv_specdec/`](../05_colab_t4_sm75_roofline_kv_specdec/REPRODUCIBILITY.md) (T4 hardware roofline), [`06_colab_t4_triton_int4_splitk_energy/`](../06_colab_t4_triton_int4_splitk_energy/REPRODUCIBILITY.md) (Triton Split-K MHA), [`07_colab_t4_all_cuda_32k_dual_regime/`](../07_colab_t4_all_cuda_32k_dual_regime/REPRODUCIBILITY.md) (E31–E34 dual-regime layer), [`08_colab_t4_e36_int8_unified_ptx_32k/`](../08_colab_t4_e36_int8_unified_ptx_32k/REPRODUCIBILITY.md) (SILICON E36-INT8 unified PTX 32K attention), [`09_colab_t4_fused_swiglu_qkv_e37_32k/`](../09_colab_t4_fused_swiglu_qkv_e37_32k/REPRODUCIBILITY.md) (SILICON E37 fused W4A16 SwiGLU/QKV/FWHT128 32K)
> - **Provenance:** Verbatim, byte-identical cloud Tesla T4 JSON receipt (`simulation_only: false`, `fleet_watt_credit_w: 0.0`) with canonical compact-JSON `receipt_sha256` self-seal (`af9b8ab0...`), bound by SHA-256 (`cde3a09b...`) and AST-extracted `CUDA_SRC` SHA-256 (`069948c2...`) to the exact benchmark script bundled in `scripts/`.
> - **Power & Attestation Boundary Notice:** All energy (`mJ/tok`) and power (`W`) metrics come from NVIDIA NVML total-energy-counter GPU board telemetry (idle draw included), **not** an external calibrated AC wall meter. `fleet_watt_credit_w` is strictly `0.0 W` with no fleet-level watt savings claim. The `receipt_sha256` self-seal verifies internal canonical consistency, not cryptographic GPU execution attestation.

---

## 1. Bundled Hardware Receipt, Benchmark Script & Validator

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/e38_fused_rmsnorm_e37_and_64k_receipt.json` | `591,292` | `17005f5ad3d2aa9c800861ee915d3ed31bdba0b7f8bd03ff690c4601ab460eff` | Live Tesla T4 (`sm_75`) 32K + 64K receipt (`verdict: E38_PARTIAL_OR_PARITY`, `75/75` rival wins, `0` losses vs E37, `embedded`: `af9b8ab0...`). |
| `scripts/e38_fused_rmsnorm_e37_and_64k.py` | `196,725` | `cde3a09b1100c45978eeb48de1c7809060fbf5d620004f1b706795b0fc270d41` | Verbatim CUDA/Triton/PyTorch benchmark harness (`receipt.script_sha256` exact match; `CUDA_SRC` SHA-256 `069948c2...`) + offline CPU `--self-test`. |
| `../src/silicon_research/sm75_e38_rmsnorm_64k_validator.py` | see manifest | see manifest (`companion_analyzer.sha256`) | Pure-stdlib, `-O`-safe offline validator: pins `70.0 W +- 0.5 W` T4 power limit, enforces zero default-0 spills (`39/39` PTXAS + `31/31` runtime), full AST `CUDA_SRC` rebinding protection, per-block energy cross-checks, and re-derives all `270` blocks, `20` 64K-vs-32K scaling rows, and `105` primary + `35` secondary paired cells + 10,000-resample bootstrap LCB95. |

The live cloud Tesla T4 run executed in one continuous session from `2026-12-25T16:55:01Z` to `2026-12-25T17:00:06Z` (`5 min 05 s` wall time, `270` timed blocks, `135` arm trials, `72,477` timed iterations, live peak VRAM allocation `6.70214 GiB`).

---

## 2. Hardware, Software & SILICON E38 Microarchitecture

### 2.1 Recorded Hardware & Software Conditions

| Item | Recorded value |
|---|---|
| GPU | NVIDIA `Tesla T4`, compute capability `[7, 5]` (Turing `sm_75`, `40` SMs, `15,360 MiB` VRAM, `70.0 W` board power limit, `57°C` at start) |
| Ephemeral GPU hash (`gpu_uuid_sha8`) | `9153653c` (irreversible 32-bit truncated SHA-256 prefix of ephemeral cloud GPU UUID) |
| Driver / CUDA / `nvcc` | Driver `580.82.07`, PyTorch CUDA `13.0`, `nvcc V13.0.88` (`7.083 s` build with `-O3 --use_fast_math -arch=sm_75 --ptxas-options=-v`) |
| Python / PyTorch / Triton | Python `3.13.18`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, SDPA backend `mem_efficient` |
| Energy telemetry | `nvml_total_energy_counter` (`is_fallback: false`; counter probe advanced `66,302 mJ` in `1.01 s` of load; all `270/270` blocks `counter_edge_aligned`) |
| Model shape | `Llama-3-8B decode layer WITH pre-attn and post-attn RMSNorm, synthetic weights, 32K & 64K KV cache`: `d_model = 4096`, `h_q = 32`, `h_kv = 8` (4:1 GQA), `head_dim = 128`, `d_ff = 14336`, `rms_eps = 1e-5`, `seq_lens = {layer_32k: 32768, layer_64k: 65536}` |
| Draft-token sweep | `M ∈ {1, 2, 4, 8, 16}` |
| `simulation_only` / `fleet_watt_credit_w` | `false` / `0.0` |

### 2.2 Two Honest Findings & Offline `gamma` Folding Architecture

1. **Finding A — Honest Roofline Physics vs Optimal Unfused E37 (`E38_PARTIAL_OR_PARITY`, `0` Losses):** SILICON E38 extends Bundle 09's E37 champion to a complete Llama-3-8B pre-norm decode layer including **both** pre-attention `RMSNorm(gamma1)` and post-attention `RMSNorm(gamma2)`, while giving E37 and E36 an **optimal single-launch vectorized `float4` L2-resident CUDA RMSNorm kernel** (`41` registers, `32 B` SMEM, `0 B` spills) so E38 is benchmarked against the strongest honest unfused rival, never a strawman. Two optimal `float4` L2-resident RMSNorm launches on `M × 4096` FP16 activations cost only `~13 µs` total (`~1%` of a `0.95–2.16 ms` layer). Eliminating those 2 launches (`7` vs `9` launches at `M ∈ {1, 2}`; `9` vs `11` at `M ∈ {4, 8, 16}`) and both intermediate activation buffers yields real modest clock-normalized efficiency gains (`1.0209×` clock-adjusted at `M = 1` 32K, `1.0154×` at `M = 1` 64K) and slightly lower `mJ/tok` in `8/10` cells (`1.0007×–1.0142×`; `0.9879×`/`0.9927×` at `M = 4`, all within noise), while T4's **`70.0 W` `sw_power_cap`** throttles SM clocks slightly harder on E38 (`484.9` vs `494.4 MHz` at `M = 1` 32K; `471.5` vs `479.0 MHz` at `M = 1` 64K) to equalize raw wall time (`0.9954×–1.0034×`, **`30/30` `TIE`**, **`0` losses** vs E37).
2. **Offline `gamma` Folding + Free Epilogue `sum_sq(h)` + 1-Warp `FWHT128`:** Rather than injecting per-CTA `gamma` loads and FP16↔FP32 conversions inside tight SIMT/MMA inner loops (which costs occupancy on register-tight kernels; similarly `M = 2` Down_proj keeps E37's `7` blocks/SM `BK_T = 1024` kernel rather than a `4` blocks/SM `BK_T = 3584` variant), E38 exploits the exact linear-algebra identity `RMSNorm(x, gamma) @ W^T == inv_rms(x) * (x @ (W * gamma)^T)`:
   - Static `gamma1`/`gamma2` are folded **once offline** into `W_qkv`/`W_g`/`W_u` before W4 packing.
   - Dynamic per-token `inv_rms(x)` is computed in a single pass with zero extra `X` reads inside `QKV` (`sX` load at `M ∈ {1, 2}`; in-flight over `x_pref` during the `kt` loop at `M ∈ {4, 8, 16}`) and applied once in the epilogue.
   - Post-attention `sum_sq(h)` is accumulated for free in the epilogue of `O_proj + Res` (with `rms_buf` zeroed inside `e38_reduce_splitk_attn_zero_rms`, zero `cudaMemset` launch), and `inv_rms(h)` is applied once in the epilogue of `SwiGLU`.
   - `e38_fwht128_q_kv_1warp` runs `1` warp per CTA (`18` registers, `0 B` SMEM, `16` blocks/SM).
3. **Finding B — 64K Ultra-Long Context (`L = 65,536`) on a Single 16 GB 70 W T4 (`75/75` Rival Wins):** E38 wins **`75/75`** paired cells against E36 and FP16 rivals (`45/45` in `layer_32k`, `30/30` in `layer_64k`, `0` ties, `0` losses). At `64K`, E38 achieves **`1.3306–2.1591 ms`/layer** (**`23.5–231.6 tok/s`** projected 32L), delivering **`15.6849×` raw wall / `30.769×` clock-adjusted** over `fp16_baseline` (`20.8690 ms`) and **`4.4043×` raw / `12.611×` clock-adjusted** over `fp16_gqa_shared` (`5.8599 ms`) at `M = 1`, while retaining **`70.1%–75.7%`** of 32K throughput (`1.322×–1.427×` latency increase for `2×` context) inside a **`7.41 GiB`** projected 32-layer footprint vs **`21.00 GiB`** (`fp16_gqa_shared`) and **`45.00 GiB`** (`fp16_baseline`) OOM.
4. **Verified Zero Register Spills (`39/39` PTXAS + `31/31` Runtime):** Every compiled PTXAS entry records explicit integer `stack_bytes == 0`, `spill_store_bytes == 0`, `spill_load_bytes == 0`, and all `31/31` queried runtime CUDA kernels (`5` E36 attention + `14` E37/RMSNorm + `12` E38 fused) record `local_bytes == 0`.

---

## 3. Pre-Registered Measurement Protocol, Gates & Controls

### 3.1 Five Compared Arms (Same Process, Shared Seeded Inputs)

| Arm | Suites | Definition |
|---|---|---|
| `fp16_baseline` | `layer_32k`, `layer_64k` | PyTorch FP16 reference with PyTorch pre-attn & post-attn RMSNorm, separate `Q/K/V`, `Gate/Up`, expanded-KV SDPA |
| `fp16_gqa_shared` | `layer_32k`, `layer_64k` | PyTorch FP16 strong rival with PyTorch RMSNorm, stacked `QKV`/`GU`, shared-KV GQA SDPA |
| `e36_int8` | `layer_32k` | Verbatim E36 champion + optimal `float4` standalone CUDA RMSNorm |
| `e37_fused` | `layer_32k`, `layer_64k` | Verbatim E37 champion + optimal `float4` standalone CUDA RMSNorm |
| `e38_fused` | `layer_32k`, `layer_64k` | E38 fused offline-`gamma` RMSNorm + W4A16 QKV/SwiGLU/Proj+Res + 1-warp CUDA FWHT128 + E36-INT8 attention |

### 3.2 Randomization, Reverse-Ordering & Pre-Registered Verdict Rule

- **Seeds & blocks:** `3` seeds (`42`, `137`, `2026`) × `2` blocks per `(suite, M, arm)` = `90` blocks/seed = **`270` blocks total** (`135` arm trials, **`72,477` timed iterations** total; `≥ 40` timed iterations per block, `0.2 s` warmup + `0.7 s` timed window, 32 MB L2 flush before every block).
- **Deterministic counterbalancing:** For each seed, `(suite, M)` groups and arms inside each group are shuffled via `random.Random(f"e38-{seed}")`, executed forward (`45` blocks), then executed in exact reverse order (`45` blocks). The companion validator independently reconstructs and verifies all `270` block positions.
- **Headline metrics & verdict rule:** Primary cells cover `layer_32k` (`5 M × 4 rivals × 3 metrics = 60`) + `layer_64k` (`5 M × 3 rivals × 3 metrics = 45`) = **`105` primary paired cells** (`75` vs E36 & FP16 rivals + `30` vs `e37_fused`), plus `35` secondary clock-adjusted comparisons (`SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz`, which **never** enters the verdict). `E38_WIN` requires paired 95% bootstrap LCB `> 1.0×` (`10,000` deterministic resamples over the `6` paired forward/reverse blocks), 3-seed paired geometric mean `>= 1.0 + noise_margin`, and all `3` seeds `> 1.0×`.
  - `E38_BEATS_E37`: `75/75` `E38_WIN` vs E36/FP16, `0` latency losses vs E37, `10/10` latency wins vs E37 in `layer_32k`, and `>= 6/10` in `layer_64k`.
  - `E38_PARTIAL_OR_PARITY`: `75/75` `E38_WIN` vs E36/FP16 and `0` latency losses vs E37 (or latency wins `>` latency losses).
  - `E37_REMAINS_CHAMPION`: otherwise; `E38_REJECTED_FAIL_CLOSED`: any correctness failure, spill, or wall-vs-event gap `> 2.0%`.

### 3.3 Correctness Gates & Controls (All Independently Re-Verified)

| Control Suite | Count / Scope | Verified Result |
|---|---|---|
| Positive controls | Hadamard `H² = I`, INT8 KV roundtrip, E36 INT8 unpack, E37 W4 LOP3 unpack, E38 1-warp FWHT128 `Q_rot` & `KV_int8`, standalone CUDA RMSNorm (`M = 16`) | `pass = true`; `H² = I` max abs `5.96e-08`; E37 W4 LOP3 **`128/128`** exact (`0/128` wrong bias); E36 INT8 **`1024/1024`** exact (`0/1024` wrong bias); 1-warp FWHT128 `Q_rot` cosine `1.000000` (`max_abs = 2.43e-4`), `KV_int8` cosine `0.999978`; standalone RMSNorm cosine `1.000000` (`max_abs = 1.94e-3`, `rel_l2 = 0.000209`) |
| Pre-timing arm checks | `3` seeds × (`5×5 + 5×4`) = `135` checks | **`135/135`** passed (`0` failures) |
| Direct E38-vs-E37 checks | `3` seeds × `5 M` × `2` suites = `30` checks | **`30/30`** passed (min cosine **`0.997359`**, max rel L2 `0.072692`, gate `>= 0.995` / `<= 0.10`) |
| Component equivalence checks | `3` seeds × `5 M` × `6` components (standalone RMSNorm, 1-warp FWHT128, and all 4 E38 fused W4+RMSNorm stages) = `90` checks | **`90/90`** passed (serialized cosine `1.000000`, component W4 max rel L2 **`0.000815`**, gate `<= 0.005`) |
| Negative controls | `3` seeds × `5 M` × `5` corrupted controls = `75` checks | **`75/75`** rejected (`W_o` unfolded at 32K & 64K, negated `gamma1`, `3.5×` mis-scaled `gamma2`, broken `eps = 50.0` proving live online `inv_rms`) |
| Timed arm correctness & gap gate | `135` timed arm trials (`270` blocks) | **`135/135`** passed; worst E38 `layer_32k` cosine **`0.997264`** (`no_res = 0.980063`); worst E38 `layer_64k` cosine **`0.997245`** (`no_res = 0.978468`); max `|wall - event| / event` **`0.5736%`** per trial / **`1.1488%`** per block (`<= 2.0%`) |

---

## 4. Complete Measured Results (All Rows, Generated by the Validator)

The tables in this section are the unedited output of:

```bash
python3 -B -O src/silicon_research/sm75_e38_rmsnorm_64k_validator.py --pinned --format markdown
```

`tests/test_sm75_e38_rmsnorm_64k_validator.py` fails if any generated row is missing from this file. Every value is recomputed directly from the `270` raw timed blocks.

#### Suite 1 — `layer_32k` (`L = 32,768`, Full Pre-Norm Layer with Pre-Attn & Post-Attn RMSNorm)

| `M` | `e38` Wall (ms) | `e38` Event (ms) | `e38` ClkAdj (ms) | `e38` 32L mJ/tok | `e38` 32L tok/s | SM Clk E38 / E37 (MHz) | `e37` Wall (ms) | `e36` Wall (ms) | `fp16_gqa` Wall (ms) | `fp16_base` Wall (ms) | Wall vs E37 (Call / ClkAdj) | Wall vs E36 (95% LCB) | Wall vs FP16-GQA (LCB) | Wall vs FP16-Base (LCB) | Worst E38 Cos |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `1` | `0.9512` | `0.9511` | `0.3454` | `2002.19` | `32.9` | `484.9 / 494.4` | `0.9525` | `1.2335` | `3.9886` | `11.5387` | `1.0014×` (`TIE` / `1.0209×`) | **`1.2967×`** (`1.2899×`) | **`4.1932×`** (`4.1280×`) | **`12.1301×`** (`12.0291×`) | `0.997264` |
| `2` | `1.0891` | `1.0889` | `0.4501` | `1153.61` | `57.4` | `551.8 / 547.4` | `1.0912` | `1.9148` | `4.0481` | `11.4940` | `1.0020×` (`TIE` / `0.9940×`) | **`1.7583×`** (`1.7496×`) | **`3.7173×`** (`3.6413×`) | **`10.5545×`** (`10.4479×`) | `0.997439` |
| `4` | `1.1439` | `1.1423` | `0.4754` | `611.01` | `109.3` | `554.9 / 553.4` | `1.1388` | `1.9830` | `4.0784` | `11.5348` | `0.9954×` (`TIE` / `0.9928×`) | **`1.7335×`** (`1.7195×`) | **`3.5654×`** (`3.5034×`) | **`10.0836×`** (`9.9634×`) | `0.997413` |
| `8` | `1.2841` | `1.2839` | `0.5269` | `333.62` | `194.7` | `547.8 / 547.0` | `1.2850` | `2.1665` | `4.1682` | `11.6195` | `1.0007×` (`TIE` / `0.9993×`) | **`1.6872×`** (`1.6744×`) | **`3.2459×`** (`3.2052×`) | **`9.0485×`** (`8.9895×`) | `0.997382` |
| `16` | `1.5130` | `1.5118` | `0.6734` | `200.09` | `330.5` | `594.2 / 587.2` | `1.5165` | `2.4968` | `4.3742` | `11.9231` | `1.0023×` (`TIE` / `0.9904×`) | **`1.6502×`** (`1.6427×`) | **`2.8911×`** (`2.8445×`) | **`7.8803×`** (`7.8251×`) | `0.997425` |

#### Suite 2 — `layer_64k` (`L = 65,536`, Ultra-Long Context Scaling on Single 16 GB Tesla T4)

| `M` | `e38` Wall (ms) | `e38` Event (ms) | `e38` ClkAdj (ms) | `e38` 32L mJ/tok | `e38` 32L tok/s | 32K→64K Retention | SM Clk E38 / E37 (MHz) | `e37` Wall (ms) | `fp16_gqa` Wall (ms) | `fp16_base` Wall (ms) | Wall vs E37 (Call / ClkAdj) | Wall vs FP16-GQA (LCB / ClkAdj) | Wall vs FP16-Base (LCB / ClkAdj) | Worst E38 Cos |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `1` | `1.3306` | `1.3303` | `0.4699` | `2836.74` | `23.5` | `71.5%` | `471.5 / 479.0` | `1.3300` | `5.8599` | `20.8690` | `0.9996×` (`TIE` / `1.0154×`) | **`4.4043×`** (`4.3593×` / `12.611×`) | **`15.6849×`** (`15.5730×` / `30.769×`) | `0.997245` |
| `2` | `1.4681` | `1.4635` | `0.5796` | `1555.21` | `42.6` | `74.2%` | `527.1 / 524.7` | `1.4718` | `5.9253` | `20.7724` | `1.0025×` (`TIE` / `0.9978×`) | **`4.0361×`** (`3.9678×` / `10.672×`) | **`14.1492×`** (`13.9357×` / `25.353×`) | `0.997471` |
| `4` | `1.5121` | `1.5102` | `0.5973` | `802.04` | `82.7` | `75.7%` | `527.4 / 531.7` | `1.5172` | `5.9881` | `20.9371` | `1.0034×` (`TIE` / `1.0115×`) | **`3.9606×`** (`3.9164×` / `10.328×`) | **`13.8481×`** (`13.7133×` / `24.579×`) | `0.997373` |
| `8` | `1.7751` | `1.7748` | `0.7021` | `469.26` | `140.8` | `72.3%` | `528.1 / 523.5` | `1.7698` | `6.1110` | `21.0947` | `0.9970×` (`TIE` / `0.9884×`) | **`3.4427×`** (`3.4021×` / `8.870×`) | **`11.8837×`** (`11.8078×` / `20.846×`) | `0.997446` |
| `16` | `2.1591` | `2.1565` | `0.9693` | `287.76` | `231.6` | `70.1%` | `599.4 / 599.2` | `2.1587` | `6.4097` | `21.3904` | `0.9998×` (`TIE` / `0.9995×`) | **`2.9688×`** (`2.9539×` / `6.180×`) | **`9.9072×`** (`9.8680×` / `15.112×`) | `0.997482` |

#### Projected 32-Layer Memory Footprint (`Llama-3-8B`, 16 GB Tesla T4 Headroom `< 14.5 GiB`)

| Suite | Arm | Weights (1L) | KV Cache (1L) | Total (1L) | Projected 32L | Fits 16 GB T4? |
|---|---|---:|---:|---:|---:|:---:|
| `layer_32k` | `fp16_baseline` | `416.02 MiB` | `512.00 MiB` | `928.02 MiB` | `29.00 GiB` | No (OOM) |
| `layer_32k` | `fp16_gqa_shared` | `416.02 MiB` | `128.00 MiB` | `544.02 MiB` | `17.00 GiB` | No (OOM) |
| `layer_32k` | `e36_int8` | `107.27 MiB` | `65.00 MiB` | `172.27 MiB` | `5.38 GiB` | **Yes** |
| `layer_32k` | `e37_fused` | `107.27 MiB` | `65.00 MiB` | `172.27 MiB` | `5.38 GiB` | **Yes** |
| `layer_32k` | `e38_fused` | `107.27 MiB` | `65.00 MiB` | `172.27 MiB` | `5.38 GiB` | **Yes** |
| `layer_64k` | `fp16_baseline` | `416.02 MiB` | `1024.00 MiB` | `1440.02 MiB` | `45.00 GiB` | No (OOM) |
| `layer_64k` | `fp16_gqa_shared` | `416.02 MiB` | `256.00 MiB` | `672.02 MiB` | `21.00 GiB` | No (OOM) |
| `layer_64k` | `e37_fused` | `107.27 MiB` | `130.00 MiB` | `237.27 MiB` | `7.41 GiB` | **Yes** |
| `layer_64k` | `e38_fused` | `107.27 MiB` | `130.00 MiB` | `237.27 MiB` | `7.41 GiB` | **Yes** |

#### E38 Runtime Launch Plan & Spill-Free Kernel Occupancy (`39/39` PTXAS + `31/31` Runtime Kernels Zero Spill)

| `M` | Attention Kernel | Splits | CTAs | Waves | E38 Launches | E37 Launches | Spill-Free |
|---:|---|---:|---:|---:|---:|---:|---|
| `1` | `e36<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `9` | `true` |
| `2` | `e36<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `9` | `true` |
| `4` | `e36<1,4> 3/SM` | `15` | `120` | `1.00` | `9` | `11` | `true` |
| `8` | `e36<2,2> 3/SM` | `15` | `120` | `1.00` | `9` | `11` | `true` |
| `16` | `e36<4,1> 2/SM` | `10` | `80` | `1.00` | `9` | `11` | `true` |

#### E38 Fused RMSNorm, W4A16 & 1-Warp FWHT128 Runtime Kernels (`12/12` Zero `local_bytes`)

| Kernel | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM |
|---|---:|---:|---:|---:|
| `e38_fwht128_q_kv_1warp` | `18` | `0` | `0` | `16` |
| `e38_mma_rmsnorm_qkv_s2` | `95` | `4096` | `0` | `5` |
| `e38_mma_rmsnorm_swiglu_s1` | `103` | `4096` | `0` | `4` |
| `e38_reduce_sk2_res_rmssq` | `18` | `32` | `0` | `4` |
| `e38_reduce_splitk_attn_zero_rms` | `44` | `0` | `0` | `8` |
| `e38_simt_proj_res_rmssq_m1` | `72` | `8192` | `0` | `7` |
| `e38_simt_proj_res_rmssq_m2` | `74` | `16384` | `0` | `4` |
| `e38_simt_rmsnorm_qkv_m1` | `50` | `8192` | `0` | `8` |
| `e38_simt_rmsnorm_qkv_m2` | `61` | `16384` | `0` | `4` |
| `e38_simt_rmsnorm_swiglu_m1` | `59` | `8192` | `0` | `8` |
| `e38_simt_rmsnorm_swiglu_m2` | `80` | `16384` | `0` | `4` |
| `e38_simt_tiledk_m2_bk3584_res` | `82` | `14464` | `0` | `4` |

---

## 5. Scientific Qualifications, Confounders & Sensitivity Disclosures

All scientific qualifications are disclosed explicitly alongside the verified receipt:

1. **Honest Roofline Parity vs Optimal Unfused E37 (`70.0 W` Power Cap):** Because two vectorized `float4` L2-resident CUDA RMSNorm launches cost only `~13 µs` (`~1%` of total decode-layer latency), T4's `70.0 W` software power cap (`270/270` `sw_power_cap` blocks, `0/270` thermal throttles) slightly reduces E38 SM clocks (`484.9` vs `494.4 MHz` at `M = 1` 32K; `471.5` vs `479.0 MHz` at `M = 1` 64K), yielding raw wall parity (`0.9954×–1.0034×`, `30/30` `TIE`, `0` losses -> `E38_PARTIAL_OR_PARITY`). Clock-adjusted latency (`SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz`) is reported strictly as a secondary estimate and never enters the verdict.
2. **Iteration-Weighted 3-Seed Geomean vs Unweighted 6-Block Bootstrap Dependence:** The pre-registered `10,000`-resample bootstrap draws over `6` paired forward/reverse blocks sharing `3` independent seeds, seeded inputs, and continuous single-GPU device state (max weighted-3-seed vs unweighted-6-block discrepancy across all `105` primary cells is **`0.0751%`**, `3.582763×` vs `3.580072×` at `layer_32k M = 4 fp16_gqa_shared mj_per_tok_32L`). Sensitivity checks confirm all `75/75` E36 & FP16 rival wins survive under conservative floor-rounded lower bounds:
   - `10,000`-resample `6`-block bootstrap LCB95 across all `75` rival wins: **`>= 1.289865×`** (`> 1.0×`).
   - Exact `27`-resample `3`-seed bootstrap one-sided 95% LCB across all `75` rival wins: **`>= 1.295302×`** (`> 1.0×`).
   - Paired `3`-seed Student-`t` 95% CI lower bound (`2` d.o.f.) across all `75` rival wins: **`>= 1.236386×`** (`> 1.0×`).
   - Raw unaligned NVML counter delta energy (`mj_per_tok_32L_raw_counter_delta`) retains **`25/25`** energy wins vs E36 & FP16 rivals.
3. **6-Significant-Digit `%.6g` Rounding & Offline `gamma` Quantization Delta:** Receipt floats are serialized through `float(f"{v:.6g}")`. Component cosines printed as `1.000000` reflect rounding at `6` significant digits (component W4 max rel L2 `0.000815`, standalone RMSNorm max rel L2 `0.000209`), **not** bit-exact floating-point equality. Folding `gamma1`/`gamma2` offline into `W_qkv`/`W_g`/`W_u` before W4 group quantization changes W4 rounding relative to quantizing `W` alone, explaining why direct E38-vs-E37 cosine is `>= 0.997359` while timed E38 vs FP16 accuracy (`>= 0.997245`) matches E37 (`>= 0.99743`).
4. **Thermal Ramp, Zero Fleet Watt Credit, Spill Gate Mitigation & Single-Layer Scope:** Burn-in progressed **`64°C → 78°C`** over `40.0649 s` (`burn_in.reached_steady_temperature: false`), timed measurement spanned **`75°C → 81°C`** (`270/270` `sw_power_cap`, `0/270` thermal throttles), and `fleet_watt_credit_w` is strictly **`0.0`**. The frozen script's `build_so()` uses default-0 dict lookups when summing PTXAS spills; the companion standalone validator closes this weakness by pinning all **`39/39`** PTXAS symbols and all **`31/31`** queried runtime kernels with zero default-0 fallbacks. Finally, `32L` throughput, energy, and the `7.41 GiB` 64K footprint extrapolate one synthetic layer `× 32` and omit RoPE, token embedding, LM head, sampling, draft-model latency, and KV-cache append/paging.

---

## 6. Offline Verification Commands

Run from the repository root (standard library only; zero GPU, zero network):

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Independently re-derive all 270 blocks, 20 scaling rows, spills, and 105 paired cells (with -O)
python3 -B -O src/silicon_research/sm75_e38_rmsnorm_64k_validator.py --pinned --format markdown
python3 -B -O src/silicon_research/sm75_e38_rmsnorm_64k_validator.py --pinned --format summary

# 3. Run the bundled benchmark script's CPU-only mathematical self-test (W4 LOP3, INT8, swizzle, FWHT128, RMSNorm, decide)
python3 -B 10_colab_t4_fused_rmsnorm_64k_e38/scripts/e38_fused_rmsnorm_e37_and_64k.py --self-test

# 4. Run the full test suite with and without assertions stripped from non-test code
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -q
python3 -B -O -m pytest -p no:cacheprovider -q
```

The validator exits `0` on `PASS`, `1` on `HOLD`, and `2` on any malformed, tampered, or internally contradictory receipt/script input (or undeliverable stdout).

Manifest-only check (zero `assert` statements; `python3 -B -O`-safe), run from inside `10_colab_t4_fused_rmsnorm_64k_e38/`:

```bash
python3 -B -O - <<'EOF'
import hashlib, json, math, pathlib


def no_dups(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise SystemExit(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def no_nan(tok):
    raise SystemExit(f"non-finite JSON constant: {tok}")


def finite_float(tok):
    v = float(tok)
    if not math.isfinite(v):
        raise SystemExit(f"non-finite float: {tok}")
    return v


def load_json_strict(raw):
    return json.loads(
        raw,
        object_pairs_hook=no_dups,
        parse_float=finite_float,
        parse_constant=no_nan,
    )


expected_receipts = {
    "e38_fused_rmsnorm_e37_and_64k_receipt.json",
}
expected_script_path = "scripts/e38_fused_rmsnorm_e37_and_64k.py"
expected_analyzer_path = "src/silicon_research/sm75_e38_rmsnorm_64k_validator.py"

m = load_json_strict(pathlib.Path("BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
if not isinstance(m, dict):
    raise SystemExit("manifest root must be an object")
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
if len(filenames) != 1 or set(filenames) != expected_receipts:
    missing = sorted(expected_receipts - set(filenames))
    extra = sorted(set(filenames) - expected_receipts)
    raise SystemExit(f"receipt inventory mismatch: missing={missing} extra={extra}")

rec = raw_receipts[0]
raw = pathlib.Path(rec["bundled_path"]).read_bytes()
if type(rec.get("bytes")) is not int or len(raw) != rec["bytes"]:
    raise SystemExit(f"size mismatch: {rec['filename']}")
if not isinstance(rec.get("sha256"), str) or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
    raise SystemExit(f"sha256 mismatch: {rec['filename']}")
data = load_json_strict(raw)
if not isinstance(data, dict):
    raise SystemExit("receipt root must be an object")
claimed = data.pop("receipt_sha256", None)
canon = json.dumps(
    data, sort_keys=True, separators=(",", ":"), allow_nan=False
).encode("utf-8")
actual = hashlib.sha256(canon).hexdigest()
if not (
    isinstance(claimed, str) and claimed == actual == rec.get("embedded_receipt_sha256")
):
    raise SystemExit(f"embedded receipt_sha256 mismatch: {rec['filename']}")

if data.get("simulation_only") is not False:
    raise SystemExit("receipt simulation_only must be false")
if type(data.get("fleet_watt_credit_w")) not in (int, float) or data.get("fleet_watt_credit_w") != 0.0:
    raise SystemExit("receipt fleet_watt_credit_w must be 0.0")
if data.get("verdict") != "E38_PARTIAL_OR_PARITY":
    raise SystemExit(f"unexpected receipt verdict: {data.get('verdict')!r}")

summary = data.get("summary")
if not isinstance(summary, dict):
    raise SystemExit("receipt summary missing")
rival_wins = 0
e37_non_losses = 0
suite_rivals = {
    "layer_32k": ("e37_fused", "e36_int8", "fp16_gqa_shared", "fp16_baseline"),
    "layer_64k": ("e37_fused", "fp16_gqa_shared", "fp16_baseline"),
}
for suite, rivals in suite_rivals.items():
    by_m = summary.get(suite)
    if not isinstance(by_m, dict):
        raise SystemExit(f"summary missing suite {suite}")
    for m_key in ("1", "2", "4", "8", "16"):
        vs = (by_m.get(m_key) or {}).get("e38_vs")
        if not isinstance(vs, dict):
            raise SystemExit(f"summary.{suite}.{m_key}.e38_vs missing")
        for rival in rivals:
            rmap = vs.get(rival)
            if not isinstance(rmap, dict):
                raise SystemExit(f"summary.{suite}.{m_key}.e38_vs.{rival} missing")
            for metric in ("wall_ms", "event_ms", "mj_per_tok_32L"):
                cell = rmap.get(metric)
                if not isinstance(cell, dict):
                    raise SystemExit(f"missing cell at {suite} M={m_key} {rival} {metric}")
                call = cell.get("call")
                if rival == "e37_fused":
                    if call not in ("E38_WIN", "TIE"):
                        raise SystemExit(f"loss vs e37_fused at {suite} M={m_key} {metric}: {call!r}")
                    e37_non_losses += 1
                else:
                    if call != "E38_WIN":
                        raise SystemExit(f"non-win cell at {suite} M={m_key} {rival} {metric}")
                    rival_wins += 1
if rival_wins != 75:
    raise SystemExit(f"expected 75/75 rival wins, got {rival_wins}")
if e37_non_losses != 30:
    raise SystemExit(f"expected 30/30 non-loss cells vs e37_fused, got {e37_non_losses}")

b = m.get("companion_benchmark")
if not isinstance(b, dict) or b.get("bundled_path") != expected_script_path:
    raise SystemExit(f"unexpected companion_benchmark path: {b!r}")
b_raw = pathlib.Path(b["bundled_path"]).read_bytes()
b_sha = hashlib.sha256(b_raw).hexdigest()
if (
    type(b.get("bytes")) is not int
    or len(b_raw) != b["bytes"]
    or not isinstance(b.get("sha256"), str)
    or b_sha != b["sha256"]
    or b_sha != data.get("script_sha256")
    or b_sha != rec.get("recorded_script_sha256")
):
    raise SystemExit(f"benchmark script mismatch: {b['bundled_path']}")
cuda_sha = b.get("embedded_cuda_source_sha256")
if not (
    isinstance(cuda_sha, str)
    and len(cuda_sha) == 64
    and cuda_sha
    == data.get("cuda_source_sha256")
    == rec.get("recorded_cuda_source_sha256")
):
    raise SystemExit("cuda_source_sha256 mismatch across manifest and receipt")

a = m.get("companion_analyzer")
if not isinstance(a, dict) or a.get("repo_relative_path") != expected_analyzer_path:
    raise SystemExit(f"unexpected companion_analyzer path: {a!r}")
a_raw = (pathlib.Path("..") / a["repo_relative_path"]).read_bytes()
if (
    type(a.get("bytes")) is not int
    or len(a_raw) != a["bytes"]
    or not isinstance(a.get("sha256"), str)
    or hashlib.sha256(a_raw).hexdigest() != a["sha256"]
):
    raise SystemExit(f"analyzer mismatch: {a['repo_relative_path']}")

print("OK: Bundle 10 (1/1 receipt + self-seal + 75/75 rival wins + 0 E37 losses + benchmark script + analyzer) verified.")
EOF
```
