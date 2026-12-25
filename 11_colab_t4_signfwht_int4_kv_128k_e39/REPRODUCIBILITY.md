# Bundle 11 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) SILICON E39 SignFWHT128-Rotated `K8V4` Hybrid & `K4V4` INT4 KV-Cache + 32K / 64K / 128K Decode (`E39_K4V4_FULL_WIN`)

> - **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)
> - **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) | **Overview:** [`README.md`](./README.md)
> - **Benchmark Script (verbatim):** [`scripts/e39_fwht_int4_kv_and_128k_t4.py`](./scripts/e39_fwht_int4_kv_and_128k_t4.py) (includes offline CPU `--self-test` & `--emit-cuda`)
> - **Companion Validator:** [`../src/silicon_research/e39_fwht_int4_kv_128k_validator.py`](../src/silicon_research/e39_fwht_int4_kv_128k_validator.py) (pure standard library, zero `assert` statements; tests in [`../tests/test_bundle11_e39_validator.py`](../tests/test_bundle11_e39_validator.py))
> - **Predecessor Bundles:** [`05_colab_t4_sm75_roofline_kv_specdec/`](../05_colab_t4_sm75_roofline_kv_specdec/REPRODUCIBILITY.md) (T4 hardware roofline), [`06_colab_t4_triton_int4_splitk_energy/`](../06_colab_t4_triton_int4_splitk_energy/REPRODUCIBILITY.md) (Triton Split-K MHA), [`07_colab_t4_all_cuda_32k_dual_regime/`](../07_colab_t4_all_cuda_32k_dual_regime/REPRODUCIBILITY.md) (E31–E34 dual-regime layer), [`08_colab_t4_e36_int8_unified_ptx_32k/`](../08_colab_t4_e36_int8_unified_ptx_32k/REPRODUCIBILITY.md) (SILICON E36-INT8 unified PTX 32K attention), [`09_colab_t4_fused_swiglu_qkv_e37_32k/`](../09_colab_t4_fused_swiglu_qkv_e37_32k/REPRODUCIBILITY.md) (SILICON E37 fused W4A16 SwiGLU/QKV/FWHT128 32K), [`10_colab_t4_fused_rmsnorm_64k_e38/`](../10_colab_t4_fused_rmsnorm_64k_e38/REPRODUCIBILITY.md) (SILICON E38 fused RMSNorm + 64K scaling)
> - **Provenance:** Verbatim, byte-identical cloud Tesla T4 JSON receipt (`simulation_only: false`, `fleet_watt_credit_w: 0.0`) with canonical compact-JSON `receipt_sha256` self-seal (`7de4ddff...`), bound by SHA-256 (`f6f73b1a...`) and AST-extracted `CUDA_SRC` SHA-256 (`7401224c...`) to the exact benchmark script bundled in `scripts/`.
> - **Power & Attestation Boundary Notice:** All energy (`mJ/tok`) and power (`W`) metrics come from NVIDIA NVML total-energy-counter GPU board telemetry (idle draw included), **not** an external calibrated AC wall meter. `fleet_watt_credit_w` is strictly `0.0 W` with no fleet-level watt savings claim. The `receipt_sha256` self-seal verifies internal canonical consistency, not cryptographic GPU execution attestation.

---

## 1. Bundled Hardware Receipt, Benchmark Script & Validator

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/e39_fwht_int4_kv_and_128k_t4_receipt.json` | `1,585,400` | `fcc8df6e9ba65f07eac5676ae8ac7ebc6d22d8c2a5031c31beff67b128b06f79` | Live Tesla T4 (`sm_75`) 32K / 64K / 128K receipt (`verdict: E39_K4V4_FULL_WIN`, `30/30` full-layer & `28/30` attn `WIN` vs E38, `90/90` `WIN` vs FP16-GQA, `embedded`: `7de4ddff...`). |
| `scripts/e39_fwht_int4_kv_and_128k_t4.py` | `210,135` | `f6f73b1a1861d5630d29a7a3063fcb0c2c49556804edf1781a140d467c0510d4` | Verbatim CUDA/PyTorch benchmark harness (`receipt.script_sha256` exact match; `CUDA_SRC` SHA-256 `7401224c...`; Rademacher mask `['0xfdb90a4', '0xc10ce303', '0x9f83877a', '0xade3df97']`) + offline CPU `--self-test`. |
| `../src/silicon_research/e39_fwht_int4_kv_128k_validator.py` | see manifest | see manifest (`companion_analyzer.sha256`) | Pure-stdlib, `-O`-safe offline validator: immutably locked `--archived`/`--pinned` mode, `70.0 W +- 0.5 W` T4 power-limit pin, zero-default-0 spill verification (`46/46` PTXAS + `30/30` runtime), hardened static AST `CUDA_SRC` guard, strict `_write_all_bytes` stdout delivery, and full bottom-up re-derivation of all `720` blocks, `360` primary + `120` secondary + `90` direct cells, `40` scaling rows, and 4-distribution accuracy/ablation suite. |

The live cloud Tesla T4 run executed in one continuous session from `2026-12-25T17:20:18Z` to `2026-12-25T17:27:18Z` (`7 min 00 s` wall time, `720` timed blocks, `360` arm trials, `255,784` timed iterations, live peak VRAM allocation `7.499 GiB`).

---

## 2. Hardware, Software & SILICON E39 Microarchitecture

### 2.1 Recorded Hardware & Software Conditions

| Item | Recorded value |
|---|---|
| GPU | NVIDIA `Tesla T4`, compute capability `[7, 5]` (Turing `sm_75`, `40` SMs, `15,360 MiB` = `15.0 GiB` reported VRAM, `70.0 W` board power limit, `38°C` at start) |
| Ephemeral GPU hash (`gpu_uuid_sha8`) | `805c3cdd` (irreversible 32-bit truncated SHA-256 prefix of ephemeral cloud GPU UUID) |
| Driver / CUDA / `nvcc` | Driver `580.82.07`, PyTorch CUDA `13.0`, `nvcc V13.0.88` (`11.326 s` build with `-O3 --use_fast_math -arch=sm_75 --ptxas-options=-v`) |
| Python / PyTorch | Python `3.13.18`, PyTorch `2.14.1+cu130`, SDPA backend `mem_efficient` |
| Energy telemetry | `nvml_total_energy_counter` (`is_fallback: false`; counter probe advanced `69,616 mJ` in `1.00 s` of load; `698` `counter_edge_aligned` + `22` `counter_start_end_delta` blocks) |
| Model shape | `Llama-3-8B GQA decode layer WITH pre-attn & post-attn RMSNorm, 32K/64K/128K realistic outlier+needle KV cache`: `d_model = 4096`, `h_q = 32`, `h_kv = 8` (4:1 GQA), `head_dim = 128`, `d_ff = 14336`, `rms_eps = 1e-5`, `seq_lens = {32K: 32768, 64K: 65536, 128K: 131072}` |
| Draft-token sweep | `M ∈ {1, 2, 4, 8, 16}` |
| Rademacher sign mask | `['0xfdb90a4', '0xc10ce303', '0x9f83877a', '0xade3df97']` (deterministic `SHA-256("SILICON-E39-RADEMACHER-128")`) |
| `simulation_only` / `fleet_watt_credit_w` | `false` / `0.0` |

### 2.2 SignFWHT128 (`R = D · H_128`), `K8V4` / `K4V4` Asymmetric INT4 KV & Honest 3-Point Pareto Frontier

1. **Why Randomized Sign-Hadamard (`SignFWHT128`) Is Essential:**
   - **Without rotation (`ablation_norot_k4v4`):** Heavy-tail `30×` channel outliers + competing needles collapse 4-bit KV attention accuracy to **`0.989390`** (`< 0.990`, `max_logit_err = 1.175130`, `softmax_l1 = 0.099427`).
   - **Unsigned Hadamard (`ablation_plain_fwht_k4v4`):** Non-zero channel mean bias piles constructively into Hadamard coordinate `0` (DC spike), pushing `llama_outlier_needle` below `0.995` (**`0.994914`**).
   - **Deterministic Rademacher Sign + FWHT128 (`R = D · H_128`):** Multiplying by the SHA-256-derived 128-bit Rademacher vector `D` before the 1-warp warp-shuffle `H_128` spreads both channel outliers and channel-mean DC bias uniformly across all `128` coordinates, keeping both `e39_k8v4_hybrid` (`0.995073–0.995609` core, `0.995342` hard) and `e39_k4v4_int4` (`0.995024–0.995565` core, `0.993967` hard) passing `high_fidelity_4bit` (`>= 0.995`, `rel_l2 <= 0.105`) and `stress_competing_needles` (`>= 0.990`, `rel_l2 <= 0.145`).
2. **Empirically Observed `~0.995` 4-Bit `V` Fidelity Ceiling & Three-Point Pareto Frontier:**
   - Neither `e39_k8v4_hybrid` nor `e39_k4v4_int4` reaches the strict near-lossless `>= 0.998` isolated-attention cosine tier (`passes_strict_near_lossless_0998: false` for both), reflecting the **empirically observed `~0.995` fidelity ceiling for per-token-head `g = 128` uniform 4-bit `V`**.
   - All `8/8` head-0 `kernel_vs_dequant_fp32_h0` checks pass (`cos = 1.000000`, `max_abs_err <= 0.001013`, **`rel_l2 <= 0.000327`**, exact max `0.00032623`), showing close agreement between the CUDA kernels and dequantized FP32 reference on the tested 4-distribution suite and attributing the observed `~0.995` ceiling primarily to per-token-head `g = 128` uniform 4-bit `V` quantization.
   - `e39_k8v4_hybrid` reduces `Q · K` max logit error by **`16.84×`** (`0.038853` vs `0.654398`) and softmax probability L1 error by **`7.24×`** (`0.006184` vs `0.044761`) vs `e39_k4v4_int4` on hard `30×` competing needles (and `13.3×–17.5×` lower logit error across all four stress distributions), forming a genuine three-point Pareto frontier: `e38_int8_kv` (`>= 0.9999`, `11.477 GiB` 128K) vs `e39_k8v4_hybrid` (`16.84×` sharper logits, `9.540 GiB` 128K) vs `e39_k4v4_int4` (`200.5 tok/s`, **`7.602 GiB`** = **`50.68%` of reported `15,360 MiB` (`15.0 GiB`) T4 VRAM** at 128K).
3. **Bank-Conflict-Free INT4 KV Tile Layout & Zero Register Spills (`46/46` PTXAS + `30/30` Runtime):**
   - `warp_store_int4_asym` + `unpack_tile_i4` packs `32 × 128` INT4 tiles (`4096/4096` exact bijection), unpacked in registers with `LOP3` and swizzled into `16,896 B` SMEM (`0` bank conflicts on both `st128` and `ldmatrix`), with prologue `q_sum` K-zero-point folding and online scalar `z0`/`z1` V-zero-point folding.
   - All **`46/46`** compiled PTXAS entries report explicit integer `stack_bytes == 0`, `spill_store_bytes == 0`, `spill_load_bytes == 0`, and all **`30/30`** queried runtime kernels (`5` E38 INT8 attn + `5` E39 K8V4 attn + `5` E39 K4V4 attn + `15` layer kernels) report `local_bytes == 0`.

---

## 3. Pre-Registered Measurement Protocol, Gates & Controls

### 3.1 Four Compared Arms (Same Process, Shared Seeded Inputs)

| Arm | Definition |
|---|---|
| `fp16_gqa_shared` | PyTorch FP16 strong rival (shared-KV GQA SDPA; `F.rms_norm` + stacked `QKV`/`GU`) |
| `e38_int8_kv` | Incumbent E38 champion (`FWHT128` + INT8-K + INT8-V + fused offline-`gamma` RMSNorm W4A16 layer) |
| `e39_k8v4_hybrid` | E39 hybrid (`SignFWHT128` + INT8-K + asymmetric INT4-V `LOP3` unpack + online scalar V-zp fold) |
| `e39_k4v4_int4` | E39 pure INT4-KV (`SignFWHT128` + asymmetric INT4-K + INT4-V `LOP3` unpack + prologue K-zp & online V-zp fold) |

### 3.2 Randomization, Reverse-Ordering & Pre-Registered Verdict Rule

- **Seeds & blocks:** `3` seeds (`42`, `137`, `2026`) × `3` context lengths (`32K`, `64K`, `128K`) × `80` forward-then-reverse blocks per stage (`2` suites × `5 M` × `4` arms × `2` blocks) = **`720` timed blocks** (`360` arm trials, **`255,784` timed iterations**; `>= 32` timed iterations/block, `0.09 s` warmup + `0.36 s` timed window, 32 MB L2 flush before every block).
- **Deterministic counterbalancing:** For each `(seed, L)` stage, groups and arms inside each group are shuffled via `random.Random(f"e39-{seed}-{L}")`, run forward (`40` blocks), then run in exact reverse order (`40` blocks). The standalone validator reconstructs and verifies all `720` block positions.
- **Headline metrics & verdict rule:** Primary cells cover `6` suites × `5 M` × `2` E39 candidates × `2` rivals (`e38_int8_kv`, `fp16_gqa_shared`) × `3` metrics (`wall_ms`, `event_ms`, `mj_per_tok_32L`) = **`360` primary paired cells**, plus `120` secondary clock-adjusted comparisons (`SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz`, strictly excluded from verdicts) and `90` direct `k4v4_vs_k8v4` cells. `WIN` requires 10,000-resample 95% bootstrap LCB `> 1.0×`, 3-seed paired geomean `>= 1.0 + noise_margin`, and all `3/3` seeds `> 1.0×`. `E39_K4V4_FULL_WIN` requires `e39_k4v4_int4` passing both `high_fidelity_4bit` (`>= 0.995`) and `stress_competing_needles` (`>= 0.990`), `0` latency losses vs E38, `>= 24/30` attn & `>= 20/30` layer latency wins vs E38, and `60/60` latency wins vs FP16-GQA.

### 3.3 Correctness Gates & Controls (All Independently Re-Verified)

| Control Suite | Count / Scope | Verified Result |
|---|---|---|
| Positive controls | Hadamard & SignHadamard `H² = I`, E39 KV4 tile bijection, W4 LOP3 unpack, E36 INT8 unpack, 1-warp SignFWHT128 Q/K8/K4/V4 | `pass = true`; orthogonality max abs `5.96e-08`; E39 KV4 tile **`4096/4096`** exact; W4 LOP3 **`128/128`** exact (`0/128` wrong bias); E36 INT8 **`1024/1024`** exact (`0/1024` wrong bias); 1-warp Q-rot `1.000000` (`max_abs = 4.60e-4`), K-INT8 `0.999980`, K-INT4 `0.995386`, V-INT4 `0.995231` |
| 4-distribution stress & ablations | `4` distributions × `7` variants (`L = 32,768`, `M = 4`) + `8/8` head-0 `kernel_vs_dequant_fp32_h0` | **`8/8`** deq equiv passed (`cos = 1.000000`, `max_abs_err <= 0.001013`, **`rel_l2 <= 0.000327`**, exact max `0.00032623`); `norot_k4v4` hard cos **`0.989390`** (`< 0.990`); `plain_fwht_k4v4` outlier cos **`0.994914`** (`< 0.995`); `K8V4` `16.84×` lower logit error than `K4V4` on hard competing needles |
| Pre-timing arm checks | `3` seeds × `3` lengths × `5 M` × `2` suites × `4` arms = `360` checks | **`360/360`** passed (`0` failures); observed `top8_softmax_mass`: **32K `90.6–94.2%`** (`0.906454–0.942363`), **64K `83.7–88.7%`** (`0.837135–0.887192`), **128K `73.2–80.7%`** (`0.731722–0.807244`) |
| Negative controls | `3` seeds × `3` lengths × `5 M` × `2` fault modes = `90` checks | **`90/90`** rejected (plain-FWHT Q vs SignFWHT K, plain-FWHT `W_o` fold, `+4.0` corrupted V zero-point, broken RMSNorm `eps = 50.0`, unrotated 128K Q, negated 128K pre-attn `gamma1`) |
| Timed arm correctness & gap gate | `360` timed arm trials (`720` blocks) | **`360/360`** passed; `K4V4` worst attn cos **`0.995313`**, worst layer cos **`0.995950`** (`no_res = 0.981381`); `K8V4` worst attn **`0.995359`**, worst layer **`0.995964`** (`no_res = 0.981601`); max trial `|wall - event| / event` **`1.839928%`** (`<= 2.0%`; max E39 trial `0.981034%`) |

---

## 4. Complete Measured Results (All Rows, Generated by the Validator)

The tables in this section are the unedited output of:

```bash
python3 -B -O src/silicon_research/e39_fwht_int4_kv_128k_validator.py --archived --format markdown
```

`tests/test_bundle11_e39_validator.py` fails if any generated row is missing from this file. Every value is recomputed directly from the `720` raw timed blocks.

#### Suite A — 4-Distribution Real-GPU Stress Suite & Rotation Ablations (`L = 32,768`, `M = 4`, vs Exact FP32 Attention)

| Distribution (`top8` mass) | Variant | Cosine | Rel L2 | Max Abs Err | Max Logit Err (H0) | Softmax L1 (H0) | Kernel vs Deq FP32 (H0 Rel L2) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gaussian_uniform` (`0.0004`) | `fp16_gqa_shared` | `1.000000` | `0.000299` | `0.000005` | `0.000000` | `0.000000` | — |
| `gaussian_uniform` (`0.0004`) | `e38_int8_kv` | `0.999979` | `0.006482` | `0.000067` | `0.003829` | `0.000520` | — |
| `gaussian_uniform` (`0.0004`) | `e39_k8v4_hybrid` | `0.995073` | `0.099351` | `0.000891` | `0.003790` | `0.000519` | `cos 1.000000` (`0.00031381`) |
| `gaussian_uniform` (`0.0004`) | `e39_k4v4_int4` | `0.995024` | `0.099856` | `0.000956` | `0.057704` | `0.008041` | `cos 1.000000` (`0.00032623`) |
| `gaussian_uniform` (`0.0004`) | `ablation_plain_fwht_k4v4` | `0.995374` | `0.096683` | `0.001054` | `0.060667` | `0.008050` | — |
| `gaussian_uniform` (`0.0004`) | `ablation_norot_k8v4` | `0.994913` | `0.101584` | `0.001156` | `0.004137` | `0.000518` | — |
| `gaussian_uniform` (`0.0004`) | `ablation_norot_k4v4` | `0.994866` | `0.102056` | `0.001164` | `0.051344` | `0.008033` | — |
| `needle_sharp` (`0.9280`) | `fp16_gqa_shared` | `1.000000` | `0.000230` | `0.000756` | `0.000000` | `0.000000` | — |
| `needle_sharp` (`0.9280`) | `e38_int8_kv` | `0.999976` | `0.006949` | `0.017799` | `0.020798` | `0.001888` | — |
| `needle_sharp` (`0.9280`) | `e39_k8v4_hybrid` | `0.995428` | `0.095912` | `0.218489` | `0.022274` | `0.001988` | `cos 1.000000` (`0.00020884`) |
| `needle_sharp` (`0.9280`) | `e39_k4v4_int4` | `0.995381` | `0.096324` | `0.223844` | `0.296966` | `0.013027` | `cos 1.000000` (`0.00020625`) |
| `needle_sharp` (`0.9280`) | `ablation_plain_fwht_k4v4` | `0.995002` | `0.100441` | `0.225008` | `0.372368` | `0.013129` | — |
| `needle_sharp` (`0.9280`) | `ablation_norot_k8v4` | `0.995472` | `0.095587` | `0.168629` | `0.026582` | `0.001863` | — |
| `needle_sharp` (`0.9280`) | `ablation_norot_k4v4` | `0.995412` | `0.096342` | `0.170582` | `0.428410` | `0.010124` | — |
| `llama_outlier_needle` (`0.9327`) | `fp16_gqa_shared` | `1.000000` | `0.000270` | `0.000972` | `0.000000` | `0.000000` | — |
| `llama_outlier_needle` (`0.9327`) | `e38_int8_kv` | `0.999976` | `0.006985` | `0.019277` | `0.030034` | `0.001829` | — |
| `llama_outlier_needle` (`0.9327`) | `e39_k8v4_hybrid` | `0.995609` | `0.094142` | `0.264002` | `0.020267` | `0.001683` | `cos 1.000000` (`0.00022417`) |
| `llama_outlier_needle` (`0.9327`) | `e39_k4v4_int4` | `0.995565` | `0.094635` | `0.259938` | `0.355242` | `0.011274` | `cos 1.000000` (`0.00020699`) |
| `llama_outlier_needle` (`0.9327`) | `ablation_plain_fwht_k4v4` | `0.994914` | `0.101214` | `0.280005` | `0.315311` | `0.012775` | — |
| `llama_outlier_needle` (`0.9327`) | `ablation_norot_k8v4` | `0.995743` | `0.092552` | `0.158603` | `0.047077` | `0.002251` | — |
| `llama_outlier_needle` (`0.9327`) | `ablation_norot_k4v4` | `0.995675` | `0.093391` | `0.167688` | `0.563994` | `0.012267` | — |
| `llama_hard_competing_needles` (`0.9974`) | `fp16_gqa_shared` | `1.000000` | `0.000265` | `0.001417` | `0.000000` | `0.000000` | — |
| `llama_hard_competing_needles` (`0.9974`) | `e38_int8_kv` | `0.999945` | `0.010471` | `0.050683` | `0.044493` | `0.006303` | — |
| `llama_hard_competing_needles` (`0.9974`) | `e39_k8v4_hybrid` | `0.995342` | `0.096924` | `0.397412` | `0.038853` | `0.006184` | `cos 1.000000` (`0.00020731`) |
| `llama_hard_competing_needles` (`0.9974`) | `e39_k4v4_int4` | `0.993967` | `0.110448` | `0.465683` | `0.654398` | `0.044761` | `cos 1.000000` (`0.00020996`) |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_plain_fwht_k4v4` | `0.994052` | `0.109712` | `0.418635` | `0.501444` | `0.043703` | — |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_norot_k8v4` | `0.995472` | `0.095624` | `0.281112` | `0.094495` | `0.012915` | — |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_norot_k4v4` | `0.989390` | `0.146915` | `0.819743` | `1.175130` | `0.099427` | — |

#### Suite B — Attention Isolation (`attn_32k`, `attn_64k`, `attn_128k`)

| Suite | `M` | `k4v4` Wall (ms) | `k4v4` Event (ms) | `k4v4` SM Clk (MHz) | `k4v4` Eff GB/s | `k8v4` Wall (ms) | `e38` Wall (ms) | `fp16` Wall (ms) | `k4v4` vs `e38` (Call / LCB) | `k8v4` vs `e38` (Call) | `k4v4` vs `fp16` (LCB) | `k4v4` vs `k8v4` (Call) | Worst `k4v4` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `attn_32k` | `1` | `0.2351` | `0.2348` | `785.6` | `151.8` | `0.2817` | `0.3072` | `1.8229` | **`1.3069×`** (`WIN` / `1.2930×`) | `1.0903×` (`TIE`) | **`7.7574×`** (`7.6210×`) | **`1.1986×`** (`WIN`) | `0.995313` |
| `attn_32k` | `2` | `0.2481` | `0.2480` | `751.5` | `143.8` | `0.2949` | `0.3215` | `1.8332` | **`1.2957×`** (`WIN` / `1.2881×`) | **`1.0902×`** (`WIN`) | **`7.3906×`** (`7.2713×`) | **`1.1886×`** (`WIN`) | `0.995444` |
| `attn_32k` | `4` | `0.2630` | `0.2629` | `722.8` | `135.7` | `0.3133` | `0.3364` | `1.8458` | **`1.2793×`** (`WIN` / `1.2628×`) | **`1.0740×`** (`WIN`) | **`7.0218×`** (`6.8538×`) | **`1.1912×`** (`WIN`) | `0.995448` |
| `attn_32k` | `8` | `0.3374` | `0.3372` | `781.8` | `105.7` | `0.3881` | `0.4217` | `1.8973` | **`1.2500×`** (`WIN` / `1.2302×`) | `1.0865×` (`TIE`) | **`5.6247×`** (`5.5370×`) | **`1.1504×`** (`WIN`) | `0.995440` |
| `attn_32k` | `16` | `0.4969` | `0.4967` | `953.2` | `71.7` | `0.5293` | `0.5620` | `1.9654` | **`1.1305×`** (`WIN` / `1.1179×`) | **`1.0614×`** (`WIN`) | **`3.9552×`** (`3.9334×`) | **`1.0651×`** (`WIN`) | `0.995479` |
| `attn_64k` | `1` | `0.4758` | `0.4741` | `732.6` | `149.9` | `0.5734` | `0.6346` | `3.6472` | **`1.3338×`** (`WIN` / `1.3235×`) | **`1.1068×`** (`WIN`) | **`7.6666×`** (`7.5532×`) | **`1.2051×`** (`WIN`) | `0.995345` |
| `attn_64k` | `2` | `0.4986` | `0.4973` | `706.3` | `143.0` | `0.5997` | `0.6584` | `3.6571` | **`1.3205×`** (`WIN` / `1.3075×`) | **`1.0981×`** (`WIN`) | **`7.3345×`** (`7.2518×`) | **`1.2026×`** (`WIN`) | `0.995418` |
| `attn_64k` | `4` | `0.5304` | `0.5302` | `670.0` | `134.5` | `0.6606` | `0.6941` | `3.6862` | **`1.3084×`** (`WIN` / `1.2997×`) | `1.0524×` (`TIE`) | **`6.9509×`** (`6.8286×`) | **`1.2433×`** (`WIN`) | `0.995380` |
| `attn_64k` | `8` | `0.6763` | `0.6761` | `740.7` | `105.4` | `0.7786` | `0.8468` | `3.7471` | **`1.2521×`** (`WIN` / `1.2382×`) | **`1.0877×`** (`WIN`) | **`5.5407×`** (`5.4761×`) | **`1.1511×`** (`WIN`) | `0.995375` |
| `attn_64k` | `16` | `0.9826` | `0.9822` | `926.5` | `72.6` | `1.0689` | `1.1410` | `3.9402` | **`1.1609×`** (`WIN` / `1.1465×`) | **`1.0674×`** (`WIN`) | **`4.0101×`** (`3.9863×`) | **`1.0876×`** (`WIN`) | `0.995436` |
| `attn_128k` | `1` | `0.8942` | `0.8921` | `766.5` | `160.1` | `1.0739` | `1.1864` | `7.2737` | **`1.3257×`** (`WIN` / `1.3123×`) | **`1.1038×`** (`WIN`) | **`8.1501×`** (`7.8263×`) | **`1.2011×`** (`WIN`) | `0.995409` |
| `attn_128k` | `2` | `0.9243` | `0.9239` | `743.8` | `154.8` | `1.1166` | `1.2232` | `7.2507` | **`1.3220×`** (`WIN` / `1.2990×`) | **`1.0942×`** (`WIN`) | **`7.8573×`** (`7.5605×`) | **`1.2082×`** (`WIN`) | `0.995458` |
| `attn_128k` | `4` | `0.9650` | `0.9643` | `715.5` | `148.4` | `1.1501` | `1.2587` | `7.3245` | **`1.3037×`** (`WIN` / `1.2875×`) | **`1.0941×`** (`WIN`) | **`7.6071×`** (`7.2842×`) | **`1.1916×`** (`WIN`) | `0.995368` |
| `attn_128k` | `8` | `1.3069` | `1.3061` | `752.3` | `109.1` | `1.4579` | `1.5765` | `7.4331` | `1.2032×` (`TIE` / `1.1341×`) | **`1.0803×`** (`WIN`) | **`5.6879×`** (`5.5198×`) | `1.1138×` (`TIE`) | `0.995505` |
| `attn_128k` | `16` | `1.8524` | `1.8517` | `972.0` | `77.1` | `2.0043` | `2.1124` | `7.6811` | **`1.1390×`** (`WIN` / `1.1211×`) | **`1.0532×`** (`WIN`) | **`4.1487×`** (`4.1036×`) | **`1.0815×`** (`WIN`) | `0.995484` |

#### Suite C — Full Decode Layer (`layer_32k`, `layer_64k`, `layer_128k`, Pre-Attn & Post-Attn RMSNorm + GQA + SwiGLU)

| Suite | `M` | `k4v4` Wall (ms) | `k4v4` Event (ms) | `k4v4` 32L tok/s | `k4v4` 32L mJ/tok | `k4v4` SM Clk (MHz) | `k8v4` Wall (ms) | `e38` Wall (ms) | `fp16` Wall (ms) | `k4v4` vs `e38` (Call / LCB) | `k8v4` vs `e38` (Call) | `k4v4` vs `fp16` (LCB / ClkAdj) | `k4v4` mJ vs `e38` (Call) | Worst `k4v4` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `layer_32k` | `1` | `0.7151` | `0.7148` | `43.7` | `1587.50` | `817.1` | `0.7608` | `0.7880` | `3.8437` | **`1.1020×`** (`WIN` / `1.0959×`) | **`1.0359×`** (`WIN`) | **`5.3757×`** (`5.3156×` / `8.685×`) | `1.0997×` (`TIE`) | `0.996035` |
| `layer_32k` | `2` | `0.8347` | `0.8342` | `74.9` | `915.02` | `779.9` | `0.8801` | `0.8976` | `3.9173` | **`1.0755×`** (`WIN` / `1.0690×`) | `1.0199×` (`TIE`) | **`4.6947×`** (`4.6258×` / `8.349×`) | `1.0417×` (`TIE`) | `0.995950` |
| `layer_32k` | `4` | `0.8584` | `0.8579` | `145.7` | `470.21` | `746.7` | `0.9091` | `0.9406` | `3.9569` | **`1.0956×`** (`WIN` / `1.0868×`) | `1.0347×` (`TIE`) | **`4.6104×`** (`4.5723×` / `8.483×`) | `1.0838×` (`TIE`) | `0.996061` |
| `layer_32k` | `8` | `0.9760` | `0.9747` | `256.2` | `262.32` | `737.2` | `1.0296` | `1.0595` | `4.0528` | **`1.0855×`** (`WIN` / `1.0783×`) | `1.0290×` (`TIE`) | **`4.1532×`** (`4.1007×` / `7.608×`) | **`1.1091×`** (`WIN`) | `0.996193` |
| `layer_32k` | `16` | `1.1589` | `1.1584` | `431.6` | `153.35` | `817.1` | `1.2283` | `1.2630` | `4.1816` | **`1.0898×`** (`WIN` / `1.0860×`) | `1.0284×` (`TIE`) | **`3.6088×`** (`3.5767×` / `5.597×`) | **`1.1647×`** (`WIN`) | `0.996086` |
| `layer_64k` | `1` | `0.9807` | `0.9804` | `31.9` | `2120.13` | `725.3` | `1.0733` | `1.1246` | `5.7368` | **`1.1467×`** (`WIN` / `1.1404×`) | **`1.0477×`** (`WIN`) | **`5.8516×`** (`5.7704×` / `11.321×`) | **`1.1307×`** (`WIN`) | `0.996042` |
| `layer_64k` | `2` | `1.1004` | `1.1000` | `56.8` | `1170.14` | `727.0` | `1.1960` | `1.2587` | `5.7786` | **`1.1437×`** (`WIN` / `1.1307×`) | **`1.0523×`** (`WIN`) | **`5.2512×`** (`5.2373×` / `10.497×`) | **`1.1443×`** (`WIN`) | `0.996176` |
| `layer_64k` | `4` | `1.1347` | `1.1329` | `110.2` | `617.21` | `707.1` | `1.2369` | `1.2755` | `5.8305` | **`1.1239×`** (`WIN` / `1.1127×`) | **`1.0310×`** (`WIN`) | **`5.1383×`** (`5.1163×` / `10.504×`) | `1.1027×` (`TIE`) | `0.996168` |
| `layer_64k` | `8` | `1.3206` | `1.3158` | `189.3` | `357.10` | `726.8` | `1.4365` | `1.5237` | `5.9698` | **`1.1537×`** (`WIN` / `1.1338×`) | `1.0606×` (`TIE`) | **`4.5210×`** (`4.4806×` / `8.896×`) | **`1.1367×`** (`WIN`) | `0.996180` |
| `layer_64k` | `16` | `1.6652` | `1.6646` | `300.3` | `238.15` | `831.2` | `1.7953` | `1.8731` | `6.2377` | **`1.1247×`** (`WIN` / `1.1131×`) | **`1.0432×`** (`WIN`) | **`3.7461×`** (`3.7169×` / `5.927×`) | `1.0590×` (`TIE`) | `0.996236` |
| `layer_128k` | `1` | `1.3562` | `1.3554` | `23.1` | `2934.16` | `796.7` | `1.5362` | `1.6453` | `9.1998` | **`1.2129×`** (`WIN` / `1.2078×`) | **`1.0717×`** (`WIN`) | **`6.7938×`** (`6.6113×` / `13.077×`) | **`1.2283×`** (`WIN`) | `0.996477` |
| `layer_128k` | `2` | `1.5037` | `1.5031` | `41.7` | `1630.08` | `769.9` | `1.6826` | `1.7851` | `9.2913` | **`1.1868×`** (`WIN` / `1.1818×`) | **`1.0603×`** (`WIN`) | **`6.1896×`** (`5.9939×` / `12.449×`) | **`1.2041×`** (`WIN`) | `0.996324` |
| `layer_128k` | `4` | `1.5385` | `1.5378` | `81.6` | `839.97` | `745.5` | `1.7335` | `1.8303` | `9.3666` | **`1.1896×`** (`WIN` / `1.1856×`) | **`1.0557×`** (`WIN`) | **`6.1013×`** (`5.8941×` / `12.634×`) | **`1.1895×`** (`WIN`) | `0.996394` |
| `layer_128k` | `8` | `1.8803` | `1.8754` | `133.5` | `487.88` | `768.0` | `2.0821` | `2.2160` | `9.6339` | **`1.1791×`** (`WIN` / `1.1667×`) | `1.0644×` (`TIE`) | **`5.1328×`** (`4.9796×` / `10.175×`) | **`1.1797×`** (`WIN`) | `0.996381` |
| `layer_128k` | `16` | `2.4990` | `2.4914` | `200.5` | `326.74` | `928.7` | `2.6742` | `2.7980` | `9.9690` | **`1.1189×`** (`WIN` / `1.1077×`) | `1.0459×` (`TIE`) | **`3.9921×`** (`3.9215×` / `6.100×`) | **`1.1899×`** (`WIN`) | `0.996429` |

#### Projected 32-Layer Memory Footprint (`Llama-3-8B`, Reported T4 VRAM `15,360 MiB` = `15.0 GiB`, Headroom `< 14.5 GiB`)

| Context | Arm | Weights (1L) | KV Cache (1L) | Total (1L) | KV Cache (32L) | Projected 32L Total | % of 15,360 MiB VRAM | KV vs FP16 | KV vs E38 | Fits T4? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `32K` | `fp16_gqa_shared` | `416.02 MiB` | `128.00 MiB` | `544.02 MiB` | `4.000 GiB` | `17.000 GiB` | `113.34%` | `1.000×` | `0.508×` | No (OOM) |
| `32K` | `e38_int8_kv` | `107.27 MiB` | `65.00 MiB` | `172.27 MiB` | `2.031 GiB` | `5.383 GiB` | `35.89%` | `1.969×` | `1.000×` | **Yes** |
| `32K` | `e39_k8v4_hybrid` | `107.27 MiB` | `49.50 MiB` | `156.77 MiB` | `1.547 GiB` | `4.899 GiB` | `32.66%` | `2.586×` | `1.313×` | **Yes** |
| `32K` | `e39_k4v4_int4` | `107.27 MiB` | `34.00 MiB` | `141.27 MiB` | `1.062 GiB` | `4.415 GiB` | `29.43%` | `3.765×` | `1.912×` | **Yes** |
| `64K` | `fp16_gqa_shared` | `416.02 MiB` | `256.00 MiB` | `672.02 MiB` | `8.000 GiB` | `21.000 GiB` | `140.00%` | `1.000×` | `0.508×` | No (OOM) |
| `64K` | `e38_int8_kv` | `107.27 MiB` | `130.00 MiB` | `237.27 MiB` | `4.062 GiB` | `7.415 GiB` | `49.43%` | `1.969×` | `1.000×` | **Yes** |
| `64K` | `e39_k8v4_hybrid` | `107.27 MiB` | `99.00 MiB` | `206.27 MiB` | `3.094 GiB` | `6.446 GiB` | `42.97%` | `2.586×` | `1.313×` | **Yes** |
| `64K` | `e39_k4v4_int4` | `107.27 MiB` | `68.00 MiB` | `175.27 MiB` | `2.125 GiB` | `5.477 GiB` | `36.51%` | `3.765×` | `1.912×` | **Yes** |
| `128K` | `fp16_gqa_shared` | `416.02 MiB` | `512.00 MiB` | `928.02 MiB` | `16.000 GiB` | `29.000 GiB` | `193.34%` | `1.000×` | `0.508×` | No (OOM) |
| `128K` | `e38_int8_kv` | `107.27 MiB` | `260.00 MiB` | `367.27 MiB` | `8.125 GiB` | `11.477 GiB` | `76.51%` | `1.969×` | `1.000×` | **Yes** |
| `128K` | `e39_k8v4_hybrid` | `107.27 MiB` | `198.00 MiB` | `305.27 MiB` | `6.188 GiB` | `9.540 GiB` | `63.60%` | `2.586×` | `1.313×` | **Yes** |
| `128K` | `e39_k4v4_int4` | `107.27 MiB` | `136.00 MiB` | `243.27 MiB` | `4.250 GiB` | `7.602 GiB` | `50.68%` | `3.765×` | `1.912×` | **Yes** |

#### E39 Runtime Launch Plan & Spill Verification (`46/46` PTXAS + `30/30` Runtime Kernels Zero Spill)

| Arm | `M` | Attention Kernel | Splits | CTAs | Waves | Layer Launches | Spill-Free |
|---|---:|---|---:|---:|---:|---:|---|
| `e38_int8_kv` | `1` | `e38_int8<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `true` |
| `e38_int8_kv` | `2` | `e38_int8<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `true` |
| `e38_int8_kv` | `4` | `e38_int8<1,4> 3/SM` | `15` | `120` | `1.00` | `9` | `true` |
| `e38_int8_kv` | `8` | `e38_int8<2,2> 3/SM` | `15` | `120` | `1.00` | `9` | `true` |
| `e38_int8_kv` | `16` | `e38_int8<4,1> 2/SM` | `10` | `80` | `1.00` | `9` | `true` |
| `e39_k8v4_hybrid` | `1` | `e39_k8v4<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `true` |
| `e39_k8v4_hybrid` | `2` | `e39_k8v4<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `true` |
| `e39_k8v4_hybrid` | `4` | `e39_k8v4<1,4> 3/SM` | `15` | `120` | `1.00` | `9` | `true` |
| `e39_k8v4_hybrid` | `8` | `e39_k8v4<2,2> 3/SM` | `15` | `120` | `1.00` | `9` | `true` |
| `e39_k8v4_hybrid` | `16` | `e39_k8v4<4,1> 2/SM` | `10` | `80` | `1.00` | `9` | `true` |
| `e39_k4v4_int4` | `1` | `e39_k4v4<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `true` |
| `e39_k4v4_int4` | `2` | `e39_k4v4<1,4> 3/SM` | `15` | `120` | `1.00` | `7` | `true` |
| `e39_k4v4_int4` | `4` | `e39_k4v4<1,4> 3/SM` | `15` | `120` | `1.00` | `9` | `true` |
| `e39_k4v4_int4` | `8` | `e39_k4v4<2,2> 3/SM` | `15` | `120` | `1.00` | `9` | `true` |
| `e39_k4v4_int4` | `16` | `e39_k4v4<4,1> 2/SM` | `10` | `80` | `1.00` | `9` | `true` |

#### E39 Queried Runtime Kernels (`12/12` Zero `local_bytes`)

| Kernel | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM |
|---|---:|---:|---:|---:|
| `e39_k4v4<1,4> 2/SM` | `167` | `16896` | `0` | `3` |
| `e39_k4v4<1,4> 3/SM` | `167` | `16896` | `0` | `3` |
| `e39_k4v4<2,2> 2/SM` | `176` | `16896` | `0` | `2` |
| `e39_k4v4<2,2> 3/SM` | `168` | `16896` | `0` | `3` |
| `e39_k4v4<4,1> 2/SM` | `196` | `16896` | `0` | `2` |
| `e39_k8v4<1,4> 2/SM` | `167` | `16896` | `0` | `3` |
| `e39_k8v4<1,4> 3/SM` | `163` | `16896` | `0` | `3` |
| `e39_k8v4<2,2> 2/SM` | `175` | `16896` | `0` | `2` |
| `e39_k8v4<2,2> 3/SM` | `164` | `16896` | `0` | `3` |
| `e39_k8v4<4,1> 2/SM` | `198` | `16896` | `0` | `2` |
| `e39_sign_fwht128_k4v4_1warp` | `21` | `0` | `0` | `16` |
| `e39_sign_fwht128_k8v4_1warp` | `21` | `0` | `0` | `16` |

---

## 5. Scientific Qualifications, Confounders & Sensitivity Disclosures

All scientific qualifications are disclosed explicitly alongside the verified receipt:

1. **Empirically Observed `~0.995` 4-Bit `V` Fidelity Ceiling & Kernel-vs-Dequant Agreement:** Neither `e39_k8v4_hybrid` nor `e39_k4v4_int4` achieves the strict `>= 0.998` isolated-attention cosine tier (`passes_strict_near_lossless_0998: false` for both), reflecting the **empirically observed `~0.995` fidelity ceiling for per-token-head `g = 128` uniform 4-bit `V`**. All `8/8` head-0 `kernel_vs_dequant_fp32_h0` checks pass (`cos = 1.000000`, `max_abs_err <= 0.001013`, **`rel_l2 <= 0.000327`**, exact max `0.00032623`), showing close agreement between the CUDA kernels and dequantized FP32 reference on the tested 4-distribution suite rather than bit-exact equality (receipt floats are serialized at 6 significant digits `%.6g`).
2. **Exact 128K Footprint Percentage & Observed Top-8 Attention Mass:** At `L = 131,072` (`128K`), `e39_k4v4_int4` requires **`7.602 GiB`** projected 32-layer memory (`4.250 GiB` KV + `3.352 GiB` W4), which is **`50.68%` of reported `15,360 MiB` (`15.0 GiB`) Tesla T4 VRAM** (fitting within the `< 14.5 GiB` memory budget with `~7.4 GiB` spare vs `29.000 GiB` FP16-GQA OOM). Observed pre-timing `top8_softmax_mass` spans **`90.6–94.2%`** at 32K (`0.906454–0.942363`), **`83.7–88.7%`** at 64K (`0.837135–0.887192`), and **`73.2–80.7%`** at 128K (`0.731722–0.807244`).
3. **Honest `attn_128k M = 8` `TIE` vs E38 & 6-Block / 3-Seed Sensitivity Bounds:** At `attn_128k M = 8`, `e39_k4v4_int4` vs `e38_int8_kv` runs `1.2032×` faster (`1.2035×` event; 95% LCB `1.1341×`, `3/3` seeds `> 1.0×`), yet classifies as **`TIE`** because one intra-seed forward-vs-reverse block clock drift inflated `noise_margin` to `24.27%`. Across all `360` primary cells, max 6-block unweighted vs 3-seed iteration-weighted geomean discrepancy is **`1.1314%`** (at `attn_128k M = 8 e39_k4v4_int4 vs fp16_gqa_shared wall_ms`). Strictly conservative floor-rounded lower bounds (strictly `<=` exact unrounded minima) confirm all headline wins survive sensitivity checks:
   - `e39_k4v4_int4` vs `fp16_gqa_shared` (`90/90 WIN`): 6-block bootstrap LCB95 **`>= 3.38142×`**, exact 27-resample 3-seed bootstrap **`>= 3.39934×`**, paired 3-seed Student-`t` CI95 lo **`>= 2.80831×`**, raw NVML counter deltas **`30/30 WIN`**.
   - `e39_k8v4_hybrid` vs `fp16_gqa_shared` (`90/90 WIN`): 6-block LCB95 **`>= 3.36003×`**, 27-resample 3-seed bootstrap **`>= 3.35531×`**, 3-seed Student-`t` **`>= 3.15373×`**, raw NVML counter deltas **`30/30 WIN`**.
   - `e39_k4v4_int4` vs `e38_int8_kv` full-layer latency (`30/30 WIN`): 6-block LCB95 **`>= 1.06895×`**, 27-resample 3-seed bootstrap **`>= 1.06936×`**, 3-seed Student-`t` **`>= 1.05236×`**.
   - `e39_k4v4_int4` vs `e38_int8_kv` winning attention latency (`28/30 WIN`): 6-block LCB95 **`>= 1.11505×`**, 27-resample 3-seed bootstrap **`>= 1.11408×`**, 3-seed Student-`t` **`>= 1.04784×`**.
4. **70.0 W Power-Cap Regime, Single-Block Sync Jitter, Spill Gate Mitigation & Single-Layer Scope:** Burn-in progressed **`45°C → 57°C`** over `30.0988 s` (`burn_in.reached_steady_temperature: false`), timed measurement spanned **`57°C → 85°C`** with `707/720` `70.0 W` `sw_power_cap` blocks and `0/720` thermal throttles (`fleet_watt_credit_w: 0.0`). Halving KV DRAM traffic lowers DRAM power draw and frees power-cap headroom for higher SM clocks on `K4V4` (`647–1025 MHz` vs `510–912 MHz` E38 and `1255–1589 MHz` FP16-GQA); `SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz` is strictly secondary and excluded from headline verdicts. All `360/360` trials pass `wall_vs_event_gap_pct <= 2.0%` (max `1.839928%`, max E39 `0.981034%`), while `6/720` individual blocks (`5` `fp16_gqa_shared`, `1` `e38_int8_kv`, `0` E39) experienced transient `2.22%–3.64%` host sync jitter that averaged below `1.84%` across paired blocks. The frozen script's `build_so()` uses default-0 dict lookups when summing PTXAS spills; the standalone validator closes this weakness by pinning all **`46/46`** PTXAS symbols and **`30/30`** queried runtime kernels with zero default-0 fallbacks. Finally, `32L` tok/s, mJ/tok, and footprint extrapolate one synthetic layer `× 32` and omit RoPE, token embedding, LM head, sampling, draft-model latency, and KV-cache append/paging.

---

## 6. Offline Verification Commands

Run from the repository root (standard library only; zero GPU, zero network):

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Independently re-derive all 720 blocks, 360+ paired cells, 40 scaling rows, and 46/46 + 30/30 zero spills (with -O)
python3 -B -O src/silicon_research/e39_fwht_int4_kv_128k_validator.py --archived --format markdown
python3 -B -O src/silicon_research/e39_fwht_int4_kv_128k_validator.py --archived --format summary

# 3. Run the bundled benchmark script's CPU-only mathematical self-test (KV4 tile bijection, swizzle, SignFWHT128, algebra, decide)
python3 -B 11_colab_t4_signfwht_int4_kv_128k_e39/scripts/e39_fwht_int4_kv_and_128k_t4.py --self-test

# 4. Run the full test suite with and without assertions stripped from non-test code
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -q
python3 -B -O -m pytest -p no:cacheprovider -q
```

The validator exits `0` on `PASS`, `1` on `HOLD`, and `2` on any malformed, tampered, or internally contradictory receipt/script input, locked `--archived`/`--pinned` override attempt, or undeliverable stdout.

Manifest-only check (zero `assert` statements; `python3 -B -O`-safe), run from inside `11_colab_t4_signfwht_int4_kv_128k_e39/`:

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
    "e39_fwht_int4_kv_and_128k_t4_receipt.json",
}
expected_script_path = "scripts/e39_fwht_int4_kv_and_128k_t4.py"
expected_analyzer_path = "src/silicon_research/e39_fwht_int4_kv_128k_validator.py"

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
if data.get("verdict") != "E39_K4V4_FULL_WIN":
    raise SystemExit(f"unexpected receipt verdict: {data.get('verdict')!r}")

summary = data.get("summary")
if not isinstance(summary, dict):
    raise SystemExit("receipt summary missing")
k4_layer_wins = 0
k4_attn_wins = 0
fp16_wins = 0
suites = ("attn_32k", "attn_64k", "attn_128k", "layer_32k", "layer_64k", "layer_128k")
for suite in suites:
    by_m = summary.get(suite)
    if not isinstance(by_m, dict):
        raise SystemExit(f"summary missing suite {suite}")
    for m_key in ("1", "2", "4", "8", "16"):
        comps = (by_m.get(m_key) or {}).get("comparisons")
        if not isinstance(comps, dict):
            raise SystemExit(f"summary.{suite}.{m_key}.comparisons missing")
        for cand in ("e39_k4v4_int4", "e39_k8v4_hybrid"):
            cmap = comps.get(cand)
            if not isinstance(cmap, dict):
                raise SystemExit(f"missing candidate {cand} at {suite} M={m_key}")
            for metric in ("wall_ms", "event_ms", "mj_per_tok_32L"):
                cell_fp = (cmap.get("fp16_gqa_shared") or {}).get(metric)
                if not isinstance(cell_fp, dict) or cell_fp.get("call") != "WIN":
                    raise SystemExit(f"non-win vs fp16 at {suite} M={m_key} {cand} {metric}")
                fp16_wins += 1
            for metric in ("wall_ms", "event_ms"):
                cell_e38 = (cmap.get("e38_int8_kv") or {}).get(metric)
                if not isinstance(cell_e38, dict):
                    raise SystemExit(f"missing e38 cell at {suite} M={m_key} {cand} {metric}")
                call = cell_e38.get("call")
                if call not in ("WIN", "TIE"):
                    raise SystemExit(f"loss vs e38_int8_kv at {suite} M={m_key} {cand} {metric}: {call!r}")
                if cand == "e39_k4v4_int4" and call == "WIN":
                    if suite.startswith("layer_"):
                        k4_layer_wins += 1
                    else:
                        k4_attn_wins += 1
if fp16_wins != 180:
    raise SystemExit(f"expected 180/180 FP16 wins across K4V4+K8V4, got {fp16_wins}")
if k4_layer_wins != 30:
    raise SystemExit(f"expected 30/30 K4V4 full-layer wins vs E38, got {k4_layer_wins}")
if k4_attn_wins != 28:
    raise SystemExit(f"expected 28/30 K4V4 attn wins vs E38, got {k4_attn_wins}")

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

print("OK: Bundle 11 (1/1 receipt + self-seal + 30/30 layer & 28/30 attn K4V4 wins vs E38 + 180/180 FP16 wins + benchmark script + analyzer) verified.")
EOF
```
