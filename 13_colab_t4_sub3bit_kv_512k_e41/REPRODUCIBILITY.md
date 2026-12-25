# Bundle 13 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) SILICON E41 Half-Million-Token (`512K`) Sub-3-Bit Unbiased-IP KV Cache & Live 32-Layer Decode (`E41_512K_SUB3BIT_FRONTIER_BREAKTHROUGH`)

- **Evidence class:** `MEASURED_CLOUD_HARDWARE` (self-verifying SHA-256 JSON receipt + verbatim CUDA/PyTorch benchmark harness + pure-stdlib zero-assert validator)
- **Headline verdict:** `E41_512K_SUB3BIT_FRONTIER_BREAKTHROUGH` (`simulation_only: false`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false` during offline validation)
- **Measured window (UTC):** `2026-12-25T18:44:36Z` → `2026-12-25T18:52:45Z`
- **Experimental scope:** `3` seeds (`42, 137, 2026`) × `3` context lengths (`128K, 256K, 512K`) × `80` randomized forward+reverse interleaved blocks = **`720` blocks**, **`360` arm trials**, **`110,119` timed iterations** (`360` primary + `120` secondary + `90` direct `e41_k2v2_vs_e41_k2v3` paired cells, `40` context-scaling rows, `4`-distribution stress suite + `3` mechanistic ablations), followed by a separate physical 32-layer `512K` (`L = 524,288`) synthetic-residency allocation & execution block (`run_live_512k_32layer_t4_proof`).

> **Scope note:** No production deployment approval and **0.0 W** fleet watt credit are claimed. Offline validation verifies internal canonical receipt consistency (`receipt_sha256`), AST-extracted `CUDA_SRC` pinning, zero-spill compilation and runtime kernel facts, and bottom-up arithmetic recomputation — not cryptographic GPU execution attestation.

---

## 1. Bundled Hardware Receipt, Benchmark Script & Validator

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| [`receipts/e41_sub3bit_kv_and_512k_t4_receipt.json`](./receipts/e41_sub3bit_kv_and_512k_t4_receipt.json) | `1,604,182` | `c3c51dba983d59c7b3e25669216b62443b7ad59e641125e2693d2a7eb44ef58d` | Verbatim live Tesla T4 receipt (`receipt_sha256`: `a24b63e6d0f3813c8b230c251c70385a8989f5afe4be79829de84f583f5b4906`) |
| [`scripts/e41_sub3bit_kv_and_512k_t4.py`](./scripts/e41_sub3bit_kv_and_512k_t4.py) | `261,238` | `a193d0bcaf1427f0fa77a38af33a941dffbf8e835a040de293e1518980c3a38c` | Verbatim CUDA/PyTorch benchmark harness (`CUDA_SRC` SHA-256: `1bb99856d47366932f99893f99d8fd9dc3c81caa916a2403faf89f3ff8d35db6`) + CPU `--self-test` |
| [`../src/silicon_research/e41_sub3bit_512k_validator.py`](../src/silicon_research/e41_sub3bit_512k_validator.py) | `259,442` | `aeda1a12ed2985c62768ce240cce9097049d6ad3296956d3052bec3f88bfd6da` | Pure-stdlib, `mypy --strict`, zero-`assert` offline validator with dynamic telemetry caveats & locked `--archived`/`--pinned` CLI |

Both the receipt and benchmark script are preserved **byte-for-byte** (not reformatted post-capture) so `script_sha256`, `CUDA_SRC` SHA-256, and `receipt_sha256` match cleanly.

---

## 2. Hardware, Software, MMSE Geometry & Prior-Art Context

### 2.1 Recorded Hardware & Software Conditions

- **GPU:** NVIDIA Tesla T4 (Turing `sm_75`, compute capability `[7, 5]`, `40` SMs, `70.0 W` board TDP limit, irreversible UUID prefix `19bb92ac`).
- **VRAM Accounting:** NVML reports **`15,360 MiB` (`15.0 GiB`) total VRAM** in this receipt; typical usable ECC CUDA/driver budget on Tesla T4 is **`TESLA_T4_USABLE_VRAM_MIB = 15,095.1 MiB` (`14.7413 GiB`)** (consistent with Bundle 01's `15,095.06 MiB` measured usable T4 VRAM). All 32-layer memory tables and the live residency proof **exclude untied FP16 `embed_tokens` + `lm_head`** (`128,256 × 4,096 × 2 B` each = `1,002.0 MiB` each / **`2,004 MiB` = `1.957 GiB`** total).
- **Software Stack:** Driver `580.82.07`, CUDA `13.0`, NVCC `V13.0.88` (`-O3 --use_fast_math -arch=sm_75 --ptxas-options=-v`, `12.659 s` build), PyTorch `2.14.1+cu130`, Python `3.13.18`, energy source `nvml_total_energy_counter` (`counter_probe: "advanced 68901 mJ in 1.00 s of load"`, `is_fallback: false`).
- **Model Shape:** Llama-3-8B GQA decode layer (`d_model = 4096`, `h_q = 32`, `h_kv = 8`, `head_dim = 128`, `d_ff = 14336`, `rms_eps = 1e-5`, `N_LAYERS = 32`), including pre-attention and post-attention RMSNorm, excluding RoPE, embeddings, LM head, sampling, draft-model cost, and KV-cache append.
- **Rotation & Quantization Constants:**
  - `rademacher_mask_u32`: `['0xfdb90a4', '0xc10ce303', '0x9f83877a', '0xade3df97']` from `SHA-256("SILICON-E39-RADEMACHER-128")`.
  - Optimal symmetric `N(0,1)` mid-riser step constants: `delta_2bit = 0.9957`, `delta_3bit = 0.586`.

### 2.2 Exact MMSE Geometry vs Unbiased-IP Key Scaling

Under standard MMSE quantization (`s_MMSE = <k, u> / ||u||^2`), letting `rho = cos(theta) = <k, u> / (||k|| ||u||)` (`ρ = cos(θ)`) denote the cosine between key vector `k` and quantized direction `u`:
- The **norm ratio** is `||s_MMSE u|| / ||k|| = cos(theta) = rho` (`cos(θ) = ρ`).
- The **squared-norm / aligned-logit ratio** is `||s_MMSE u||^2 / ||k||^2 = <k, s_MMSE u> / ||k||^2 = cos^2(theta) = rho^2` (`cos²(θ) = ρ²`).

Replacing the single per-row FP16 key scale with unbiased-IP scaling (`s_K = ||k||^2 / <k, u> = s_MMSE / rho^2`) preserves inner products **strictly along the aligned direction (`q || k`) before FP16 scale rounding** (`err_unbiased_ip_needle = 0.0` in `--self-test`), cutting needle softmax L1 error by **`89.80×`** on `needle_sharp` (`0.003770` vs `0.338527`) and **`44.91×`** on `llama_outlier_needle` (`0.006137` vs `0.275625`). The tradeoff is norm inflation `||s_K u|| = ||k|| / rho`, yielding a **`1/rho` (`1/ρ`) RMS isotropic-query variance tradeoff** (`1/rho^2` in variance).

### 2.3 Prior-Art Context

E41 builds on the line of randomized-rotation and quantized inner-product / KV-cache methods including **EDEN (ICML 2022)**, **RaBitQ (SIGMOD 2024)**, **RaBitQCache (Li et al., ICML 2026)**, and **TurboQuant (Zandieh et al., 2025)**. Within that line, E41 specializes randomized `SignFWHT128` (`R = D · H_128`) for Turing `sm_75` decode using unbiased-IP symmetric 2-bit `K` (`34 B/head`) paired with either contiguous tiled `2+1` `lop3.b32` 3-bit `V` (`50 B/head`, `84 B/kv` = `2.625` bits/elem) or pure `lop3.b32` 2-bit `V` (`34 B/head`, `68 B/kv` = `2.125` bits/elem), unpacking into conflict-free swizzled `16,640 B` SMEM with zero register spills.

---

## 3. Pre-Registered Protocol, Tally Unit, Controls & Exact Bounds

- **Four Compared Arms (Same Process, Shared Seeded Inputs):** `e40_k4v6_pack` (`168 B/kv`, `5.250` bits/elem), `e39_k4v4_g128` (`136 B/kv`, `4.250` bits/elem), `e41_k2v3_pack` (`84 B/kv`, `2.625` bits/elem), `e41_k2v2_pack` (`68 B/kv`, `2.125` bits/elem).
- **Throughput Lead & `M=16` Shared-Prefix Definition:** Single-stream **`M = 1`** `512K` throughput is **`8.57 tok/s`** (`e41_k2v3_pack`) and **`9.51 tok/s`** (`e41_k2v2_pack`) projected 32L (1 layer × 32, without RoPE or KV append) in the 720-block benchmark, and `9.35` / `10.20 tok/s` live 32L synthetic-residency. **`M = 16`** throughput — `65.60 tok/s` (`e41_k2v3_pack`) and `68.21 tok/s` (`e41_k2v2_pack`) projected 32L (1 layer × 32, without RoPE or KV append) in the 720-block benchmark, and `72.49` / `79.84 tok/s` live 32L synthetic-residency — explicitly measures **16 queries reading one shared KV cache (shared-prefix / speculative verification, not 16 independent conversations)**.
- **Win/Loss Tally Unit:** Headline **`240/240`** latency wins count **`120` unique `(suite, context, M, pair)` configs × `2` timing metrics (`wall_ms` & `event_ms`) from the same measured blocks (not independent replicates)**; **`60/60`** direct `e41_k2v2_pack` vs `e41_k2v3_pack` wins count **`30` unique configs × `2` timing metrics** from the same measured blocks. Each per-pair `30/30` suite tally is `15` unique configs (`3` contexts × `5` query counts `M`) × `2` timing metrics. `SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz` is excluded from headline verdicts.
- **Pre-Timing Gates & Positive/Negative Controls:**
  - `360/360` pre-timing arm checks passed; observed `top8_softmax_mass` spans **`0.731722–0.807244`** (`128K`), **`0.577060–0.706381`** (`256K`), and **`0.407764–0.572629`** (`512K`).
  - Positive controls (`pass: true`): `128/128` W4 LOP3 (`0/128` wrong bias), `64/64` I2 `lop3.b32` unpack (`0/64` wrong bias), `128/128` V3 `2+1` `lop3.b32` unpack (`0/128` wrong bias), `4096/4096` I2 tiled bijection, `4096/4096` V3 `2+1` tiled bijection, `e41_k2_unb` & `e41_v3_mmse` exact `cos 1.0` (`0.0` abs err) vs pure-PyTorch reference, Hadamard/SignHadamard orthogonality `5.96046e-08`, and 1-warp `SignFWHT128` Q (`1.000000`) / K2 (`0.939858`) / V3 (`0.983009`) / V2 (`0.942447`).
  - **`90/90` negative controls rejected** (`3` seeds × `5` `M` × `6` fault modes across `128K/256K/512K`), including **`15/15` `V3` `hi1` bitplane-only corruption** (leaving `lo2` intact — confirming the 3rd bitplane is live in CUDA execution).
  - **`16/16` `kernel_vs_dequant_fp32_h0` equivalence checks passed:** rounded cosine **`1.0000`** (`1.000000` rounded at 6 significant digits `%.6g`), conservative bounds **`rel_l2 <= 0.000327`** (exact max **`0.00032623`**) and **`max_abs_err <= 0.000995`** (exact max **`0.000994205`**).
- **Exact `65/65` PTXAS + `36/36` Runtime Zero-Spill Breakdown (Zero Default-0 Fallbacks):**
  - All **`65/65`** PTXAS symbols report explicit integer `0` for `stack_bytes`, `spill_store_bytes`, and `spill_load_bytes`: **`64` namespace-mangled symbols** (`e37=5`, `e38=10`, `e39=7`, `e40=7`, `e41=35`) plus **`1` global-namespace kernel** (`reduce_splitk_attn_fp16_kernel`, mangled `_Z30reduce_splitk_attn_fp16_kernelPKfS0_S0_P6__halfi`).
  - All **`36/36`** queried runtime kernels (`e39_k4v4_attn=5`, `e40_k4v6_attn=5`, `e41_k2v3_attn=5`, `e41_k2v2_attn=5`, `layer=16`) report explicit integer `0` for `local_bytes`.

---

## 4. Complete Measured Results (Generated by `e41_sub3bit_512k_validator.py --archived --format markdown`)

#### Suite A — 4-Distribution Real-GPU Stress Suite & 3 Mechanistic Ablations (`L = 32,768`, `M = 4`, vs Exact FP32 Attention)

| Distribution (`top8` mass) | Variant | Cosine | Rel L2 | Max Abs Err | Max Logit Err (H0) | Softmax L1 (H0) | Kernel vs Deq FP32 (H0 Rel L2 / Abs) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gaussian_uniform` (`0.0004`) | `e39_k4v4_g128` | `0.995024` | `0.099856` | `0.000956` | `0.057704` | `0.008041` | `cos 1.000000` (`0.00032623` / `4.45824e-06`) |
| `gaussian_uniform` (`0.0004`) | `e40_k4v6_pack` | `0.999680` | `0.025297` | `0.000261` | `0.057704` | `0.008041` | `cos 1.000000` (`0.000301872` / `4.39771e-06`) |
| `gaussian_uniform` (`0.0004`) | `e41_k2v3_pack` | `0.982065` | `0.188560` | `0.001844` | `0.206671` | `0.029407` | `cos 1.000000` (`0.000283579` / `3.60142e-06`) |
| `gaussian_uniform` (`0.0004`) | `e41_k2v2_pack` | `0.941057` | `0.338404` | `0.004370` | `0.206671` | `0.029407` | `cos 1.000000` (`0.00027481` / `3.0119e-06`) |
| `gaussian_uniform` (`0.0004`) | `ablation_norot_k2v3` | `0.980239` | `0.197817` | `0.002202` | `0.185694` | `0.029400` | — |
| `gaussian_uniform` (`0.0004`) | `ablation_minmax_k2v3` | `0.972563` | `0.240380` | `0.002599` | `0.318283` | `0.044246` | — |
| `gaussian_uniform` (`0.0004`) | `ablation_mmse_k2v3` | `0.982051` | `0.188628` | `0.001842` | `0.188160` | `0.027706` | — |
| `needle_sharp` (`0.9280`) | `e39_k4v4_g128` | `0.995381` | `0.096324` | `0.223844` | `0.296966` | `0.013027` | `cos 1.000000` (`0.000206253` / `0.000528574`) |
| `needle_sharp` (`0.9280`) | `e40_k4v6_pack` | `0.999690` | `0.024893` | `0.060914` | `0.296966` | `0.013027` | `cos 1.000000` (`0.000207787` / `0.000537157`) |
| `needle_sharp` (`0.9280`) | `e41_k2v3_pack` | `0.982858` | `0.184445` | `0.522728` | `1.214150` | `0.003770` | `cos 1.000000` (`0.000208636` / `0.000485301`) |
| `needle_sharp` (`0.9280`) | `e41_k2v2_pack` | `0.943176` | `0.332372` | `0.827633` | `1.214150` | `0.003770` | `cos 1.000000` (`0.000198491` / `0.00051403`) |
| `needle_sharp` (`0.9280`) | `ablation_norot_k2v3` | `0.982667` | `0.185389` | `1.073270` | `1.115470` | `0.003804` | — |
| `needle_sharp` (`0.9280`) | `ablation_minmax_k2v3` | `0.973726` | `0.233749` | `0.534680` | `1.992710` | `0.079674` | — |
| `needle_sharp` (`0.9280`) | `ablation_mmse_k2v3` | `0.974807` | `0.281900` | `0.952072` | `2.216770` | `0.338527` | — |
| `llama_outlier_needle` (`0.9327`) | `e39_k4v4_g128` | `0.995565` | `0.094635` | `0.259938` | `0.355242` | `0.011274` | `cos 1.000000` (`0.000206994` / `0.000474453`) |
| `llama_outlier_needle` (`0.9327`) | `e40_k4v6_pack` | `0.999709` | `0.024120` | `0.057929` | `0.355242` | `0.011274` | `cos 1.000000` (`0.000217551` / `0.000535846`) |
| `llama_outlier_needle` (`0.9327`) | `e41_k2v3_pack` | `0.983325` | `0.181882` | `0.412278` | `1.447090` | `0.006137` | `cos 1.000000` (`0.000205427` / `0.000486135`) |
| `llama_outlier_needle` (`0.9327`) | `e41_k2v2_pack` | `0.944844` | `0.327648` | `0.853020` | `1.447090` | `0.006137` | `cos 1.000000` (`0.00020635` / `0.000486016`) |
| `llama_outlier_needle` (`0.9327`) | `ablation_norot_k2v3` | `0.983370` | `0.181643` | `0.874935` | `2.346710` | `0.015702` | — |
| `llama_outlier_needle` (`0.9327`) | `ablation_minmax_k2v3` | `0.974940` | `0.230449` | `0.628331` | `2.298390` | `0.056577` | — |
| `llama_outlier_needle` (`0.9327`) | `ablation_mmse_k2v3` | `0.976319` | `0.257274` | `0.784808` | `2.470580` | `0.275625` | — |
| `llama_hard_competing_needles` (`0.9974`) | `e39_k4v4_g128` | `0.993967` | `0.110448` | `0.465683` | `0.654398` | `0.044761` | `cos 1.000000` (`0.000209955` / `0.00096941`) |
| `llama_hard_competing_needles` (`0.9974`) | `e40_k4v6_pack` | `0.998372` | `0.057146` | `0.356319` | `0.654398` | `0.044761` | `cos 1.000000` (`0.000212249` / `0.000994205`) |
| `llama_hard_competing_needles` (`0.9974`) | `e41_k2v3_pack` | `0.981792` | `0.189967` | `0.701323` | `2.046080` | `0.042112` | `cos 1.000000` (`0.000204224` / `0.000909567`) |
| `llama_hard_competing_needles` (`0.9974`) | `e41_k2v2_pack` | `0.943548` | `0.331280` | `1.135110` | `2.046080` | `0.042112` | `cos 1.000000` (`0.000207857` / `0.000926733`) |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_norot_k2v3` | `0.981174` | `0.193716` | `1.630320` | `7.723970` | `0.065187` | — |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_minmax_k2v3` | `0.969459` | `0.254671` | `1.127390` | `2.648850` | `0.061248` | — |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_mmse_k2v3` | `0.978910` | `0.205029` | `0.759332` | `3.395560` | `0.095809` | — |

#### Suite B — Attention Isolation (`attn_128k`, `attn_256k`, `attn_512k`)

| Suite | `M` | `k2v3` Wall (ms) | `k2v3` Event (ms) | `k2v3` SM Clk (MHz) | `k2v3` Eff GB/s | `k2v2` Wall (ms) | `k4v4` Wall (ms) | `k4v6` Wall (ms) | `k2v3` vs `k4v6` (Call / LCB) | `k2v3` vs `k4v4` (Call) | `k2v2` vs `k4v6` (Call) | Worst `k2v3` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `attn_128k` | `1` | `0.7966` | `0.7955` | `799.1` | `110.6` | `0.7090` | `0.8707` | `0.9977` | `1.2525x` (`WIN` / `1.2430x`) | `1.0931x` (`WIN`) | `1.4071x` (`WIN`) | `0.983801` |
| `attn_128k` | `2` | `0.8289` | `0.8286` | `768.4` | `106.3` | `0.7231` | `0.9004` | `1.0259` | `1.2377x` (`WIN` / `1.2290x`) | `1.0863x` (`WIN`) | `1.4188x` (`WIN`) | `0.984141` |
| `attn_128k` | `4` | `0.8541` | `0.8527` | `749.0` | `103.1` | `0.7488` | `0.9297` | `1.0738` | `1.2572x` (`WIN` / `1.2531x`) | `1.0885x` (`WIN`) | `1.4339x` (`WIN`) | `0.983984` |
| `attn_128k` | `8` | `1.1288` | `1.1284` | `777.4` | `78.0` | `1.0347` | `1.2245` | `1.3589` | `1.2038x` (`WIN` / `1.1977x`) | `1.0847x` (`WIN`) | `1.3133x` (`WIN`) | `0.984122` |
| `attn_128k` | `16` | `1.7672` | `1.7665` | `913.0` | `49.8` | `1.6816` | `1.9294` | `2.0131` | `1.1391x` (`WIN` / `1.1292x`) | `1.0918x` (`WIN`) | `1.1972x` (`WIN`) | `0.984276` |
| `attn_256k` | `1` | `1.5957` | `1.5950` | `783.5` | `110.4` | `1.4039` | `1.7282` | `1.9951` | `1.2503x` (`WIN` / `1.2357x`) | `1.0831x` (`WIN`) | `1.4212x` (`WIN`) | `0.985248` |
| `attn_256k` | `2` | `1.6600` | `1.6594` | `755.1` | `106.1` | `1.4315` | `1.7955` | `2.0678` | `1.2456x` (`WIN` / `1.2407x`) | `1.0816x` (`WIN`) | `1.4445x` (`WIN`) | `0.985287` |
| `attn_256k` | `4` | `1.6907` | `1.6897` | `739.6` | `104.2` | `1.4698` | `1.8455` | `2.1034` | `1.2442x` (`WIN` / `1.2294x`) | `1.0916x` (`WIN`) | `1.4310x` (`WIN`) | `0.985333` |
| `attn_256k` | `8` | `2.2487` | `2.2478` | `775.0` | `78.3` | `2.0264` | `2.4005` | `2.7011` | `1.2012x` (`WIN` / `1.1954x`) | `1.0675x` (`WIN`) | `1.3329x` (`WIN`) | `0.985400` |
| `attn_256k` | `16` | `3.5115` | `3.5101` | `912.1` | `50.2` | `3.3569` | `3.8425` | `4.0077` | `1.1413x` (`WIN` / `1.1334x`) | `1.0942x` (`WIN`) | `1.1939x` (`WIN`) | `0.985370` |
| `attn_512k` | `1` | `3.1952` | `3.1910` | `774.7` | `110.3` | `2.8079` | `3.4823` | `4.0080` | `1.2544x` (`WIN` / `1.2476x`) | `1.0899x` (`WIN`) | `1.4274x` (`WIN`) | `0.987765` |
| `attn_512k` | `2` | `3.2981` | `3.2968` | `752.9` | `106.8` | `2.8479` | `3.5742` | `4.1313` | `1.2526x` (`WIN` / `1.2477x`) | `1.0837x` (`WIN`) | `1.4506x` (`WIN`) | `0.987719` |
| `attn_512k` | `4` | `3.3555` | `3.3446` | `736.2` | `105.0` | `2.9079` | `3.6696` | `4.2036` | `1.2527x` (`WIN` / `1.2440x`) | `1.0936x` (`WIN`) | `1.4456x` (`WIN`) | `0.987424` |
| `attn_512k` | `8` | `4.4726` | `4.4666` | `772.6` | `78.8` | `4.0367` | `4.8326` | `5.3662` | `1.1998x` (`WIN` / `1.1882x`) | `1.0805x` (`WIN`) | `1.3293x` (`WIN`) | `0.987780` |
| `attn_512k` | `16` | `7.0672` | `7.0495` | `907.2` | `49.9` | `6.6812` | `7.6548` | `8.0006` | `1.1321x` (`WIN` / `1.1256x`) | `1.0831x` (`WIN`) | `1.1975x` (`WIN`) | `0.987555` |

#### Suite C — Full Decode Layer (`layer_128k`, `layer_256k`, `layer_512k`, Pre-Attn & Post-Attn RMSNorm + GQA + SwiGLU)

| Suite | `M` | `k2v3` Wall (ms) | `k2v3` Event (ms) | `k2v3` 32L tok/s | `k2v3` 32L mJ/tok | `k2v3` SM Clk (MHz) | `k2v2` Wall (ms / tok/s) | `k4v4` Wall (ms) | `k4v6` Wall (ms) | `k2v3` vs `k4v6` (Call / LCB) | `k2v3` vs `k4v4` (Call) | `k2v2` vs `k4v6` (Call) | `k2v3` mJ vs `k4v6` (Call) | Worst `k2v3` Cos |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|---:|
| `layer_128k` | `1` | `1.2508` | `1.2504` | `24.98` | `2885.06` | `832.9` | `1.1910` (`26.24`) | `1.3304` | `1.4506` | `1.1597x` (`WIN` / `1.1551x`) | `1.0636x` (`WIN`) | `1.2180x` (`WIN`) | `1.2947x` (`TIE`) | `0.995012` |
| `layer_128k` | `2` | `1.3783` | `1.3771` | `45.34` | `1597.90` | `805.1` | `1.2865` (`48.58`) | `1.4551` | `1.5946` | `1.1568x` (`WIN` / `1.1480x`) | `1.0557x` (`WIN`) | `1.2394x` (`WIN`) | `1.0926x` (`TIE`) | `0.994875` |
| `layer_128k` | `4` | `1.4197` | `1.4173` | `88.05` | `781.15` | `768.5` | `1.3126` (`95.23`) | `1.5036` | `1.6439` | `1.1579x` (`WIN` / `1.1512x`) | `1.0591x` (`WIN`) | `1.2524x` (`WIN`) | `1.1561x` (`TIE`) | `0.995070` |
| `layer_128k` | `8` | `1.7516` | `1.7510` | `142.73` | `523.56` | `764.6` | `1.6475` (`151.76`) | `1.8250` | `1.9727` | `1.1262x` (`WIN` / `1.1197x`) | `1.0419x` (`WIN`) | `1.1974x` (`WIN`) | `1.0499x` (`TIE`) | `0.995003` |
| `layer_128k` | `16` | `2.3811` | `2.3802` | `209.99` | `319.51` | `887.2` | `2.3185` (`215.66`) | `2.5653` | `2.6284` | `1.1039x` (`WIN` / `1.0996x`) | `1.0773x` (`WIN`) | `1.1337x` (`WIN`) | `1.1637x` (`WIN`) | `0.995065` |
| `layer_256k` | `1` | `2.0572` | `2.0512` | `15.19` | `5120.52` | `806.0` | `1.8912` (`16.52`) | `2.1780` | `2.4638` | `1.1976x` (`WIN` / `1.1902x`) | `1.0587x` (`WIN`) | `1.3027x` (`WIN`) | `1.0798x` (`TIE`) | `0.995570` |
| `layer_256k` | `2` | `2.1939` | `2.1891` | `28.49` | `2615.12` | `780.1` | `1.9955` (`31.32`) | `2.3440` | `2.6053` | `1.1875x` (`WIN` / `1.1811x`) | `1.0684x` (`WIN`) | `1.3056x` (`WIN`) | `1.1561x` (`TIE`) | `0.995432` |
| `layer_256k` | `4` | `2.2578` | `2.2570` | `55.37` | `1269.85` | `750.7` | `2.0541` (`60.85`) | `2.4502` | `2.6812` | `1.1875x` (`WIN` / `1.1827x`) | `1.0852x` (`WIN`) | `1.3053x` (`WIN`) | `1.1882x` (`WIN`) | `0.995605` |
| `layer_256k` | `8` | `2.8607` | `2.8590` | `87.39` | `852.48` | `768.2` | `2.6200` (`95.42`) | `3.0313` | `3.3495` | `1.1709x` (`WIN` / `1.1629x`) | `1.0597x` (`WIN`) | `1.2784x` (`WIN`) | `1.0863x` (`TIE`) | `0.995733` |
| `layer_256k` | `16` | `4.1017` | `4.1001` | `121.90` | `566.74` | `889.0` | `3.9834` (`125.52`) | `4.4452` | `4.6211` | `1.1267x` (`WIN` / `1.1180x`) | `1.0837x` (`WIN`) | `1.1601x` (`WIN`) | `1.1446x` (`TIE`) | `0.995654` |
| `layer_512k` | `1` | `3.6471` | `3.6458` | `8.57` | `8331.17` | `784.6` | `3.2854` (`9.51`) | `3.9383` | `4.4526` | `1.2209x` (`WIN` / `1.2176x`) | `1.0798x` (`WIN`) | `1.3553x` (`WIN`) | `1.2846x` (`TIE`) | `0.996296` |
| `layer_512k` | `2` | `3.8232` | `3.8173` | `16.35` | `4940.58` | `765.3` | `3.4078` (`18.34`) | `4.1639` | `4.6968` | `1.2285x` (`WIN` / `1.2214x`) | `1.0891x` (`WIN`) | `1.3782x` (`WIN`) | `1.1427x` (`TIE`) | `0.996348` |
| `layer_512k` | `4` | `3.9610` | `3.9596` | `31.56` | `2361.83` | `737.2` | `3.4784` (`35.94`) | `4.2743` | `4.8081` | `1.2139x` (`WIN` / `1.2116x`) | `1.0791x` (`WIN`) | `1.3823x` (`WIN`) | `1.1421x` (`TIE`) | `0.996251` |
| `layer_512k` | `8` | `5.1165` | `5.1033` | `48.86` | `1510.37` | `765.6` | `4.6181` (`54.14`) | `5.4453` | `6.0140` | `1.1754x` (`WIN` / `1.1722x`) | `1.0643x` (`WIN`) | `1.3022x` (`WIN`) | `1.1296x` (`TIE`) | `0.996441` |
| `layer_512k` | `16` | `7.6219` | `7.6192` | `65.60` | `1094.91` | `900.2` | `7.3307` (`68.21`) | `8.2871` | `8.5843` | `1.1263x` (`WIN` / `1.1224x`) | `1.0873x` (`WIN`) | `1.1710x` (`WIN`) | `1.0882x` (`TIE`) | `0.996329` |

#### Live 32-Layer 512K Residency & Synthetic-Decode Check (Reported `15,360 MiB` / Usable `15,095.1 MiB` T4 VRAM)

| Arm | Fits Live 16 GB T4? | Torch Alloc (GiB) | NVML Used / Total (Free MiB) | `M=1` Wall / tok/s (`finite`, `rms`) | `M=16` Shared-Prefix Wall / tok/s (`finite`, `rms`) |
|---|:---:|---:|---|---|---|
| `e40_k4v6_pack` | `false` (analytical OOM: `24.352 GiB`) | — | — | — | — |
| `e39_k4v4_g128` | `false` (analytical OOM: `20.352 GiB`) | — | — | — | — |
| `e41_k2v3_pack` | `true` | `13.8596` | `14786.2 / 15360.0` (`573.8`) | `106.97 ms` / `9.35` (`true`, `0.4339`) | `220.72 ms` / `72.49` (`true`, `0.4336`) |
| `e41_k2v2_pack` | `true` | `11.8596` | `12746.2 / 15360.0` (`2613.8`) | `98.07 ms` / `10.20` (`true`, `0.3415`) | `200.41 ms` / `79.84` (`true`, `0.3414`) |

#### Projected 32-Layer Memory Footprint (`128K` / `256K` / `512K`, Excludes Untied FP16 `embed_tokens` + `lm_head` = `2,004 MiB`)

| Context | Arm | `B/kv` | Bits/Elem | KV 32L (GiB) | Total 32L (GiB) | Fits `<14.5 GiB`? |
|---|---|---:|---:|---:|---:|:---:|
| `context_128k` | `fp16_ref` | `512` | `16.000` | `16.000` | `19.352` | `false` |
| `context_128k` | `e38_int8_kv` | `260` | `8.125` | `8.125` | `11.477` | `true` |
| `context_128k` | `e39_k4v4_g128` | `136` | `4.250` | `4.250` | `7.602` | `true` |
| `context_128k` | `e40_k4v6_pack` | `168` | `5.250` | `5.250` | `8.602` | `true` |
| `context_128k` | `e41_k2v3_pack` | `84` | `2.625` | `2.625` | `5.977` | `true` |
| `context_128k` | `e41_k2v2_pack` | `68` | `2.125` | `2.125` | `5.477` | `true` |
| `context_256k` | `fp16_ref` | `512` | `16.000` | `32.000` | `35.352` | `false` |
| `context_256k` | `e38_int8_kv` | `260` | `8.125` | `16.250` | `19.602` | `false` |
| `context_256k` | `e39_k4v4_g128` | `136` | `4.250` | `8.500` | `11.852` | `true` |
| `context_256k` | `e40_k4v6_pack` | `168` | `5.250` | `10.500` | `13.852` | `true` |
| `context_256k` | `e41_k2v3_pack` | `84` | `2.625` | `5.250` | `8.602` | `true` |
| `context_256k` | `e41_k2v2_pack` | `68` | `2.125` | `4.250` | `7.602` | `true` |
| `context_512k` | `fp16_ref` | `512` | `16.000` | `64.000` | `67.352` | `false` |
| `context_512k` | `e38_int8_kv` | `260` | `8.125` | `32.500` | `35.852` | `false` |
| `context_512k` | `e39_k4v4_g128` | `136` | `4.250` | `17.000` | `20.352` | `false` |
| `context_512k` | `e40_k4v6_pack` | `168` | `5.250` | `21.000` | `24.352` | `false` |
| `context_512k` | `e41_k2v3_pack` | `84` | `2.625` | `10.500` | `13.852` | `true` |
| `context_512k` | `e41_k2v2_pack` | `68` | `2.125` | `8.500` | `11.852` | `true` |

#### Zero-Spill Summary (`65/65` PTXAS + `36/36` Runtime Kernels Zero Spill)

- `total_spill_bytes = 0`, `total_stack_bytes = 0`, `all_kernels_local_bytes_zero = true`
- `e37=5`, `e38=10`, `e39=7`, `e40=7`, `e41=35`, global-namespace=`1` (`reduce_splitk_attn_fp16_kernel`) PTXAS kernel symbols checked
- `e39_k4v4_attn=5`, `e40_k4v6_attn=5`, `e41_k2v3_attn=5`, `e41_k2v2_attn=5`, `layer=16` runtime kernels queried

---

## 5. Strictly Conservative Floor-Rounded Lower Bounds

- **Sub-linear `128K → 512K` (`4×` context) full-layer scaling:** `e41_k2v3_pack` wall latency scales `2.774×–3.201×` (`1.590×–1.723×` for `128K → 256K`), with attention share rising from `60.1%–74.2%` at `128K` to `84.7%–92.7%` at `512K` (`e41_k2v2_pack`: `2.649×–3.162×`, attention share `56.2%–72.5%` → `83.6%–91.1%`).
- **Strictly conservative floor-rounded `>=` lower bounds (verified strictly `<=` BOTH stored JSON and raw-block recomputed values):**
  - `e41_k2v3_pack` vs `e40_k4v6_pack` attention (`30/30 WIN`): 6-block LCB95 **`>= 1.12564×`**, exact 27-resample 3-seed 5th pct **`>= 1.12695×`** (min **`>= 1.12487×`**), 3-seed Student-`t` **`>= 1.11298×`**.
  - `e41_k2v3_pack` vs `e40_k4v6_pack` full-layer (`30/30 WIN`): 6-block LCB95 **`>= 1.09961×`**, 27-resample 5th pct **`>= 1.10009×`** (min **`>= 1.09864×`**), 3-seed Student-`t` **`>= 1.08981×`**.
  - `e41_k2v3_pack` vs `e39_k4v4_g128` attention (`30/30 WIN`): 6-block LCB95 **`>= 1.06084×`**, 27-resample 5th pct **`>= 1.05959×`** (min **`>= 1.05821×`**), 3-seed Student-`t` **`>= 1.03632×`**.
  - `e41_k2v3_pack` vs `e39_k4v4_g128` full-layer (`30/30 WIN`): 6-block LCB95 **`>= 1.03924×`**, 27-resample 5th pct **`>= 1.03959×`** (min **`>= 1.03923×`**), 3-seed Student-`t` **`>= 1.02309×`**.
  - `e41_k2v2_pack` vs `e40_k4v6_pack` attention (`30/30 WIN`): 6-block LCB95 **`>= 1.18569×`**, 27-resample 5th pct **`>= 1.19087×`**, 3-seed Student-`t` **`>= 1.17120×`**.
  - `e41_k2v2_pack` vs `e40_k4v6_pack` full-layer (`30/30 WIN`): 6-block LCB95 **`>= 1.12945×`**, 27-resample 5th pct **`>= 1.13036×`**, 3-seed Student-`t` **`>= 1.11985×`**.
  - `e41_k2v2_pack` vs `e39_k4v4_g128` attention (`30/30 WIN`): 6-block LCB95 **`>= 1.13679×`**, 27-resample 5th pct **`>= 1.13642×`**, 3-seed Student-`t` **`>= 1.10701×`**.
  - `e41_k2v2_pack` vs `e39_k4v4_g128` full-layer (`30/30 WIN`): 6-block LCB95 **`>= 1.10148×`**, 27-resample 5th pct **`>= 1.10093×`**, 3-seed Student-`t` **`>= 1.08591×`**.
  - Direct `e41_k2v2_pack` vs `e41_k2v3_pack` (`60/60 WIN`): attn LCB95 **`>= 1.03854×`** (Student-`t` **`>= 1.02637×`**), layer LCB95 **`>= 1.02198×`** (Student-`t` **`>= 1.01062×`**).
  - Timed accuracy floors across all `720` timed blocks (`360` arm trials): `e41_k2v3_pack` attn cosine **`>= 0.98380`** (`0.983801`), layer cosine **`>= 0.99487`** (`0.994875`, without residual **`>= 0.97415`**); `e41_k2v2_pack` attn **`>= 0.94712`** (`0.947130`), layer **`>= 0.99043`** (`0.990436`, without residual **`>= 0.95013`**); `e39_k4v4_g128` attn **`>= 0.99484`** (`0.994849`), layer **`>= 0.99632`** (without residual **`>= 0.97922`**); `e40_k4v6_pack` attn **`>= 0.99865`** (`0.998656`), layer **`>= 0.99681`** (without residual **`>= 0.98052`**).

---

## 6. Scientific Qualifications, Confounders & Sensitivity Disclosures

1. **Zero Watt Credit & Synthetic Single-Layer Scope:** `simulation_only: false`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`. The 720-block benchmark uses synthetic Llama-3-8B-shaped weights and synthetic outlier+needle KV caches, includes pre-attn and post-attn RMSNorm, omits RoPE and KV-cache append, and extrapolates one measured layer × 32.
2. **Exact Dequant Equivalence Bounds (`%.6g` Rounding):** All `16/16` head-0 `kernel_vs_dequant_fp32_h0` checks pass with rounded cosine **`1.0000`** (`1.000000` at 6 significant digits `%.6g`), conservative bounds **`rel_l2 <= 0.000327`** (exact max **`0.00032623`**) and **`max_abs_err <= 0.000995`** (exact max **`0.000994205`**) — reflecting FP32/FP16 rounding, not bit-exact equality.
3. **Analytical OOMs & `run_32l` Synthetic-Residency Disclosures (`e41_sub3bit_kv_and_512k_t4.py:4031-4179`):**
   - `e40_k4v6_pack` (`24.352 GiB`, `+9.35 GiB` over `15.0 GiB`), `e39_k4v4_g128` (`20.352 GiB`, `+5.35 GiB`), `e38_int8_kv` (`35.852 GiB`), and `fp16_ref` (`67.352 GiB`) `512K` OOM entries are **analytical** (not attempted allocations).
   - `run_live_512k_32layer_t4_proof` fills all 32 layers of W4A16 weights with `e41_fill_zero_mean_w4_launch` (`{-7..+7}` nibbles, constant FP16 scales `0.0020/0.0010/0.0018/0.0018/0.0005`) and fills all 32 layers of `512K` KV codes uniformly with `0x55AA55AA` (balanced `{-1,+1}` for 2-bit K/V with scale `0.10`; balanced `{-5,-3,+3,+5}` for 3-bit V with scale `0.05`) purely to prove physical VRAM residency and full-layer kernel-launch throughput, **not** trained-model perplexity.
   - `run_32l` resets `x_work.copy_(x_in)` before each of the `2` warm-up and `6` timed passes (unchained single-step 32-layer decode passes; the `x_work.copy_(x_in)` device copy sits inside the timed 6-pass loop), and `output_finite` + `output_rms` are checked **only once** after the final (6th) timed pass.
   - Live 32L records **no GPU clock or power telemetry**; per-layer wall times (`e41_k2v3_pack`: `3.343 ms/L` at `M=1`, `6.898 ms/L` at `M=16`; `e41_k2v2_pack`: `3.065 ms/L` at `M=1`, `6.263 ms/L` at `M=16`) fall below the 720-block full-layer `512K` benchmark (`3.647 & 7.622 ms/L`; `3.285 & 7.331 ms/L`) and at `M=16` below isolated `512K` attention (`7.067 & 6.681 ms/L`). This timing gap is **unexplained by recorded telemetry**.
4. **Excluded Untied FP16 `embed_tokens` + `lm_head` (`2,004 MiB`):** Untied Llama-3-8B FP16 `embed_tokens` (`1,002 MiB`) + `lm_head` (`1,002 MiB`) total **`2,004 MiB` (`1.957 GiB`)** and are excluded from all 32L tables and `run_32l`. Adding `2,004 MiB` to `e41_k2v3_pack` (`14,786.2 MiB` → `16,790.2 MiB`) exceeds both reported **`15,360 MiB`** (`+1,430.2 MiB`) and usable **`TESLA_T4_USABLE_VRAM_MIB = 15,095.1 MiB`** (`+1,695.1 MiB`). Adding `2,004 MiB` to `e41_k2v2_pack` (`12,746.2 MiB` → `14,750.2 MiB`) leaves only `344.9 MiB` vs usable `15,095.1 MiB` before extra runtime, activation, or KV-append headroom (not tested live).
5. **Thermal/Power Regime, SM Clocks, Sync Jitter & Dynamic Caveats:**
   - Burn-in progressed `48°C → 81°C` over `113.471 s` (`reached_steady_temperature: true`); measurement ran `74°C → 81°C` with **`720/720`** `70.0 W` `sw_power_cap` blocks and `0/720` thermal throttles (`e41_k2v2_pack` `807.2–982.1 MHz` mean `872.4 MHz`, `e41_k2v3_pack` `725.0–934.4 MHz` mean `797.4 MHz`, `e39_k4v4_g128` `713.6–966.0 MHz` mean `799.1 MHz`, `e40_k4v6_pack` `700.7–900.9 MHz` mean `773.2 MHz`). Reduced DRAM traffic coincides with higher SM clocks; `SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz` is strictly excluded from headline verdicts.
   - Energy blocks used `579` `counter_edge_aligned` + `141` `counter_start_end_delta` (`0` fallback).
   - All `360/360` trials satisfy `wall_vs_event_gap_pct <= 2.0%` (max `1.663946%` raw / `1.66407%` stored at `layer_128k M=8 seed=42 e40_k4v6_pack`), while `2/720` individual blocks (`layer_128k M=8 seed=42 e40_k4v6_pack b1` at `3.24542%`, `layer_512k M=2 seed=42 e39_k4v4_g128 b0` at `2.02021%`) saw transient host sync jitter `> 2.0%`.
   - The validator emits dynamic telemetry caveats on non-70 W HOLD receipts (tested on resealed `65 W` and `250 W` receipts).

---

## 7. Offline Verification Commands

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Independently re-derive all 720 blocks, 360+ paired cells, 40 scaling rows, and 65/65 + 36/36 zero spills (with -O)
python3 -B -O src/silicon_research/e41_sub3bit_512k_validator.py --archived --format summary

# 3. Run the bundled benchmark script's CPU-only mathematical self-test (no GPU/torch required)
python3 -B 13_colab_t4_sub3bit_kv_512k_e41/scripts/e41_sub3bit_kv_and_512k_t4.py --self-test

# 4. Run Bundle 13 + OPSEC/integrity tests with and without assertions stripped
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -p no:cacheprovider --capture=sys -q tests/test_bundle13_e41_validator.py tests/test_opsec_and_integrity.py
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -O -m pytest -p no:cacheprovider --capture=sys -q tests/test_bundle13_e41_validator.py tests/test_opsec_and_integrity.py
```
