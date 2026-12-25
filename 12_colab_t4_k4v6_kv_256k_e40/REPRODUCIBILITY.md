# Bundle 12 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) SILICON E40 `K4V6` Contiguous `4+2` `lop3.b32` Near-Lossless KV-Cache, `LM4-g32` Throughput Study & Live 32-Layer `256K` Decode (`E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH`)

- **Evidence class:** `MEASURED_CLOUD_HARDWARE` (self-verifying SHA-256 JSON receipt + verbatim CUDA/PyTorch benchmark harness + pure-stdlib zero-assert validator)
- **Headline verdict:** `E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH` (`simulation_only: false`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false` during offline validation)
- **Measured window (UTC):** `2026-12-25T18:01:16Z` → `2026-12-25T18:09:08Z`
- **Experimental scope:** `3` seeds (`42, 137, 2026`) × `3` context lengths (`64K, 128K, 256K`) × `80` randomized forward+reverse interleaved blocks = **`720` blocks**, **`360` arm trials**, **`171,909` timed iterations** (`360` primary + `120` secondary + `90` direct `e39_k4v4_g128`-vs-`e38_int8_kv` paired cells, `40` context-scaling rows, `4`-distribution stress suite + rotation ablations), followed by a separate physical 32-layer `256K` synthetic-residency allocation & execution block (`run_live_256k_32layer_t4_proof`).

> **Scope note:** No production deployment approval and **0.0 W** fleet watt credit are claimed. Offline validation verifies internal canonical receipt consistency (`receipt_sha256`), AST-extracted `CUDA_SRC` pinning, zero-spill compilation and runtime kernel facts, and bottom-up arithmetic recomputation — not cryptographic GPU execution attestation.

---

## 1. Bundled Hardware Receipt, Benchmark Script & Validator

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| [`receipts/e40_optimal_kv_and_256k_t4_receipt.json`](./receipts/e40_optimal_kv_and_256k_t4_receipt.json) | `1,596,467` | `68399029678a13b96565d8c10ad5d2423b024133516f32caa05cb825f6b30034` | Verbatim live Tesla T4 receipt (`receipt_sha256`: `7978057630fc16973a46d4a056ae74d14ef49ce6115e4064184d7d100474d464`) |
| [`scripts/e40_optimal_kv_and_256k_t4.py`](./scripts/e40_optimal_kv_and_256k_t4.py) | `261,323` | `0464b280dc4e1e43c3a4f23be449cb719c8e02a9ec99f41d68dc7f17c706aa51` | Verbatim CUDA/PyTorch benchmark harness (`CUDA_SRC` SHA-256: `c5245df9fc7c2c935dd647ac8ad6c8530ed6a84774d543cd52d148957abaadbd`) + CPU `--self-test` |
| [`../src/silicon_research/e40_k4v6_256k_validator.py`](../src/silicon_research/e40_k4v6_256k_validator.py) | `247,429` | `ac76daecd0ecfbc4076cf32f748d6bc7685c76486d21917524d92d9e1180c32e` | Pure-stdlib, `mypy --strict`, zero-`assert` offline validator with dynamic telemetry caveats & locked `--archived`/`--pinned` CLI |

Both the receipt and benchmark script are preserved **byte-for-byte** (not reformatted post-capture) so `script_sha256`, `CUDA_SRC` SHA-256, and `receipt_sha256` match cleanly.

---

## 2. Hardware, Software & Methodological Context

### 2.1 Recorded Hardware & Software Conditions

- **GPU:** NVIDIA Tesla T4 (Turing `sm_75`, compute capability `[7, 5]`, `40` SMs, `70.0 W` board TDP limit, irreversible UUID prefix `dad7ec7a`).
- **VRAM Accounting:** NVML reports **`15,360 MiB` (`15.0 GiB`) total VRAM** in this receipt; typical usable CUDA/driver budget on Tesla T4 is **`TESLA_T4_USABLE_VRAM_MIB = 15,095.1 MiB` (`14.7413 GiB`)** (consistent with Bundle 01's `15,095.06 MiB` measured usable T4 VRAM). All 32-layer memory tables and the live residency proof **exclude untied FP16 `embed_tokens` + `lm_head`** (`128,256 × 4,096 × 2 B` each = `1,002.0 MiB` each / **`2,004 MiB` = `1.957 GiB`** total).
- **Software Stack:** Driver `580.82.07`, CUDA `13.0`, NVCC `V13.0.88` (`-O3 --use_fast_math -arch=sm_75 --ptxas-options=-v`, `13.399 s` build), PyTorch `2.14.1+cu130`, Python `3.13.18`, energy source `nvml_total_energy_counter` (`counter_probe: "advanced 68426 mJ in 1.01 s of load"`, `is_fallback: false`).
- **Model Shape:** Llama-3-8B GQA decode layer (`d_model = 4096`, `h_q = 32`, `h_kv = 8`, `head_dim = 128`, `d_ff = 14336`, `rms_eps = 1e-5`, `N_LAYERS = 32`), including pre-attention and post-attention RMSNorm, excluding RoPE, embeddings, LM head, sampling, draft-model cost, and KV-cache append.
- **Rotation & Quantization Constants:**
  - `rademacher_mask_u32`: `['0xfdb90a4', '0xc10ce303', '0x9f83877a', '0xade3df97']` from `SHA-256("SILICON-E39-RADEMACHER-128")`.
  - Symmetric 16-level `N(0,1)` Lloyd-Max binary16 table: `['0xc177', '0xc023', '0xbe78', '0xbd06', '0xbb89', '0xb940', '0xb635', '0xb01b', '0x301b', '0x3635', '0x3940', '0x3b89', '0x3d06', '0x3e78', '0x4023', '0x4177']` (theoretical `N(0,1)` MSE `0.009501`).

### 2.2 Prior Art Context

E40 builds on the line of randomized-rotation and vector/KV quantization methods including **EDEN** (randomized Hadamard rotation before scalar quantization), **RaBitQ** (randomized orthogonal projection with sharp error bounds for quantized inner products), **RaBitQCache** (rotated quantized KV-cache design), and **TurboQuant** (randomized rotation / polar-and-residual KV compression). Within that family, E40 specifically targets **Turing `sm_75` decode** with:
1. Fused 1-warp `SignFWHT128` (`R = D · H_128`) + asymmetric `K4` (`68 B/head`) + contiguous tiled **`4+2` `lop3.b32` bitplane `V6`** (`100 B/head`, `lo4` + `hi2` planes, zero SMEM LUT, zero warp-shuffle lookup; `168 B/kv` = `5.25` bits/elem);
2. An isolated same-binary empirical comparison against warp-shuffle 16-level Lloyd-Max 4-bit (`e40_lm4_g32`, `g = 32` RMS sub-group scales, `144 B/kv`) demonstrating both the **empirically observed 4-bit fidelity ceiling** (`< 0.998`) and an **empirically observed throughput slowdown** (`0.9833×` attn / `0.9857×` layer wall geomean vs E38 despite `44.6%` lower KV DRAM traffic; consistent with `SHFL.IDX` MIO-pipe pressure, **without direct hardware MIO-saturation counters in the receipt**).

---

## 3. Pre-Registered Protocol, Controls & Exact Bounds

- **Four Compared Arms (Same Process, Shared Seeded Inputs):** `e38_int8_kv` (`260 B/kv`, `8.125` bits/elem), `e39_k4v4_g128` (`136 B/kv`, `4.25` bits/elem), `e40_lm4_g32` (`144 B/kv`, `4.50` bits/elem), `e40_k4v6_pack` (`168 B/kv`, `5.25` bits/elem).
- **Randomization & Verdict Rule:** Each `(seed, suite, M)` executes reverse-paired forward+reverse interleaved blocks (`720` total blocks). Ratios are `cost(rival) / cost(candidate)` (`> 1.0` favors candidate); `SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz` is strictly excluded from headline verdicts.
- **Win/Loss Tally Unit:** Win/loss tallies count `(suite, M, timing metric)` triples: `15` unique attention configurations (`3` contexts × `5` query counts) and `15` unique full-layer configurations, each judged on both `wall_ms` and `event_ms` from the same measured blocks (`30` attention and `30` full-layer judgments total — not `30` independent replicates; e.g., `10/10` at 128K is `5` query counts `M` × `2` timing metrics).
- **Pre-Timing Gates & Positive/Negative Controls:**
  - `360/360` pre-timing arm checks passed; observed `top8_softmax_mass` spans **`0.837135–0.887192`** (`64K`), **`0.731722–0.807244`** (`128K`), and **`0.577060–0.706381`** (`256K`).
  - Positive controls (`pass: true`): `512/512` exact V6 `4+2` `lop3.b32` unpack (`0/512` wrong bias), `4096/4096` exact V6 tiled bijection, `4096/4096` exact LM4-g32 tile vs dequantizer, `4096/4096` exact E39 KV4 tile bijection, `128/128` W4 LOP3, `1024/1024` E36 INT8, Hadamard/SignHadamard orthogonality, and 1-warp SignFWHT128 Q/LM4/K4V6.
  - **`90/90` negative controls rejected** (`3` seeds × `5` `M` × `6` fault modes across `64K/128K/256K`), including **V6 `hi2` bitplane-only corruption** (leaving `lo4` intact — confirming the 6-bit `hi2` plane is live in CUDA execution).
  - **`12/12` `kernel_vs_dequant_fp32_h0` equivalence checks passed:** cosine **`1.0000`** (`1.000000` rounded at 6 significant digits `%.6g`), conservative bounds **`rel_l2 <= 0.000327`** (exact max **`0.00032623`**) and **`max_abs_err <= 0.000995`** (exact max **`0.000994205`**).
- **Zero-Default-0 Spill Gate:** **`61/61`** PTXAS symbols report explicit integer `0` for `stack_bytes`, `spill_store_bytes`, and `spill_load_bytes` (`59` prefix-grouped symbols: `e36=5, e37=5, e38=11, e39=8, e40=30`, plus `2` global-namespace kernels: `e36_unpack_probe_kernel` and `reduce_splitk_attn_fp16_kernel`); **`36/36`** queried runtime kernels report explicit integer `0` for `local_bytes`.

---

## 4. Complete Measured Results (Generated by `e40_k4v6_256k_validator.py --archived --format markdown`)

#### Suite A — 4-Distribution Real-GPU Stress Suite & Rotation Ablations (`L = 32,768`, `M = 4`, vs Exact FP32 Attention)

| Distribution (`top8` mass) | Variant | Cosine | Rel L2 | Max Abs Err | Max Logit Err (H0) | Softmax L1 (H0) | Kernel vs Deq FP32 (H0 Rel L2 / Abs) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gaussian_uniform` (`0.0004`) | `e38_int8_kv` | `0.999979` | `0.006482` | `0.000067` | `0.003829` | `0.000520` | — |
| `gaussian_uniform` (`0.0004`) | `e39_k4v4_g128` | `0.995024` | `0.099856` | `0.000956` | `0.057704` | `0.008041` | `cos 1.000000` (`0.00032623` / `4.45824e-06`) |
| `gaussian_uniform` (`0.0004`) | `e40_lm4_g32` | `0.995628` | `0.093452` | `0.000877` | `0.059057` | `0.007638` | `cos 1.000000` (`0.000275237` / `4.04473e-06`) |
| `gaussian_uniform` (`0.0004`) | `e40_k4v6_pack` | `0.999680` | `0.025297` | `0.000261` | `0.057704` | `0.008041` | `cos 1.000000` (`0.000301872` / `4.39771e-06`) |
| `gaussian_uniform` (`0.0004`) | `ablation_norot_lm4_g32` | `0.995471` | `0.095191` | `0.001017` | `0.060081` | `0.007646` | — |
| `gaussian_uniform` (`0.0004`) | `ablation_norot_k4v6` | `0.999684` | `0.025149` | `0.000303` | `0.051344` | `0.008033` | — |
| `needle_sharp` (`0.9280`) | `e38_int8_kv` | `0.999976` | `0.006949` | `0.017799` | `0.020798` | `0.001888` | — |
| `needle_sharp` (`0.9280`) | `e39_k4v4_g128` | `0.995381` | `0.096324` | `0.223844` | `0.296966` | `0.013027` | `cos 1.000000` (`0.000206253` / `0.000528574`) |
| `needle_sharp` (`0.9280`) | `e40_lm4_g32` | `0.995627` | `0.093679` | `0.247267` | `0.436253` | `0.021054` | `cos 1.000000` (`0.000211458` / `0.000486612`) |
| `needle_sharp` (`0.9280`) | `e40_k4v6_pack` | `0.999690` | `0.024893` | `0.060914` | `0.296966` | `0.013027` | `cos 1.000000` (`0.000207787` / `0.000537157`) |
| `needle_sharp` (`0.9280`) | `ablation_norot_lm4_g32` | `0.995725` | `0.092484` | `0.488105` | `0.439287` | `0.020200` | — |
| `needle_sharp` (`0.9280`) | `ablation_norot_k4v6` | `0.999687` | `0.025089` | `0.062709` | `0.428410` | `0.010124` | — |
| `llama_outlier_needle` (`0.9327`) | `e38_int8_kv` | `0.999976` | `0.006985` | `0.019277` | `0.030034` | `0.001829` | — |
| `llama_outlier_needle` (`0.9327`) | `e39_k4v4_g128` | `0.995565` | `0.094635` | `0.259938` | `0.355242` | `0.011274` | `cos 1.000000` (`0.000206994` / `0.000474453`) |
| `llama_outlier_needle` (`0.9327`) | `e40_lm4_g32` | `0.995821` | `0.091533` | `0.205833` | `0.310191` | `0.015553` | `cos 1.000000` (`0.000211245` / `0.000487924`) |
| `llama_outlier_needle` (`0.9327`) | `e40_k4v6_pack` | `0.999709` | `0.024120` | `0.057929` | `0.355242` | `0.011274` | `cos 1.000000` (`0.000217551` / `0.000535846`) |
| `llama_outlier_needle` (`0.9327`) | `ablation_norot_lm4_g32` | `0.995918` | `0.090421` | `0.400319` | `0.361018` | `0.018451` | — |
| `llama_outlier_needle` (`0.9327`) | `ablation_norot_k4v6` | `0.999700` | `0.024547` | `0.076365` | `0.563994` | `0.012267` | — |
| `llama_hard_competing_needles` (`0.9974`) | `e38_int8_kv` | `0.999945` | `0.010471` | `0.050683` | `0.044493` | `0.006303` | — |
| `llama_hard_competing_needles` (`0.9974`) | `e39_k4v4_g128` | `0.993967` | `0.110448` | `0.465683` | `0.654398` | `0.044761` | `cos 1.000000` (`0.000209955` / `0.00096941`) |
| `llama_hard_competing_needles` (`0.9974`) | `e40_lm4_g32` | `0.994504` | `0.104713` | `0.575887` | `0.649861` | `0.047534` | `cos 1.000000` (`0.000202924` / `0.000942945`) |
| `llama_hard_competing_needles` (`0.9974`) | `e40_k4v6_pack` | `0.998372` | `0.057146` | `0.356319` | `0.654398` | `0.044761` | `cos 1.000000` (`0.000212249` / `0.000994205`) |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_norot_lm4_g32` | `0.995065` | `0.099287` | `0.693798` | `0.508896` | `0.036149` | — |
| `llama_hard_competing_needles` (`0.9974`) | `ablation_norot_k4v6` | `0.993558` | `0.113950` | `0.859782` | `1.175130` | `0.099427` | — |

#### Suite B — Attention Isolation (`attn_64k`, `attn_128k`, `attn_256k`)

| Suite | `M` | `k4v6` Wall (ms) | `k4v6` Event (ms) | `k4v6` SM Clk (MHz) | `k4v6` Eff GB/s | `lm4` Wall (ms) | `k4v4` Wall (ms) | `e38` Wall (ms) | `k4v6` vs `e38` (Call / LCB) | `lm4` vs `e38` (Call) | `k4v4` vs `e38` (Call) | Worst `k4v6` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `attn_64k` | `1` | `0.5566` | `0.5563` | `708.2` | `158.3` | `0.6569` | `0.4814` | `0.6392` | `1.1484x` (`WIN` / `1.1371x`) | `0.9730x` (`TIE`) | `1.3277x` (`WIN`) | `0.999608` |
| `attn_64k` | `2` | `0.5779` | `0.5776` | `685.1` | `152.5` | `0.6779` | `0.5011` | `0.6683` | `1.1561x` (`WIN` / `1.1471x`) | `0.9855x` (`TIE`) | `1.3332x` (`WIN`) | `0.999609` |
| `attn_64k` | `4` | `0.6007` | `0.6004` | `666.0` | `146.7` | `0.7139` | `0.5312` | `0.6995` | `1.1645x` (`WIN` / `1.1465x`) | `0.9797x` (`TIE`) | `1.3169x` (`WIN`) | `0.999591` |
| `attn_64k` | `8` | `0.7511` | `0.7507` | `687.8` | `117.3` | `0.8754` | `0.6771` | `0.8548` | `1.1380x` (`WIN` / `1.1196x`) | `0.9763x` (`TIE`) | `1.2622x` (`WIN`) | `0.999616` |
| `attn_64k` | `16` | `1.0412` | `1.0407` | `865.6` | `84.6` | `1.1678` | `0.9607` | `1.1434` | `1.0982x` (`WIN` / `1.0908x`) | `0.9791x` (`LOSS`) | `1.1900x` (`WIN`) | `0.999618` |
| `attn_128k` | `1` | `1.1277` | `1.1272` | `680.3` | `156.2` | `1.3214` | `0.9787` | `1.3179` | `1.1687x` (`WIN` / `1.1620x`) | `0.9973x` (`TIE`) | `1.3466x` (`WIN`) | `0.999527` |
| `attn_128k` | `2` | `1.1674` | `1.1669` | `655.0` | `150.9` | `1.3731` | `1.0145` | `1.3640` | `1.1684x` (`WIN` / `1.1567x`) | `0.9933x` (`TIE`) | `1.3445x` (`WIN`) | `0.999489` |
| `attn_128k` | `4` | `1.2033` | `1.2028` | `638.0` | `146.4` | `1.4271` | `1.0594` | `1.3986` | `1.1623x` (`WIN` / `1.1538x`) | `0.9800x` (`TIE`) | `1.3202x` (`WIN`) | `0.999495` |
| `attn_128k` | `8` | `1.5280` | `1.5266` | `658.4` | `115.3` | `1.7502` | `1.3580` | `1.7304` | `1.1324x` (`WIN` / `1.1133x`) | `0.9887x` (`TIE`) | `1.2742x` (`WIN`) | `0.999433` |
| `attn_128k` | `16` | `2.1056` | `2.1047` | `839.5` | `83.7` | `2.3649` | `1.9155` | `2.3007` | `1.0926x` (`WIN` / `1.0892x`) | `0.9729x` (`LOSS`) | `1.2010x` (`WIN`) | `0.999481` |
| `attn_256k` | `1` | `2.1643` | `2.1634` | `701.5` | `163.1` | `2.5587` | `1.8755` | `2.5277` | `1.1673x` (`WIN` / `1.1548x`) | `0.9873x` (`TIE`) | `1.3474x` (`WIN`) | `0.998787` |
| `attn_256k` | `2` | `2.2206` | `2.2183` | `676.7` | `158.9` | `2.6336` | `1.9513` | `2.5942` | `1.1683x` (`WIN` / `1.1490x`) | `0.9852x` (`TIE`) | `1.3297x` (`WIN`) | `0.999255` |
| `attn_256k` | `4` | `2.3181` | `2.3171` | `659.7` | `152.3` | `2.7245` | `2.0085` | `2.6898` | `1.1598x` (`WIN` / `1.1489x`) | `0.9868x` (`TIE`) | `1.3390x` (`WIN`) | `0.999144` |
| `attn_256k` | `8` | `2.9059` | `2.8954` | `676.4` | `121.5` | `3.3560` | `2.6048` | `3.2900` | `1.1318x` (`WIN` / `1.1199x`) | `0.9800x` (`TIE`) | `1.2628x` (`WIN`) | `0.999201` |
| `attn_256k` | `16` | `4.0298` | `4.0278` | `871.8` | `87.5` | `4.5125` | `3.7326` | `4.4438` | `1.1024x` (`WIN` / `1.0964x`) | `0.9846x` (`TIE`) | `1.1897x` (`WIN`) | `0.999179` |

#### Suite C — Full Decode Layer (`layer_64k`, `layer_128k`, `layer_256k`, Pre-Attn & Post-Attn RMSNorm + GQA + SwiGLU)

| Suite | `M` | `k4v6` Wall (ms) | `k4v6` Event (ms) | `k4v6` 32L tok/s | `k4v6` 32L mJ/tok | `k4v6` SM Clk (MHz) | `lm4` Wall (ms) | `k4v4` Wall (ms / tok/s) | `e38` Wall (ms) | `k4v6` vs `e38` (Call / LCB) | `lm4` vs `e38` (Call) | `k4v4` vs `e38` (Call) | `k4v6` mJ vs `e38` (Call) | Worst `k4v6` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---|---:|
| `layer_64k` | `1` | `1.0560` | `1.0546` | `29.6` | `2288.64` | `708.5` | `1.1598` | `0.9809` (`31.9`) | `1.1404` | `1.0800x` (`WIN` / `1.0733x`) | `0.9831x` (`TIE`) | `1.1627x` (`WIN`) | `1.0839x` (`WIN`) | `0.996726` |
| `layer_64k` | `2` | `1.1936` | `1.1931` | `52.4` | `1257.37` | `705.5` | `1.3001` | `1.1154` (`56.1`) | `1.2691` | `1.0631x` (`TIE` / `1.0536x`) | `0.9761x` (`TIE`) | `1.1377x` (`WIN`) | `1.0750x` (`TIE`) | `0.996783` |
| `layer_64k` | `4` | `1.2362` | `1.2357` | `101.2` | `656.35` | `684.1` | `1.3403` | `1.1539` (`108.4`) | `1.3297` | `1.0755x` (`WIN` / `1.0682x`) | `0.9919x` (`TIE`) | `1.1521x` (`WIN`) | `1.0836x` (`TIE`) | `0.996827` |
| `layer_64k` | `8` | `1.4415` | `1.4408` | `173.5` | `391.97` | `674.0` | `1.5374` | `1.3510` (`185.2`) | `1.5532` | `1.0775x` (`WIN` / `1.0723x`) | `1.0103x` (`TIE`) | `1.1498x` (`WIN`) | `1.0461x` (`TIE`) | `0.996794` |
| `layer_64k` | `16` | `1.7711` | `1.7700` | `282.5` | `236.74` | `782.0` | `1.8999` | `1.6751` (`298.6`) | `1.8745` | `1.0585x` (`WIN` / `1.0525x`) | `0.9867x` (`TIE`) | `1.1190x` (`WIN`) | `1.0262x` (`TIE`) | `0.996866` |
| `layer_128k` | `1` | `1.6525` | `1.6515` | `18.9` | `3510.93` | `668.8` | `1.8454` | `1.4863` (`21.0`) | `1.8244` | `1.1040x` (`WIN` / `1.0963x`) | `0.9886x` (`TIE`) | `1.2275x` (`WIN`) | `1.0995x` (`TIE`) | `0.997054` |
| `layer_128k` | `2` | `1.7874` | `1.7854` | `35.0` | `1957.33` | `677.1` | `2.0014` | `1.6546` (`37.8`) | `1.9380` | `1.0841x` (`WIN` / `1.0722x`) | `0.9682x` (`TIE`) | `1.1712x` (`WIN`) | `1.0928x` (`TIE`) | `0.996858` |
| `layer_128k` | `4` | `1.8490` | `1.8470` | `67.6` | `993.50` | `654.8` | `2.0771` | `1.7068` (`73.2`) | `2.0361` | `1.1012x` (`WIN` / `1.0921x`) | `0.9803x` (`TIE`) | `1.1929x` (`WIN`) | `1.0801x` (`TIE`) | `0.996946` |
| `layer_128k` | `8` | `2.2356` | `2.2320` | `111.8` | `593.51` | `655.5` | `2.4583` | `2.0477` (`122.1`) | `2.4594` | `1.1001x` (`WIN` / `1.0944x`) | `1.0005x` (`TIE`) | `1.2011x` (`WIN`) | `1.0417x` (`TIE`) | `0.996877` |
| `layer_128k` | `16` | `2.8363` | `2.8352` | `176.3` | `392.63` | `796.2` | `3.0874` | `2.6323` (`190.0`) | `3.0448` | `1.0735x` (`WIN` / `1.0632x`) | `0.9862x` (`TIE`) | `1.1567x` (`WIN`) | `1.0377x` (`TIE`) | `0.996917` |
| `layer_256k` | `1` | `2.6759` | `2.6743` | `11.7` | `5984.15` | `698.1` | `3.0659` | `2.3782` (`13.2`) | `3.0106` | `1.1251x` (`WIN` / `1.1118x`) | `0.9819x` (`TIE`) | `1.2657x` (`WIN`) | `1.0999x` (`WIN`) | `0.996811` |
| `layer_256k` | `2` | `2.8272` | `2.8223` | `22.2` | `3187.28` | `697.2` | `3.2312` | `2.5353` (`24.7`) | `3.1758` | `1.1232x` (`WIN` / `1.1162x`) | `0.9827x` (`TIE`) | `1.2523x` (`WIN`) | `1.1392x` (`TIE`) | `0.996892` |
| `layer_256k` | `4` | `2.8999` | `2.8969` | `43.2` | `1626.91` | `679.6` | `3.3003` | `2.6194` (`47.8`) | `3.2432` | `1.1186x` (`WIN` / `1.1144x`) | `0.9827x` (`TIE`) | `1.2383x` (`WIN`) | `1.1160x` (`WIN`) | `0.996950` |
| `layer_256k` | `8` | `3.5943` | `3.5926` | `69.7` | `972.70` | `676.0` | `4.0477` | `3.2885` (`76.1`) | `4.0103` | `1.1157x` (`WIN` / `1.1075x`) | `0.9908x` (`TIE`) | `1.2193x` (`WIN`) | `1.1475x` (`WIN`) | `0.996924` |
| `layer_256k` | `16` | `4.7758` | `4.7735` | `104.9` | `675.44` | `838.5` | `5.2465` | `4.4140` (`113.4`) | `5.1208` | `1.0722x` (`WIN` / `1.0668x`) | `0.9759x` (`LOSS`) | `1.1599x` (`WIN`) | `1.0316x` (`TIE`) | `0.996987` |

#### Live 32-Layer 256K Residency & Synthetic-Decode Check (Reported `15,360 MiB` / Usable `15,095.1 MiB` T4 VRAM)

| Arm | Fits Live 16 GB T4? | Torch Alloc (GiB) | NVML Used / Total (Free MiB) | `M=1` Wall / tok/s (`finite`) | `M=16` Wall / tok/s (`finite`) |
|---|:---:|---:|---|---|---|
| `e38_int8_kv` | `false` (analytical OOM: `19.602 GiB`) | — | — | — | — |
| `e39_k4v4_g128` | `true` | `11.8596` | `12748.2 / 15360.0` (`2611.8`) | `64.61 ms` / `15.48` (`false`) | `122.01 ms` / `131.13` (`true`) |
| `e40_lm4_g32` | `true` | `12.3596` | `13248.2 / 15360.0` (`2111.8`) | `86.39 ms` / `11.58` (`false`) | `136.17 ms` / `117.50` (`true`) |
| `e40_k4v6_pack` | `true` | `13.8596` | `14788.2 / 15360.0` (`571.8`) | `67.99 ms` / `14.71` (`true`) | `128.09 ms` / `124.91` (`true`) |

#### Projected 32-Layer Memory Footprint (`64K` / `128K` / `256K`, Excludes Untied FP16 `embed_tokens` + `lm_head` = `2,004 MiB`)

| Context | Arm | `B/kv` | Bits/Elem | KV 32L (GiB) | Total 32L (GiB) | Fits `<14.5 GiB`? |
|---|---|---:|---:|---:|---:|:---:|
| `context_64k` | `e38_int8_kv` | `260` | `8.125` | `4.062` | `7.415` | `true` |
| `context_64k` | `e39_k4v4_g128` | `136` | `4.250` | `2.125` | `5.477` | `true` |
| `context_64k` | `e40_lm4_g32` | `144` | `4.500` | `2.250` | `5.602` | `true` |
| `context_64k` | `e40_k4v6_pack` | `168` | `5.250` | `2.625` | `5.977` | `true` |
| `context_128k` | `e38_int8_kv` | `260` | `8.125` | `8.125` | `11.477` | `true` |
| `context_128k` | `e39_k4v4_g128` | `136` | `4.250` | `4.250` | `7.602` | `true` |
| `context_128k` | `e40_lm4_g32` | `144` | `4.500` | `4.500` | `7.852` | `true` |
| `context_128k` | `e40_k4v6_pack` | `168` | `5.250` | `5.250` | `8.602` | `true` |
| `context_256k` | `e38_int8_kv` | `260` | `8.125` | `16.250` | `19.602` | `false` |
| `context_256k` | `e39_k4v4_g128` | `136` | `4.250` | `8.500` | `11.852` | `true` |
| `context_256k` | `e40_lm4_g32` | `144` | `4.500` | `9.000` | `12.352` | `true` |
| `context_256k` | `e40_k4v6_pack` | `168` | `5.250` | `10.500` | `13.852` | `true` |

#### Zero-Spill Summary (`61/61` PTXAS + `36/36` Runtime Kernels Zero Spill)

- `total_spill_bytes = 0`, `total_stack_bytes = 0`, `all_kernels_local_bytes_zero = true`
- `e36=5`, `e37=5`, `e38=11`, `e39=8`, `e40=30` PTXAS kernel symbols checked
- `e38_int8_attn=5`, `e39_k4v4_attn=5`, `e40_lm4_attn=5`, `e40_k4v6_attn=5`, `layer=16` runtime kernels queried

---

## 5. Scientific Qualifications, Confounders & Sensitivity Disclosures

1. **Empirically Observed 4-Bit Floor & Throughput Slowdown (No Direct MIO Counters):** `e40_lm4_g32` demonstrates an empirically observed 4-bit Lloyd-Max fidelity ceiling (`0.995627–0.995821` core, `0.994504` hard; theoretical `N(0,1)` MSE `0.009501`) and an empirically observed throughput slowdown (`0.9833×` attention / `0.9857×` layer wall geomean vs E38 despite `44.6%` lower KV DRAM traffic). The slowdown is consistent with Turing `sm_75` MIO-pipe pressure from `SHFL.IDX` lookups, but the receipt carries **no direct hardware MIO-saturation counters**.
2. **Exact Dequant Equivalence Bounds (`%.6g` Rounding):** All `12/12` head-0 `kernel_vs_dequant_fp32_h0` checks pass with cosine `1.0000` (`1.000000` rounded at 6 significant digits `%.6g`), conservative bounds **`rel_l2 <= 0.000327`** (exact max **`0.00032623`**) and **`max_abs_err <= 0.000995`** (exact max **`0.000994205`**) — reflecting FP32/FP16 rounding, not bit-exact equality.
3. **Analytical E38 OOM & `run_32l` Synthetic-Residency Disclosures:** E38 INT8-KV's 256K OOM (`19.602 GiB`, `+4.60 GiB` over reported `15,360 MiB` / `15.0 GiB` T4 VRAM) is **analytical** (not an attempted allocation). In `run_live_256k_32layer_t4_proof` / `run_32l` (`e40_optimal_kv_and_256k_t4.py:4161-4234`):
   - KV codes are `torch.zeros`-initialized with constant FP16 scales (`0.05` for `e39_k4v4_g128`/`e40_k4v6_pack`, `0.20` for `e40_lm4_g32`) and random `randint` W4A16 weight slabs (`scale = 0.002`) solely to verify physical VRAM residency and full-layer launch throughput, **not** trained-model perplexity.
   - Because `32` is even, `cur/nxt` buffer swaps leave each pass's output in `x_in` without reset across `2` warm-up + `6` timed passes (`8 × 32 = 256` chained layer applications), and `output_finite` is checked **only once** after the 256th application; accordingly, `e40_k4v6_pack` remaining finite is **not** evidence of greater numerical stability over `e39_k4v4_g128` or `e40_lm4_g32`.
   - Live 32L records **no GPU clock telemetry**; per-layer wall times for `e40_k4v6_pack` (`4.00 ms` at `M = 16`, `2.125 ms` at `M = 1`) fall below the 720-block full-layer benchmark (`4.78 ms`, `2.68 ms`) and at/below isolated attention (`4.03 ms`, `2.16 ms`). This timing gap is **unexplained by recorded telemetry**.
4. **Excluded Untied FP16 `embed_tokens` + `lm_head` (`2,004 MiB`):** Untied Llama-3-8B FP16 `embed_tokens` (`1,002 MiB`) + `lm_head` (`1,002 MiB`) total **`2,004 MiB` (`1.957 GiB`)** and are excluded from the 32L block footprint and `run_32l`. Adding `2,004 MiB` to `e40_k4v6_pack`'s live NVML usage (`14,788.2 MiB`) gives `16,792.2 MiB`, exceeding both reported `15,360 MiB` (`15.0 GiB`) and typical usable `TESLA_T4_USABLE_VRAM_MIB = 15,095.1 MiB` (`14.7413 GiB`) T4 VRAM.
5. **Thermal/Power Regime, Honest `layer_64k M = 2` `TIE`, Sync Jitter & Sensitivity Bounds:**
   - Burn-in warmed `47°C → 67°C` (`65.2264 s`, `reached_steady_temperature: true`); measurement spanned `67°C → 78°C` with **`720/720`** `70.0 W` `sw_power_cap` blocks and `0/720` thermal throttles (`e40_k4v6_pack` `628.3–927.1 MHz`, `e39_k4v4_g128` `634.7–1002.5 MHz`, `e40_lm4_g32` `700.3–900.0 MHz`, `e38_int8_kv` `491.0–781.6 MHz`). Energy blocks used `716` `counter_edge_aligned` + `4` `counter_start_end_delta` (`0` fallback).
   - `e40_k4v6_pack` vs `e38_int8_kv` at `layer_64k M = 2` is `1.0631×` faster (`1.0536×` LCB95, `3/3` seeds `> 1.0×`), yet classifies as **`TIE`** due to `9.19%` intra-seed block clock drift.
   - All `360/360` trials satisfy `wall_vs_event_gap_pct <= 2.0%` (max `1.088225%`); `1/720` single block (`attn_256k M = 8 seed = 42 e40_k4v6_pack block 0`) saw `2.025532%` transient host sync jitter.
   - Strictly conservative floor-rounded lower bounds survive across headline wins: `e40_k4v6_pack` vs `e38_int8_kv` attention (`30/30 WIN`): `>= 1.08918×` 6-block LCB95 / `>= 1.09054×` 27-resample 3-seed / `>= 1.06342×` Student-`t`; full-layer (`28/30 WIN`, all `30/30`): `>= 1.05096×` / `>= 1.05292×` / `>= 1.03860×`; `e39_k4v4_g128` vs `e38_int8_kv` (`60/60 WIN`): `>= 1.11296×` / `>= 1.11469×` / `>= 1.09985×`.

---

## 6. Offline Verification Commands

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Independently re-derive all 720 blocks, 360+ paired cells, 40 scaling rows, and 61/61 + 36/36 zero spills (with -O)
python3 -B -O src/silicon_research/e40_k4v6_256k_validator.py --archived --format summary

# 3. Run the bundled benchmark script's CPU-only mathematical self-test (no GPU/torch required)
python3 -B 12_colab_t4_k4v6_kv_256k_e40/scripts/e40_optimal_kv_and_256k_t4.py --self-test

# 4. Run Bundle 12 + OPSEC/integrity tests with and without assertions stripped
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -p no:cacheprovider --capture=sys -q tests/test_bundle12_e40_validator.py tests/test_opsec_and_integrity.py
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -O -m pytest -p no:cacheprovider --capture=sys -q tests/test_bundle12_e40_validator.py tests/test_opsec_and_integrity.py
```
