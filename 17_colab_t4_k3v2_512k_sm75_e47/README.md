# Bundle 17 — Cloud Tesla T4 (`sm_75`) SILICON E47: Compiled Symmetric `2+1`-Bitplane `K3V2` (`84 B/kv`) CUDA Kernel at `512K`, Head-to-Head vs `E41` `K2V3` & Compiled-Kernel Real `Qwen2.5-1.5B` Proof

Self-contained public reproducibility bundle packaging the verbatim **live cloud Tesla T4 (`sm_75`, `70.0 W` board power cap, `15,360 MiB` VRAM) Operation SILICON E47 CUDA kernel receipt** (`status: COMPLETE`, `verdict: E47_K3V2_SM75_512K_VERIFIED`, `simulation_only: false`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`). Operation SILICON E47 bridges the real-LLM simulation results of Bundles 15–16 (`E43`–`E46`) directly to compiled Turing `sm_75` silicon by building, compiling, and verifying **`e47_k3v2_pack`**:

- **Format (`84 B/kv`, exact byte-iso with `E41` `e41_k2v3_pack`):** Symmetric `SignFWHT128` (`rademacher_mask_u32 = ["0xfdb90a4", "0xc10ce303", "0x9f83877a", "0xade3df97"]`) + **3-bit Unbiased-IP keys** (`50 B/token/head`: tiled contiguous `2+1` bitplanes `lo2` 32 B + `hi1` 16 B + 2 B FP16 scale `s_uip = ||k||^2 / <k, u>`, levels `{-7,-5,-3,-1,+1,+3,+5,+7}`, `OPT_DELTA_3BIT = 0.586`) + **2-bit L2/MMSE values** (`34 B/token/head`: 32 B `uint32[8]` + 2 B FP16 scale `s_l2 = <v, u> / ||u||^2`, levels `{-3,-1,+1,+3}`, `OPT_DELTA_2BIT = 0.9957`) = **`84 B/kv`** (**`10.500 GiB`** = `11,274,289,152 B` for 32 layers × 8 KV heads × `524,288` tokens), unpacked with pure `lop3.b32` + `HFMA2` into conflict-free `16,640 B` SMEM with zero register spills across all `50/50` PTXAS symbols and `40/40` runtime kernels.

> **Scope & Provenance Disclosure:** The bundled JSON receipt is **100% byte-identical** to the verbatim archived live Tesla T4 capture (`112,979 B`, file SHA-256 `2c6debf68d03f6aa3bf90b3af79fe3a7ff0d9725a9497f919f35e8cfe6f06358`, canonical compact-ASCII `receipt_sha256: b9f57e0fc1b6f805f8b1c589664962854458602b7044a602bd5c4e9a9d6bf976`, `script_sha256: 9911de34...`, `cuda_source_sha256: 6a5dd3d0...`, `total_wall_s: 356.33`) with zero OPSEC pattern hits and zero redactions. Suites 2a and 2b use synthetic Llama-3-8B weights and uniform `0x55AA55AA` KV payloads (omitting RoPE and KV append); Suite 2a beats byte-iso `e41_k2v3_pack` in `16/16` cells on median time (`13/16` on mean, wall, and event time, reversing on the 3 matched/lower-clock cells); Suite 2b ran arms sequentially (causing `85°C` / `616.8 MHz` thermal throttling on `e41_k2v3_pack` at `M=16` — Suite 2b MUST NOT be cited for relative speed claims) and excludes `2,004.0 MiB` of untied FP16 `embed_tokens` + `lm_head`; Suite 3 evaluates `480` real post-RoPE `Qwen/Qwen2.5-1.5B-Instruct` attention heads directly through the compiled `sm_75` CUDA kernels (`cos >= 0.9999995` vs Python FP32 simulator) with honest per-layer `L0` cosine/MSE nuance disclosed below.

---

## Bundled Files

- [`receipts/e47_k3v2_512k_sm75_t4_receipt.json`](./receipts/e47_k3v2_512k_sm75_t4_receipt.json) — Verbatim byte-identical live Tesla T4 E47 receipt (`112,979 B`, file SHA-256 `2c6debf68d03f6aa3bf90b3af79fe3a7ff0d9725a9497f919f35e8cfe6f06358`, canonical compact-ASCII `receipt_sha256: b9f57e0fc1b6f805f8b1c589664962854458602b7044a602bd5c4e9a9d6bf976`, `script_sha256: 9911de34598074ea83456fa1a3b25d47864712b33a766e42e3f026fc2dc41018`, `cuda_source_sha256: 6a5dd3d01ab4d4ce7b3d3664f9e8533a81d0c5eccb897fae35ad9c395948a865`, `started_utc: 2026-12-25T22:08:30Z`, `finished_utc: 2026-12-25T22:14:26Z`, `total_wall_s: 356.33`).
- [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) — Strict RFC 8259 provenance, verbatim SHA-256 pins (receipt, `README.md`, validator, and test suite), verified headline metrics across all 4 suites, and mandatory disclosures.
- Validator: [`../src/silicon_research/e47_k3v2_512k_sm75_validator.py`](../src/silicon_research/e47_k3v2_512k_sm75_validator.py) (pure stdlib, zero bare `assert`s, `python3 -B -O`-safe, `mypy --strict` clean).
- Test suite: [`../tests/test_bundle17_e47_validator.py`](../tests/test_bundle17_e47_validator.py) (hermetic positive & adversarial mutation tests).

---

## Hardware, Software & Quantizer Provenance

- **GPU & Execution Window:** `Tesla T4` (`compute_capability: [7, 5]`, `gpu_uuid_sha8: "88754e92"`, `40` SMs, driver `580.82.07`, `15,360 MiB` total VRAM, `70.0 W` board power limit, `45°C / 300.0 MHz` at start → `79°C / 1590.0 MHz` at end), `started_utc: "2026-12-25T22:08:30Z"`, `finished_utc: "2026-12-25T22:14:26Z"`, `total_wall_s: 356.33`.
- **Toolchain:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, `nvcc V13.0.88`, build flags `["-O3", "--use_fast_math", "-arch=sm_75", "-Xptxas", "-v"]` (`11.095 s`).
- **Rademacher Sign Mask (`SignFWHT128`):** `["0xfdb90a4", "0xc10ce303", "0x9f83877a", "0xade3df97"]` (first 16 bytes of `SHA-256("SILICON-E39-RADEMACHER-128")` unpacked as 4 little-endian `uint32` words).
- **Quantizer Constants (`byte_iso_with_e41_k2v3: true`):** `opt_delta_3bit = 0.586` (`k3_levels = [-7,-5,-3,-1,1,3,5,7]`, `k3_scale_mode = "unbiased_ip (||k||^2 / <k, u>)"`, `50 B/row` = `32 B lo2 + 16 B hi1 + 2 B FP16 scale`), `opt_delta_2bit = 0.9957` (`v2_levels = [-3,-1,1,3]`, `v2_scale_mode = "exact_l2_mmse (<v, u> / ||u||^2)"`, `34 B/row` = `32 B uint32[8] + 2 B FP16 scale`), total **`84 B/kv`** (`e41_k2v3_pack = 84 B/kv`, `e41_k2v2_pack = 68 B/kv`).

---

## Headline Verified Findings

### 1. Suite 0 — Zero-Spill `sm_75` Compilation (`50/50` PTXAS) & Runtime (`40/40` `cudaFuncGetAttributes`)

- **Compiler (`nvcc -Xptxas -v`):** **`50/50`** PTXAS symbols report explicit **`0 B` stack frame, `0 B` spill stores, and `0 B` spill loads** (`total_stack_bytes = 0`, `total_spill_store_bytes = 0`, `total_spill_load_bytes = 0`, `total_spill_bytes = 0`, `zero_register_spills: true`, compile wall `11.095 s`).
- **Runtime (`cudaFuncGetAttributes`):** **`40/40`** audited runtime kernels report explicit **`local_bytes == 0`** (`all_kernels_local_bytes_zero: true`).

| Kernel Group (Count) | Registers | Shared Mem (B) | Local Mem (B) | Max Blocks / SM |
|---|---:|---:|---:|---:|
| `e47_k3v2_attn_kernels` (`5`: `<1,4>`, `<2,2>`, `<4,1>`) | `161–192` | `16,640` | **`0`** | `2–3` |
| `e41_k2v3_attn_kernels` (`5`: `<1,4>`, `<2,2>`, `<4,1>`) | `158–192` | `16,640` | **`0`** | `2–3` |
| `e41_k2v2_attn_kernels` (`5`: `<1,4>`, `<2,2>`, `<4,1>`) | `161–188` | `16,640` | **`0`** | `2–3` |
| `e47_sign_fwht128_k3v2_1warp` / `k2v3` / `k2v2` (`3`) | `27` / `26` / `23` | `0` | **`0`** | `16` |
| Other aux & W4A16 RMSNorm/SwiGLU layer kernels (`22`) | `12–103` | `0–28,672` | **`0`** | `2–8` |

Execution plan (`spill_free: true`, `waves = 1.0` across all 3 arms): `M ∈ {1, 2, 4}` uses `<1,4> 3/SM` (`15` splits, `120` CTAs), `M = 8` uses `<2,2> 3/SM` (`15` splits, `120` CTAs), `M = 16` uses `<4,1> 2/SM` (`10` splits, `80` CTAs).

### 2. Suite 1 — Hardware Probes, `6/6` Kernel-vs-FP32 Numerical Parity & `20/20` Negative Controls

- **Hardware Probes (`pass: true`):** `sign_hadamard_orthogonality_err = 5.960464e-08`, `i2_lop3_unpack_exact = 64/64` (wrong bias `0/64`), `i3_lop3_unpack_exact = 128/128` (wrong bias `0/128`), `i2_tile_4096_exact = 4,096/4,096`, `i3_tile_4096_exact = 4,096/4,096`, `50 B K + 34 B V = 84 B/kv` (`10.500 GiB` @ 512K 32L), zero-error (`cos = 1.0`, `max_abs_err = 0.0`) CUDA vs PyTorch FP32 reference for quantized `k3_uip`, `v2_mmse`, and 1-warp `SignFWHT128` K3/V2 pack encodings, and FP16-tolerance parity for 1-warp `SignFWHT128` `q_rot` (`cos = 1.0`, `max_abs_err = 0.0003824234`, `rel_l2 = 0.0002080`).
- **Kernel-vs-Dequantized-FP32 Numerical Parity Grid (`6/6` cells PASS, all `finite: true`, `max_abs_err <= 0.000617`, exact max `0.000616312`):**

| Cell | `e47_k3v2` vs Deq FP32 (`cos` / `max_abs` / `rel_l2`) | `e41_k2v3` vs Deq FP32 (`max_abs` / `rel_l2`) | `e41_k2v2` vs Deq FP32 (`max_abs` / `rel_l2`) | Synthetic vs Unquant FP32 (`k3v2` / `k2v3` / `k2v2` cos)\* |
|---|---|---|---|---|
| `L1024_M1` | `1.0` / `0.0004884` / `0.0002089` | `0.0004849` / `0.0002070` | `0.0004858` / `0.0002100` | `0.9448` / `0.9835` / `0.9448` |
| `L1024_M16` | `1.0` / `0.0006113` / `0.0002110` | `0.0006047` / `0.0002101` | `0.0006446` / `0.0002110` | `0.9440` / `0.9831` / `0.9440` |
| `L8192_M1` | `1.0` / `0.0004935` / `0.0002083` | `0.0004908` / `0.0002107` | `0.0004857` / `0.0002109` | `0.9442` / `0.9828` / `0.9442` |
| `L8192_M16` | `1.0` / `0.0006163` / `0.0002118` | `0.0006020` / `0.0002107` | `0.0006531` / `0.0002119` | `0.9451` / `0.9836` / `0.9451` |
| `L32768_M1` | `1.0` / `0.0004859` / `0.0002130` | `0.0004946` / `0.0002105` | `0.0005054` / `0.0002102` | `0.9448` / `0.9833` / `0.9448` |
| `L32768_M16` | `1.0` / `0.0005909` / `0.0002101` | `0.0006601` / `0.0002114` | `0.0005983` / `0.0002112` | `0.9452` / `0.9834` / `0.9452` |

\* On Suite 1's synthetic anisotropic outlier-channel Gaussian K/V with planted needles (where 4 sharp needles isolate attention onto high-variance random V vectors), 2-bit V quantization noise governs unquantized output cosine (`~0.944–0.945` for `K3V2`/`K2V2` vs `~0.983` for 3-bit-V `K2V3`). Suite 1 verifies close numerical parity between the compiled CUDA attention kernel and the dequantized FP32 reference across all 6 grid cells — each cell has small nonzero FP16/fast-math rounding error (`cos = 1.0` at `%.7g`, `max_abs_err` in `0.0004859–0.000616312`, `max_abs_err <= 0.000617`, `rel_l2 <= 0.0002130`, alongside `sign_fwht_1warp_q_rot` `max_abs_err = 0.0003824234`); real-LLM attention routing where 3-bit K dominates 2-bit K is evaluated in Suite 3. Full-layer sanity at `L=8192`: `M=1` `finite: true` (`output_rms = 0.4508036`), `M=16` `finite: true` (`output_rms = 0.4671671`).

- **Negative Controls (`20/20` rejected across `L ∈ {8192, 32768}` × `M ∈ {1, 16}`):**
  - `corrupt_k3_bitplane2_only` (`4/4` rejected): cosine collapses to **`0.3317–0.3685`** (`rel_l2 = 0.9303–0.9434`), proving K3's 3rd `hi1` bitplane is live in compiled CUDA hardware.
  - `zero_k3_scale` (`4/4`): cosine `0.3330–0.3690`; `zero_v2_scale` (`4/4`): cosine `0.0`, `rel_l2 = 1.0`; `wrong_rademacher_sign_seed` (`4/4`): cosine `0.3349–0.3693`; `negated_v2_scale` (`4/4`): cosine `-1.0`, `rel_l2 = 2.0`.

### 3. Suite 2a — Paired ABBA Single-Layer Head-to-Head Speed Sweep (`16/16` Median Wins; `13/16` Mean/Wall/Event)

Burn-in: `18.83 s`, `51°C → 62°C`, `1065.0 MHz`, NVML energy counter active (`advanced 54151 mJ in 0.80 s`). Every cell runs a randomized 6-block ABBA palindrome (`order + order[::-1]`) across all 3 arms with `10,000`-resample bootstrap 95% CIs on `median(rival) / median(e47_k3v2_pack)`. All `48/48` arm-cells are `all_finite: true` with `wall_vs_event_gap_pct <= 1.3077%` (`e47_k3v2_pack` `<= 0.5418%`).

| Kind | `L` | `M` | `e47_k3v2` Med ms (SM MHz, °C, W) | `e41_k2v3` Med ms (SM MHz, °C, W) | `e41_k2v2` Med ms (SM MHz) | `K3V2` vs `K2V3` Speedup [95% CI] | `ΔSM Clk` (`K3V2−K2V3`) | `K3V2` vs `K2V2` |
|---|---|---:|---|---|---|---:|---:|---:|
| `attn` | `32k` | 1 | `0.1746` (`1045.6`, `63`, `52.4`) | `0.1785` (`1008.9`, `63`, `79.1`) | `0.1579` (`1097.2`) | **`1.0227×`** `[1.0222, 1.0233]` | `+36.8 MHz` | `0.9047×` |
| `attn` | `32k` | 16 | `0.3788` (`1139.1`, `67`, `52.4`) | `0.3932` (`979.1`, `67`, `68.8`) | `0.3549` (`1162.8`) | **`1.0379×`** `[1.0376, 1.0384]` | `+160.0 MHz` | `0.9368×` |
| `attn` | `128k` | 1 | `0.7167` (`912.0`, `70`, `65.4`) | `0.7488` (`859.9`, `70`, `80.0`) | `0.6421` (`929.5`) | **`1.0448×`** `[1.0429, 1.0560]` | `+52.1 MHz` | `0.8960×` |
| `attn` | `128k` | 16 | `1.5153` (`1080.0`, `71`, `69.5`) | `1.5647` (`954.4`, `72`, `68.0`) | `1.4090` (`1140.0`) | **`1.0326×`** `[1.0314, 1.0642]` | `+125.7 MHz` | `0.9299×` |
| `attn` | `256k` | 1 | `1.4769` (`871.2`, `74`, `65.0`) | `1.5462` (`821.2`, `74`, `77.7`) | `1.3005` (`899.2`) | **`1.0470×`** `[1.0461, 1.0472]` | `+50.0 MHz` | `0.8806×` |
| `attn` | `256k` | 16 | `3.0747` (`1067.9`, `74`, `65.3`) | `3.1942` (`904.6`, `75`, `52.3`) | `2.8774` (`1126.3`) | **`1.0389×`** `[1.0359, 1.0632]` | `+163.3 MHz` | `0.9358×` |
| `attn` | `512k` | 1 | `3.1292` (`807.6`, `77`, `69.0`) | `3.2998` (`765.2`, `77`, `65.6`) | `2.6890` (`919.0`) | **`1.0545×`** `[1.0543, 1.0553]` | `+42.3 MHz` | `0.8593×` |
| `attn` | `512k` | 16 | `6.3121` (`1029.2`, `78`, `64.0`) | `6.5637` (`916.7`, `78`, `69.9`) | `5.8776` (`1077.7`) | **`1.0399×`** `[1.0385, 1.0652]` | `+112.5 MHz` | `0.9312×` |
| `layer` | `32k` | 1 | `0.6817` (`928.7`, `69`, `77.3`) | `0.6929` (`850.3`, `69`, `67.5`) | `0.6596` (`956.3`) | **`1.0165×`** `[1.0153, 1.0181]` | `+78.3 MHz` | `0.9676×` |
| `layer` | `32k` | 16 | `1.0662` (`863.5`, `71`, `52.6`) | `1.1045` (`825.2`, `71`, `78.5`) | `1.0466` (`802.7`) | **`1.0359×`** `[1.0324, 1.0371]` | `+38.3 MHz` | `0.9816×` |
| `layer` | `128k` | 1 | `1.2574` (`855.6`, `72`, `60.5`) | `1.2877` (`737.6`, `73`, `66.2`) | `1.1572` (`922.5`) | **`1.0241×`** `[1.0231, 1.0255]` | `+118.0 MHz` | `0.9203×` |
| `layer` | `128k` | 16 | `2.1690` (`991.5`, `73`, `64.5`) | `2.2385` (`839.4`, `73`, `75.8`) | `2.0841` (`1022.0`) | **`1.0320×`** `[1.0177, 1.0336]` | `+152.1 MHz` | `0.9609×` |
| **`layer`** | **`256k`** | **1** | `2.0898` (**`752.7`**, `75`, `51.2`) | `2.1222` (**`778.2`**, `75`, `65.0`) | `1.8595` (`904.3`) | **`1.0155×`** `[1.0148, 1.0171]` | **`-25.5 MHz`** | `0.8898×` |
| `layer` | `256k` | 16 | `3.7663` (`1009.3`, `76`, `65.3`) | `3.8926` (`873.0`, `76`, `70.9`) | `3.5660` (`1032.3`) | **`1.0335×`** `[1.0252, 1.0347]` | `+136.3 MHz` | `0.9468×` |
| **`layer`** | **`512k`** | **1** | `3.8523` (**`719.0`**, `79`, `64.9`) | `3.9944` (**`712.2`**, `79`, `62.7`) | `3.3606` (`852.8`) | **`1.0369×`** `[1.0250, 1.0377]` | **`+6.8 MHz`** | `0.8724×` |
| **`layer`** | **`512k`** | **16** | `7.1869` (**`894.3`**, `81`, `65.4`) | `7.4218` (**`909.1`**, `80`, `64.6`) | `6.7564` (`1018.4`) | **`1.0327×`** `[1.0306, 1.0622]` | **`-14.8 MHz`** | `0.9401×` |

- **Median vs. mean/wall/event time & SM-clock telemetry:** `e47_k3v2_pack` beats byte-iso `e41_k2v3_pack` in **`16/16` cells on median time** (`+1.55%` to `+5.45%`, comprising `1` clock-matched cell within `+-10 MHz` [`layer 512k M1` `+6.8 MHz`], `2` lower-clock cells [`layer 256k M1` `-25.5 MHz`, `layer 512k M16` `-14.8 MHz`], and `13` higher-clock cells [`+36.8` to `+163.3 MHz`]). However, on **mean, wall, and event time**, `e47_k3v2_pack` wins **`13/16` cells** and **reverses specifically on those 3 matched/lower-clock cells** (`layer 256k M1` wall `0.9556×`, `layer 512k M1` wall `0.9750×`, `layer 512k M16` wall `0.9506×`), while the 13 cells where mean, wall, and event time also favor `e47_k3v2_pack` coincide with higher SM clocks (`+36.8` to `+163.3 MHz`) under the T4's `70.0 W` board power cap. Suite 2a therefore demonstrates a **`16/16` median-time speedup** (`13/16` on mean/wall/event), with matched/lower-clock mean/wall/event reversals disclosed rather than claimed as a clock-independent speedup.
- **NVML energy counter granularity:** Some short `~0.26 s` blocks report transient `avg_power_w` up to `80.0 W` (or down to `51.2 W`) because T4's `nvmlDeviceGetTotalEnergyConsumption` counter updates on coarse `~50–100 ms` boundaries relative to `0.26 s` block windows — a polling-quantization artifact, not a breach of the `70.0 W` limit.

### 4. Suite 2b — Live 32-Layer `512K` (`L = 524,288`) Physical Residency Proof

After freeing Suite 2a buffers, Suite 2b physically allocates all 32 distinct Llama-3-8B W4A16 weight layers (`3,432.00 MiB` 32L W4 weights + `8.25 MiB` baseline = `3,440.25 MiB` `torch_allocated`) plus all 32 distinct layers of `512K` KV cache on one 16 GB Tesla T4 (`15,360.0 MiB` NVML / `14,912.69 MiB` `cudaMemGetInfo`), executes `3` warm-up + `10` timed unchained 32-layer decode passes at `M=1` and `M=16`, and frees cleanly back to baseline (`622.19 MiB` NVML / `174.88 MiB` `cudaMemGetInfo`).

| Arm | `B/kv` | 32L KV Exact (`GiB`) | Peak `M=16` NVML Used (Free) | Peak `M=16` `cudaMemGetInfo` Used (Free) | Peak `M=16` `torch` Alloc / Res | Live `M=1` Med ms (tok/s, MHz, °C) | Live `M=16` Med ms (tok/s, MHz, °C) |
|---|---:|---:|---|---|---|---|---|
| **`e47_k3v2_pack`** | **84** | **`10.500`** (`11,274,289,152 B`) | **`14,784.19`** (`575.81 MiB`) | **`14,336.88`** (`575.81 MiB`) | `14,196.68 / 14,204.0 MiB` | `128.20` (`7.80`, `717.9`, `82°C`) | `230.77` (`69.33`, `948.7`, `83°C`) |
| `e41_k2v3_pack` | 84 | `10.500` (`11,274,289,152 B`) | **`14,784.19`** (`575.81 MiB`) | **`14,336.88`** (`575.81 MiB`) | `14,196.68 / 14,204.0 MiB` | `141.10` (`7.09`, `626.0`, `84°C`) | `360.17`\* (`44.42`, **`616.8`**, **`85°C`**) |
| `e41_k2v2_pack` | 68 | `8.500` (`9,126,805,504 B`) | `12,744.19` (`2,615.81 MiB`) | `12,296.88` (`2,615.81 MiB`) | `12,148.67 / 12,164.0 MiB` | `120.12` (`8.33`, `733.0`, `84°C`) | `225.79` (`70.86`, `969.4`, `84°C`) |

\* **Mandatory Suite 2b disclosures:**
1. **Sequential `85°C` thermal throttling on `e41_k2v3_pack`:** Suite 2b runs arms **sequentially** (`e47_k3v2_pack` → `e41_k2v3_pack` → `e41_k2v2_pack`), not interleaved. During `e41_k2v3_pack`, the passive T4 reached **`85°C` thermal throttling** at `M=16`, dropping SM clocks to **`616.8 MHz`** (`58.3 W`, IQR `47.88 ms`, `360.17 ms`) vs `948.7 MHz` (`83°C`) for `e47_k3v2_pack` and `969.4 MHz` (`84°C`) for `e41_k2v2_pack`. **Suite 2b MUST NOT be cited for relative speed claims; Suite 2a's paired ABBA sweep (`16/16` median wins `+1.55%` to `+5.45%`; `13/16` mean/wall/event wins with reversals on the 3 matched/lower-clock cells) is the valid speed comparison.**
2. **Excluded `2,004.0 MiB` untied FP16 `embed_tokens` + `lm_head`:** Suite 2b allocates all 32 transformer decoder layers (`3,432.00 MiB` W4A16 linear weights + `8.25 MiB` baseline = `3,440.25 MiB` `torch_allocated`, plus `10.500 GiB` 512K KV) and **excludes** Llama-3-8B's untied FP16 `embed_tokens` (`1,002.0 MiB`) and `lm_head` (`1,002.0 MiB`, **`2,004.0 MiB`** combined). Adding `2,004.0 MiB` exceeds the remaining `575.81 MiB` free VRAM (`14,784.19 + 2,004.0 > 15,360.0 MiB`); full-model 512K fit on one 16 GB T4 therefore requires W4-quantized embeddings (`532.31 MiB`, proven live in Bundle 14 / E42) or CPU-resident embedding lookup.
3. **Synthetic weights & uniform `0x55AA55AA` KV:** Both Suite 2a and Suite 2b use synthetic weights and uniform `0x55AA55AA` KV bit patterns purely to measure kernel latency and physical VRAM residency; real-LLM quality is proven in Suite 3.

### 5. Suite 3 — Compiled `sm_75` CUDA Kernel Real `Qwen/Qwen2.5-1.5B-Instruct` Quality Proof (`480` Heads)

Model `Qwen/Qwen2.5-1.5B-Instruct` (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `1,543,714,304` params, `28` layers, `12` Q / `2` KV heads, `head_dim = 128`), dataset `Salesforce/wikitext` (`wikitext-2-raw-v1/test-00000-of-00001.parquet`, SHA `b08601e04326c79dfdd32d625aee71d232d685c3`, `text_sha256: 430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9`), `8` non-overlapping `4,096`-token windows (`window_starts = [0, 36846, 73692, 110538, 147384, 184230, 221076, 257922]`, stride `36,846 >= 4,164`) across layers `[0, 7, 14, 21, 27]` (`40` layer×window pairs × `12` Q heads = **`480` heads**). Window-0 capture verification against live SDPA: `min_cosine_vs_live_sdpa = 1.0` (`rel_l2 <= 0.0002375`). `6:1` GQA is mapped cleanly into the compiled `GQA=4` `sm_75` kernel via `M_PAD = 2` (8 Q slots per KV head, slots `6..7` zero-padded and discarded).

| Regime | Arm (`B/kv`) | Logit RMSE | Softmax KL | Attn Cosine | Attn MSE | Attn Rel L2 | Kernel vs PySim Cos (Worst) |
|---|---|---:|---:|---:|---:|---:|---:|
| `s0r0_pure_kernel` | **`e47_k3v2_pack` (`84`)** | **`0.80935`** | **`0.12406`** | **`0.95463`** | **`0.01942`** | **`0.29681`** | `0.9999999` (`0.9999995`) |
| `s0r0_pure_kernel` | `e41_k2v3_pack` (`84`) | `1.52875` | `0.46129` | `0.94329` | `0.02957` | `0.33234` | `0.9999999` (`0.9999989`) |
| `s0r0_pure_kernel` | `e41_k2v2_pack` (`68`) | `1.52875` | `0.46129` | `0.92142` | `0.03716` | `0.38875` | `0.9999999` (`0.9999988`) |
| `s4r64_hybrid_kernel` | **`e47_k3v2_pack` (`84`)** | **`0.65905`** | **`0.04169`** | **`0.98894`** | **`0.01052`** | **`0.12376`** | **`1.0`** (**`1.0`**) |
| `s4r64_hybrid_kernel` | `e41_k2v3_pack` (`84`) | `1.24805` | `0.18220` | `0.98142` | `0.01333` | `0.15585` | `1.0` (`0.9999996`) |
| `s4r64_hybrid_kernel` | `e41_k2v2_pack` (`68`) | `1.24805` | `0.18220` | `0.97757` | `0.01824` | `0.17534` | `1.0` (`1.0`) |

Head-to-head `e47_k3v2_pack` vs byte-iso `e41_k2v3_pack`:
- **`s0r0_pure_kernel`:** **`3.718×` (`3.72×`) lower Softmax KL** (**`40/40`** wins), **`40/40`** logit RMSE wins, **`+0.01133`** aggregate cosine (`20/40` pairs), **`1.523×` lower aggregate MSE** (`19/40` pairs).
- **`s4r64_hybrid_kernel`:** **`4.371×` (`4.37×`) lower Softmax KL** (**`40/40`** wins), **`40/40`** logit RMSE wins, **`+0.00752`** aggregate cosine (`28/40` pairs), **`1.267×` lower aggregate MSE** (`27/40` pairs).

#### Per-Layer Breakdown & Honest `L0` Cosine Nuance

| Layer | `s0r0` KL (`K3V2` vs `K2V3`, Ratio) | `s0r0` Cos (`K3V2` vs `K2V3`) | `s0r0` MSE (`K3V2` vs `K2V3`) | `s4r64` KL (`K3V2` vs `K2V3`, Ratio) | `s4r64` Cos (`K3V2` vs `K2V3`) | `s4r64` MSE (`K3V2` vs `K2V3`) |
|---|---:|---:|---:|---:|---:|---:|
| **`L0`** | `0.29993` vs `1.13979` (**`3.80×`**) | `0.95471` vs **`0.97510`** | `0.00724` vs **`0.00395`** | `0.03914` vs `0.26329` (**`6.73×`**) | `0.99833` vs **`0.99927`** | `0.00028` vs **`0.00012`** |
| `L7` | `0.06377` vs `0.16913` (**`2.65×`**) | `0.95017` vs `0.95711` | `0.00912` vs `0.00753` | `0.01718` vs `0.06268` (**`3.65×`**) | **`0.99883`** vs `0.99766` | **`0.00018`** vs `0.00037` |
| `L14` | `0.11255` vs `0.36293` (**`3.22×`**) | **`0.91731`** vs `0.87782` | **`0.01865`** vs `0.03187` | `0.07113` vs `0.26440` (**`3.72×`**) | **`0.96628`** vs `0.93422` | **`0.01786`** vs `0.03128` |
| `L21` | `0.09584` vs `0.46526` (**`4.85×`**) | **`0.97120`** vs `0.93160` | **`0.02071`** vs `0.05820` | `0.04216` vs `0.18164` (**`4.31×`**) | **`0.99254`** vs `0.98736` | **`0.00515`** vs `0.00834` |
| `L27` | `0.04822` vs `0.16933` (**`3.51×`**) | **`0.97974`** vs `0.97484` | **`0.04138`** vs `0.04630` | `0.03882` vs `0.13897` (**`3.58×`**) | **`0.98872`** vs `0.98859` | `0.02915` vs `0.02654` |

`K3V2` wins Softmax KL on **all 5 layers (`40/40` pairs)** in both regimes, while at **`L0`** (and `L7` under `s0r0`, plus `L27` MSE under `s4r64`) where concentrated sink/local attention is less sensitive to moderate logit noise, 3-bit value precision gives `K2V3` slightly higher output cosine / lower MSE. In middle and deep semantic layers (`L14`, `L21`), where 2-bit key noise severely misroutes softmax weights (`L21` `s0r0` KL `0.4653` vs `0.0958`, `4.85×` worse), 3-bit keys dominate both KL and output reconstruction, driving the aggregate wins and aligning with Bundles 15–16 across all 4 pretrained LLMs: against same-size `K2V3`, Passkey NIAH **tied** at `100%` (`100/100` each on Bundle 15; `60/60` each on E44, E45, and E46), KL divergence was strictly lower on all 4 models, and point-estimate WikiText-2 PPL was lower on all 4 models (with passage/window-level PPL contrasts significant at `p = 0.0` on E44 and E46, while not statistically significant on Bundle 15 `p = 0.06` and E45 `s4r64` `p = 0.1658`).

---

## Scope Limits & Honest Scientific Caveats

- **Zero watt credit & non-deployment scope:** `simulation_only: false`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false`. All power (W) and temperature telemetry come from NVIDIA board sensors on a `70.0 W` Tesla T4, not external AC wall-meter instrumentation.
- **Suite 2a/2b synthetic payloads, thermal throttling & excluded embeddings:** Suites 2a and 2b use synthetic Llama-3-8B weights and uniform `0x55AA55AA` KV payloads (omitting RoPE & KV append); Suite 2b ran arms sequentially (`85°C` / `616.8 MHz` thermal throttling on `e41_k2v3_pack` at `M=16`) and excludes `2,004.0 MiB` of untied FP16 `embed_tokens` + `lm_head`.
- **Suite 3 single-step attention evaluation:** Suite 3 passes real captured post-RoPE `(Q, K, V)` tensors across 5 layers (`480` heads) of `Qwen/Qwen2.5-1.5B-Instruct` at `L = 4,096` directly through the compiled `sm_75` CUDA kernels (verifying `cos >= 0.9999995` parity with the Bundles 15–16 Python simulator); end-to-end autoregressive PPL and Passkey NIAH across 4 pretrained LLMs are documented in Bundles 15–16.
- **`%.7g` float serialization & self-seal scope:** Receipt floats are serialized at 7 significant digits (`%.7g`). `receipt_sha256` proves internal canonical consistency, not cryptographic GPU hardware attestation.

---

## Related Work

- **EDEN:** Vargaftik et al., *"EDEN: Communication-Efficient and Robust Distributed Mean Estimation for Federated Learning"*, ICML 2022.
- **RaBitQ:** Gao & Long, *"RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search"*, SIGMOD 2024.
- **RaBitQCache:** Li et al., *"RaBitQCache"*, ICML 2026.
- **TurboQuant:** Zandieh et al., *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*, 2025.

---

## Quick Offline Verification

```bash
PYTHONPATH=src python3 -B -O -m silicon_research.e47_k3v2_512k_sm75_validator --archived --format summary
```
