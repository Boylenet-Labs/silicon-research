# Operation SILICON E50 -- Compiled Turing `sm_75` 1-Bit `1M`-Token Single-L2-Norm (`s_cn`) CUDA Kernel, Live 32-Layer `1M` Single-T4 Residency & Real-LLM Rescue

**Status:** Live Tesla T4 (`sm_75`) evidence archived 100% byte-identical verbatim (`cmp` + `sha256sum` verified), offline-validated (`status: OK`, `simulation_only: false`, `total_wall_s: 241.24`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false`). Operation SILICON E50 delivers the Turing `sm_75` CUDA realization of E49's single-L2-norm constant-norm 1-bit key scale **`s_cn = gamma * sqrt(pi/2) * ||k_mc||_2 / sqrt(D)`** on E42's **exact `36 B/kv` SoA layout** (`0` extra bytes, `0` extra bits, `0` decode overhead) -- eliminating E42's L1 norm warp reduction, `fabsf`, and FP32 division while rescuing real pretrained LLMs directly through compiled Turing silicon.

### Key Validated Results (Every Figure Verified Against `receipts/e50_k1v1_cn_1m_sm75_t4_receipt.json`)

1. **Exact `36 B/kv` E42 Byte-Iso Layout (`0` Extra Bytes / `0` Extra Bits):** `16 B` K sign (`uint4`) + `2 B` K FP16 scale + `16 B` V sign (`uint4`) + `2 B` V FP16 scale = **`36 B/kv` exact** (zero padding; `32L x 8 H_kv x 1,048,576 x 36 B = 9,663,676,416 B = 9,216.0 MiB = 9.000 GiB`), byte-identical to archived Bundle 14 E42 (`kv_cold_bytes_per_kv = 36`).
2. **`19/19` PTXAS & `19/19` Runtime Zero-Spill Proof + SASS Reduction (`-104` Insns, `RCP 2->0`):** `nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC --ptxas-options=-v` (`7.272 s`, AST `CUDA_SRC` SHA-256 `9b96f0772ca20e28afde1b7956aa9bb167689df6ca59e6be8385b3b9d5992e57`) compiles **`19/19` PTXAS kernels with `0 B` spill stores and `0 B` spill loads**, and **`19/19` runtime kernels (`cudaFuncGetAttributes`) with `local_size_bytes == 0`**. Disassembled `sm_75` SASS confirms `s_cn` strips **`-104` SASS instructions**, **`-5` `SHFL`**, **`-2` `MUFU` (`3->1`)**, and **`RCP 2->0`** in both K+V (`480->376`) and K-only (`336->232`) pack kernels.
3. **Bit-Exact Unpack, Adversarial Stability (`10.03x`), Paired ABBA Pack Wins (`29/30` K+V, `30/30` K-Only) & `0` Decode Overhead:**
   - `lop3_1bit_unpack_probe_max_err = 0.0`; `6/6` exactness cases x `2` arms (`12/12` `all_finite: true`, `cosine >= 0.99999952`, `max_abs_err <= 3.655e-05`); `3/3` negative controls strongly degraded (`wrong_rademacher_seed_cos = 0.3187`, `zero_k_scales_cos = 0.2306`, `flipped_k_bits_cos = -0.0100`).
   - On an adversarial 1-sparse post-FWHT key (`||k||_2 = 9.9989`), `uip_raw` inflates the reconstructed norm by **`11.3149x`** (`113.14`), whereas `s_cn` (`gamma = 0.90`) stays bounded at **`1.1282x`** (`11.28`) -- a **`10.029x`** blowup reduction.
   - Paired ABBA pack benchmarks across `S in {4K, 32K, 128K, 512K, 1M}` (`3` rounds = `6` blocks/arm/length = `30` blocks): `e50_k1v1_cn_pack` wins **`29/30` K+V blocks** (`+2.11%` to `+5.36%`, `93.67-105.60 GB/s`) and **`30/30` K-only blocks** (`+9.09%` to `+13.39%`, `87.17-101.81 GB/s`), with every 95% bootstrap CI lower bound strictly `> 1.0`.
   - Paired ABBA decode across `S in {128K, 512K, 1M}` x `M in {1, 16}` confirms **`6/6` zero-decode-overhead cells** (`zero_decode_overhead_verified: true`, **`uip_raw_ms / s_cn_ms` speedup ratio `0.9994x-1.0237x`**, where **`> 1.0` means `s_cn` is faster**, e.g., `6.5770 / 6.4245 = 1.0237x` at `1M`, `M=1` and `3.2113 / 3.2133 = 0.9994x` at `512K`, `M=1`). Continuous-Q `mma.sync` beats secondary 1-bit POPC Q1 by `1.167x-1.202x` (`M=1`) and `2.728x-2.854x` (`M=16`). Cross-experiment reference against archived Bundle 14 E42 live 32L continuous-Q `pure_1m_fused_wmma_qfp16` (`1,662.56 ms` / `9.62 tok/s` @ `1M`, `M=16`; `355.15 ms` / `2.82 tok/s` @ `M=1`) shows `3.92x` at `1M`, `M=16` (`424.23 ms` / `37.72 tok/s`) and `1.68x` at `M=1` (`210.90 ms` / `4.74 tok/s`), NOT an in-session ABBA pair.
4. **Live 32-Layer `1M`-Token Single-T4 Synthetic Residency (`13,880.19 / 15,360.0 MiB` NVML, Excluded `2,004.0 MiB` Disclosed):** Physically allocates all 32 distinct `1,048,576`-token `e50_k1v1_cn` layers (`9,216.0 MiB` = `9.000 GiB`) + 32L W4-g128 linear/norm weights (`3,536.51 MiB`) + 4K FP16 hot window (`512.0 MiB`) = `13,264.51 MiB` resident tensors (`0` host swap), landing at **`13,880.19 / 15,360.0 MiB` NVML** (`1,479.81 MiB` free) post-alloc and **`13,882.19 / 15,360.0 MiB` NVML** (`1,477.81 MiB` free; `13,434.88 MiB` `cudaMemGetInfo`; `13,435 MiB` `nvidia-smi`) at live 32L decode peak, with finite outputs (`M=1`: `210.90 ms`, `4.74 tok/s`; `M=16`: `424.23 ms`, `37.72 tok/s`; `97.48%` / `99.90%` of projected `1L x 32`) and clean post-free return (`622.19 MiB` NVML). **Explicit disclosure:** `2,004.0 MiB` of untied Llama-3-8B FP16 `embed_tokens` (`1,002.0 MiB`) + `lm_head` (`1,002.0 MiB`) are excluded; adding both in FP16 would push footprint to `15,884.2 MiB > 15,360.0 MiB`, requiring W4-quantized embeddings (`~532 MiB` as in E42) or CPU lookup.
5. **All-64-Layer CUDA-vs-Python Parity (`min cos = 0.99999803`) & End-to-End Compiled-Kernel Real-LLM Rescue (`-9.11` / `-3.61` PPL, `8/8` Windows Each):**
   - Across **all `64` real transformer layers** (`28L` `Qwen/Qwen2.5-1.5B-Instruct` + `36L` `Qwen/Qwen2.5-3B-Instruct`, `4,096`-token WikiText-2 + Passkey needle), compiled `sm_75` kernels match Python FP32 simulation with a global minimum cosine of **`0.99999803`** (`>= 0.99999` across every model, regime, and arm) while lowering Softmax KL and lifting Top-1 and needle cold-argmax recovery.
   - Hooking the compiled `sm_75` pack + decode kernels directly into HuggingFace `ALL_ATTENTION_FUNCTIONS` across all layers (`224` hook calls/arm on `1.5B`, `288` on `3B`, `8` windows = `2,048` eval tokens) measures end-to-end 4K WikiText-2 PPL rescue on real Turing silicon:
     - **`Qwen2.5-1.5B` (4K):** `uip_raw` `23.4578` -> `cn_g90` **`14.3453`** (**`-9.11` PPL**, `dNLL = -0.4918`, **`8/8` windows**, `p = 0.0`, `A_BETTER`; rescuing 1-bit from worse than zeroing cold KV `18.6256` to `-4.28` PPL better than zeroing cold KV; `fp16_ref = 10.3579`).
     - **`Qwen2.5-3B` (4K):** `uip_raw` `15.3740` -> `cn_g90` **`11.7608`** (**`-3.61` PPL**, `dNLL = -0.2679`, **`8/8` windows**, `p = 0.0`, `A_BETTER`; `fp16_ref = 8.7302`, `neg_ctrl_zero_cold = 16.3487`).
     - **2K E49-aligned check:** `cn_g90` beats `uip_raw` **`8/8` windows (`p = 0.0`)** on both `Qwen2.5-1.5B` (`17.1432->11.5249`, `-5.62` PPL) and `Qwen2.5-3B` (`11.5965->10.3946`, `-1.20` PPL).

Verify archive integrity and re-validate offline (pure stdlib, no GPU or `torch` required):
```bash
sha256sum -c SHA256SUMS.txt
python3 -m silicon_research.e50_k1v1_cn_1m_sm75_validator --archived
```

## 1. Frozen Evidence Artifacts & Cryptographic Seals

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `receipts/e50_k1v1_cn_1m_sm75_t4_receipt.json` | 99434 | `9c5dfd9f41df48f43c916d2efd3f6cd976312443b3028064151a136edb6a17bb` | Bundled verbatim live Tesla T4 self-sealed receipt (`timestamp_utc: 2026-12-25T23:33:47Z`, `total_wall_s: 241.24`, `status: OK`, canonical `receipt_sha256: 83c2d45561087371eb3c10ebfec15e3f40df8bdd11593d7f66d236b9d9e461fa`) |
| `e50_k1v1_cn_1m_sm75_t4.py` (unbundled) | 171780 | `04bcd7b958e0083bfe17dd6f5fdbba8c4296e939274aebce0d151fb83ed2026f` | Unbundled benchmark generator script (pinned by digest in `BUNDLE_MANIFEST.json`; AST `CUDA_SRC` SHA-256 `9b96f0772ca20e28afde1b7956aa9bb167689df6ca59e6be8385b3b9d5992e57`) |

**Benign Predecessor Provenance Note:** Because `receipts/e50_k1v1_cn_1m_sm75_t4_receipt.json` is bundled 100% byte-identical verbatim, its internal note on the E42 byte-iso layout (`suite1_kernels_and_paired_abba.e42_byte_iso_verified.note`) retains the original archive relative path referencing `e42_1bit_unbiased_1m_t4_receipt.json`. In this public repository, that file is archived verbatim in Bundle 14 at [`../14_colab_t4_1bit_1m_kv_e42/receipts/e42_1bit_unbiased_1m_t4_receipt.json`](../14_colab_t4_1bit_1m_kv_e42/receipts/e42_1bit_unbiased_1m_t4_receipt.json).

### Hardware, Software & Build Provenance

- **Hardware:** `Tesla T4` (`sm_75`, `40` SMs, driver `580.82.07`, `15,360.0 MiB` NVML total / `14,912.69 MiB` `cudaMemGetInfo` total, enforced power cap `70.0 W`, `power_cap_70w_ok: true` across start/end/all stages; `hardware_start`: `47 C / 300 MHz / 11.54 W / 450.19 MiB` NVML -> `hardware_end`: `80 C / 1590 MHz / 51.65 W / 626.19 MiB` NVML).
- **Toolchain:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA runtime `13.0`, `nvcc` `Build cuda_13.0.r13.0/compiler.36424714_0`, build wall `7.272 s`.
- **Script Seal Provenance:** Executed over stdin, so `script_sha256_source` is `"cuda_src_fallback"`, matching the AST-extracted `CUDA_SRC` SHA-256 (`9b96f0772ca20e28afde1b7956aa9bb167689df6ca59e6be8385b3b9d5992e57`) in both `script_sha256` and `cuda_build_and_spill_proof.cuda_src_sha256`; the full unbundled `.py` file SHA-256 (`04bcd7b9...`) is pinned in `BUNDLE_MANIFEST.json`.
- **Dataset:** `Salesforce/wikitext`, `wikitext-2-raw-v1/test-00000-of-00001.parquet`, SHA `b08601e04326c79dfdd32d625aee71d232d685c3`, `2,891` nonempty lines, `1,288,512` chars, `text_sha256: 430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9`.

## 2. Build, Zero-Spill & `sm_75` SASS Audit (`19/19` PTXAS + `19/19` Runtime)

- **PTXAS (`nvcc --ptxas-options=-v`):** **`19/19`** compiled kernel symbols report **`0 B` spill stores** and **`0 B` spill loads** (`ptxas_all_zero_spill: true`).
- **Runtime (`cudaFuncGetAttributes`):** **`19/19`** runtime kernels report **`local_size_bytes == 0`** (`runtime_all_zero_local_mem: true`). Stage-1 continuous-Q MMA decode kernels use `168-188` registers and `16,640 B` SMEM (`2-3` blocks/SM); `e50_k1v1_cn_pack` uses `27` registers (`0 B` SMEM, `4` blocks/SM); `e50_k1_cn_pack` uses `21` registers (`0 B` SMEM, `4` blocks/SM).

| Pack Kernel (`sm_75` SASS) | Total SASS Insns | `SHFL` Insns | `MUFU` Insns | `RCP` Insns | Delta vs `uip_raw` |
|---|---:|---:|---:|---:|---|
| `e50_k1v1_uip_raw_pack` (`36 B/kv`) | `480` | `69` | `3` | `2` | baseline |
| **`e50_k1v1_cn_pack` (`36 B/kv`)** | **`376`** | **`64`** | **`1`** | **`0`** | **`-104` insns, `-5` `SHFL`, `-2` `MUFU`, `RCP 2->0`** |
| `e50_k1_uip_raw_pack` (`18 B/k`) | `336` | `37` | `3` | `2` | baseline |
| **`e50_k1_cn_pack` (`18 B/k`)** | **`232`** | **`32`** | **`1`** | **`0`** | **`-104` insns, `-5` `SHFL`, `-2` `MUFU`, `RCP 2->0`** |

## 3. Suite 1 -- Exactness, Adversarial Stability & Paired ABBA Pack/Decode Benchmarks

- **Exactness (`6` geometries x `2` arms = `12/12` `all_finite: true`):** `llama_gqa4_S1024_M1`, `llama_gqa4_S4096_M16`, `llama_gqa4_S1791_M1` (non-power-of-two tail), `qwen15b_gqa6_S4096_M1`, `qwen3b_gqa8_S4096_M1`, and `qwen15b_gqa6_causal_M64` all match FP32 reference with `cosine in [0.99999952, 1.0]`, `max_abs_err <= 3.655e-05`, `rel_l2_err <= 0.000947`, `k_word_mismatches = 0` across all 12 cells, and `k/v_scale_max_abs_err <= 0.00048828125` (`<= 1` FP16 ULP). (In `llama_gqa4_S4096_M16`, 1 single `uint32` V sign word flips at a near-zero crossing in both arms with `cosine >= 0.99999952`.)
- **Adversarial Blowup vs `s_cn` Stability:** For a 1-sparse post-FWHT key (`true_norm = 9.99893`), `uip_raw` produces `fp16_scale = 10.0` (`reconstructed_norm = 113.137`, inflation **`11.3149x`**), while `s_cn` (`gamma = 0.90`) produces `fp16_scale = 0.99707` (`reconstructed_norm = 11.281`, norm ratio **`1.1282x`**, close to `0.90 * sqrt(pi/2)`), reducing adversarial norm blowup by **`10.029x`**. Near-zero scales remain bounded (`nearzero_uip_raw_scale = 1.219e-04`, `nearzero_cn_g90_scale = 1.128e-04`).
- **Negative Controls (`3/3` degraded, `all_negative_controls_degraded: true`):** `wrong_rademacher_seed_cos = 0.31871`, `zero_k_scales_cos = 0.23057`, `flipped_k_bits_cos = -0.00997`.

### Paired ABBA Pack Benchmarks (`H_kv = 8`, `3` ABBA Rounds = `6` Blocks/Arm/Length)

| Seq Len `S` | K+V `36 B/kv` `cn` Med ms (`GB/s`) | K+V `uip_raw` Med ms | K+V Speedup `uip_raw_ms / cn_ms` [95% CI] (`Wins`) | K-Only `18 B/k` `cn` Med ms (`GB/s`) | K-Only `uip_raw` Med ms | K-Only Speedup `uip_raw_ms / cn_ms` [95% CI] (`Wins`) |
|---:|---:|---:|---|---:|---:|---|
| `4,096` | `0.1700` (`105.60`) | `0.1792` | **`1.0536x`** `[1.0417, 1.0548]` (`5/6`) | `0.0882` (`101.81`) | `0.1000` | **`1.1339x`** `[1.1317, 1.1354]` (`6/6`) |
| `32,768` | `1.4255` (`100.77`) | `1.4586` | **`1.0232x`** `[1.0231, 1.0234]` (`6/6`) | `0.7601` (`94.49`) | `0.8309` | **`1.0931x`** `[1.0929, 1.0934]` (`6/6`) |
| `131,072` | `5.7894` (`99.25`) | `6.0318` | **`1.0419x`** `[1.0418, 1.0420]` (`6/6`) | `3.0802` (`93.28`) | `3.4284` | **`1.1131x`** `[1.1130, 1.1131]` (`6/6`) |
| `524,288` | `23.5847` (`97.46`) | `24.5711` | **`1.0418x`** `[1.0407, 1.0419]` (`6/6`) | `12.7984` (`89.80`) | `13.9619` | **`1.0909x`** `[1.0909, 1.0909]` (`6/6`) |
| `1,048,576` | `49.0737` (`93.67`) | `50.1228` | **`1.0211x`** `[1.0209, 1.0392]` (`6/6`) | `26.3685` (`87.17`) | `29.0530` | **`1.1024x`** `[1.0815, 1.1122]` (`6/6`) |
| **Total Wins** | -- | -- | **`29/30` blocks** | -- | -- | **`30/30` blocks** |

### Paired ABBA Single-Layer Decode (`36 B/kv`, `H_kv = 8`, `H_q = 32`, `6/6` Zero Decode Overhead)

Speedup ratio is **`uip_raw_ms / s_cn_ms`** (`> 1.0` means `s_cn` is faster, e.g., `6.5770 / 6.4245 = 1.0237x` at `1M`, `M=1`; `3.2113 / 3.2133 = 0.9994x` at `512K`, `M=1`).

| `S` | `M` | `s_cn` MMA Med ms (`GB/s`, `proj 32L tok/s`) | `uip_raw` MMA Med ms | `uip_raw_ms / s_cn_ms` Speedup [95% CI] | `POPC_Q1` Med ms (`MMA / POPC`) |
|---:|---:|---|---:|---|---|
| `131,072` | `1` | `0.8087` (`46.68`, `38.64`) | `0.8089` | `1.0002x` `[1.0000, 1.0005]` | `0.9724` (**`1.202x`**) |
| `131,072` | `16` | `1.6568` (`22.78`, `301.78`) | `1.6578` | `1.0005x` `[0.9997, 1.0013]` | `4.7283` (**`2.854x`**) |
| `524,288` | `1` | `3.2133` (`46.99`, `9.73`) | `3.2113` | `0.9994x` `[0.9987, 1.0000]` | `3.8047` (**`1.184x`**) |
| `524,288` | `16` | `6.4756` (`23.32`, `77.21`) | `6.4819` | `1.0012x` `[0.9994, 1.0023]` | `18.1761` (**`2.807x`**) |
| `1,048,576` | `1` | `6.4245` (`47.01`, `4.86`) | `6.5770` | `1.0237x` `[0.9879, 1.0277]` | `7.4967` (**`1.167x`**) |
| `1,048,576` | `16` | `13.2437` (`22.80`, `37.75`) | `13.2585` | `1.0012x` `[1.0001, 1.0020]` | `36.1338` (**`2.728x`**) |

## 4. Suite 2 -- Live 32-Layer `1M`-Token Single-T4 Synthetic Residency (`live_32l_synthetic_residency`)

Suite 2 physically allocates all 32 distinct `1,048,576`-token `e50_k1v1_cn` layers (`Llama-3-8B` GQA: `32L`, `32 Q / 8 KV`, `D = 128`, `36 B/kv` = `9,216.0 MiB` = `9.000 GiB`) + 32L W4-g128 linear/norm weights (`3,536.51 MiB`) + 32L 4K FP16 hot window (`512.0 MiB`) = `13,264.51 MiB` resident tensors (`in_place_gpu_fill_ms = 65.18`, `zero_host_swap_verified: true`, `fits_live_16gb_t4: true`).

| Stage / Mode | NVML Used / Total (`Free`) | `cudaMemGetInfo` Used (`Free`) | `nvidia-smi` Used (`Free`) | Live 32L Med ms (`tok/s`) | Projected `1L x 32` (`Live/Proj`) | NVML Temp / SM MHz / Power |
|---|---|---|---|---|---|---|
| Baseline | `620.19 / 15,360.0` (`14,739.81 MiB`) | `172.88` (`14,739.81 MiB`) | `173` (`14,740 MiB`) | -- | -- | `66 C / 1590 / 39.97 W` |
| Post-Alloc (32L `1M`) | **`13,880.19 / 15,360.0`** (`1,479.81 MiB`) | `13,432.88` (`1,479.81 MiB`) | `13,433` (`1,480 MiB`) | -- | -- | `67 C / 1140 / 76.81 W`\* |
| Live 32L Decode `M=1` | **`13,882.19 / 15,360.0`** (`1,477.81 MiB`) | `13,434.88` (`1,477.81 MiB`) | `13,435` (`1,478 MiB`) | `210.90 ms` (**`4.74 tok/s`**) | `205.58 ms` / `4.86 tok/s` (`97.48%`) | `68 C / 1050 / 66.18 W` |
| Live 32L Decode `M=16` | **`13,882.19 / 15,360.0`** (`1,477.81 MiB`) | `13,434.88` (`1,477.81 MiB`) | `13,435` (`1,478 MiB`) | `424.23 ms` (**`37.72 tok/s`**) | `423.80 ms` / `37.75 tok/s` (`99.90%`) | `69 C / 1050 / 62.89 W` |
| Post-Free | `622.19 / 15,360.0` (`14,737.81 MiB`) | `174.88` (`14,737.81 MiB`) | -- | -- | -- | `68 C / 1590 / 45.24 W` |

\* Instantaneous NVML power read (`76.81 W`) right after bulk allocation/fill reflects a short-window telemetry excursion under the enforced `70.0 W` power limit (`power_cap_70w_ok: true`); steady live 32L decode runs at `66.18 W` (`M=1`) and `62.89 W` (`M=16`). Separate `nvidia-smi` subprocess snapshots recorded `1365 MHz` (post-alloc) and `1290 MHz` (peak) vs NVML `1140 MHz` / `1050 MHz`. Both live 32L decode runs produce `output_finite: true` (`last_layer_out_sha256_prefix`: `02aa405224fc8bf9` at `M=1`, `8e81799650f87dda` at `M=16`).
- **Cross-Experiment Reference vs Bundle 14 E42 Continuous-Q (`pure_1m_fused_wmma_qfp16`):** Against archived E42 live 32L `1M` continuous-Q decode (`1,662.56 ms` / `9.62 tok/s` at `M=16`; `355.15 ms` / `2.82 tok/s` at `M=1`), E50's `mma.sync.m16n8k8` kernel measures **`3.92x` at `M=16`** (`424.23 ms` / `37.72 tok/s`) and **`1.68x` at `M=1`** (`210.90 ms` / `4.74 tok/s`). This is a cross-experiment comparison across separate T4 runs, NOT an in-session ABBA pair.
- **Mandatory Excluded-Embeddings Disclosure:** Untied Llama-3-8B FP16 `embed_tokens` (`1,002.0 MiB`) + `lm_head` (`1,002.0 MiB`) = **`2,004.0 MiB`** are excluded from GPU residency (`projected_with_fp16_embeddings_mib = 15,884.2 > 15,360.0 MiB`, `would_exceed_t4_15360_mib: true`). Full-model `1M` residency on one 16 GB T4 therefore requires W4-quantized `embed_tokens`/`lm_head` (`~532 MiB`, proven live in Bundle 14 E42) or CPU-resident embedding lookup.

## 5. Suite 3 -- Kernel-Exact Real-LLM Rescue (`Qwen2.5-1.5B` 28L + `Qwen2.5-3B` 36L = 64 Layers)

### Suite 3A -- All-Layer `4K` `(Q, K, V)` Compiled-Kernel Audit (`64` Real Layers, `32` Tail Queries/Layer)

| Model (`Layers`, `Capture Cos Min`, `Active Needle Heads`) | Regime | Arm | CUDA vs PySim Cos Min (`Max Abs`) | Softmax KL Mean | Top-1 Attn Rec | Attn Out Cos vs FP32 | Needle Cold Argmax Rec |
|---|---|---|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` (`28L`, `0.99999988`, `124`) | `s0r0` | `uip_raw` | `0.99999976` (`1.56e-03`) | `1.6887` | `35.40%` | `0.6585` | `63.14%` |
| `Qwen2.5-1.5B` (`28L`) | `s0r0` | `cn_g090` | `0.99999976` (`1.37e-03`) | **`1.4971`** | **`37.14%`** | **`0.6760`** | **`68.21%`** |
| `Qwen2.5-1.5B` (`28L`) | `s4r64` | `uip_raw` | `0.99999964` (`4.51e-03`) | `0.6598` | `74.14%` | `0.8972` | `63.14%` |
| `Qwen2.5-1.5B` (`28L`) | `s4r64` | `cn_g090` | `0.99999964` (`4.74e-03`) | **`0.4187`** | **`87.21%`** | **`0.9458`** | **`68.21%`** |
| `Qwen2.5-3B` (`36L`, `0.99999988`, `193`) | `s0r0` | `uip_raw` | `0.99999988` (`2.86e-03`) | `1.3723` | `42.84%` | `0.6250` | `53.40%` |
| `Qwen2.5-3B` (`36L`) | `s0r0` | `cn_g090` | `0.99999982` (`2.77e-03`) | **`1.2057`** | **`46.53%`** | **`0.6479`** | **`57.15%`** |
| `Qwen2.5-3B` (`36L`) | `s4r64` | `uip_raw` | `0.99999976` (`5.88e-03`) | `0.5365` | `75.51%` | `0.8685` | `53.40%` |
| `Qwen2.5-3B` (`36L`) | `s4r64` | `cn_g090` | `0.99999952` (`6.29e-03`) | **`0.3329`** | **`86.45%`** | **`0.9216`** | **`57.15%`** |

Global minimum CUDA-vs-Python parity cosine across all 64 real layers, both regimes, and all 5 arms (`uip_raw`, `cn_g100/g095/g090/g080`) is **`0.99999803`** (`qwen25_3b`, `s0r0`, `cn_g080`; `parity_ge_0p99999_ok: true`). *Honest undamped nuance:* on `Qwen2.5-3B` `s4r64`, undamped `cn_g100` has marginally higher KL (`0.5386` vs `0.5365`) and marginally lower output cosine (`0.8677` vs `0.8685`) before damping, while `cn_g095/g090/g080` sharply lower KL (`0.4142 / 0.3329 / 0.2833`) and raise Top-1 recovery (`81.96% / 86.45% / 90.78%` vs `75.51%`).

### Suite 3B -- End-to-End Compiled-Kernel WikiText-2 PPL (`8` Windows x `256` Eval Tokens = `2,048` Tokens, `s4r64`)

| Model & Context (Hook Calls / Arm) | `fp16_ref` PPL | `neg_ctrl_zero_cold` PPL | `uip_raw` PPL | `cn_g100` PPL | `cn_g95` PPL | **`cn_g90` PPL** (`dPPL` vs `uip_raw`) | `cn_g90` vs `uip_raw` `dNLL` [95% CI] (`Wins`, `p`) | Window-0 E2E CUDA vs PySim (`cos` / `top1` / `|dNLL|`) |
|---|---:|---:|---:|---:|---:|---|---|---|
| **`Qwen2.5-1.5B` 4K** (`224`) | `10.3579` | `18.6256` | `23.4578` | `22.4510` | `16.1226` | **`14.3453`** (**`-9.11`**) | **`-0.4918`** `[-0.6293, -0.3888]` (**`8/8`**, `p=0.0`) | `0.999923` / `98.83%` / `0.00389` |
| `Qwen2.5-1.5B` 2K (`224`) | `8.4892` | `14.5437` | `17.1432` | `15.0166` | `12.5248` | **`11.5249`** (`-5.62`) | **`-0.3971`** `[-0.5636, -0.2894]` (**`8/8`**, `p=0.0`) | `0.999902` / `98.44%` / `0.00062` |
| **`Qwen2.5-3B` 4K** (`288`) | `8.7302` | `16.3487` | `15.3740` | `15.1533`\* | `12.6152` | **`11.7608`** (**`-3.61`**) | **`-0.2679`** `[-0.3423, -0.1911]` (**`8/8`**, `p=0.0`) | `0.999872` / `100.00%` / `0.00344` |
| `Qwen2.5-3B` 2K (`288`) | `7.7160` | `13.6415` | `11.5965` | `11.3357` | `10.4096` | **`10.3946`** (`-1.20`) | **`-0.1094`** `[-0.1260, -0.0940]` (**`8/8`**, `p=0.0`) | `0.999689` / `98.05%` / `0.00630` |

\* On `Qwen2.5-3B` 4K, undamped `cn_g100` vs `uip_raw` crosses zero (`dNLL = -0.0145`, CI95 `[-0.0526, +0.0212]`, `p = 0.4624`, `5/8` wins, `CI_CROSSES_ZERO`), whereas damped `cn_g95` (`8/8`, `p = 0.0`) and `cn_g90` (`8/8`, `p = 0.0`) cleanly rescue PPL. On `Qwen2.5-1.5B` (both 4K and 2K), `uip_raw` is worse than `neg_ctrl_zero_cold` (`23.46` vs `18.63` at 4K; `17.14` vs `14.54` at 2K), and `cn_g90` rescues 1-bit KV to beat zeroing cold KV (`14.35` and `11.52`).

## 6. Scope Limits & Honest Scientific Caveats

- **Zero watt credit & non-deployment scope:** `simulation_only: false`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false`. Offline validation certifies receipt integrity, zero-spill `sm_75` compilation, SASS reductions, bit-exactness, paired ABBA pack/decode timing, live 32L `1M` synthetic VRAM residency, and compiled-kernel real-LLM PPL rescue -- not a production deployment approval.
- **Suite 2 synthetic residency & excluded FP16 embeddings:** Suite 2 is explicitly labeled `live_32l_synthetic_residency` (synthetic W4 weights and GPU-filled 1-bit KV, omitting RoPE/MLP execution) and excludes `2,004.0 MiB` of untied FP16 `embed_tokens` + `lm_head`; keeping both in FP16 exceeds the `15,360.0 MiB` T4 ceiling (`15,884.2 MiB`), requiring W4-quantized embeddings (`~532 MiB`) or CPU lookup.
- **Suite 3 corpus & model scope:** End-to-end compiled-kernel PPL covers 2 `Qwen2.5` `D = 128` models (`1.5B` & `3B`, `64` layers total) on `8` WikiText-2 windows (`2,048` eval tokens) at `2K` and `4K` context with `s4r64` hybrid windows; it does not directly measure `1M`-token real-LLM task accuracy or non-Qwen architectures (see Bundle 18 `18_colab_t4_sigma_perp_1bit_pareto_e48_e49` for `Llama-3.2-3B` NIAH/PPL Pareto scaling).
- **Canonical self-seal & stdin fallback provenance:** `script_sha256_source` is `"cuda_src_fallback"` (hashing the AST-extracted `CUDA_SRC` string `9b96f077...`); the full unbundled `.py` file SHA-256 (`04bcd7b9...`) is independently pinned in `BUNDLE_MANIFEST.json`. `receipt_sha256` proves internal canonical JSON consistency, not cryptographic GPU hardware attestation.
