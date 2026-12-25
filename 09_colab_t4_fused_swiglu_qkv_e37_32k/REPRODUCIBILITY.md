# Bundle 09 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) SILICON E37 Fused W4A16 QKV / SwiGLU / Proj+Res + CUDA FWHT128 + E36-INT8 32K Decoder Layer (`90/90` Paired Wins)

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) | **Overview:** [`README.md`](./README.md)  
> **Benchmark Script (verbatim):** [`scripts/e37_fused_swiglu_qkv_vs_e36_32k.py`](./scripts/e37_fused_swiglu_qkv_vs_e36_32k.py) (includes offline CPU `--self-test` & `--emit-cuda`)  
> **Companion Validator:** [`../src/silicon_research/sm75_e37_fused_swiglu_validator.py`](../src/silicon_research/sm75_e37_fused_swiglu_validator.py) (pure standard library, zero `assert` statements; tests in [`../tests/test_sm75_e37_fused_swiglu_validator.py`](../tests/test_sm75_e37_fused_swiglu_validator.py))  
> **Predecessor Bundles:** [`05_colab_t4_sm75_roofline_kv_specdec/`](../05_colab_t4_sm75_roofline_kv_specdec/REPRODUCIBILITY.md) (T4 hardware roofline), [`06_colab_t4_triton_int4_splitk_energy/`](../06_colab_t4_triton_int4_splitk_energy/REPRODUCIBILITY.md) (Triton Split-K MHA), [`07_colab_t4_all_cuda_32k_dual_regime/`](../07_colab_t4_all_cuda_32k_dual_regime/REPRODUCIBILITY.md) (E31–E34 dual-regime layer), [`08_colab_t4_e36_int8_unified_ptx_32k/`](../08_colab_t4_e36_int8_unified_ptx_32k/REPRODUCIBILITY.md) (SILICON E36-INT8 unified PTX 32K attention)  
> **Provenance:** Verbatim, byte-identical cloud Tesla T4 JSON receipt (`simulation_only: false`, `fleet_watt_credit_w: 0.0`) with canonical compact-JSON `receipt_sha256` self-seal (`ea5d48e2...`), bound by SHA-256 (`90324c85...`) and AST-extracted `CUDA_SRC` SHA-256 (`0248c5fd...`) to the exact benchmark script bundled in `scripts/`.  
> **Power & Attestation Boundary Notice:** All energy (`mJ/tok`) and power (`W`) metrics come from NVIDIA NVML total-energy-counter GPU board telemetry (idle draw included), **not** an external calibrated AC wall meter. `fleet_watt_credit_w` is strictly `0.0 W` with no fleet-level watt savings claim. The `receipt_sha256` self-seal verifies internal canonical consistency, not cryptographic GPU execution attestation.

---

## 1. Bundled Hardware Receipt, Benchmark Script & Validator

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/e37_fused_swiglu_qkv_vs_e36_32k_receipt.json` | `507,988` | `e6c6e96873f1589a8a1184579d81fbd346e0877ea6606970610a02505bfcbe58` | Live Tesla T4 (`sm_75`) 32K receipt (`verdict: E37_BEATS_E36_AND_FP16`, `90/90` paired wins, `embedded`: `ea5d48e2...`). |
| `scripts/e37_fused_swiglu_qkv_vs_e36_32k.py` | `143,852` | `90324c85561122aea5ecc0c8cb4d1d991f8a299c88871a0c190f58ee659c15c9` | Verbatim CUDA/Triton/PyTorch benchmark harness (`receipt.script_sha256` exact match; `CUDA_SRC` SHA-256 `0248c5fd...`) + offline CPU `--self-test`. |
| `../src/silicon_research/sm75_e37_fused_swiglu_validator.py` | see manifest | see manifest (`companion_analyzer.sha256`) | Pure-stdlib, `-O`-safe offline validator: enforces zero default-0 spills (`26/26` PTXAS + `18/18` runtime), full AST `CUDA_SRC` rebinding protection, per-block energy cross-checks, and re-derives all `240` blocks and `90/90` paired wins + 10,000-resample bootstrap LCB95. |

The live cloud Tesla T4 run executed in one continuous session from `2026-12-25T15:40:05Z` to `2026-12-25T15:45:02Z` (`4 min 57 s` wall time, `240` timed blocks, `120` arm trials, `101,429` timed iterations).

---

## 2. Hardware, Software & SILICON E37 Turing (`sm_75`) Kernel Architecture

### 2.1 Recorded Hardware & Software Conditions

| Item | Recorded value |
|---|---|
| GPU | NVIDIA `Tesla T4`, compute capability `[7, 5]` (Turing `sm_75`, `40` SMs, `15,360 MiB` VRAM, `70.0 W` board power limit, `38°C` at start) |
| Ephemeral GPU hash (`gpu_uuid_sha8`) | `eafb5043` (irreversible 32-bit truncated SHA-256 prefix of ephemeral cloud GPU UUID) |
| Driver / CUDA / `nvcc` | Driver `580.82.07`, PyTorch CUDA `13.0`, `nvcc V13.0.88` (`6.853 s` build with `-O3 --use_fast_math -arch=sm_75 --ptxas-options=-v`) |
| Python / PyTorch / Triton | Python `3.13.18`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, SDPA backend `mem_efficient` |
| Energy telemetry | `nvml_total_energy_counter` (`is_fallback: false`; counter probe advanced `69,082 mJ` in `1.00 s` of load; all `240/240` blocks `counter_edge_aligned`) |
| Model shape | `Llama-3-8B-shaped decode layer, synthetic weights and 32K KV cache`: `d_model = 4096`, `h_q = 32`, `h_kv = 8` (4:1 GQA), `head_dim = 128`, `d_ff = 14336`, `seq_len = 32768` |
| Draft-token sweep | `M ∈ {1, 2, 4, 8, 16}` |
| `simulation_only` / `fleet_watt_credit_w` | `false` / `0.0` |

### 2.2 How SILICON E37 Closes the Remaining 69%–79% Non-Attention Decode Wall

After Bundle 08's **SILICON E36-INT8** cut 32K attention latency to `0.3762–0.6644 ms` on Tesla T4, the non-attention linear projections, SwiGLU MLP, residual adds, and Triton FWHT128 launches accounted for `69%–79%` of total layer wall time (`0.84–1.71 ms` in E36). **SILICON E37** keeps E36-INT8's exact 32K attention kernel verbatim and replaces the entire non-attention stack with zero-spill SM75 fused kernels over the exact same W4A16 quantized weights `(q, sc)` repacked once offline:

1. **Unified LOP3 (`0xEA`) W4 Layout Across All `M ∈ {1..16}`:** Weights are stored in `[N/8, K/128, 32]` `uint4` + `[N/8, K/128, 8]` FP16 scales with zero-shift `LOP3` nibble interleaving (`9` instructions per `8` weights, `128/128` bit-exact across all `16` values × `8` bit positions, `0/128` with wrong bias).
2. **`M ∈ {1, 2}` Persistent SMEM-Resident-`X` SIMT Kernels (`simt_persistent_smem_x`):** `LDG.128` + `LOP3` kernels hold `X` resident in shared memory (`8,192 B` at `M = 1`, `16,384 B` at `M = 2`, `28,672 B` for `M = 1, K = 14336`, tiled-K `4,224 B` for `M = 2, K = 14336`), fusing `O_proj + Res`, `Gate + Up + SiLU * mul` (writing only `M × 14336` instead of `M × 28672`), and `Down + Res` directly in registers.
3. **`M ∈ {4, 8, 16}` Native SM75 PTX `mma.sync.m16n8k8` + `ldmatrix.x4` (`mma_m16n8k8_ldmatrix_lop3`):** Uses XOR-swizzled `4,096 B` `sX` (`64/64` conflict-free warp passes, exact `ldmatrix` address invariant), register-direct `LOP3` W4 unpack (**zero `sW` shared memory**), cross-`k_tile` software pipelining, register-fused `Gate + Up + SiLU * mul`, and split-K=2 with fused residual reduction for `N = 4096`.
4. **Native 1-Warp-per-Head CUDA Warp-Shuffle `FWHT128` (`e37_fwht128_q_kv`):** `20` registers, `0 B` SMEM, `8` blocks/SM, replacing E36's two Triton FWHT128 kernel launches with a single CUDA launch rotating `Q` and rotating + INT8-quantizing new `K/V` rows (`2.22e-16` CPU reference error; live GPU `Q_rot` cosine `1.000000`, `max_abs_err = 0.000116`).
5. **Verified Zero Register Spills (`26/26` PTXAS + `18/18` Runtime):** Every compiled PTXAS entry records `stack_bytes = 0`, `spill_store_bytes = 0`, `spill_load_bytes = 0`, and all `18/18` queried CUDA runtime kernels (`5` E36 attention + `13` E37 linear/SwiGLU/FWHT) record `local_bytes = 0`.

---

## 3. Pre-Registered Measurement Protocol, Gates & Controls

### 3.1 Four Compared Arms (Same Process, Shared Seeded Inputs)

| Arm | Definition |
|---|---|
| `fp16_baseline` | PyTorch FP16 reference (separate `Q/K/V`, `Gate/Up`, expanded-KV SDPA) |
| `fp16_gqa_shared` | PyTorch FP16 strong rival (stacked `QKV`/`GU`, shared-KV GQA SDPA) |
| `e36_int8` | Verbatim E36 champion (E36-INT8 32K attention + E36 dual-regime W4A16 + Triton FWHT128) |
| `e37_fused` | E37 champion (E36-INT8 32K attention + E37 fused W4A16 QKV/SwiGLU/Proj+Res + CUDA FWHT128) |

Both quantized arms (`e36_int8` and `e37_fused`) consume the exact same quantized W4 values `(q, sc)` emitted by `pack_w4_dual()` and the exact same Hadamard-rotated INT8 32K KV cache.

### 3.2 Randomization, Reverse-Ordering & Pre-Registered Verdict Rule

- **Seeds & blocks:** `3` seeds (`42`, `137`, `2026`) × `2` blocks per `(M, regime, arm)` = `240` blocks (`120` arm trials, `101,429` timed iterations total; `≥ 40` timed iterations per block, `0.2 s` warmup + `0.7 s` timed window, 32 MB L2 flush before every block).
- **Deterministic counterbalancing:** For each seed, `(M, regime)` groups are shuffled and arms are shuffled inside each group via `random.Random(f"e37-{seed}")`, executed forward, then executed in exact reverse order (`80` blocks/seed). The companion validator independently reconstructs and verifies all `240` block positions.
- **Headline metrics & verdict rule:** Cells are `{mlp_proj, layer_32k} × M ∈ {1,2,4,8,16} × rival ∈ {e36_int8, fp16_gqa_shared, fp16_baseline} × {wall_ms, event_ms, mj_per_tok_32L}` (`90` cells total). `E37_WIN` requires paired 95% bootstrap LCB `> 1.0×` (`10,000` deterministic resamples over the `6` paired forward/reverse blocks), 3-seed paired geometric mean `>= 1.0 + noise_margin`, and all `3` seeds `> 1.0×`. Clock-adjusted `SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz` is recorded strictly as a secondary estimate and **never** enters the verdict. `E37_BEATS_E36_AND_FP16` requires `90/90` `E37_WIN`, zero register spills, zero correctness failures, `60/60` negative controls rejected, and `|wall_ms - event_ms| / event_ms <= 2%` on every trial (observed max `0.355%`).

### 3.3 Correctness Gates & Controls (All Independently Re-Verified)

| Control Suite | Count / Scope | Verified Result |
|---|---|---|
| Positive controls | Hadamard `H² = I`, INT8 KV roundtrip, E36 INT8 unpack, E37 W4 LOP3 unpack, CUDA FWHT128 `Q_rot` & `KV_int8` | `pass = true`; `H² = I` max abs `5.96e-08`; E37 W4 LOP3 **`128/128`** exact (`0/128` wrong bias); E36 INT8 **`1024/1024`** exact (`0/1024` wrong bias); CUDA FWHT128 `Q_rot` cosine `1.000000` (`max_abs = 0.000116`), `KV_int8` cosine `0.999979` |
| Pre-timing arm checks | `3` seeds × `5 M` × `2` regimes × `4` arms = `120` checks | **`120/120`** passed (`0` failures) |
| Direct E37-vs-E36 checks | `3` seeds × `5 M` × `2` regimes = `30` checks | **`30/30`** passed (rounded cosine `1.000000`, max abs diff **`0.000488281`**, max rel L2 `0.000678`, gate `≤ 0.01`) |
| Component W4A16 & FWHT equivalence | `3` seeds × `5 M` × `5` components (`QKV`, `O+Res`, `SwiGLU`, `Down+Res`, `FWHT128`) = `75` checks | **`75/75`** passed (rounded cosine `1.000000`, W4 component max abs `0.000383`, gate `≤ 0.01`) |
| Negative controls | `3` seeds × `5 M` × `4` corrupted controls = `60` checks | **`60/60`** rejected (unfolded `W_o`, missing residual `x`, doubled output where cosine stays `1.0`, SwiGLU without SiLU) |
| Timed arm correctness & gap gate | `120` timed arm trials | **`120/120`** passed; worst E37 `mlp_proj` cosine **`0.996542`** (`no_res = 0.990271`); worst E37 `layer_32k` cosine **`0.996434`** (`no_res = 0.989959`); max `|wall - event| / event` **`0.355%`** (`≤ 2.0%`) |

---

## 4. Complete Measured Results (All Rows, Generated by the Validator)

The tables in this section are the unedited output of:

```bash
python3 -B -O src/silicon_research/sm75_e37_fused_swiglu_validator.py --pinned --format markdown
```

`tests/test_sm75_e37_fused_swiglu_validator.py` fails if any generated row is missing from this file. Every value is recomputed directly from the `240` raw timed blocks.

#### Ablation A — `mlp_proj` Isolation (`QKV + O_proj+Res + SwiGLU + Down+Res`, 3 Seeds × 2 Reverse-Ordered Blocks)

| `M` | `e37_fused` Wall (ms) | `e37` SM Clock (MHz) | `e36_int8` Wall (ms) | `fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | Wall vs E36 | Wall vs Shared FP16 | Wall vs FP16 Base | mJ/tok vs E36 | mJ/tok vs Shared FP16 | `e37` 32L tok/s | `e37` 32L mJ/tok | `e37` Eff GB/s | Worst E37 Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.5464` | `563.48` | `0.8375` | `4.8895` | `4.7308` | `1.534×` | `8.741×` | `8.392×` | `1.528×` | `7.861×` | `57.41` | `1159.87` | `206.60` | `0.996542` |
| `2` | `0.6676` | `616.21` | `1.4709` | `2.0571` | `2.0590` | `2.202×` | `3.084×` | `3.088×` | `2.215×` | `3.192×` | `94.02` | `704.11` | `169.18` | `0.996717` |
| `4` | `0.6985` | `621.26` | `1.5215` | `2.1276` | `2.1221` | `2.177×` | `3.046×` | `3.040×` | `2.171×` | `3.086×` | `179.84` | `373.27` | `161.80` | `0.996576` |
| `8` | `0.7468` | `589.87` | `1.5951` | `2.2269` | `2.2248` | `2.135×` | `2.982×` | `2.981×` | `2.128×` | `2.985×` | `336.55` | `198.02` | `151.40` | `0.996563` |
| `16` | `0.8170` | `556.35` | `1.7086` | `2.3879` | `2.3973` | `2.092×` | `2.921×` | `2.934×` | `2.107×` | `2.961×` | `615.14` | `107.78` | `138.36` | `0.996603` |

#### Ablation B — `layer_32k` Full 32K Decoder Layer (`S = 32768`, 3 Seeds × 2 Reverse-Ordered Blocks)

| `M` | `e37_fused` Wall (ms) | `e37` SM Clock (MHz) | `e36_int8` Wall (ms) | `fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | Wall vs E36 | Wall vs Shared FP16 | Wall vs FP16 Base | mJ/tok vs E36 | mJ/tok vs Shared FP16 | `e37` 32L tok/s | `e37` 32L mJ/tok | `e37` Eff GB/s | Worst E37 Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.9203` | `527.79` | `1.2025` | `3.9433` | `11.3198` | `1.308×` | `4.296×` | `12.319×` | `1.296×` | `4.301×` | `34.15` | `1966.88` | `197.37` | `0.996478` |
| `2` | `1.0361` | `581.43` | `1.8221` | `3.9494` | `11.1106` | `1.759×` | `3.820×` | `10.742×` | `1.780×` | `3.879×` | `60.60` | `1093.34` | `175.14` | `0.996631` |
| `4` | `1.0842` | `583.67` | `1.8926` | `4.0106` | `11.2269` | `1.745×` | `3.707×` | `10.371×` | `1.749×` | `3.727×` | `115.82` | `574.88` | `167.35` | `0.996463` |
| `8` | `1.2420` | `562.77` | `2.0873` | `4.0891` | `11.3507` | `1.680×` | `3.298×` | `9.149×` | `1.693×` | `3.328×` | `202.09` | `329.53` | `146.00` | `0.996434` |
| `16` | `1.4576` | `607.50` | `2.3944` | `4.2716` | `11.6119` | `1.643×` | `2.936×` | `7.976×` | `1.658×` | `2.996×` | `344.66` | `192.14` | `124.50` | `0.996489` |

#### E37 Runtime Launch Plan & Spill-Free Kernel Occupancy (`26/26` PTXAS + `18/18` Runtime Kernels Zero Spill)

| `M` | Attention Kernel | Linear/SwiGLU Regime | Attn Regs | Attn SMEM | Local Bytes | Splits | CTAs | Waves | Spill-Free |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| `1` | `e36<1,4> 3/SM` | `simt_persistent_smem_x` | `160` | `16640` | `0` | `15` | `120` | `1.00` | `true` |
| `2` | `e36<1,4> 3/SM` | `simt_persistent_smem_x` | `160` | `16640` | `0` | `15` | `120` | `1.00` | `true` |
| `4` | `e36<1,4> 3/SM` | `mma_m16n8k8_ldmatrix_lop3` | `160` | `16640` | `0` | `15` | `120` | `1.00` | `true` |
| `8` | `e36<2,2> 3/SM` | `mma_m16n8k8_ldmatrix_lop3` | `161` | `16640` | `0` | `15` | `120` | `1.00` | `true` |
| `16` | `e36<4,1> 2/SM` | `mma_m16n8k8_ldmatrix_lop3` | `194` | `16640` | `0` | `10` | `80` | `1.00` | `true` |

#### E37 Fused Linear, SwiGLU & FWHT128 Runtime Kernels (`13/13` Zero `local_bytes`)

| Kernel | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM |
|---|---:|---:|---:|---:|
| `e37_fwht128_q_kv` | `20` | `0` | `0` | `8` |
| `e37_mma_lin_n4k1_s2_sk1` | `98` | `4096` | `0` | `4` |
| `e37_mma_lin_n4k1_s2_sk2` | `100` | `4096` | `0` | `4` |
| `e37_mma_swiglu_s1` | `105` | `4096` | `0` | `4` |
| `e37_reduce_sk2_res` | `14` | `0` | `0` | `4` |
| `e37_simt_lin_m1_k14336_res` | `49` | `28672` | `0` | `2` |
| `e37_simt_lin_m1_k4096_nores` | `51` | `8192` | `0` | `8` |
| `e37_simt_lin_m1_k4096_res` | `49` | `8192` | `0` | `8` |
| `e37_simt_lin_m2_k4096_nores` | `59` | `16384` | `0` | `4` |
| `e37_simt_lin_m2_k4096_res` | `59` | `16384` | `0` | `4` |
| `e37_simt_swiglu_m1` | `56` | `8192` | `0` | `8` |
| `e37_simt_swiglu_m2` | `79` | `16384` | `0` | `4` |
| `e37_simt_tiledk_m2_k14336_res` | `72` | `4224` | `0` | `7` |

Key verified takeaways:
- **Verdict:** `E37_BEATS_E36_AND_FP16` — **`90/90` `E37_WIN`** (`0` tie, `0` loss), minimum 10,000-resample bootstrap LCB95 across all `90` cells **`1.253887×`**, max `|wall_ms - event_ms| / event_ms` gap **`0.355%`** (`≤ 2%`).
- **Ablation A (`mlp_proj`):** Cuts non-attention latency to **`0.5464 ms`** (`M = 1`, `563.48 MHz` / `563 MHz` mean SM clock, `206.60 GB/s`, **`1.534×`** vs E36, **`8.741×`** vs shared FP16, **`8.392×`** vs FP16 baseline) and **`0.6676–0.8170 ms`** across `M = 2..16` (**`2.092×–2.202×`** vs E36, **`2.921×–3.084×`** vs shared FP16, **`2.107×–2.215×`** lower `mJ/tok` vs E36).
- **Ablation B (`layer_32k`):** Cuts full 32K layer latency to **`0.9203 ms`** at `M = 1` (**`1.308×`** vs E36, **`4.296×`** vs shared FP16, **`12.319×`** vs FP16 baseline) and **`1.4576 ms`** at `M = 16` (**`344.66 tok/s`** 32L extrapolated, **`192.14 mJ/tok`**, **`1.643×`** wall & **`1.658×`** energy vs E36, **`2.936×`** wall & **`2.996×`** energy vs shared FP16, **`7.976×`** wall vs FP16 baseline).

---

## 5. Scientific Qualifications, Confounders & Sensitivity Disclosures

All four independent audit qualifications are disclosed explicitly alongside the verified receipt:

1. **Iteration-Weighted 3-Seed Geomean vs Unweighted 6-Block Bootstrap Dependence:** The pre-registered `10,000`-resample bootstrap draws over `6` paired forward/reverse blocks that share `3` independent seeds, seeded inputs, and continuous single-GPU device state (not `6` independent boards or sessions). Because block iteration counts vary slightly between forward and reverse passes, unweighted 6-block geomeans differ from the headline iteration-weighted 3-seed geomeans by up to **`3.67%`** (`8.392×` vs `8.700×` at `M = 1` `mlp_proj` vs `fp16_baseline`). Sensitivity checks confirm every win holds without 6-block dependence:
   - Exact `27`-resample `3`-seed bootstrap one-sided 95% LCB across all `90` cells: **`>= 1.286119×`** (`> 1.0×`).
   - Paired `3`-seed Student-`t` 95% CI lower bound (`2` d.o.f.) across all `90` cells: **`>= 1.245065×`** (`> 1.0×`).
   - Raw unaligned NVML counter delta energy (`mj_per_tok_32L_raw_counter_delta`) retains **`30/30`** energy wins under the same noise-margin and bootstrap criterion.
2. **6-Significant-Digit `%.6g` Receipt Rounding:** The harness serializes receipt floats through `float(f"{v:.6g}")`. Consequently, a recorded cosine of `1.000000` (e.g., direct E37-vs-E36 and component W4 equivalence checks) certifies that cosine cleared the `0.999` / `0.9999` gate to 6 significant figures, **not** bit-exact floating-point equality: direct E37-vs-E36 outputs exhibit `max_abs_err` up to **`0.000488281`** (`rel_l2_err` up to `0.000678`), and component W4 checks exhibit `max_abs_err` up to `0.000383`. Small (`~0.001`) last-digit differences can also appear between pre-rounded summary figures and bottom-up recomputations from the rounded raw blocks.
3. **Thermal Ramp, Software Power Cap & Zero Fleet Watt Credit:** The `45.193 s` burn-in warmed the T4 from **`43°C` to `60°C`** without reaching steady temperature (`burn_in.reached_steady_temperature: false`), and timed measurement spanned **`60°C` to `78°C`** under the `70 W` software power cap (`240/240` blocks observed `sw_power_cap`, **`0/240`** blocks observed thermal throttling flags). Reverse-ordered counterbalancing cancels linear drift across arms; because E37 saturates GDDR6 and Tensor Cores harder inside `70 W`, its mean SM clock is lower than E36 (`563.48 MHz` vs `945.67 MHz` at `M = 1` `mlp_proj`) while still winning every raw latency and board-energy cell. `fleet_watt_credit_w` is strictly **`0.0`** — no fleet-level watt savings claim is made.
4. **Frozen Script `build_so()` Default-0 PTXAS Spill Weakness & Synthetic Single-Layer Scope:** Inside the frozen benchmark script, `build_so()` aggregates PTXAS spill bytes via `v.get("spill_store_bytes", 0) + v.get("spill_load_bytes", 0)`, which would silently default to `0` if a PTXAS record were missing those keys. In Bundle 09 this weakness is closed by the standalone validator (`sm75_e37_fused_swiglu_validator.py`), which enforces strict schema presence (zero default-0) across all **`26/26`** compiled PTXAS entries (`stack_bytes == 0`, `spill_store_bytes == 0`, `spill_load_bytes == 0`) and all **`18/18`** queried runtime kernels (`local_bytes == 0`). Finally, this benchmark measures one synthetic Llama-3-8B-shaped 32K layer extrapolated `× 32` (`*_32L`), omitting RMSNorm, RoPE, token embedding, LM head, sampling, draft-model latency, and KV-cache append/paging; both quantized arms incur W4A16 weight quantization error (`~0.9964–0.9967` layer cosine, no perplexity evaluation).

---

## 6. Offline Verification Commands

Run from the repository root (standard library only; zero GPU, zero network):

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Independently re-derive all 240 blocks, controls, spills, and 90/90 paired wins (with -O)
python3 -B -O src/silicon_research/sm75_e37_fused_swiglu_validator.py --pinned --format markdown
python3 -B -O src/silicon_research/sm75_e37_fused_swiglu_validator.py --pinned --format summary

# 3. Run the bundled benchmark script's CPU-only mathematical self-test (W4 LOP3, INT8, swizzle, FWHT128, decide)
python3 -B 09_colab_t4_fused_swiglu_qkv_e37_32k/scripts/e37_fused_swiglu_qkv_vs_e36_32k.py --self-test

# 4. Run the full test suite with and without assertions stripped from non-test code
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -q
python3 -B -O -m pytest -p no:cacheprovider -q
```

The validator exits `0` on `PASS`, `1` on `HOLD`, and `2` on any malformed, tampered, or internally contradictory receipt/script input.

Manifest-only check (zero `assert` statements; `python3 -B -O`-safe), run from inside `09_colab_t4_fused_swiglu_qkv_e37_32k/`:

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
    "e37_fused_swiglu_qkv_vs_e36_32k_receipt.json",
}
expected_script_path = "scripts/e37_fused_swiglu_qkv_vs_e36_32k.py"
expected_analyzer_path = "src/silicon_research/sm75_e37_fused_swiglu_validator.py"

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
if data.get("verdict") != "E37_BEATS_E36_AND_FP16":
    raise SystemExit(f"unexpected receipt verdict: {data.get('verdict')!r}")

summary = data.get("summary")
if not isinstance(summary, dict):
    raise SystemExit("receipt summary missing")
wins = 0
for rg in ("mlp_proj", "layer_32k"):
    by_m = summary.get(rg)
    if not isinstance(by_m, dict):
        raise SystemExit(f"summary missing regime {rg}")
    for m_key in ("1", "2", "4", "8", "16"):
        vs = (by_m.get(m_key) or {}).get("e37_vs")
        if not isinstance(vs, dict):
            raise SystemExit(f"summary.{rg}.{m_key}.e37_vs missing")
        for rival in ("e36_int8", "fp16_gqa_shared", "fp16_baseline"):
            rmap = vs.get(rival)
            if not isinstance(rmap, dict):
                raise SystemExit(f"summary.{rg}.{m_key}.e37_vs.{rival} missing")
            for metric in ("wall_ms", "event_ms", "mj_per_tok_32L"):
                cell = rmap.get(metric)
                if not isinstance(cell, dict) or cell.get("call") != "E37_WIN":
                    raise SystemExit(f"non-win cell at {rg} M={m_key} {rival} {metric}")
                wins += 1
if wins != 90:
    raise SystemExit(f"expected 90/90 wins, got {wins}")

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

print("OK: Bundle 09 (1/1 receipt + self-seal + 90/90 wins + benchmark script + analyzer) verified.")
EOF
```
