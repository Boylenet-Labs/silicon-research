# Bundle 01 — Reproducibility Guide: Turing (`sm_75`) FlashAttention 4-Arm Attribution & Thermal Artifact Forensics

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0` for documentation, receipts, and analysis)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Companion Paper Section:** [`DRAFT_PAPER_SECTION.md`](./DRAFT_PAPER_SECTION.md)  
> **Upstream Licensing Notice:** Upstream `ssiu/flash-attention-turing` has no `LICENSE` file (and open PR `#27` collides with the `head_dim=256` guard). This bundle therefore ships **only** benchmark receipts, telemetry, and methodology — zero third-party CUDA source or binaries.

---

## 1. Bundled Evidence Receipts (Self-Contained & Offline-Verifiable)

All five JSON receipts are bundled directly under [`receipts/`](./receipts/) and pinned byte-for-byte in [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json). Four receipts had two non-scientific metadata strings sanitized for public release (`build_host` lab hostname/IP and fork owner handle, plus one partial host octet in a diagnostic note); original private-archive SHA-256 digests are preserved alongside the bundled SHA-256 digests in the manifest, while 100% of measured benchmark numbers remain untouched:

| Bundled File | Bytes | Bundled SHA-256 | Role |
|---|---:|---|---|
| `receipts/p0a_2080ti_3way.json` | `562,648` | `b181ca682103d010a336732e1e32ba58622abf00ab04f7ca6b1d66ffa0ac92de` | RTX 2080 Ti 54-shape kernel + `Qwen3-1.7B` E2E (`33–54°C`, `0` thermal slowdown) |
| `receipts/p0a_t4_3way.json` | `604,214` | `3611f2fa877afbec68421c6b2db95f06c2606cac999c5f440c4cf6c294d316ef` | Tesla T4 thermal-pure rerun (`76` rejected trials archived, `residual_hot = 0`) |
| `receipts/p0a_t4_3way_pre_cool_archive.json` | `578,717` | `2d0ada9e818bef7ea04adf194bee78dbd983de179bfe0177ffe1989bdafdfa05` | Preserved pre-cooldown T4 archive documenting `84°C / 300 MHz` confounder (`10.89×` spurious speedup) |
| `receipts/p0a_cudagraph_and_guards.json` | `50,351` | `5682be5f4d17bd83dbdc04e860912509b750a08b6080bc8c0bb42e46dd1f4891` | Dual-GPU `CUDAGraph`, async stream race, dynamic SMEM, `cudaFuncSetAttribute`, and 7 input guards |
| `receipts/ptxas_compare.json` | `19,992` | `96f18fe72014682490cecfb7e795e3aecb2ff9a0d89ade649a9400e9112180e5` | `ptxas -v` register & spill counts across all `42` compiled `sm_75` kernels (`B` vs `C`, verbatim) |

---

## 2. Hardware, Software & Side-by-Side Build Provenance

To eliminate compiler or CUTLASS drift between upstream (`B`) and patched (`C`), both shared libraries were compiled side-by-side on the same CPU-only build host (`build-host-cpu-01`, `nvcc 12.4.131`, `g++-13 13.4.0`, `torch 2.11.0+cu128`) using identical flags:

```text
-std=c++17 --expt-relaxed-constexpr -arch=sm_75 -O3 --use_fast_math --ptxas-options=-v -lineinfo
```

and identical `cutlass` commit `df18f5e4f5de76bed8be1de8e4c245f2f5ec3020`:

- **`B_upstream`:** Unmodified `ssiu/flash-attention-turing` commit `9ef98fcb506bb1e2fe3cece50935e2935bf6b124`, compiled `.so` SHA-256 `02c22753b8130f84dc0ba04ee8e2658557f624d33e38353816f1b2bc55ea28eb`.
- **`C_patched`:** Research fork branch `fix/sm75-stream-smem-guards-perf` (original fork commit `34a5ca6adc05b785dc2ec988b09aef9f7aba0011`, replayed cleanly via `git am` onto `9ef98fc` as `4558dc36ecd503fd26057bce1f19aac73956f1d0` so CUTLASS is byte-identical), compiled `.so` SHA-256 `06a11601662f66e086ac14c91dc5f43423e6896758e4195eab15905da49bd1c7`.

**Testbed GPUs (Identical Runtime Stack: Python `3.12`, PyTorch `2.11.0+cu128`, CUDA `12.8`, Transformers `5.27.1`, Model `Qwen/Qwen3-1.7B` FP16):**

| Lab Node & Device | Architecture / SMs | VRAM (`total_vram_mib` / `gib`) | Cooling & Power Envelope | `mem_fraction_limit` |
|---|---|---|---|---:|
| **`gpu-workstation-01` — NVIDIA GeForce RTX 2080 Ti** | Turing `sm_75` (`TU102`, `68` SMs, `64 KiB` max SMEM/SM) | `11,263.56 MiB` (`10.9996 GiB`) | Active fan (`33–54°C`, `260 W` TDP, `SwPowerCap` on heavy `B=4` shapes, `0` thermal slowdown) | `0.90` |
| **`gpu-worker-02` — NVIDIA Tesla T4** | Turing `sm_75` (`TU104`, `40` SMs, `64 KiB` max SMEM/SM) | `15,095.06 MiB` (`14.7413 GiB`) | Passive chassis (`70 W` board TDP; external P8 cooldown target `<=66°C` / `<=60°C` for `S=8192`) | `0.94` |

*(Reproducibility scope note: The benchmark runner scripts are not distributed here because the patched extension is not redistributed pending upstream licensing clarification; offline verification below validates all bundled JSON receipts deterministically.)*

---

## 3. Experimental Design & 4-Arm Attribution Baselines

A naive 2-way comparison (`PyTorch SDPA` vs `patched fork`) conflates three distinct effects: (1) escaping PyTorch's `MATH` fallback, (2) switching from PyTorch's fused `EFFICIENT_ATTENTION` to `flash-attention-turing`, and (3) applying our fork's patches on top of upstream `ssiu/main`. We therefore measure **four arms** per round (`5` rounds × `54` GQA `16:8` kernel shapes = `1,080` pre/post snapshots; `3` rounds for `Qwen3-1.7B` E2E prefill `S ∈ {512, 1024, 2048, 4096, 8192, 16384}`, `5` 128-token greedy decode prompts, and `3,123`-token perplexity). **Schedule-order disclosure:** On RTX 2080 Ti (`p0a_2080ti_3way.json`), `round_execution_order` follows the randomized `round_schedule` across all 5 rounds (no explicit PRNG seed field stored); on thermal-pure Tesla T4 (`p0a_t4_3way.json`), although `round_schedule` logs a randomized permutation per round, `round_execution_order` shows the thermal-pure kernel run actually executed in fixed arm order (`A_sdpa -> A_sdpa_eff -> B_upstream -> C_patched`) across rounds `0..4`.

1. **`A_sdpa` (Stock HF/PyTorch Baseline):** `F.scaled_dot_product_attention(q[1,16,S,128], k[1,8,S,128], v[1,8,S,128], is_causal=True, enable_gqa=True)` as invoked verbatim by `transformers 5.27.1`. On `sm_75`, PyTorch `2.11.0+cu128` rejects `enable_gqa=True` on `EFFICIENT_ATTENTION` (`sdp_utils_cpp.h:418`) and silently falls back to `MATH` (`volta_sgemm` + `cunn_SoftMaxForwardReg` + `O(S^2)` VRAM).
2. **`A_sdpa_eff` (2-Line Fused Control):** Stock PyTorch `2.11` SDPA with `k.repeat_interleave(2, dim=1)` / `v.repeat_interleave(2, dim=1)` and `enable_gqa=False`, unlocking PyTorch's built-in fused `sm_75` kernel `fmha_cutlassF_f16_aligned_*_rf_sm75` (`EFFICIENT_ATTENTION`).
3. **`B_upstream`:** Unmodified `ssiu/flash-attention-turing` (`9ef98fcb...`). Decode `T_q=1` falls back to stock `A_sdpa`.
4. **`C_patched`:** Fork `fix/sm75-stream-smem-guards-perf` (`4558dc36...`). Decode `T_q=1` likewise falls back to stock `A_sdpa`.

---

## 4. Correctness, Stream Isolation, `CUDAGraph`, SMEM & Parity Verification

All results verified directly in `receipts/p0a_cudagraph_and_guards.json` and `receipts/ptxas_compare.json` across **both** RTX 2080 Ti and Tesla T4:

| Verification Check | `B_upstream` (`9ef98fc`) | `C_patched` (`4558dc3`) |
|---|---|---|
| **`CUDAGraph` fwd capture + mutated replay (`D ∈ {64,96,128}`, causal/non-causal)** | **`0 / 6` PASS** — silently drops kernel from capture without error; replays stale outputs (`replay_tracks_mutation: false`, `max_abs_diff = 0.510–4.309` 2080 Ti, `0.684–3.615` T4) | **`6 / 6` PASS** — captures & tracks mutated inputs (`replay_tracks_mutation: true`, `max_abs_diff = 0.000155–0.001154` 2080 Ti, `0.000170–0.001109` T4) |
| **`CUDAGraph` bwd (`D=128` causal)** | `PASS` (finiteness only; gradient ref diff not checked) | `PASS` (finiteness only) |
| **Non-default `torch.cuda.Stream()` isolation (default stream blocked `~350–510 ms`)** | **FAIL (silent data race):** kernel launches on profiler stream **`7`** (default) instead of **`45`** (`s_work`); `snap_all_zero_before_s0_sync = true`, `max_err = 3.694663` (2080 Ti) / `3.367188` (T4) | **PASS:** kernel launches on profiler stream **`45`** (`s_work`); `snap_fraction_match_before_s0_sync = 1.0`, `max_err = 0.001015` (2080 Ti) / `0.001069` (T4) |
| **Runtime dynamic SMEM (`D=64` / `D=128`)** | `65,536 B` / `65,536 B` (hardcoded `64 KiB`) | `32,768 B` / `49,152 B` (exact; `D=96` formula = `36,864 B`) |
| **`ptxas -v` spills (`42` kernels) & occupancy** | `0` spills; `fwd d64`: `236–254` regs/thread | `0` spills; `fwd d64`: `234–254` regs/thread (`234×256 = 59,904` of `65,536` regs/SM -> **remains register-limited at `1 CTA/SM`**) |
| **`cudaFuncSetAttribute` calls / `20` launches (`d64` cold / `d128` warm)** | `20 / 20` and `20 / 20` | **`0 / 20`** and **`0 / 20`** (cached per spec per device) |
| **Tiny dispatch latency (`S=64, D=64`, 500 calls avg)** | `64.56 µs` (2080 Ti) / `76.18 µs` (T4) | **`32.73 µs` (`1.97×`)** (2080 Ti) / **`54.42 µs` (`1.40×`)** (T4) |
| **Input guards (`7` cases)** | **`2 / 7` PASS** — fails `hd=256` (silent all-zero `o` & `l`, verified in `direct_hd256_zero_check_t4`), non-contig BHSD (`max_abs_err = 5.051` 2080 Ti / `4.917` T4), `float32` (`has_nan=True`), `bfloat16` (silent garbage `absmax=2.283/2.264`), `bwd fp16 lse` (`NaN` grads) | **`7 / 7` PASS** — explicit `RuntimeError` upfront on `hd=256`, non-contig, `float32`, `bfloat16`, CPU tensor, `bwd fp16 lse`; NaN-poisoned causal `sq > sk` clean (`0` NaN/Inf) |

### End-to-End Numerical Parity (`Qwen/Qwen3-1.7B` FP16)
- **Standalone GQA `16:8`, `S=512` accuracy (`receipts/p0a_cudagraph_and_guards.json`):** Across all `6` `(D ∈ {64,96,128} × causal/non-causal)` cells on both GPUs, `C_patched` matches reference with `max_abs_err <= 0.001227`, `mean_abs_err <= 2.6e-5`, and `cos_sim >= 0.99999988`.
- **Prefill logits (`S=512..16384`, both GPUs):** **`top1_match = True`** and **`top5_overlap = 5/5`** across all pairs (`B_vs_A`, `C_vs_A`, `C_vs_Aeff`, `C_vs_B`). At `S=1024..8192`, `C_vs_A` achieves `cos_sim = 0.999986–0.999994` (`max_abs_diff = 0.0186–0.0391`).
- **Perplexity (`3,123` tokens / `3,122` scored, identical on both GPUs):** `A_sdpa` `30.9371` (`NLL 3.432`), `A_sdpa_eff` `30.9371`, `B_upstream` `30.9389` (`+0.006%`), `C_patched` `30.9388` (`+0.005%`).
- **128-Token Greedy Decode Parity:** `C_vs_B = 128/128` exact match across all `5/5` prompts on both GPUs. `C_vs_A = 128/128` on `5/5` prompts on 2080 Ti and `4/5` prompts on T4; on T4 `math_reasoning_nat`, both `B` and `C` identically diverge from `A_sdpa` at token index `43` (`48/128` exact match, standard FP16 reduction-order tie-break).
- **Important Audit Note on `kernel_3way.parity_round0_vs_sdpa`:** In the raw kernel timing loop, `B` and `C` drew `(B,S,H,D)` RNG tensors identically (`C_vs_B max_abs_diff = 0.000122–0.000488, cos_sim = 1.0000`), whereas `A` filled RNG in `(B,H,S,D)` layout order — therefore `B_vs_A`/`C_vs_A` in `parity_round0_vs_sdpa` reflects different random inputs (`cos_sim ~0.02–0.06`), NOT kernel error. Validated `C_vs_SDPA` numerical parity lives in `receipts/p0a_cudagraph_and_guards.json` (`accuracy_gqa_16_8_s512`) and `e2e_qwen3_1_7b_3way.{prefill,decode,perplexity}`.

---

## 5. Thermal Artifact Forensics (`10.89× -> 6.432×` on Passive Tesla T4)

Because a passive Tesla T4 held inside an active PyTorch CUDA context remains in P0 (`~31.7 W` idle, plateauing near `76°C`), an unbroken multi-round sweep (`receipts/p0a_t4_3way_pre_cool_archive.json`) drove `76` trials into `>=80°C` or `SwThermalSlowdown` (`26` kernel, `6` prefill, `44` decode):

- **Tainted Artifact (`receipts/p0a_t4_3way_pre_cool_archive.json`):** `A_sdpa` `S=8192` prefill started at `77.0°C` and hit **`84.0°C` / `300.0 MHz` (`SwThermalSlowdown`)**, stretching median prefill latency to **`25,159.84 ms`** (`325.6 tok/s`) and inflating `C_patched / A_sdpa` (`2,310.82 ms`) to a **spurious `10.8878×` (`10.89×`)**. Similarly, `A_sdpa` decode dropped to `5.13–10.28 tok/s` at `83–87°C / 300–450 MHz`.
- **Thermal-Pure Remediation (`receipts/p0a_t4_3way.json`):** All `76` tainted trials were preserved verbatim in `thermal_purity_audit.rejected_thermal_trials` (`status = REJECTED_THERMAL_THROTTLE`) and re-run in isolated short-burst subprocesses after **external P8 cooldowns** (outside any CUDA context, `~10.5–11 W` idle, target `<=66.0°C`, and `<=60.0°C` for `A_sdpa S=8192`).
- **Corrected Result:** `A_sdpa` `S=8192` ran at `60.0°C -> 76.0°C` and **`1,215–1,290 MHz`** (`SwPowerCap` only, zero `SwThermalSlowdown`) in **`14,863.45 ms`** (`551.2 tok/s`), correcting the true `C_patched / A_sdpa` speedup from **`10.89×` down to `6.4321×` (`6.432×`)**, with **`residual_ge80c_or_throttled_after_rerun_count = 0`** across 100% of T4 headline metrics.
- **Profiler Caveat:** On T4, round-0 `A_sdpa` `torch.profiler` (`1,347.3 ms` @ `S=1024`, `12,311.8 ms` @ `S=4096`) ran immediately after pre-cool `S=8192/16384` at `84°C/300 MHz` and MUST NOT be used for latency comparisons (use `e2e_qwen3_1_7b_3way.prefill` thermal-pure medians instead).

---

## 6. Headline Performance & Explicit Loss Cases

### 6.1 Summary Attribution (`Qwen3-1.7B` FP16 Prefill & 54-Shape Kernel Suite)
- **Kernel Peak TFLOPS & Standard Interpolated Medians (`statistics.median` across `n = 54` shapes):**
  - RTX 2080 Ti: `C_patched = 54.70 TFLOPS` vs `B_upstream = 53.88` vs `A_sdpa_eff = 35.57` vs `A_sdpa = 5.06`. Overall `C / A_sdpa_eff` standard median = **`1.39145×`** (`1.391×`); overall `C / B` standard median = **`1.03825×`** (`1.0383×`; by head dim: `D=64` `1.0293×`, `D=96` `1.0508×`, `D=128` `1.0292×` [`1.02915×`], max `1.7817×` at `B=1, S=512, D=64, noncausal`).
  - Tesla T4 (thermal-pure): `C_patched = 31.78 TFLOPS` vs `B_upstream = 31.13` vs `A_sdpa_eff = 12.98` at the same peak shape (`B=1, S=2048, D=128, noncausal`; `A_sdpa_eff` peaks at `17.27 TFLOPS` at `B=4, S=1024, D=64, noncausal`). Overall `C / A_sdpa_eff` standard median = **`1.80675×`** (`1.807×`); overall `C / B` standard median = **`1.0404×`** (by head dim: `D=64` `1.0324×` [`1.03235×`], `D=96` `1.0739×`, `D=128` `1.0418×`, max `1.2487×` at `B=1, S=512, D=96, causal`).
- **E2E Prefill (`Qwen3-1.7B`):** At `S=4096`, **`~94%` of the speedup ratio (`97.5%–97.7%` of total latency reduction)** in the headline `3.608×` (2080 Ti) / `3.672×` (T4) speedup over `A_sdpa` comes from escaping PyTorch's `MATH` fallback (`A_sdpa_eff` alone achieves `3.400×` / `3.438×`). Over fused `A_sdpa_eff`, `C_patched` adds **`+6.1%` to `+17.9%`** on 2080 Ti (`S=4096..16384`) and **`+6.8%` to `+25.1%`** on T4. Over `B_upstream`, `C_patched` E2E prefill delta is `-0.52%` to `+1.28%` (`S>=1024`), matching Amdahl's Law (`attention_fa` is `13.48%` on 2080 Ti / `16.29%` on T4 of total `S=4096` GPU time). Peak allocated VRAM drops from `5,900.79 MiB` (`5.763 GiB`) to `3,500.73 MiB` (`3.419 GiB`) at `S=4096` (`-2,400 MiB`, `0.00 MiB` fork delta vs `B`), and from `13,246.92 MiB` (`12.936 GiB`) to `3,710.79 MiB` (`3.624 GiB`) on T4 at `S=8192`.

### 6.2 Explicit Loss Cases, Ceilings & Upstream Constraints (Disclosed Verbatim)
1. **Tesla T4 E2E `S=16384` Prefill Loss (`C/B = 0.9948×`):** `C_patched` measured `5,887.343 ms` (`2,782.9 tok/s`) vs `B_upstream` `5,856.750 ms` (`2,797.5 tok/s`), i.e. **`0.9948×` (`+0.52%` higher latency / `-0.52%` speedup)** (`C/A_eff = 1.2513×` remains positive).
2. **Short-Sequence E2E `S=512` Prefill Noise/Loss:** `2080 Ti` `C/B = 0.9633×` (`71.390 ms` vs `68.767 ms`; **`+3.81%` higher latency / `-3.67%` speedup**; raw receipt field `delta_C_vs_B_pct = -3.81` reflects `-(C - B) / B`), and `A_sdpa_eff` (`117.304 ms`, 3-trial values `[122.695, 63.967, 117.304]`) is slower than stock `A_sdpa` (`79.292 ms`, `[75.810, 136.434, 79.292]`) due to short-sequence host-jitter variance (`n=3`); `T4` `C/B = 0.9978×` (`120.667 ms` vs `120.404 ms`; `+0.22%` higher latency / `-0.22%` speedup).
3. **Heavy Kernel `SwPowerCap` Regressions (`C/B < 0.99×`):** On 2080 Ti (`5/54` shapes, all `B=4, D=128`), `SwPowerCap` clock dips pulled raw 5-round medians down to `0.8999×` (`B=4, S=2048, D=128, noncausal`, `2.8932` vs `2.6035 ms`). On T4 (`6/54` shapes), `C/B` dipped to `0.8492×` (`B=4, S=1024, D=128, noncausal`, `1.3376` vs `1.1359 ms`) and `0.9429×` (`B=1, S=16384, D=128, causal`). Zero losses occurred against `A_sdpa_eff` (`0/54` on both GPUs; min `1.0549×` 2080 Ti, `1.1555×` T4).
4. **Decode `T_q=1` Fallback Loss & RTX 2080 Ti Decode Jitter:** Because `flash-attention-turing` lacks a split-KV `T_q=1` decode kernel, `B` and `C` both fall back to stock `enable_gqa=True` SDPA (`MATH`). On thermal-pure T4, `A_sdpa_eff` hit **`18.56–19.06 tok/s`** (short) and **`15.60 tok/s`** (`S=4096`) vs `15.57–16.65` and `12.64–13.50 tok/s` for `B`/`C` — a **`+12% to +23%` decode advantage for a 2-line Python `repeat_interleave`**. On RTX 2080 Ti (despite `B` and `C` sharing the identical fallback path), 3-round host/jitter variance produced `C/B = 0.649×` on `technical_systems_nat` (`10.065` vs `15.510 tok/s`) and `0.773×` on `python_code_nat` (`12.478` vs `16.138 tok/s`), while `C` led `B` on `math_reasoning_nat` (`13.748` vs `10.821 tok/s`, `1.270×`) and `technical_systems_S4096` (`17.597` vs `16.427 tok/s`, `1.071×`).
5. **T4 Kernel Execution Order vs. Stored Schedule:** Although `p0a_t4_3way.json` stores a randomized `round_schedule`, `round_execution_order` confirms the thermal-pure T4 kernel sweep executed in fixed order (`A_sdpa -> A_sdpa_eff -> B_upstream -> C_patched`) across all 5 rounds (unlike 2080 Ti, which followed its randomized schedule).
6. **Register Occupancy Wall:** Halving dynamic SMEM (`65,536 B -> 32,768 B` for `D=64`) does **not** raise CTA occupancy from `1` to `2` CTAs/SM because `fwd d64` still consumes `234–254` registers/thread (`59,904–65,024` of `65,536` regs/SM).
7. **Missing Upstream `LICENSE` & Open PR `#27` Collision:** `ssiu/flash-attention-turing` has **no `LICENSE` file** in the upstream repository (blocking redistribution of the patched extension until clarified by the author), and open upstream **PR `#27`** collides with our `head_dim=256` guard.

---

## 7. Offline Receipt Verification Command

Run from inside `01_turing_flash_attention_sm75/`:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("BUNDLE_MANIFEST.json").read_text())
for r in m["raw_receipts"]:
    p = pathlib.Path(r["bundled_path"])
    assert p.stat().st_size == r["bytes"], f"size mismatch: {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], f"sha256 mismatch: {p}"
print(f"OK: {len(m['raw_receipts'])}/{len(m['raw_receipts'])} bundled receipts verified byte-for-byte.")
EOF
```
