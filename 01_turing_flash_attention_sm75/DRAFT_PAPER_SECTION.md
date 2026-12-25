# Silent Correctness Over Micro-Benchmarks: 4-Arm Turing FlashAttention Attribution & Thermal Artifact Forensics

> **Pinned Receipts:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) · [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md) · [`receipts/`](./receipts/)

---

## 1. Introduction: The Attribution Trap in Legacy-GPU Attention Kernels

Evaluating custom CUDA attention extensions on Turing (`sm_75`) accelerators commonly produces inflated end-to-end speedup headlines while masking silent correctness failures. Two measurement traps dominate real deployments on GeForce RTX 2080 Ti (`TU102`, `68` SMs, `10.9996 GiB`) and passively cooled Tesla T4 (`TU104`, `40` SMs, `14.7413 GiB`):

1. **Denominator Conflation via PyTorch `enable_gqa=True`:** On `sm_75`, HuggingFace `transformers 5.27.1` invokes PyTorch `2.11.0+cu128` `F.scaled_dot_product_attention(..., enable_gqa=True)` for Grouped-Query Attention models such as `Qwen/Qwen3-1.7B` (`H_q=16, H_kv=8, D=128`). Because PyTorch rejects `enable_gqa=True` on its `EFFICIENT_ATTENTION` dispatch path (`sdp_utils_cpp.h:418`), stock inference silently falls back to the unfused `MATH` backend (`volta_sgemm` + `cunn_SoftMaxForwardReg` + `O(S^2)` VRAM). Comparing a custom fork solely against stock `A_sdpa` misattributes a `3.4×` framework-dispatch penalty to kernel engineering.
2. **Passive-GPU Thermal Slowdown Artifacts:** Holding a CUDA context open on a passively cooled Tesla T4 keeps the card in P0 (`~31.7 W` idle, `~76°C`). Under back-to-back long-context sweeps, the slower `MATH` baseline crosses `80°C` and triggers `SwThermalSlowdown` (`84°C / 300 MHz`), exaggerating `S=8192` speedup from a real **`6.432×`** to an artifactual **`10.888×`**.

To separate correctness, framework dispatch, upstream kernel quality, and fork-level engineering cleanly, we compile unmodified upstream `ssiu/flash-attention-turing` (`B_upstream`, `9ef98fc`) and our hardened branch (`C_patched`, `4558dc3`) side-by-side under identical `nvcc 12.4.131`, `g++-13 13.4.0`, flags, and `cutlass` (`df18f5e4`), and evaluate all four arms (`A_sdpa`, `A_sdpa_eff`, `B_upstream`, `C_patched`) across both Turing SKUs.

---

## 2. Silent Correctness Failures Dominate Practical Impact

Across both RTX 2080 Ti and Tesla T4 (`receipts/p0a_cudagraph_and_guards.json`), the dominant contribution of `C_patched` over `B_upstream` is not micro-benchmark throughput — it is eliminating **silent, exception-free data corruption** across production PyTorch features:

| Safety / Correctness Invariant | `B_upstream` (`9ef98fc`) | `C_patched` (`4558dc3`) | Failure Mode Eliminated |
|---|---|---|---|
| **`CUDAGraph` fwd capture & replay** (`6` configs: `D ∈ {64,96,128}` × causal/non-causal) | **`0 / 6` PASS** (`max_abs_diff 0.510–4.309` 2080 Ti; `0.684–3.615` T4) | **`6 / 6` PASS** (`max_abs_diff 0.000155–0.001154` 2080 Ti; `0.000170–0.001109` T4) | Kernel launched on default stream `0`, silently omitted from graph capture; replays stale buffer without raising `cudaErrorStreamCaptureUnsupported`. |
| **Non-default `torch.cuda.Stream()` isolation** | **FAIL** (profiler stream `7` vs `45`; `snap_all_zero=True`, `max_err 3.695` / `3.367`) | **PASS** (profiler stream `45`; `100%` match, `max_err 0.001015` / `0.001069`) | Silent cross-stream data race: `s_work.synchronize()` returns while kernel is queued behind blocked default stream `0`. |
| **`head_dim=256` unsupported dispatch** | **FAIL** (no exception; `o` & `l` silently all-zero) | **PASS** (`RuntimeError: Unsupported head_dim: 256`) | Silent zero-tensor output on unsupported head dimensions (e.g., `D=256` QSA models). |
| **Non-contiguous BHSD (`stride(-1)==1`)** | **FAIL** (no exception; `max_abs_err = 5.051` / `4.917`) | **PASS** (`RuntimeError: q must be contiguous`) | Silent layout misread when callers pass transposed views. |
| **Unsupported dtypes (`float32`, `bfloat16`, `bwd fp16 lse`)** | **FAIL** (`float32` -> `NaN`; `bfloat16` -> garbage `absmax 2.28`; `bwd fp16 lse` -> `NaN` grads) | **PASS** (explicit `RuntimeError` upfront for all three + CPU tensor check) | Silent pointer reinterpretation as `half_t` / `float` with zero validation. |

Alongside correctness, `C_patched` caches `cudaFuncSetAttribute` per specialization per device (eliminating **`20/20 -> 0/20`** runtime attribute calls and accelerating tiny `S=64, D=64` host dispatch by **`1.97×`** on 2080 Ti (`64.56 -> 32.73 µs`) and **`1.40×`** on T4 (`76.18 -> 54.42 µs`)) and replaces the hardcoded `65,536 B` dynamic shared memory request with exact specialization footprints (`32,768 B` for `D=64`, `36,864 B` for `D=96`, `49,152 B` for `D=128`).

**Why SMEM Reduction Alone Does Not Double Occupancy:** `ptxas -v` inspection across all `42` compiled `sm_75` kernels (`receipts/ptxas_compare.json`) confirms **`0` local-memory spills** in both builds, while `flash_fwd_kernel_d64` uses `234–254` registers/thread across `256` threads (`59,904–65,024` of Turing's `65,536` registers/SM). Even after halving dynamic SMEM to `32 KiB`, the forward kernel remains **register-limited at `1 CTA/SM`**, bounding sustained kernel gains over `B_upstream` to dispatch/cache effects (`+2.9%` to `+7.4%` median `C/B` across head dimensions).

---

## 3. Four-Arm Attribution & End-to-End Amdahl Bounds

Across `54` GQA (`16:8`) kernel shapes (`5` rounds; genuinely randomized per round on RTX 2080 Ti, whereas the thermal-pure Tesla T4 `round_execution_order` executed in fixed arm order `A_sdpa -> A_sdpa_eff -> B_upstream -> C_patched` despite randomized `round_schedule` metadata), `C_patched` reaches **`54.70 TFLOPS`** on RTX 2080 Ti (vs `53.88` `B_upstream`, `35.57` `A_sdpa_eff`, `5.06` `A_sdpa`) and **`31.78 TFLOPS`** on thermal-pure Tesla T4 (vs `31.13` `B_upstream`, `12.98` `A_sdpa_eff` at `B=1, S=2048, D=128, noncausal`; `A_sdpa_eff` peaks at `17.27 TFLOPS` at `B=4, S=1024, D=64`). Against fused `A_sdpa_eff`, `C_patched` achieves `0` losses (`54/54` wins on both GPUs; standard interpolated `statistics.median` = **`1.39145×`** on 2080 Ti and **`1.80675×`** on T4; overall `C/B` standard medians = **`1.03825×`** on 2080 Ti and **`1.0404×`** on T4).

End-to-end `Qwen/Qwen3-1.7B` FP16 prefill (`3` randomized rounds, `logits_to_keep=1`) reveals the true attribution hierarchy:

| GPU | `S` | `A_sdpa` (MATH) | `A_sdpa_eff` (`fmha`) | `B_upstream` | `C_patched` | `C / A_sdpa` | `C / A_sdpa_eff` | `C / B` | Peak Alloc VRAM (`A` -> `C`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2080 Ti** | `1024` | `144.58 ms` | `83.46 ms` | `82.69 ms` | **`82.52 ms`** | `1.752×` | `1.011×` | `1.002×` | `3,499 -> 3,343 MiB` |
| **2080 Ti** | `4096` | `1,217.67 ms` | `358.10 ms` | `340.06 ms` | **`337.47 ms`** | **`3.608×`** | **`1.061×`** | `1.008×` | `5,901 -> 3,501 MiB` (`-2.34 GiB`) |
| **2080 Ti** | `16384` | `SKIPPED_VRAM` | `2,132.16 ms` | `1,824.33 ms` | **`1,808.34 ms`** | — | **`1.179×`** | `1.009×` | `4,131 MiB` (`4.034 GiB`) |
| **T4 (pure)** | `4096` | `3,840.05 ms` | `1,116.84 ms` | `1,059.40 ms` | **`1,045.87 ms`** | **`3.672×`** | **`1.068×`** | `1.013×` | `5,901 -> 3,501 MiB` (`-2.34 GiB`) |
| **T4 (pure)** | `8192` | **`14,863.45 ms`**† | `2,577.20 ms` | `2,314.72 ms` | **`2,310.82 ms`** | **`6.432×`**† | **`1.115×`** | `1.002×` | `13,247 -> 3,711 MiB` (`-9.31 GiB`) |
| **T4 (pure)** | `16384` | `SKIPPED_VRAM` | `7,366.72 ms` | **`5,856.75 ms`** | `5,887.34 ms` | — | **`1.251×`** | **`0.995×`** | `4,131 MiB` (`4.034 GiB`) |

*† Thermal-pure re-run (`<=60°C` start, `76.0°C / 1,215–1,290 MHz`, `SwPowerCap` only), replacing the `84°C / 300 MHz` `25,159.84 ms` (`10.888×`) confounder.*

Three quantitative insights follow directly from this table and `torch.profiler` (`S=4096`):

1. **Framework Dispatch Dominates the Naive Headline:** At `S=4096`, **`~94%` of the speedup ratio (`97.5%–97.7%` of total latency saved)** in the `3.61×–3.67×` gain over `A_sdpa` is already recovered by a 2-line `repeat_interleave` (`A_sdpa_eff`: `3.400×` on 2080 Ti, `3.438×` on T4).
2. **Fused-to-Fused Speedup Grows With Context Length:** Over `A_sdpa_eff`, `flash-attention-turing` delivers genuine, monotonic gains from `+6.1%` / `+6.8%` (`S=4096`) to **`+17.9%` / `+25.1%`** (`S=16384`).
3. **Amdahl's Law Caps Fork-Over-Upstream E2E Gain:** At `S=4096`, `attention_fa` accounts for only **`13.48%`** of total GPU kernel time on RTX 2080 Ti (`58.51%` FP16 GEMMs, `25.94%` copies/transposes) and **`16.29%`** on Tesla T4 (`60.08%` FP16 GEMMs, `21.84%` copies/transposes). A `+3%` to `+6%` kernel speedup therefore maps directly to `~0.5%–1.3%` E2E prefill improvement, with **identical numerical quality** (`top1` & `top5` `100%` match across `S=512..16384`; `3,123`-token perplexity `30.9371` `A_sdpa` vs `30.9389` `B` vs `30.9388` `C` on both GPUs).

---

## 4. Thermal Artifact Forensics & Honest Loss-Case Disclosure

**Thermal Artifact Forensics:** Without external out-of-context P8 cooldowns, the continuous T4 benchmark (`receipts/p0a_t4_3way_pre_cool_archive.json`) accumulated **`76` thermally tainted trials (`>=80°C` or `SwThermalSlowdown`)**. Because `A_sdpa` `S=8192` ran `6.4×` longer than the fused kernels, it self-heated to `84.0°C` and collapsed to `300 MHz`, inflating its latency by `+69.3%` (`14,863.45 -> 25,159.84 ms`) and creating an illusory `10.89×` speedup. Preserving the tainted archive, tagging all `76` trials `REJECTED_THERMAL_THROTTLE`, and re-running under external P8 cooldowns (`<=66°C`, `<=60°C` for `S=8192`) drove `residual_ge80c_or_throttled_after_rerun_count` to **`0`** and restored the honest **`6.432×`** figure.

**Explicit Loss Cases & Threats to Validity:**
- **Long-Context T4 `C/B` Tie/Loss (`0.9948×`) & Short-Sequence `S=512` Variance:** At T4 `S=16384`, `C_patched` trails `B_upstream` by `30.59 ms` (`0.9948×`; `+0.52%` higher latency / `-0.52%` speedup, within `SwPowerCap` clock jitter `1,140–1,320 MHz`). At `S=512`, `2080 Ti` `C/B` is `0.9633×` (`71.390 ms` vs `68.767 ms`; `+3.81%` higher latency / `-3.67%` speedup) — and `A_sdpa_eff` (`117.304 ms`) also trails stock `A_sdpa` (`79.292 ms`) across `n=3` noisy trials — while `T4` `S=512` `C/B` is `0.9978×` (`+0.22%` latency / `-0.22%` speedup).
- **Heavy `B=4, D=128` Power-Cap Variance:** Raw 5-round medians include `SwPowerCap` dips down to `C/B = 0.8999×` (2080 Ti) and `0.8492×` (T4).
- **Decode `T_q=1` Regression vs `A_sdpa_eff` & 2080 Ti Decode Jitter:** Because `flash-attention-turing` falls back to `orig_sdpa` at `T_q=1`, `A_sdpa_eff` outperforms both `B` and `C` by **`+12% to +23%`** on thermal-pure T4 decode (`15.60–19.06` vs `12.64–16.65 tok/s`). On RTX 2080 Ti decode (where `B` and `C` share the same fallback path), 3-round host jitter yields `C/B = 0.649×` (`10.065` vs `15.510 tok/s`) and `0.773×` (`12.478` vs `16.138 tok/s`) on two short prompts while `C` leads `B` on `math_reasoning_nat` (`1.270×`) and `S=4096` (`1.071×`). Production Turing stacks should pair `C_patched` for prefill (`T_q > 1`) with `repeat_interleave` `EFFICIENT_ATTENTION` or a dedicated fused Split-K KV kernel (see **Bundle 06**) for decode (`T_q = 1`).
- **T4 Kernel Order Disclosure:** Although `p0a_t4_3way.json` stores a randomized `round_schedule`, `round_execution_order` confirms the thermal-pure T4 kernel sweep executed in fixed arm order (`A_sdpa -> A_sdpa_eff -> B_upstream -> C_patched`) across all 5 rounds.
- **Upstream Licensing & PR `#27` Note:** Because `ssiu/flash-attention-turing` lacks an upstream `LICENSE` file and open PR `#27` collides with the `head_dim=256` guard, no third-party extension code is redistributed in this bundle; any future upstreaming requires clarifying licensing first and isolating the `CUDAGraph`/stream-propagation fix.
