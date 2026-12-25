# Cloud Tesla T4 (`sm_75`) Roofline Characterization: Why Unfused Single-K Quantization Costs `2.8×–6.6×` While Speculative Verification Remains Near-Free Through Observed `gamma = 5`

> **Pinned Receipt & Harness:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) · [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md) · [`receipts/receipt_colab_t4_sm75.json`](./receipts/receipt_colab_t4_sm75.json) · [`bench/silicon_colab_gpu_bench.py`](./bench/silicon_colab_gpu_bench.py) · **Fused Triton Follow-Up:** [`../06_colab_t4_triton_int4_splitk_energy/`](../06_colab_t4_triton_int4_splitk_energy/DRAFT_PAPER_SECTION.md)

---

## 1. Roofline Physics on `70 W`-Class Turing (`sm_75`) Silicon

Autoregressive LLM decoding on `70.00 W` TDP NVIDIA Tesla T4 GPUs (`40` SMs, `14,912.7 MiB` usable GDDR6, CUDA `13.0`, PyTorch `2.14.1+cu130`) is governed by an extreme ridge-point asymmetry between peak Tensor Core throughput and off-chip memory bandwidth. Direct hardware measurement (`receipts/receipt_colab_t4_sm75.json`, self-verifying canonical SHA-256 `72538839669b30152882b1a244fc0a59741c3b1d9ed7d46497638ce193fb946d`) establishes:

1. **Effective GDDR6 Bandwidth Ceiling:** `241.54 GB/s` at `64 MB`, `241.13 GB/s` at `256 MB`, and `235.47 GB/s` at `512 MB` (`73.6%–75.5%` of the `320 GB/s` theoretical bus rate).
2. **FP16 Tensor Core Peak vs. Sustained Large-GEMM Throughput:** Small square GEMMs (`1024³`) achieve **`36.839 TFLOPS`** (`0.0583 ms`), placing the peak ridge point at **`152.5 FLOPs/byte`**. Larger sustained GEMMs (`4096³` / `8192³`) within the `70.00 W` static board TDP envelope settle at **`23.898–24.441 TFLOPS`** (sustained ridge point **`101.2 FLOPs/byte`**). *(Disclosure: Bundle 05 records only the static `70.00 W` `power.limit` via `nvidia-smi` without live power-cap saturation flags; live `nvidia-smi` board power polling during `4096³` FP16 GEMM is measured in **Bundle 06**, averaging `63.74 W` with peak samples up to `70.49 W`.)*
3. **Flat Memory-Bound Decode Plateau (`M = 1..32`):** For a single `4096 × 4096` FP16 projection, increasing batch/token dimension `32×` from `M = 1` (`AI = 1.00 FLOPs/B`) to `M = 8` (`AI = 7.97`) and `M = 32` (`AI = 31.51`) raises achieved compute **`35.8×`** (`0.224 -> 1.808 -> 8.018 TFLOPS`) while wall latency stays flat or slightly improves (**`0.1497 ms -> 0.1484 ms -> 0.1339 ms`**) due to better tile occupancy below the `101.2 FLOPs/B` ridge point.

This single physical fact explains two counter-intuitive systems results measured on the same T4 device.

---

## 2. The Unfused KV-Cache Dequantization Tax (`2.80×–6.58×` Latency Penalty)

Quantizing the KV cache from FP16 to INT8 (`-49.22%` VRAM) or group-32 packed INT4 (`-71.88%` VRAM) dramatically expands concurrent context capacity on 15 GiB cards: for `32` layers (`8` KV heads, `D = 128`), a **single `K` tensor** shrinks from `536.87 MB` to `272.63 MB` (INT8) or `150.99 MB` (INT4) at `S = 8192`, corresponding to a **full combined `K+V` cache** shrinking from **`1,073.74 MB`** to **`545.26 MB`** (INT8) or **`301.99 MB`** (INT4). However, timing eager PyTorch `Q @ K^T` decode dot-products across **`sub_layers = 8` layers** (`T_q = 1`, single `K` tensor) proves that **unfused dequantization destroys latency**:

| Context `S` | Format | 32-Layer K-Only *(JSON)* | 32-Layer Full `K+V` | VRAM Savings | `sub_layers = 8` Latency | Slowdown vs. FP16 | Logit RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|
| `4096` | FP16 | `268.44 MB` | **`536.87 MB`** | — | **`0.6700 ms`** | `1.00×` | `0.00000` |
| `4096` | INT8 (unfused) | `136.31 MB` | **`272.63 MB`** | `-49.22%` | `1.8733 ms` | **`2.80×` slower** | `0.07379` |
| `4096` | INT4 packed (unfused) | `75.50 MB` | **`150.99 MB`** | `-71.88%` | `4.2079 ms` | **`6.28×` slower** | `1.10553` |
| `8192` | FP16 | `536.87 MB` | **`1,073.74 MB`** | — | **`1.2859 ms`** | `1.00×` | `0.00000` |
| `8192` | INT8 (unfused) | `272.63 MB` | **`545.26 MB`** | `-49.22%` | `3.9717 ms` | **`3.09×` slower** | `0.07201` |
| `8192` | INT4 packed (unfused) | `150.99 MB` | **`301.99 MB`** | `-71.88%` | `8.4574 ms` | **`6.58×` slower** | `1.08034` |

**Why It Fails:** Because unfused `kv_i8.to(torch.float16) * scales8` (and nibble bit-unpacking + `torch.stack` for INT4) writes the full dequantized FP16 tensor back to GDDR6 before the subsequent `matmul` reads it again, total memory traffic *increases* rather than decreases, compounded by extra kernel launches and bit-manipulation passes. Furthermore, group-32 INT4 incurs a `15×` larger attention logit RMSE (`1.080–1.106`) than per-token INT8 (`0.072–0.074`). **Engineering Takeaway (Validated in Bundle 06):** On `sm_75`, KV-cache quantization only yields latency wins when dequantization is **fused into register-level loads inside the attention/GEMV kernel** — directly demonstrated in **Bundle 06**, where fused Triton INT8/INT4 single-K kernels achieve **`3.62×–11.46×`** over FP16 (`14.68×–21.50×` over unfused INT8) in Experiment 6A and full `K+V` Split-K **8-head MHA (`Hq = Hk = Hv = 8`, 1:1 KV ratio — distinct from Bundle 01's 16:8 GQA)** FlashDecoding achieves steady **`7.57×–7.80×`** speedups (`32K`/`65K`) and **`-80.72%` GPU board energy per attention-layer call** (combining Split-K parallelism with KV-cache quantization; raw `15.467×` at `16K` flagged anomalous) in Experiment 6C.

---

## 3. Speculative Decoding: Near-Zero Verification Tax & Observed `gamma = 5` Optimum

Conversely, speculative decoding exploits the exact memory-bound plateau measured in §1. On the T4 (`t_target_1 = 0.1484 ms` for `[1, 4096]×[4096, 4096]` FP16; `t_draft_1 = 0.0166 ms` for `[1, 1024]×[1024, 1024]` FP16, `8.94×` cheaper), verifying `gamma + 1` tokens in a single target pass stays far below the `101.2 FLOPs/byte` ridge point:

- At **`gamma = 1`** (`2` tokens verified): `t_verify = 0.1468 ms` (`0.989×` of single-token baseline).
- At **`gamma = 5`** (`6` tokens verified): `t_verify = 0.1497 ms` (**`1.009×`** — only **`+0.9%`** latency overhead for verifying 6 tokens simultaneously).
- Even at **`gamma = 12`** (`13` tokens verified): `t_verify = 0.1545 ms` (`1.041×`, `+4.1%` overhead).

Because target verification latency is virtually flat while cumulative draft latency grows linearly as `gamma * t_draft_1`, modeled speedup `S(gamma, alpha) = E[tokens] * t_target_1 / (gamma * t_draft_1 + t_verify)` exhibits a clear acceptance-rate-dependent concave peak:

- **Moderate alignment (`alpha = 0.70`):** Observed maximum **`1.906×`** at **`gamma = 4`** (`1.896×` at `gamma=3`, declining to `1.876×` at `gamma=5` and `1.385×` at `gamma=12`).
- **Typical matched-family alignment (`alpha = 0.80`):** Observed maximum **`2.353×`** at **`gamma = 5`**, ahead of `gamma = 4` (`2.311×`) and `gamma = 6` (`2.342×`, a narrow `+0.47%` margin within the `~1.1%` single-run microbenchmark noise; a `0.73%` timing shift flips `gamma = 5` vs `6`), before sequential draft cost drags `gamma = 12` down to `1.983×`.
- **High alignment (`alpha = 0.88`):** Observed maximum **`2.974×`** at **`gamma = 8`** (vs `2.847×` at `gamma=5` and `2.833×` at `gamma=12`).

**Scope Qualification:** These figures isolate the dominant FP16 projection roofline on real T4 silicon; full end-to-end speculative decoding systems must additionally account for KV-cache verification bandwidth, multi-layer draft launch latency, and token acceptance variance across prompts. Combined with Bundle 01's prefill vs. decode attribution and **Bundle 06**'s fused Triton Split-K decode kernels, the measured T4 roofline shows that **fused prefill attention + speculative batched verification (observed `gamma = 5` at `alpha = 0.80`) + fused-register Split-K KV quantization** form a coherent optimization stack for legacy `sm_75` inference deployments.
