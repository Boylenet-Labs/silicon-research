# Eliminating the Unfused KV-Quantization Tax on Turing (`sm_75`): Fused Triton INT8 / Packed-INT4 `65K` Crossover, Split-K GQA FlashDecoding (`15.47×`), and `-80.7%` Board Energy per Token

> **Pinned Receipts & Harnesses:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) · [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md) · [`receipts/`](./receipts/) · [`bench/`](./bench/) · **Preceding Roofline Bundle:** [`../05_colab_t4_sm75_roofline_kv_specdec/`](../05_colab_t4_sm75_roofline_kv_specdec/DRAFT_PAPER_SECTION.md)

---

## 1. Motivation: Closing the Loop From Bundle 05's Unfused Dequantization Penalty

Bundle 05 established that eager PyTorch KV-cache quantization on NVIDIA Tesla T4 (`sm_75`, `40` SMs, `70 W` TDP, `241.54 GB/s` measured copy ceiling) suffers a **`2.80×–3.09×` (INT8)** and **`6.28×–6.58×` (packed INT4)** decode latency penalty despite cutting cache footprint by `-49.22%` and `-71.88%`, because unfused dequantization materializes FP16 tensors back to GDDR6 before the attention dot product.

Here, using **Triton `3.8.0`** on the same cloud Tesla T4 hardware (`CUDA 13.0`, `PyTorch 2.14.1+cu130`), we close the experimental loop across three self-verifying hardware receipts (`receipts/receipt_colab_t4_triton_power.json`, `receipt_colab_t4_triton_int4.json`, `receipt_colab_t4_flashdecode_energy.json`):

1. **In-Register Fused Dequantization (Single-K `Q @ K^T`):** Fused Triton INT8 eliminates intermediate GDDR6 writes, sustaining **`229.4–257.8 GB/s` physical GDDR6 bandwidth** (`80.6%` of `320 GB/s` spec), up to **`21.50×`** faster than unfused INT8 and **`3.62×–11.46×`** faster than PyTorch FP16 `torch.bmm`.
2. **Packed-INT4 `65K` Bandwidth Crossover (Single-K `Q @ K^T`):** In-register nibble unpacking pays an ALU tax that keeps group-32 INT4 slower than fused INT8 through `S = 32,768` (`0.532×–0.923×`), until memory traffic dominates at **`S = 65,536`** where packed INT4 overtakes INT8 (**`1.181×` faster**, **`5.427×`** vs FP16, **`590.90 GB/s` FP16-equivalent**, **`-71.88%` VRAM**).
3. **Split-K Occupancy Unlock & `-80.7%` Board Energy (Full `K+V` FlashDecoding):** For low-batch GQA decode (`B = 1, bh = 8, D = 128`), naive `Split-K = 1` launches only `8` CTAs and leaves `32 / 40` T4 SMs idle (`1.04×–1.43×` vs FP16 SDPA). Partitioning sequence reduction across **`Split-K = 8` (`64` CTAs)** saturates all `40` SMs, achieving **`15.467×` (`15.47×`)** peak speedup (`S = 16,384`, `488.5 GB/s` FP16-equiv, output RMSE `3×10⁻⁵`) and **`523.4 GB/s`** at `S = 65,536` (`7.802×`), cutting live `nvidia-smi` GPU board energy per layer-call by **`-80.72%` (`5.19×` fewer Joules: `215.71 mJ -> 41.59 mJ`)**.

---

## 2. Fused Triton INT8 & the Packed-INT4 `65K` Crossover (Single-K Dot Product)

### 2.1 Breaking the Unfused Dequantization Wall (`bh = 64`, `D = 128`)

Across `S ∈ {2048, 4096, 8192, 16384}` (`receipt_colab_t4_triton_power.json`), unfused PyTorch INT8 dequantization remains `1.74×–4.93×` slower than FP16 `torch.bmm`, confirming Bundle 05. Fusing `k_i8 -> float32` conversion and scale multiplication into Triton registers eliminates the GDDR6 round-trip:

- Latency scales strictly linearly (`0.0755 ms -> 0.1377 ms -> 0.2686 ms -> 0.5398 ms` as `S` doubles from `2K` to `16K`), sustaining **`251.48–257.76 GB/s`** physical GDDR6 throughput for `S >= 4096` with identical quantization accuracy (`RMSE = 0.0723–0.0734` vs unfused `0.0723–0.0734`).
- Speedup reaches **`17.87×–21.50×`** over unfused INT8 and **`3.62×–11.46×`** over FP16 `torch.bmm`. *(Honest baseline note: the `11.46×` peak at `S = 4096` reflects both `2×` byte compression and a non-monotonic cuBLAS `M = 1` batched-GEMV tiling slowdown in `torch.bmm` [`0.2736 -> 1.5776 ms`], whereas `S = 16384` settles at `4.74×`.)*

On the same hardware run, sustained `4096³` FP16 GEMM (`160` iters) achieved **`22.008 TFLOPS`** at **`63.74 W`** mean board power (samples `[70.49, 51.12, 69.61] W` -> **`0.3453 TFLOPS/W`**; synchronous `nvidia-smi` polls and uncooled post-kernel `idle_power_w = 68.82 W` disclosed in `REPRODUCIBILITY.md`), and eager top-1 MoE routing (`128` tokens, `64` experts) ran **`1.998×`** faster under Zipf-hot4 skew (`36` active experts, `1.2356 ms`) than uniform routing (`64` active experts, `2.4687 ms`).

### 2.2 When Does Packed-INT4 Beat Fused INT8? (`bh = 32`, `S = 4K..65K`)

Quantization kernel design on Turing faces a sharp compute-vs-bandwidth crossover (`receipt_colab_t4_triton_int4.json`, single K-tensor `bh = 32`, group-32 symmetric packed INT4):

- **ALU-Bound Loss Regime (`S = 4096..32768`):** Unpacking two 4-bit nibbles per `uint8` (`>> 4`, `& 0x0F`, `- 8`) and indexing group-32 scales slows Triton INT4 to **`0.532×–0.923×`** of fused Triton INT8 (`0.1357` vs `0.0738 ms` at `4K`; `0.5780` vs `0.5335 ms` at `32K`), even though INT4 still beats FP16 `bmm` by `4.89×–10.13×`.
- **`65K` Bandwidth Crossover (`S = 65,536`):** Once the single-K FP16 footprint reaches `536.87 MB` (`1,073.74 MB` K+V for `bh = 32`; INT4 = `150.99 MB` K-only / `301.99 MB` K+V, **`-71.88%`**), DRAM pressure overtakes bit-unpacking ALU cost: Triton Packed-INT4 finishes in **`0.9086 ms`** vs **`1.0727 ms`** for fused INT8 (**`1.181×` faster than INT8**, **`5.427×`** vs FP16, **`590.90 GB/s` FP16-equivalent** / `170.81 GB/s` physical).
- **Accuracy Boundary:** Raw dot-product RMSE for symmetric group-32 INT4 remains `1.082–1.107` vs `0.0724–0.0740` for per-token INT8 (`~15×` higher), motivating per-channel/Hadamard smoothing before deploying raw INT4 keys on accuracy-sensitive tasks.

---

## 3. Split-K GQA FlashDecoding & Race-to-Idle Board Energy (`-80.7%` mJ/tok)

Modern GQA LLMs (e.g., Llama-3 / Qwen3 `H_kv = 8`) expose a second bottleneck at batch size `B = 1`: with only `bh = 8` KV heads on a `40`-SM Tesla T4, a standard head-parallel decode kernel (`Split-K = 1`, `8` CTAs) leaves **`80%` of the GPU (`32 / 40` SMs) idle**. Our full K+V online-softmax Split-K FlashDecoding kernel (`receipt_colab_t4_flashdecode_energy.json`) eliminates this occupancy wall:

1. **Occupancy Scaling (`Split-K = 1 -> 8`):** Increasing splits from `1` (`8` CTAs) to `8` (`64` CTAs) accelerates INT8 FlashDecoding by **`5.39×`–`12.47×`** across `S = 4K..65K`:
   - At `S = 16,384`, `Split-K = 8` INT8 drops from `1.7131 ms` (`1.240×` vs FP16 SDPA) to **`0.1374 ms`** (**`15.467×` vs FP16 SDPA `2.1249 ms`**, `488.5 GB/s` FP16-equiv, attention output RMSE **`3×10⁻⁵`**). *(Disclosure: FP16 SDPA dips non-monotonically from `2.1249 ms` at `16K` to `1.9643 ms` at `32K`, so `15.47×` reflects both Split-K acceleration and a `16K` SDPA heuristic penalty; steady long-context speedups at `32K` and `65K` remain `7.568×` and `7.802×`.)*
   - At `S = 65,536`, `Split-K = 8` INT8 sustains **`523.4 GB/s` FP16-equivalent** (`0.5129 ms`, `7.802×`, RMSE `2×10⁻⁵`, full K+V `130.0 MiB` vs `256.0 MiB` FP16 = `-49.22%`).
   - **Full K+V vs. K-Only Contrast:** In full K+V online-softmax FlashDecoding, **INT8 remains faster than packed INT4 even at `S = 65,536`** (`0.5129 ms` vs `0.6445 ms` at `Split-K = 16`), because unpacking *both* `K` and `V` nibbles doubles in-loop ALU overhead relative to K-only Experiment 6B. Packed INT4 (`66.0 MiB` full K+V, `-74.22%`, output RMSE `3×10⁻⁴`) therefore serves as a capacity-first mode while Split-K INT8 is the latency-and-energy optimum.

2. **Power Goes Up `+11.8%`, Energy Drops `-80.7%` (Race-to-Idle Proof):** Continuous `nvidia-smi` GPU board power polling at `S = 65,536, bh = 8, Split-K = 8` (`12–17` samples over `2.1–3.0 s` per kernel) reveals a textbook systems power-vs-energy paradox:
   - **FP16 PyTorch SDPA:** `59.99 W × 3.5961 ms/call` = **`215.71 mJ/layer-call`** (`52.9°C`, `1,575.9 MHz`).
   - **Triton Split-K=8 INT8:** `67.04 W × 0.6204 ms/call` = **`41.59 mJ/layer-call`** (`55.1°C`, `1,128.8 MHz`) — instantaneous board draw rises by `+7.05 W` (`+11.8%`) because all `40` SMs are saturated, yet `5.80×` shorter runtime slashes GPU board energy per token by **`5.19×` (`-80.72%` Joules)**!
   - **Triton Split-K=8 INT4:** `66.43 W × 0.7726 ms/call` = **`51.32 mJ/layer-call`** (`4.20×` lower energy, **`-76.21%` Joules**).

**Boundary Qualification:** Energy measurements reflect **GPU board telemetry (`nvidia-smi power.draw`)** per single attention layer call (including host-loop dispatch overhead during the `2.1 s` polling window) rather than full-system AC wall metering or end-to-end transformer feed-forward layers. Together with Bundle 01 (prefill FlashAttention) and Bundle 05 (T4 roofline + speculative verification), Bundle 06 provides direct hardware evidence that **register-fused Split-K quantized decoding simultaneously solves Turing's memory-bandwidth wall, low-batch GQA SM under-utilization, and energy-per-token efficiency**.
