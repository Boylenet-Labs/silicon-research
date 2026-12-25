# Bundle 06 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) Fused Triton INT8 / Packed-INT4 Decode Kernels, Split-K 8-Head MHA FlashDecoding (`7.57×–7.80×`) & Live Board Energy (`-80.7%` mJ per Attention-Layer Call)

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Companion Paper Section:** [`DRAFT_PAPER_SECTION.md`](./DRAFT_PAPER_SECTION.md)  
> **Preceding Roofline & Unfused Tax Bundle:** [`../05_colab_t4_sm75_roofline_kv_specdec/`](../05_colab_t4_sm75_roofline_kv_specdec/REPRODUCIBILITY.md)  
> **Provenance:** `MEASURED_CLOUD_COLAB_HARDWARE` / `MEASURED_CLOUD_GPU_COLAB_A_T4` (three verbatim untouched JSON receipts with self-verifying embedded SHA-256 digests + three standalone Triton/PyTorch CUDA benchmark harnesses).  
> **Power Boundary Notice:** All power (`W`) and energy (`mJ per attention-layer call`) numbers in this bundle come from live GPU board telemetry (`nvidia-smi --query-gpu=power.draw`), **NOT** external calibrated AC wall meters.  
> **Protocol, Workload & Control Disclosure:** (1) All three sub-experiments (6A, 6B, 6C) were **single-run, fixed-order sweeps** without randomized arm ordering or per-sweep SM/memory clock logging (clocks were logged only during 6C's sustained energy loop). (2) Experiment 6C benchmarks **8-head Multi-Head Attention (MHA, `Hq = Hk = Hv = 8`, 1:1 KV head ratio — distinct from Bundle 01's 16:8 GQA)**; verbatim receipt JSON preserves the original capture keys `gqa_splitk_sweep` and `energy_65k_gqa8_per_layer`. (3) Bundle 06 lacks an **FP16 Split-K Triton control arm** (`FP16 SDPA` reaches only `~67.1 GB/s` calculated effective bandwidth at `65K`), so 6C's `7.57×–7.80×` speedup and `-80.72%` board energy reduction combine Split-K kernel parallelism with KV-cache quantization.

---

## 1. Bundled Hardware Receipts & Benchmark Harnesses

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/receipt_colab_t4_triton_power.json` | `2,815` | `fa52026c02b1c39bbdd9f459e4a4609416bea8950f419cff52f427874b177679` | Verbatim cloud T4 receipt: Fused Triton INT8 single-K dot (`257.76 GB/s` calc. eff. BW, `3.62×–11.46×` vs FP16, `14.68×–21.50×` vs unfused), `4096³` GEMM `0.3453 TFLOPS/W`, eager MoE Zipf `1.998×` (`embedded`: `0140bf5f...`, compact JSON) |
| `receipts/receipt_colab_t4_triton_int4.json` | `2,420` | `dd87e2ce26e4b9c888500f3ec4d647a747e12f6e488751d735450bde26effbbd` | Verbatim cloud T4 receipt: Fused Triton Packed-INT4 (`group=32`, symmetric `clamp(-7, 7)`) vs INT8 single-K sweep `4K..65K` (`1.181×` single-run observation at `65K`, cause unresolved; `590.90 GB/s` FP16-equiv, `-71.88%` VRAM; `embedded`: `34cf54d9...`, compact JSON) |
| `receipts/receipt_colab_t4_flashdecode_energy.json` | `7,440` | `162120f6d1b26594ef963e44d0ffed549054eb50d361f4b1459241e77a551b50` | Verbatim cloud T4 receipt: Full K+V Split-K 8-head MHA (`Hq=Hk=Hv=8`) FlashDecoding (`7.57×–7.80×` steady at `32K`/`65K`, `523.4 GB/s` FP16-equiv at `65K`; raw `15.467×` at `16K` flagged anomalous) & `65K` live board energy (`-80.72%` mJ per attention-layer call; `embedded`: `3982a462...`, default-sep JSON) |
| `bench/silicon_colab_t4_triton_power.py` | `11,210` | `e9ded4b7c006580b352b0df38878e3fe9d35d0b7391c7e3f36e2347056053b13` | Harness for `receipt_colab_t4_triton_power.json` (comments clarified & ruff-formatted post-capture; zero algorithmic changes) |
| `bench/silicon_colab_t4_triton_int4.py` | `8,422` | `4f74a73b78fe520d3b61ef67cde01b3b225c909b6c66f8da1e4ee8028eb0d4bc` | Harness for `receipt_colab_t4_triton_int4.json` (docstring clarified & ruff-formatted post-capture; zero algorithmic changes) |
| `bench/bench_t4_flashdecode_energy.py` | `20,904` | `a6ed5090d63b38f1471f44873221808674b6a4bc6f5f59215e36ed6cb90546bc` | Harness for `receipt_colab_t4_flashdecode_energy.json` (docstring/comments updated to label `Hq=Hk=Hv=8` 8-head MHA while preserving original receipt JSON keys, loop closures bound for lint hygiene & ruff-formatted post-capture; zero algorithmic changes) |

---

## 2. Hardware & Software Environment

Captured directly on Google Colab NVIDIA Tesla T4 (`2026-12-25T06:53:01Z` through `07:10:13Z`):

- **GPU:** NVIDIA Tesla T4 (`compute_capability = 7.5`, `sm_count = 40`, `vram_mib = 14,912.7`, `70 W` TDP, `320 GB/s` spec GDDR6 / `241.54 GB/s` copy ceiling in Bundle 05)
- **Software Stack:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, **Triton `3.8.0`**

---

## 3. Complete Measured Results

### 3.1 Experiment 6A — Fused Triton INT8 vs. Unfused PyTorch Single-K Dot Product (`Q @ K^T`, `bh = 64`, `D = 128`, `T_q = 1`)

Directly tests the hypothesis raised by Bundle 05 (`2.80×–3.09×` unfused INT8 dequant tax) using an in-register fused Triton INT8 dot-product kernel (`receipts/receipt_colab_t4_triton_power.json`, single-run fixed-order sweep):

| `seq_len` | FP16 `bmm` (ms) | Unfused INT8 (ms) | Triton Fused INT8 (ms) | Triton vs. FP16 | Triton vs. Unfused | Triton Calc. Eff. BW (GB/s)† | Logit RMSE (`Tri` / `Unf`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` | `0.2736` | `1.3487` (`4.929×` slower) | **`0.0755`** | **`3.624×`** | **`17.866×`** | `229.41` | `0.07318` / `0.07321` |
| `4096` | `1.5776`† | `2.9600` (`1.876×` slower) | **`0.1377`** | **`11.460×`**† | **`21.501×`** | `251.48` | `0.07335` / `0.07339` |
| `8192` | `2.2700`† | `3.9428` (`1.737×` slower) | **`0.2686`** | **`8.453×`**† | **`14.682×`** | **`257.76`** | `0.07318` / `0.07323` |
| `16384` | `2.5602` | `8.0145` (`3.130×` slower) | **`0.5398`** | **`4.742×`** | **`14.846×`** | `256.42` | `0.07228` / `0.07232` |

*† Bandwidth & baseline disclosure: `triton_effective_gbps` is calculated effective tensor-byte bandwidth (`logical read/write bytes / elapsed ms`, without hardware DRAM PMU counters), sustaining `229.41–257.76 GB/s` (`71.7%–80.6%` of `320 GB/s` spec, exceeding Bundle 05's `241.54 GB/s` copy ceiling). PyTorch `torch.bmm` on skinny `[64, 1, 128] × [64, 128, S]` (`M = 1` batched GEMV) exhibits non-monotonic cuBLAS tiling jumps between `S = 2048` (`0.2736 ms`) and `S = 4096` (`1.5776 ms`, only `42.5 GB/s` calculated effective), whereas Triton Fused INT8 scales linearly (`2×` time per `2×` `seq_len`). The `11.460×` peak ratio combines `2×` quantization byte reduction with eliminating cuBLAS's sub-optimal `M = 1` batched-GEMV dispatch; speedup over unfused INT8 spans **`14.68×–21.50×`**.*

**Live Board Power During `4096³` FP16 GEMM & Eager MoE Routing (`receipts/receipt_colab_t4_triton_power.json`):**
- **Sustained `4096³` FP16 GEMM (`160` iters):** `22.008 TFLOPS`, active board power samples `[70.49, 51.12, 69.61] W` -> **`63.74 W` mean**, **`0.3453 TFLOPS/W`**. *(Measurement caveats: `idle_power_w = 68.82 W` was queried immediately after the KV sweep without a cooldown wait and therefore reflects trailing active board power rather than true P8 idle; synchronous `nvidia-smi` subprocess polls at iters `40, 80, 120` caused the `51.12 W` dip and slightly reduced sustained GEMM throughput vs. Bundle 05's `23.898 TFLOPS`.)*
- **Eager Top-1 MoE Routing (`64` experts `2048×1024`, `128` tokens, sequential per-expert `torch.matmul` loop):**
  - `zipf_skewed_hot4` (`36` active experts: top-4 hot take `96` tokens, `32` cold take `1` token each): **`1.2356 ms`** (`103,590.0 tok/s`)
  - `uniform_all64` (`64` active experts, `2` tokens each): **`2.4687 ms`** (`51,848.5 tok/s`) -> **`1.998×` (`2.00×`)** speedup (reflecting `36` vs. `64` eager GEMM launches + weight reads; not a fused grouped-GEMM kernel).

---

### 3.2 Experiment 6B — Fused Triton Packed-INT4 (`group = 32`, symmetric `clamp(-7, 7)`) vs. Fused INT8 Single-K Sweep (`bh = 32`, `D = 128`, `T_q = 1`)

Single K-tensor (`Q @ K^T`, `bh = 32 = 4 layers × 8 heads`) single-run, fixed-order sweep across `S = 4096..65536` (`receipts/receipt_colab_t4_triton_int4.json`; no SM/memory clocks logged):

| `seq_len` | FP16 `bmm` (ms) | Triton INT8 (ms) | Triton INT4 (ms) | `INT4 / INT8` | `INT4 / FP16` | INT4 FP16-Equiv BW (GB/s) | INT4 Calc. Tensor BW (GB/s)† | K-Only VRAM (`FP16 -> INT4`)† | RMSE (`I8` / `I4`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096` | `0.6640` | **`0.0738`** | `0.1357` | `0.544×` *(slower)* | `4.891×` | `247.18` | `71.45` | `33.55 -> 9.44 MB` (`-71.88%`) | `0.07243` / `1.08200` |
| `8192` | `1.5776` | **`0.1395`** | `0.2624` | `0.532×` *(slower)* | `6.012×` | `255.77` | `73.93` | `67.11 -> 18.87 MB` (`-71.88%`) | `0.07355` / `1.10011` |
| `16384` | `2.9609` | **`0.2697`** | `0.2924` | `0.923×` *(slower)* | `10.127×` | `459.08` | `132.70` | `134.22 -> 37.75 MB` (`-71.88%`) | `0.07360` / `1.10133` |
| `32768` | `3.5013` | **`0.5335`** | `0.5780` | `0.923×` *(slower)* | `6.058×` | `464.45` | `134.25` | `268.44 -> 75.50 MB` (`-71.88%`) | `0.07398` / `1.10725` |
| `65536` | `4.9312` | `1.0727` | **`0.9086`** | **`1.181×`** *(single-run obs.‡)* | `5.427×` | `590.90` | `170.81` | `536.87 -> 150.99 MB` (`-71.88%`) | `0.07309` / `1.09542` |

*† Accounting, bandwidth & quantizer disclosure: `vram_fp16_mb` and `vram_i4_mb` in the JSON receipt measure a **single K-tensor** for `bh = 32` (`4` layers × `8` heads, decimal MB `/ 1e6`). Full combined `K+V` VRAM for `bh = 32` at `S = 65536` is `1,073.74 MB -> 301.99 MB` (`-71.88%`), and for `32` layers (`8×` larger) is `8,589.93 MB -> 2,415.92 MB`. JSON field `i4_physical_gbps` is a calculated tensor-byte rate (`logical packed bytes / ms`, not measured hardware DRAM PMU counters). Experiment 6B quantizes INT4 with group-32 scale `amax / 7.0` and symmetric **`clamp(-7, 7)`** (in contrast to Experiment 6C's `quantize_int4_packed`, which uses per-token scale `amax / 7.0` with asymmetric **`clamp(-8, 7)`**); raw logit RMSE for group-32 INT4 is `~15×` larger than per-token INT8 (`1.08–1.11` vs `0.072–0.074`).*  
*‡ Causal qualification for `S = 65,536` (`1.181×` vs INT8): This is a **single-run, fixed-order observation at `S = 65,536`, cause unresolved because SM/memory clocks were not logged during the sweep**, and is **not** claimed as an established bandwidth-vs-ALU crossover. In the receipt, fused INT8 is already near its calculated effective-bandwidth plateau by `8K–16K` (`~248–259 GB/s`, `0.509–0.532 ns/token-head` across `8K..65K`), INT4 never reaches that plateau, and both bit-unpacking ALU work and memory traffic grow linearly with `S`. Meanwhile, INT4's calculated effective rate jumped `2.3×` across lengths on the same kernel (`71.45 -> 73.93 -> 132.70 -> 134.25 -> 170.81 GB/s`, or `1.035 -> 0.433 ns/token-head`), consistent with unlogged GPU clock drift or execution-state shifts.*

---

### 3.3 Experiment 6C — Full K+V Split-K 8-Head MHA FlashDecoding (`Hq = Hk = Hv = 8`, `D = 128`, `T_q = 1`) & Live Board Energy (`S = 65536`)

Unlike Experiments 6A/6B (single K-tensor dot products), Experiment 6C (`receipts/receipt_colab_t4_flashdecode_energy.json`, single-run fixed-order sweep) implements **full K+V online-softmax Split-K FlashDecoding attention** (`Q @ K^T -> online softmax -> P @ V -> Split-K reduction`) against PyTorch FP16 `F.scaled_dot_product_attention(q_4d, k_4d, v_4d)` (`is_causal = False`, `B = 1, Hq = Hk = Hv = 8, T_q = 1, D = 128`). **Workload label clarification:** Both the timing sweep and energy benchmark construct **8-head Multi-Head Attention (MHA, `Hq = Hk = Hv = 8`, 1:1 KV head ratio — distinct from Bundle 01's 16:8 GQA)** with zero KV-head sharing across query heads; the verbatim untouched receipt preserves the original capture JSON keys `gqa_splitk_sweep` and `energy_65k_gqa8_per_layer`. With `bh = 8` on a `40`-SM T4, `Split-K = 1` launches only `8` CTAs (so by launch geometry at most `8 / 40` SMs can execute concurrently), whereas `Split-K = 8` launches `64` CTAs (exceeding the `40`-SM count; actual hardware occupancy was not measured via PMU counters).

#### Split-K Launch-Geometry Sweep (Full `K+V` 8-Head MHA Attention, Binary MiB Footprints)

| `seq_len` | Full `K+V` VRAM (`FP16 / I8 / I4` MiB)† | FP16 SDPA (ms) | `Split-K` (`CTAs`) | Triton INT8 (ms) | INT8 Speedup | INT8 FP16-Eq GB/s | INT8 RMSE | Triton INT4 (ms) | INT4 Speedup | INT4 RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096` | `16.0 / 8.12 / 4.12` | `0.4523` | `1` (`8`) | `0.4366` | `1.036×` | `38.4` | `6e-5` | `0.6435` | `0.703×` | `1.2e-3` |
| `4096` | `16.0 / 8.12 / 4.12` | `0.4523` | `8` (`64`) | `0.0810` | `5.584×` | `207.1` | `6e-5` | `0.1182` | `3.828×` | `1.2e-3` |
| `4096` | `16.0 / 8.12 / 4.12` | `0.4523` | `16` (`128`) | `0.0665` | `6.804×` | `252.4` | `6e-5` | `0.0988` | `4.579×` | `1.2e-3` |
| `16384` | `64.0 / 32.5 / 16.5` | `2.1249`‡ | `1` (`8`) | `1.7131`‡ | `1.240×` | `39.2` | `3e-5` | `2.2051` | `0.964×` | `6.0e-4` |
| `16384` | `64.0 / 32.5 / 16.5` | `2.1249`‡ | `8` (`64`) | `0.1374` | `15.467×`‡ *(anomalous)* | `488.5` | `3e-5` | `0.1901` | `11.181×`‡ | `6.0e-4` |
| `16384` | `64.0 / 32.5 / 16.5` | `2.1249`‡ | `16` (`128`) | `0.1376` | `15.441×`‡ *(anomalous)* | `487.7` | `3e-5` | `0.1417` | `15.001×`‡ | `6.0e-4` |
| `32768` | `128.0 / 65.0 / 33.0` | `1.9643` | `1` (`8`) | `1.5188` | `1.293×` | `88.4` | `2e-5` | `2.2990` | `0.854×` | `4.2e-4` |
| **`32768`** | `128.0 / 65.0 / 33.0` | `1.9643` | **`8` (`64`)** | **`0.2596`** | **`7.568×`** | **`517.1`** | `2e-5` | `0.3640` | `5.396×` | `4.2e-4` |
| `32768` | `128.0 / 65.0 / 33.0` | `1.9643` | `16` (`128`) | `0.2642` | `7.435×` | `508.0` | `2e-5` | `0.3047` | `6.447×` | `4.2e-4` |
| `65536` | `256.0 / 130.0 / 66.0` | `4.0015` | `1` (`8`) | `2.8085` | `1.425×` | `95.6` | `2e-5` | `4.2616` | `0.939×` | `3.0e-4` |
| **`65536`** | `256.0 / 130.0 / 66.0` | `4.0015` | **`8` (`64`)** | **`0.5129`** | **`7.802×`** | **`523.4`** | **`2e-5`** | `0.8253` | `4.848×` | `3.0e-4` |
| `65536` | `256.0 / 130.0 / 66.0` | `4.0015` | `16` (`128`) | `0.5275` | `7.586×` | `508.9` | `2e-5` | `0.6445` | `6.208×` | `3.0e-4` |

*(Full 4-split table including `Split-K = 4` [`32` CTAs] is preserved verbatim in `receipts/receipt_colab_t4_flashdecode_energy.json`: INT8 `3.760×` / `10.424×` / `5.346×` / `5.571×` across `4K / 16K / 32K / 65K`.)*  
*† Quantizer & matched-Split-K comparison disclosure: Experiment 6C uses per-token FP16 scales for both INT8 (`-49.22%`: `256.0 -> 130.0 MiB`, `clamp(-127, 127)`) and packed INT4 (`-74.22%`: `256.0 -> 66.0 MiB`, binary MiB `/ 1024²`). Note that `bench_t4_flashdecode_energy.py`'s `quantize_int4_packed` uses per-token scale `amax / 7.0` with asymmetric **`clamp(-8, 7)`** (whereas Experiment 6B uses group-32 symmetric **`clamp(-7, 7)`**). In full `K+V` FlashDecoding at `S = 65,536`, INT8 remains faster than packed INT4 at every matched Split-K configuration — `Split-K = 8`: **`0.5129 ms`** (`7.802×`) vs **`0.8253 ms`** (`4.848×`); `Split-K = 16`: **`0.5275 ms`** (`7.586×`) vs **`0.6445 ms`** (`6.208×`) — because both `K` and `V` require in-loop nibble unpacking.*  
*‡ Flagged anomalous `S = 16,384` measurement & missing FP16 Split-K control disclosure: The raw `15.467×` ratio at `S = 16,384` is flagged as an **anomalous single-run, fixed-order value** and is **not** our headline result. It is **not** explained by SDPA dispatch heuristics, because Triton INT8 `Split-K = 1` (which uses no SDPA dispatch) shows the same anomaly (`1.7131 ms` at `16K` > `1.5188 ms` at `32K`, twice the work), and the apparent `12.47×` `Split-K = 1 -> 8` gain exceeds both the `8×` CTA increase (`8 -> 64`) and the `5×` SM-count ratio (`8 -> 40`), whereas `4K / 32K / 65K` yield `5.39× / 5.85× / 5.48×`. The slower arms ran first in a fixed-order sweep without clock logging (mirroring Bundle 01's fixed-order artifact). Steady long-context speedups at `32K` and `65K` (`7.568×` and `7.802×`) are the headline results. Note also that Bundle 06 lacks an **FP16 Split-K Triton control arm** (`FP16 SDPA` reaches only `~67.1 GB/s` calculated effective bandwidth at `65K`), so the `7.57×–7.80×` speedups and `-80.72%` energy savings combine Split-K kernel parallelism with quantization gains.*

#### Live GPU-Board Energy at `seq = 65536`, `bh = 8` (8-Head MHA), `Split-K = 8` (mJ per Attention-Layer Call, `nvidia-smi power.draw`)

| Kernel (`seq = 65536`, `Hq = Hk = Hv = 8`, 1 Attention Layer) | Iters / Window | Sustained ms/call | Avg Board Power (`samples`) | Avg Temp / SM Clock | Energy (mJ per attention-layer call) | Energy Savings vs. FP16 SDPA |
|---|---:|---:|---:|---:|---:|---:|
| **FP16 PyTorch SDPA** | `841` / `3.0243 s` | `3.5961 ms` | `59.99 W` (`17`) | `52.9°C` / `1,575.9 MHz` | **`215.7115 mJ`** | `1.00×` (baseline) |
| **Triton Split-K=8 INT8** | `3,416` / `2.1193 s` | **`0.6204 ms`** | `67.04 W` (`12`) | `55.1°C` / `1,128.8 MHz` | **`41.5937 mJ`** | **`5.186×` (`5.19×`) lower (`-80.72%`)** |
| **Triton Split-K=8 INT4** | `2,843` / `2.1965 s` | `0.7726 ms` | `66.43 W` (`13`) | `56.2°C` / `1,360.4 MHz` | **`51.3234 mJ`** | **`4.203×` (`4.20×`) lower (`-76.21%`)** |

*Sustained energy-loop note: The higher per-call latency for `Split-K = 8` INT8 during sustained polling (`0.6204 ms` vs `0.5129 ms` isolated CUDA-event timing) is attributable primarily to the recorded TDP-bound **`1,128.8 MHz`** average SM clock at `67.04 W` (the loop elapsed `2.1193 s` against its `1.8 s` target launch window, confirming GPU execution rather than host dispatch was the bottleneck; wall-clock `elapsed_s / iters` also includes the Python loop wrapper). `avg_board_power_w` reflects GPU board telemetry (`nvidia-smi power.draw` polled every `~0.15 s`), not external AC wall power, and without an FP16 Split-K Triton control arm the `-80.72%` energy reduction combines Split-K kernel parallelism with INT8 quantization.*

---

## 4. Offline Verification Command

Run from inside `06_colab_t4_triton_int4_splitk_energy/`:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib

m = json.loads(pathlib.Path("BUNDLE_MANIFEST.json").read_text())
for entry in m["raw_receipts"] + m["companion_benchmarks"]:
    p = pathlib.Path(entry["bundled_path"])
    raw = p.read_bytes()
    assert len(raw) == entry["bytes"], f"size mismatch: {p}"
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"], f"sha256 mismatch: {p}"

for rec in m["raw_receipts"]:
    data = json.loads(pathlib.Path(rec["bundled_path"]).read_text())
    claimed = data.pop("receipt_sha256")
    if rec["embedded_digest_mode"] == "canonical_compact_json":
        canon = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    else:
        canon = json.dumps(data, sort_keys=True).encode()
    actual = hashlib.sha256(canon).hexdigest()
    assert claimed == actual == rec["embedded_receipt_sha256"], f"self-digest mismatch: {rec['filename']}"
print("OK: Bundle 06 (3/3 receipts + 3/3 self-digests + 3/3 benchmark harnesses) verified.")
EOF
```
