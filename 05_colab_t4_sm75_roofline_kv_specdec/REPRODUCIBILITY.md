# Bundle 05 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) Roofline, Unfused Single-K Dequantization Tax & Speculative Decoding Observed `gamma = 5` Optimum

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Companion Paper Section:** [`DRAFT_PAPER_SECTION.md`](./DRAFT_PAPER_SECTION.md)  
> **Follow-Up Fused Triton & Energy Bundle:** [`../06_colab_t4_triton_int4_splitk_energy/`](../06_colab_t4_triton_int4_splitk_energy/REPRODUCIBILITY.md)  
> **Provenance:** `MEASURED_CLOUD_COLAB_HARDWARE` (verbatim untouched JSON receipt with self-verifying embedded SHA-256 digest + bundled benchmark script).

---

## 1. Bundled Hardware Receipt & Benchmark Script

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/receipt_colab_t4_sm75.json` | `6,528` | `60ea386ebbdc32c748871a9909f711bbd9813f9f763a90dec3f45cf45dbc0977` | Verbatim cloud Tesla T4 (`sm_75`) measured hardware receipt (`embedded receipt_sha256`: `72538839669b30152882b1a244fc0a59741c3b1d9ed7d46497638ce193fb946d`) |
| `bench/silicon_colab_gpu_bench.py` | `12,691` | `881f7f4be070184418f8bae66ac00c40ac610074bf0f098eba4a4386bdd15309` | Self-contained PyTorch CUDA benchmark harness (comments clarified & ruff-formatted post-capture; zero algorithmic changes) |

---

## 2. Measured Hardware & Software Environment

Captured directly via `torch.cuda.get_device_properties(0)` and `nvidia-smi` at `2026-12-25T06:42:23Z`:

- **GPU:** NVIDIA Tesla T4 (`compute_capability = 7.5`, `sm_count = 40`, `vram_mib = 14,912.7`)
- **Clock & Power Envelope (`nvidia-smi` static query):** Driver `580.82.07`, static board TDP `power.limit = 70.00 W` *(note: Bundle 05 did not sample live `power.draw` or `SwPowerCap` throttle flags during GEMM execution; live board power polling during `4096³` GEMM and Split-K attention is added in Bundle 06)*, Max Graphics Clock `1,590 MHz`, Max Memory Clock `5,001 MHz`
- **Runtime Stack:** Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`

---

## 3. Complete Measured Results

### 3.1 Effective GDDR6 Memory Bandwidth Ceiling (`dst.copy_(src)`, FP16, 40 iters)

| Buffer Size | Mean Latency (ms) | Effective Bandwidth (GB/s) | % of 320 GB/s Spec |
|---:|---:|---:|---:|
| `64 MB` | `0.5557` | **`241.54`** | `75.48%` |
| `256 MB` | `2.2264` | `241.13` | `75.35%` |
| `512 MB` | `4.5600` | `235.47` | `73.58%` |

### 3.2 FP32 & FP16 GEMM Roofline (`torch.matmul`)

| Shape `[M, N, K]` | Dtype | Arithmetic Intensity (FLOPs/B) | Mean Latency (ms) | Achieved TFLOPS | Regime |
|---|---|---:|---:|---:|---|
| `[1024, 1024, 1024]` | `float32` | `170.67` | `0.3422` | `6.275` | FP32 compute-bound |
| `[4096, 4096, 4096]` | `float32` | `682.67` | `32.4357` | `4.237` | Sustained large FP32 (`70 W` static TDP envelope) |
| `[1024, 1024, 1024]` | `float16` | `341.33` | `0.0583` | **`36.839`** | FP16 Tensor Core peak (ridge `152.5 FLOPs/B`) |
| `[4096, 4096, 4096]` | `float16` | `1,365.33` | `5.7510` | `23.898` | Sustained large FP16 (`70 W` static TDP envelope; live power not polled here) |
| `[8192, 8192, 8192]` | `float16` | `2,730.67` | `44.9864` | `24.441` | Sustained large FP16 (`70 W` static TDP envelope; ridge `101.2 FLOPs/B`) |
| `[1, 4096, 4096]` | `float16` | `1.00` | **`0.1497`** | `0.224` | Decode skinny GEMV (memory-bound) |
| `[8, 4096, 4096]` | `float16` | `7.97` | **`0.1484`** | `1.808` | Memory-bound plateau (`8×` FLOPs, flat latency) |
| `[32, 4096, 4096]` | `float16` | `31.51` | **`0.1339`** | `8.018` | Memory-bound plateau (`32×` FLOPs, flat latency) |

### 3.3 Causal PyTorch SDPA Scaling (`B=4, H=16, D=64`, FP16)

| `seq_len` | Mean Latency (ms) | Effective TFLOPS | Checksum Sample |
|---:|---:|---:|---:|
| `512` | `0.1759` | `12.208` | `-0.26318` |
| `1024` | `0.5404` | **`15.895`** | `0.63721` |
| `2048` | `2.7258` | `12.605` | `0.35864` |
| `4096` | `10.3395` | `13.293` | `-0.12720` |

### 3.4 KV-Cache Quantization: Unfused Dequantization Latency Tax (`sub_layers = 8` Timed, Single K-Tensor `Q @ K^T`, `8` KV Heads, `D = 128`, `T_q = 1`)

> **Important Accounting Disclosure:** `bench_kv_cache_quant()` allocates a **single cache tensor (`K` only)** of shape `(sub_layers=8, kv_heads=8, seq_len, head_dim=128)` and times `Q @ K^T` across **`sub_layers = 8` layers**. The receipt JSON fields (`fp16_mb`, `int8_mb`, `int4_mb`) scale that **single K-tensor** by `32 / 8 = 4×` to `32` layers (`268.44 MB` at `S=4096`, `536.87 MB` at `S=8192`). **Combined 32-layer `K+V` cache sizes are exactly `2×` those values** (`536.87 MB` at `S=4096`, `1,073.74 MB` at `S=8192`) and are shown side-by-side below. Relative VRAM savings (`-49.22%`, `-71.88%`) and slowdown ratios (`2.80×–6.58×`) are identical for K-only and K+V.

| `seq_len` | Metric | FP16 Reference | INT8 Per-Token (Unfused) | INT4 Packed Group-32 (Unfused) |
|---:|---|---:|---:|---:|
| **`4096`** | 32-Layer Single K-Tensor Size *(JSON `*_mb`)* | `268.44 MB` | `136.31 MB` (**`-49.22%`**) | `75.50 MB` (**`-71.88%`**) |
| **`4096`** | 32-Layer Full `K+V` Cache Size *(`2×` K-only)* | **`536.87 MB`** | **`272.63 MB`** (**`-49.22%`**) | **`150.99 MB`** (**`-71.88%`**) |
| **`4096`** | Timed Decode `Q @ K^T` Latency *(`sub_layers = 8`)* | **`0.6700 ms`** | `1.8733 ms` (**`2.80×` slower**) | `4.2079 ms` (**`6.28×` slower**) |
| **`4096`** | Attention Logit RMSE | `0.00000` | `0.07379` | `1.10553` |
| **`8192`** | 32-Layer Single K-Tensor Size *(JSON `*_mb`)* | `536.87 MB` | `272.63 MB` (**`-49.22%`**) | `150.99 MB` (**`-71.88%`**) |
| **`8192`** | 32-Layer Full `K+V` Cache Size *(`2×` K-only)* | **`1,073.74 MB`** | **`545.26 MB`** (**`-49.22%`**) | **`301.99 MB`** (**`-71.88%`**) |
| **`8192`** | Timed Decode `Q @ K^T` Latency *(`sub_layers = 8`)* | **`1.2859 ms`** | `3.9717 ms` (**`3.09×` slower**) | `8.4574 ms` (**`6.58×` slower**) |
| **`8192`** | Attention Logit RMSE | `0.00000` | `0.07201` | `1.08034` |

### 3.5 Speculative Decoding Draft-Length Sweep (Observed Optima; `t_target_1 = 0.1484 ms`, `t_draft_1 = 0.0166 ms`, `8.94×` Draft/Target Ratio)

| `gamma` | `t_verify(gamma+1)` (ms) | Verify Overhead Ratio | Speedup (`alpha=0.70`) | Speedup (`alpha=0.80`) | Speedup (`alpha=0.88`) |
|---:|---:|---:|---:|---:|---:|
| `1` | `0.1468` | `0.989×` | `1.544×` | `1.635×` | `1.708×` |
| `2` | `0.1476` | `0.995×` | `1.798×` | `2.003×` | `2.179×` |
| `3` | `0.1485` | `1.001×` | `1.896×` | `2.209×` | `2.496×` |
| `4` | `0.1495` | `1.008×` | **`1.906×` (obs. max)** | `2.311×` | `2.705×` |
| **`5`** | **`0.1497`** | **`1.009×`** | `1.876×` | **`2.353×` (obs. max†)** | `2.847×` |
| `6` | `0.1508` | `1.016×` | `1.813×` | `2.342×` | `2.921×` |
| `8` | `0.1515` | `1.021×` | `1.670×` | `2.260×` | **`2.974×` (obs. max)** |
| `12` | `0.1545` | `1.041×` | `1.385×` | `1.983×` | `2.833×` |

*† Single-run sensitivity note: at `alpha = 0.80`, observed `gamma = 5` (`2.353×`) leads `gamma = 6` (`2.342×`) by `+0.47%` (`0.011×`) in a single microbenchmark run where `verify_overhead_ratio` exhibits `~1.1%` timing noise (`0.989×` at `gamma = 1` vs `1.000×` baseline); a `0.73%` timing shift flips `gamma = 5` vs `6`. Report `gamma = 5` as an observed empirical optimum rather than a noise-free proof.*

---

## 4. Scope Boundaries & Honest Disclosures

1. **Single-K Tensor & `sub_layers = 8` Timing (`bench_kv_cache_quant`):** As disclosed in §3.4, the receipt allocates one tensor (`K` only, not `K+V`), times `sub_layers = 8` layers (`64` KV heads), and scales K-only bytes to `32` layers (`536.87 MB` K-only = `1,073.74 MB` combined `K+V` at `S=8192`).
2. **Static `70.00 W` TDP Limit Without Live Power-Cap Saturation Telemetry:** `receipt_colab_t4_sm75.json` records `nvidia-smi` static `power.limit = 70.00 W` only; it does not sample live `power.draw` or `SwPowerCap` flags during the `4096³`/`8192³` GEMMs. Direct live `nvidia-smi` board power sampling during sustained `4096³` FP16 GEMM (`63.74 W` mean, up to `70.49 W` peak) and 65K Split-K attention is provided in **Bundle 06** (`../06_colab_t4_triton_int4_splitk_energy/`).
3. **Microbenchmark Scope & Single-Run Margin (Speculative Sweep):** `bench_speculative_gamma_sweep` measures FP16 `[gamma+1, 4096] × [4096, 4096]` target verification and `[1, 1024] × [1024, 1024]` draft linear projections paired with the analytical Leviathan et al. expected-acceptance formula `E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha)`. End-to-end LLM speculative decoding additionally incurs attention/KV-cache read latency, draft-model multi-layer launch overhead, and sampling/rollback logic, and the `+0.47%` `gamma = 5` vs `6` margin at `alpha = 0.80` lies within single-run timing noise.
4. **Unfused Eager PyTorch Scope (KV-Cache Quantization):** The `2.80×–6.58×` slowdown proves the cost of *unfused* eager PyTorch dequantization (writing materialized FP16 tensors back to GDDR6 before `matmul`); **Bundle 06** directly validates fused in-register Triton INT8/INT4 kernels on the same cloud Tesla T4 hardware: Experiment 6A achieves **`3.62×–11.46×`** over FP16 (`14.68×–21.50×` over unfused INT8) on single-K `Q @ K^T`, while Experiment 6C achieves steady **`7.57×–7.80×`** speedups (`32K`/`65K`) and **`-80.72%` GPU board energy per attention-layer call** on full `K+V` **8-head MHA (`Hq = Hk = Hv = 8`, 1:1 KV ratio — distinct from Bundle 01's 16:8 GQA)** Split-K FlashDecoding (combining Split-K parallelism with quantization; raw `15.467×` at `16K` flagged anomalous).

---

## 5. Offline Receipt & Self-Digest Verification Command

Run from inside `05_colab_t4_sm75_roofline_kv_specdec/`:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("BUNDLE_MANIFEST.json").read_text())
for r in m["raw_receipts"] + [m["companion_benchmark"]]:
    p = pathlib.Path(r["bundled_path"])
    assert p.stat().st_size == r["bytes"], f"size mismatch: {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], f"sha256 mismatch: {p}"
data = json.loads(pathlib.Path("receipts/receipt_colab_t4_sm75.json").read_text())
claimed = data.pop("receipt_sha256")
actual = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
assert claimed == actual, f"self-digest mismatch: {claimed} != {actual}"
print(f"OK: Bundle 05 receipt + benchmark script verified (self-digest {claimed[:16]}...).")
EOF
```

To re-run live on any CUDA GPU:

```bash
python3 bench/silicon_colab_gpu_bench.py > my_t4_receipt.json
```
