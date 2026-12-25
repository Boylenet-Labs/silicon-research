# Bundle 02 — Reproducibility Guide: Arrow Lake-S Concurrent Triad & OpenVINO `2026.4.1` Silent Numerical Bugs

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Companion Upstream Bug Report:** [`DRAFT_UPSTREAM_ISSUE_OPENVINO_MATMUL_F16_NAN.md`](./DRAFT_UPSTREAM_ISSUE_OPENVINO_MATMUL_F16_NAN.md)  
> **Mandatory Cross-Reference — Bundle 04 (`QUALIFIED_OR_NOT_SUPPORTED`):** Short-window `3 × 32.0 s` 3-node scaling (`2.960×` embeddings / `3.003×` LLM) in this bundle **MUST** be interpreted alongside **[`../04_disconfirmed_triad_soak30/`](../04_disconfirmed_triad_soak30/REPRODUCIBILITY.md)** (`EXP_D5A_TRIAD_SOAK30_ERRATUM_R1`), which finds hypothesis `H_D5_1` (`>= 2.70×` sustained scaling over a 30-minute `PL1 = 45 W` soak) **`QUALIFIED_OR_NOT_SUPPORTED`** (`2.6642×` unpaused-12 / `2.5692×` steady-state `45 W` / `1.7849×` whole-window).

---

## 1. Bundled Raw Receipts & Reproducer (Verbatim & Offline-Verifiable)

All four JSON receipts and the compact zero-download ONNX reproducer are bundled under [`receipts/`](./receipts/) and [`repro/`](./repro/) with zero redactions required:

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/arrow_lake_triad_benchmark.json` | `11,189` | `6de66529bcc743cc1335aeeccaf3082965cbbfc059257a3a1011a985c1aded05` | Single-node 6-phase Triad sweep (`v1.0`, 12 s aligned RAPL `pkg`/`psys`) |
| `receipts/triad_3node_scaling.json` | `26,208` | `73b44661d57f57847c26b14b1807a08e702ace01182986b6f0eb49e38e16c914` | 3-node counterbalanced short-window scaling (`v1.1`, `3 × 32.0 s`, NTP-aligned) |
| `receipts/arrow_lake_npu_40411.json` | `23,804` | `f8f97f1e113e6dd0ec67d77d589026b8df7d4c60fa477db06a172aa579b43977` | Independent Linux reproduction of `openvino#40411` (`odd(b)` row clusters on NPU 3720 compiler `524293`) |
| `receipts/arc_f16_nan_triage.json` | `14,287` | `dc5a6fcc0093f6a1a1b4bb15a3167b57e1a93e352081a200f1d4dfe5bbdcabdd` | Controlled root-cause attribution of `MatMulInteger int32->f16` `98,304/98,304` & `589,824/589,824` `NaN` |
| `repro/repro_openvino_matmul_int32_f16_nan.py` | `2,470` | `481a1d0e39dc3d9393737db1eb81ca989f25e137861a8fd581d2dab1764d3ef7` | Minimal 67-line zero-download ONNX reproducer (`int32` accum `±122,880 > 65,504`) |

---

## 2. Platform, Software Stack & Pinned Model Checkpoints

- **Hardware:** `3×` Intel Core Ultra 5 235T (`6P+8E`, 14 cores, Arrow Lake-S, `35 W` base TDP class), Arc Xe-LPG iGPU (`8086:7d67`, `arch=v12.70.4`, `48` EUs, `3,072` FP16 GOPS), Intel AI Boost NPU `3720` (`8086:ad1d`, `6,690.13` FP16 / `13,380.27` INT8 GOPS).
- **OS & Kernel:** Ubuntu `26.04.1 LTS`, Linux `7.0.0`.
- **OpenVINO & Python:** `openvino 2026.4.1-22982-e213a147257-releases/2026/4`, `tokenizers 0.23.3`, `numpy 2.5.5`.
- **Accelerator Userspace:** `intel-level-zero-npu` / `intel-driver-compiler-npu` / `intel-fw-npu` `1.39.1.20261119-44517102376~ubuntu26.04` (`NPU_COMPILER_VERSION=524293`, `CompilerType.DRIVER`), `libze1 1.28.2-2`, `libze-intel-gpu1 26.05.37020.3-1`, `mesa-vulkan-drivers 26.2.4-1ubuntu1~26.04.1`, `Vulkan API 1.4.354`.
- **Embedding Fixture (`Xenova/all-MiniLM-L6-v2`, `seq=256`) SHA-256:**
  - `model.onnx`: `759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e` *(Note: Bundle 04 used a distinct `all-MiniLM-L6-v2` ONNX export, SHA-256 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`, with identical `seq=256` FP32 topology and `cos_min = 0.999997` parity.)*
  - `model_quantized.onnx`: `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1`
  - `tokenizer.json`: `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`
- **LLM Workload:** `qwen2.5-coder:0.5b` via Ollama Vulkan backend (`OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `num_predict=256`, `temperature=0`; `v1.1` added `OLLAMA_NUM_PARALLEL=1`, `q8_0` KV cache, `seed=42`, `stream=true`; `25/25` layers offloaded to `Vulkan0`, `size_vram == size`).

---

## 3. Mandatory Telemetry & Methodology Boundaries (Read Before Citing)

1. **RAPL-Only vs. External AC Wall-Meter Limitation:** Every watt value in `receipts/arrow_lake_triad_benchmark.json` and `receipts/triad_3node_scaling.json` comes strictly from on-package Intel RAPL MSR `powercap` counters (`pkg`, `psys`, `core`, `uncore`). Receipts explicitly state: *"These are NOT external wall-meter measurements."* Firmware-defined `psys` rails are **uncalibrated against AC wall draw** and omit PSU conversion loss and unmonitored board/chassis loads. Do **not** cite `psys` as AC wall watts. Both total (`throughput / W`) and incremental (`throughput / (W - idle_W)`) efficiency are reported side-by-side.
2. **Active `PL1`/`PL2` Capping & Consecutive-Phase Soak:**
   - Single-node (`v1.0`): `solo_cpu` (`74.75 W pkg / 127.89 W psys`) and `triad` (`66.63 W pkg / 118.21 W psys`) both tripped **`throttle_pl1_any=True` and `throttle_pl2_any=True`** (`PROCHOT=False`, max `66.0°C` / `64.0°C`). Lower Triad power than `solo_cpu` reflects PL budget placement inside the 12 s window, not unconstrained energy reduction. Triad slowdown (`82.03%` CPU, `74.40%` NPU, `55.74%` Arc retention) is caused by `PL1/PL2` power capping (`NPU 1595.5 -> 1233.1 MHz`, `Arc 489.6 -> 353.7 MHz`) plus shared DDR5 bandwidth contention.
   - 3-node (`v1.1`): **`12/12` per-node active windows** tripped `throttle_pl1_any=True` (`throttle_pl2_any=False`, `PROCHOT=False`, max `63–65°C`). Nodes running consecutive active phases without extended cooldown soaked from **`61.954–62.973 W` (`242.25–250.00 sent/s`)** down to **`54.324–55.634 W` (`222.22–231.35 sent/s`)**, driving Trial 2 down to `685.79 sent/s` (`166.46 W pkg`) vs Trial 1/3 `722.65 / 720.10 sent/s`.
3. **Ollama Version Drift Across Nodes (`v1.1` Disclosure):** Nodes A and B ran **Ollama `0.40.18`** (`vulkan_size_vram_bytes = 460,817,693 B`), whereas Node C ran **Ollama `0.40.12`** (`vulkan_size_vram_bytes = 460,062,719 B`). All three nodes verified `25/25` layers offloaded to `Vulkan0` (`size_vram == size`), and later Bundle 04 (`EXP_D5A_TRIAD_SOAK30_ERRATUM_R1`) closed this drift via isolated version-pinned Ollama `0.40.18` on all 3 nodes.
4. **Short-Window vs. 30-Minute Sustained Scaling (Cross-Reference to Bundle 04):** The `v1.1` receipt measures only **`3 × 32.0 s`** NTP-aligned windows (`max_ntp_abs_offset_ms = 0.0226 ms`), yielding `709.51 sent/s` (`2.960×`, `98.68%` of `3×` vs `239.66 sent/s` 1-node mean) and `23.90` win / `32.62` kernel `tok/s` (`3.003×` / `3.005×`). **DO NOT extrapolate `2.960×` to sustained steady-state operation:** Bundle 04 (`../04_disconfirmed_triad_soak30/`) shows that once packages settle onto the steady-state `45 W` PL1 floor over a 30-minute soak, embedding scaling drops below the `2.70×` target to **`2.6642×`** (unpaused-12), **`2.5692×`** (steady-state `45 W` 8-bucket), and **`1.7849×`** (whole-window 30-bucket under `65.0%` PowerGuard duty cycle), yielding `QUALIFIED_OR_NOT_SUPPORTED`.

---

## 4. Verified Baselines, Parity Gates & Dual Bug Matrix

### 4.1 Single-Node (`v1.0`) & 3-Node (`v1.1`) Headline Numbers
- **Solo NPU 3720 (`b=1`) vs 14-Core CPU (`b=6`) FP32 Embeddings:** `158.38` vs `153.28 sent/s` (`1.033×`) at `17.20 W` vs `74.75 W` total RAPL `pkg` (`+4.99 W` vs `+62.54 W` above `12.21 W` idle) = **`4.49×`** total / **`12.95×`** incremental `pkg` efficiency (`2.99×` total / `9.97×` incremental `psys` efficiency above `34.46 W` idle).
- **Near-Orthogonal `NPU + Arc Vulkan` Pair:** NPU retains **`99.11%`** (`156.97 sent/s`), Arc retains **`96.28%`** (`21.23` vs `22.05 tok/s` kernel), and incremental RAPL `pkg` is linear to `0.04 W` (`+14.51 W` predicted vs `+14.55 W` measured at `26.76 W` total).
- **Full Single-Node Triad:** `243.58 sent/s` (`125.74` CPU + `117.84` NPU) + `12.29 tok/s` kernel (`12.23` wall) at `66.63 W pkg` / `118.21 W psys`.
- **3-Node Parity Gate (`receipts/triad_3node_scaling.json`):** All 3 nodes passed NPU FP32 `batch=1` vs CPU FP32 with **`cos_min = 0.999997`** (`cos_per_row = [0.999997, 0.999998, ..., 0.999998]`, `max_abs_diff = 0.261539`, `0` NaN/Inf, gate `>= 0.99`).

### 4.2 OpenVINO `2026.4.1` Silent Bug #1 — Linux `openvino#40411` (`receipts/arrow_lake_npu_40411.json`)
- Reproduces BOTH Windows failure regimes on Linux NPU `3720` compiler `524293` (newer than Windows `524289`/`524291`):
  - **Regime 1 (FP32 `batch >= 2`):** `b=1` exact (`cos_min = 0.999996`, `max_abs_diff = 0.135443`, PASS both sequential and `AsyncInferQueue(4)`); `b=2..6` corrupt (`cos_min = 0.316282–0.368286`, `max_abs_diff = 5.011–5.180`, FAIL). `odd_b_identical_row_test` reproduces exact `odd(b)` clustering: `b=2 -> [0,0]` (`1` distinct), `b=3 -> [0,1,2]` (`3`), `b=4 -> [0,0,0,0]` (`1`), `b=5 -> [0,1,2,3,4]` (`5`), `b=6 -> [0,1,2,0,1,2]` (`3` periodic mod 3).
  - **Regime 2 (QDQ INT8 `model_quantized.onnx` all batches):** `b=1, 2, 6` all FAIL (`cos_min = 0.238407–0.244643`, `max_abs_diff = 6.198–6.438`).
  - **PyPI Packaging Defect:** All 5 `CompilerType.PLUGIN` cells `ERROR` because PyPI `openvino==2026.4.1` looks for `libopenvino_intel_npu_compiler_loader.so` inside `site-packages/openvino/libs/`, while Ubuntu installs it under `/usr/lib/x86_64-linux-gnu/`.
  - **Empirical Scope Caveat:** Static `[1, 256]` weights-only INT8 (`OpenVINO/bge-m3-int8-ov`, `0 FakeQuantize`) avoided both regimes on tested inputs — an empirical observation, not a universal guarantee.

### 4.3 OpenVINO `2026.4.1` Silent Bug #2 — `MatMulInteger int32 -> f16` Overflow (`receipts/arc_f16_nan_triage.json`)
- **Failure:** Default GPU (`f16`) AND CPU `INFERENCE_PRECISION_HINT=f16` on `model_quantized.onnx` emit **`98,304 / 98,304` `NaN`** (`batch=1`) and **`589,824 / 589,824` `NaN`** (`batch=6`) — ruling out `intel/compute-runtime` (`neo 26.05`).
- **Distinct from `#40715`:** Synthetic `#40715` reproduces (`16/16 NaN`), but `model_quantized.onnx` has only one constant `> 65,504` (`/Constant_1 = -3.4028235e+38`, single consumer `/Mul`), `model.onnx` (FP32) has the identical constant and passes, and clamping `/Constant_1` to `-65,504.0` **still produces `98,304/98,304 NaN`** on both GPU and CPU `f16`.
- **Exact Mechanism:** OpenVINO `f16` compression narrows `Convert(int32 -> f32)` `MatMulInteger` accumulators to `f16` *before* `output_scale` multiplication. Valid `CPU f32` accumulators reach **`[-107,629, +120,880]`** in `layer.4/output/dense/MatMul_quant` (`inf=22` CPU `f16` / `inf=21` GPU `f16` post-cast) and **`[-156,570, +228,606]`** in `layer.5/output/dense/MatMul_quant` (`inf=2,048` CPU `f16` / `inf=12,288` GPU `f16`), propagating via `LayerNorm`/`DynamicQuantizeLinear` to 100% `NaN`.
- **Causal Proof & Workarounds:** Clamping the `36` `Convert(int32->f32)` cast inputs to `[-65504, 65504]` reduces `NaN`s from `100%` to **`0`** (`cos = 0.9852–0.9901` vs CPU quant `f32`). Full-accuracy workarounds: `INFERENCE_PRECISION_HINT=f32` (GPU/CPU) or `EXECUTION_MODE_HINT=ACCURACY` (GPU alone) -> `0` NaNs and `cos_vs_cpu_quant_f32_pooled = 1.0` (`cos_vs_cpu_fp32_pooled = 0.987687` due to INT8 quantization, not the `f16` bug). **Trap:** combining `INFERENCE_PRECISION_HINT=f16` + `EXECUTION_MODE_HINT=ACCURACY` on GPU still yields `98,304/98,304 NaN`.

---

## 5. Offline Verification & Standalone Reproducer Commands

Run from inside `02_arrow_lake_triad_openvino_bugs/`:

```bash
# 1. Verify all 4 receipts + reproducer against BUNDLE_MANIFEST.json
python3 - <<'EOF'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("BUNDLE_MANIFEST.json").read_text())
for r in m["raw_receipts"] + [m["companion_reproducer"]]:
    p = pathlib.Path(r["bundled_path"])
    assert p.stat().st_size == r["bytes"], f"size mismatch: {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], f"sha256 mismatch: {p}"
print("OK: 4/4 receipts + reproducer verified byte-for-byte.")
EOF

# 2. Optional local CPU/GPU reproducer execution (requires openvino, onnx, numpy; zero downloads)
python3 repro/repro_openvino_matmul_int32_f16_nan.py
```
