# Bundle 11 — SILICON E39 SignFWHT128-Rotated `K8V4` Hybrid & `K4V4` INT4 KV-Cache + 32K / 64K / 128K Decode on Cloud Tesla T4 (`sm_75`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](../LICENSE)

**Verdict:** `E39_K4V4_FULL_WIN` — `e39_k4v4_int4` achieves **`30/30` full-layer latency `WIN`** and **`28/30` attention latency `WIN`** with **`0` losses** vs incumbent E38 INT8-KV (`e39_k8v4_hybrid`: **`24/30` attention** & **`17/30` full-layer `WIN`**, `0` losses), and **both** `K4V4` and `K8V4` achieve **`90/90` `WIN`** vs PyTorch `fp16_gqa_shared` (`simulation_only: false`, `fleet_watt_credit_w: 0.0`, **`46/46` PTXAS + `30/30` runtime kernels verified zero register spills**). At **`L = 131,072` (`128K` context)**, `e39_k4v4_int4` runs full Llama-3-8B pre-norm decode layers in **`1.3562–2.4990 ms`/layer** (**`23.1–200.5 tok/s`** projected 32L; **`6.7938×`** raw / **`13.077×`** clock-adjusted over FP16-GQA and **`1.2129×`** raw over E38 at `M = 1`; **`431.6 / 300.3 / 200.5 tok/s`** at `M = 16` across `32K / 64K / 128K`) inside **`7.602 GiB`** total projected 32-layer footprint (`4.250 GiB` KV + `3.352 GiB` W4 = **`50.68%` of reported `15,360 MiB` (`15.0 GiB`) T4 VRAM**, vs `29.000 GiB` FP16 OOM).

- **Full Reproducibility Guide & Scientific Disclosures:** [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md)
- **Cryptographic Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)
- **Verbatim Live T4 Receipt:** [`receipts/e39_fwht_int4_kv_and_128k_t4_receipt.json`](./receipts/e39_fwht_int4_kv_and_128k_t4_receipt.json) (`1,585,400 B`, file SHA-256 `fcc8df6e...`, canonical self-seal `7de4ddff...`)
- **Verbatim Benchmark Script:** [`scripts/e39_fwht_int4_kv_and_128k_t4.py`](./scripts/e39_fwht_int4_kv_and_128k_t4.py) (`210,135 B`, SHA-256 `f6f73b1a...`, `CUDA_SRC` `7401224c...`, offline `--self-test`)
- **Pure-Stdlib Offline Validator:** [`../src/silicon_research/e39_fwht_int4_kv_128k_validator.py`](../src/silicon_research/e39_fwht_int4_kv_128k_validator.py) ([tests](../tests/test_bundle11_e39_validator.py))

---

## Three-Point Speed / Memory / Fidelity Pareto Frontier (`L = 131,072` `128K` Context)

| Operating Point | Core Min Cos (`>=0.995`) | Hard 30× Cos (`>=0.990`) | Hard 30× Max Logit Err | Hard 30× Softmax L1 | Strict `>=0.998`? | 128K KV (32L) | 128K 32L Total (% of `15,360 MiB`) | 128K `M=1` / `M=16` Layer | Role |
|---|---:|---:|---:|---:|:---:|---:|---:|---|---|
| **`e38_int8_kv`** | **`0.999976`** | **`0.999945`** | `0.044493` | `0.006303` | **Yes** | `8.125 GiB` | `11.477 GiB` (`76.51%`) | `1.6453 ms` / `179.3 tok/s` | Near-lossless default when `11.48 GiB` fits |
| **`e39_k8v4_hybrid`** | **`0.995073`** | **`0.995342`** | **`0.038853`** (**`16.84×`** vs K4V4) | **`0.006184`** (**`7.24×`** vs K4V4) | No (4-bit V) | `6.188 GiB` | `9.540 GiB` (`63.60%`) | `1.5362 ms` / `187.4 tok/s` | Logit-critical retrieval (`24/30` attn, `17/30` layer `WIN` vs E38) |
| **`e39_k4v4_int4`** | **`0.995024`** | **`0.993967`** | `0.654398` | `0.044761` | No (4-bit V) | **`4.250 GiB`** | **`7.602 GiB`** (**`50.68%`**) | **`1.3562 ms` / `200.5 tok/s`** | Max speed & compact 128K VRAM (`28/30` attn, `30/30` layer `WIN` vs E38) |

---

## 128K Full Decode Layer Headline Results (`layer_128k`, `3` Seeds × `720` Blocks, `255,784` Timed Iterations)

Every value below is re-derived directly from the `720` raw timed blocks by `e39_fwht_int4_kv_128k_validator.py`. Clock-adjusted latency (`wall_ms × SM MHz / 1335`) is strictly a **secondary estimate** and never enters the verdict.

| `M` | `k4v4` Wall (ms) | `k4v4` Event (ms) | `k4v4` 32L tok/s | `k4v4` 32L mJ/tok | `k4v4` SM Clk (MHz) | `k8v4` Wall (ms) | `e38` Wall (ms) | `fp16` Wall (ms) | `k4v4` vs `e38` (Call / LCB) | `k8v4` vs `e38` (Call) | `k4v4` vs `fp16` (LCB / ClkAdj) | `k4v4` mJ vs `e38` (Call) | Worst `k4v4` Cos |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `1` | **`1.3562`** | `1.3554` | `23.1` | `2934.16` | `796.7` | `1.5362` | `1.6453` | `9.1998` | **`1.2129×`** (`WIN` / `1.2078×`) | **`1.0717×`** (`WIN`) | **`6.7938×`** (`6.6113×` / `13.077×`) | **`1.2283×`** (`WIN`) | `0.996477` |
| `2` | `1.5037` | `1.5031` | `41.7` | `1630.08` | `769.9` | `1.6826` | `1.7851` | `9.2913` | **`1.1868×`** (`WIN` / `1.1818×`) | **`1.0603×`** (`WIN`) | **`6.1896×`** (`5.9939×` / `12.449×`) | **`1.2041×`** (`WIN`) | `0.996324` |
| `4` | `1.5385` | `1.5378` | `81.6` | `839.97` | `745.5` | `1.7335` | `1.8303` | `9.3666` | **`1.1896×`** (`WIN` / `1.1856×`) | **`1.0557×`** (`WIN`) | **`6.1013×`** (`5.8941×` / `12.634×`) | **`1.1895×`** (`WIN`) | `0.996394` |
| `8` | `1.8803` | `1.8754` | `133.5` | `487.88` | `768.0` | `2.0821` | `2.2160` | `9.6339` | **`1.1791×`** (`WIN` / `1.1667×`) | `1.0644×` (`TIE`) | **`5.1328×`** (`4.9796×` / `10.175×`) | **`1.1797×`** (`WIN`) | `0.996381` |
| `16` | `2.4990` | `2.4914` | **`200.5`** | `326.74` | `928.7` | `2.6742` | `2.7980` | `9.9690` | **`1.1189×`** (`WIN` / `1.1077×`) | `1.0459×` (`TIE`) | **`3.9921×`** (`3.9215×` / `6.100×`) | **`1.1899×`** (`WIN`) | `0.996429` |

---

## Key Scientific Qualifications (Full Details in [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md))

1. **Empirically Observed `~0.995` 4-Bit V Fidelity Ceiling & Kernel-vs-Dequant Equivalence:** Neither `e39_k8v4_hybrid` nor `e39_k4v4_int4` reaches the strict `>= 0.998` isolated-attention cosine tier (`passes_strict_near_lossless_0998: false` for both) due to the **empirically observed `~0.995` fidelity ceiling for per-token-head `g = 128` uniform 4-bit `V`** (`cos 0.995024–0.995609` across core distributions). All `8/8` head-0 `kernel_vs_dequant_fp32_h0` checks pass (`cos = 1.000000`, `max_abs_err <= 0.001013`, **`rel_l2 <= 0.000327`**, exact max `0.00032623`), showing close agreement with dequantized FP32 on the tested 4-distribution suite and attributing the `~0.995` ceiling primarily to per-token-head `g = 128` uniform 4-bit `V` quantization.
2. **Exact 128K Footprint & Pre-Timing Top-8 Attention Mass:** Projected 32-layer 128K footprint for `e39_k4v4_int4` is **`7.602 GiB`** (`4.250 GiB` KV + `3.352 GiB` W4), which is **`50.68%` of reported `15,360 MiB` (`15.0 GiB`) T4 VRAM** (fitting with `~7.4 GiB` headroom vs `29.000 GiB` FP16 OOM). Observed pre-timing `top8_softmax_mass` spans `90.6–94.2%` at 32K, **`83.7–88.7%` at 64K**, and **`73.2–80.7%` at 128K**.
3. **Honest `attn_128k M = 8` `TIE` & Statistical Sensitivity:** `e39_k4v4_int4` vs E38 at `attn_128k M = 8` is `1.2032×` faster (`1.1341×` LCB95, `3/3` seeds `> 1.0×`), yet classifies as **`TIE`** because one intra-seed block clock drift inflated `noise_margin` to `24.27%`. Across all `360` primary cells, max 6-block vs 3-seed geomean gap is `1.1314%`; strictly conservative floor-rounded lower bounds survive across all headline wins (`K4V4` vs FP16 `90/90`: `>= 3.38142×` 6-block LCB95, `>= 3.39934×` 27-resample 3-seed bootstrap, `>= 2.80831×` Student-`t`, `30/30` raw NVML counter wins; `K4V4` vs E38 `30/30` full-layer: `>= 1.06895×` / `>= 1.06936×` / `>= 1.05236×`; `28/30` winning attn: `>= 1.11505×` / `>= 1.11408×` / `>= 1.04784×`).
4. **Thermal/Power Regime, Single-Block Sync Jitter, Zero-Default-0 Spill Gate & Single-Layer Scope:** Burn-in warmed `45°C → 57°C` (`reached_steady_temperature: false`), timed measurement spanned `57°C → 85°C` (`707/720` `70.0 W` `sw_power_cap` blocks, `0/720` thermal throttles, `fleet_watt_credit_w: 0.0`). All `360/360` trials pass `wall_vs_event_gap_pct <= 2.0%` (max `1.839928%`; max E39 `0.981034%`), while `6/720` single blocks (`5` FP16, `1` E38, `0` E39) saw `2.22%–3.64%` transient host sync jitter. The standalone validator enforces strict zero-default-0 spill verification across all `46/46` PTXAS symbols and `30/30` runtime kernels. `32L` figures extrapolate one synthetic layer `× 32` and omit RoPE and KV-cache append.

## Quick Offline Verification

```bash
python3 -B -O ../src/silicon_research/e39_fwht_int4_kv_128k_validator.py --archived --format summary
python3 -B scripts/e39_fwht_int4_kv_and_128k_t4.py --self-test
```
