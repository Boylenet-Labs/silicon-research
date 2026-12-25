# Bundle 10 — SILICON E38 Zero-Spill Fused RMSNorm + W4A16 QKV/SwiGLU & 64K Context Scaling on Cloud Tesla T4 (`sm_75`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](../LICENSE)

**Verdict:** `E38_PARTIAL_OR_PARITY` — **`75/75` `E38_WIN`** vs E36 & FP16 rivals (`45/45` in `layer_32k`, `30/30` in `layer_64k`; `0` ties, `0` losses) and **`0` losses** (`30/30` `TIE`) vs `e37_fused` armed with an optimal single-launch `float4` L2-resident CUDA RMSNorm kernel (`simulation_only: false`, `fleet_watt_credit_w: 0.0`, **`39/39` PTXAS + `31/31` runtime kernels verified zero register spills**). At **`L = 65,536` (`64K` context)**, E38 sustains **`23.5–231.6 tok/s`** (`1.3306–2.1591 ms`/layer, **`15.6849×`** raw / **`30.769×`** clock-adjusted over `fp16_baseline` at `M = 1`, **`70.1%–75.7%`** `32K→64K` throughput retention) in a **`7.41 GiB`** projected 32-layer footprint vs **`21.00 GiB` / `45.00 GiB`** FP16 OOM on a single 16 GB `70.0 W` Tesla T4.

- **Full Reproducibility Guide & Scientific Disclosures:** [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md)
- **Cryptographic Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)
- **Verbatim Live T4 Receipt:** [`receipts/e38_fused_rmsnorm_e37_and_64k_receipt.json`](./receipts/e38_fused_rmsnorm_e37_and_64k_receipt.json) (`591,292 B`, file SHA-256 `17005f5a...`, canonical self-seal `af9b8ab0...`)
- **Verbatim Benchmark Script:** [`scripts/e38_fused_rmsnorm_e37_and_64k.py`](./scripts/e38_fused_rmsnorm_e37_and_64k.py) (`196,725 B`, SHA-256 `cde3a09b...`, `CUDA_SRC` `069948c2...`, offline `--self-test`)
- **Pure-Stdlib Offline Validator:** [`../src/silicon_research/sm75_e38_rmsnorm_64k_validator.py`](../src/silicon_research/sm75_e38_rmsnorm_64k_validator.py) ([tests](../tests/test_sm75_e38_rmsnorm_64k_validator.py))

---

## Measured Results Summary (`3` Seeds × `90` Reverse-Ordered Blocks = `270` Blocks, `72,477` Timed Iterations)

Every value below is re-derived directly from the `270` raw timed blocks in the verbatim receipt by `sm75_e38_rmsnorm_64k_validator.py`. Clock-adjusted latency (`wall_ms × SM MHz / 1335`) is strictly a **secondary estimate** and never enters the verdict.

### Suite 1 — `layer_32k` (`L = 32,768`, Full Pre-Norm Layer with Pre-Attn & Post-Attn RMSNorm)

| `M` | `e38` Wall (ms) | `e38` ClkAdj (ms) | `e38` 32L mJ/tok | `e38` 32L tok/s | SM Clk E38 / E37 (MHz) | `e37` Wall (ms) | `e36` Wall (ms) | `fp16_gqa` Wall (ms) | `fp16_base` Wall (ms) | Wall vs E37 (Call / ClkAdj) | Wall vs E36 (LCB) | Wall vs FP16-GQA | Wall vs FP16-Base | Worst E38 Cos |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `1` | `0.9512` | `0.3454` | `2002.19` | `32.9` | `484.9 / 494.4` | `0.9525` | `1.2335` | `3.9886` | `11.5387` | `1.0014×` (`TIE` / `1.0209×`) | **`1.2967×`** (`1.2899×`) | **`4.1932×`** | **`12.1301×`** | `0.997264` |
| `2` | `1.0891` | `0.4501` | `1153.61` | `57.4` | `551.8 / 547.4` | `1.0912` | `1.9148` | `4.0481` | `11.4940` | `1.0020×` (`TIE` / `0.9940×`) | **`1.7583×`** (`1.7496×`) | **`3.7173×`** | **`10.5545×`** | `0.997439` |
| `4` | `1.1439` | `0.4754` | `611.01` | `109.3` | `554.9 / 553.4` | `1.1388` | `1.9830` | `4.0784` | `11.5348` | `0.9954×` (`TIE` / `0.9928×`) | **`1.7335×`** (`1.7195×`) | **`3.5654×`** | **`10.0836×`** | `0.997413` |
| `8` | `1.2841` | `0.5269` | `333.62` | `194.7` | `547.8 / 547.0` | `1.2850` | `2.1665` | `4.1682` | `11.6195` | `1.0007×` (`TIE` / `0.9993×`) | **`1.6872×`** (`1.6744×`) | **`3.2459×`** | **`9.0485×`** | `0.997382` |
| `16` | `1.5130` | `0.6734` | `200.09` | `330.5` | `594.2 / 587.2` | `1.5165` | `2.4968` | `4.3742` | `11.9231` | `1.0023×` (`TIE` / `0.9904×`) | **`1.6502×`** (`1.6427×`) | **`2.8911×`** | **`7.8803×`** | `0.997425` |

### Suite 2 — `layer_64k` (`L = 65,536`, Ultra-Long Context Scaling on Single 16 GB Tesla T4)

| `M` | `e38` Wall (ms) | `e38` ClkAdj (ms) | `e38` 32L mJ/tok | `e38` 32L tok/s | 32K→64K Retention | SM Clk E38 / E37 (MHz) | `e37` Wall (ms) | `fp16_gqa` Wall (ms) | `fp16_base` Wall (ms) | Wall vs E37 (Call / ClkAdj) | Wall vs FP16-GQA (ClkAdj) | Wall vs FP16-Base (ClkAdj) | Worst E38 Cos |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `1` | `1.3306` | `0.4699` | `2836.74` | `23.5` | `71.5%` | `471.5 / 479.0` | `1.3300` | `5.8599` | `20.8690` | `0.9996×` (`TIE` / `1.0154×`) | **`4.4043×`** (`12.611×`) | **`15.6849×`** (`30.769×`) | `0.997245` |
| `2` | `1.4681` | `0.5796` | `1555.21` | `42.6` | `74.2%` | `527.1 / 524.7` | `1.4718` | `5.9253` | `20.7724` | `1.0025×` (`TIE` / `0.9978×`) | **`4.0361×`** (`10.672×`) | **`14.1492×`** (`25.353×`) | `0.997471` |
| `4` | `1.5121` | `0.5973` | `802.04` | `82.7` | `75.7%` | `527.4 / 531.7` | `1.5172` | `5.9881` | `20.9371` | `1.0034×` (`TIE` / `1.0115×`) | **`3.9606×`** (`10.328×`) | **`13.8481×`** (`24.579×`) | `0.997373` |
| `8` | `1.7751` | `0.7021` | `469.26` | `140.8` | `72.3%` | `528.1 / 523.5` | `1.7698` | `6.1110` | `21.0947` | `0.9970×` (`TIE` / `0.9884×`) | **`3.4427×`** (`8.870×`) | **`11.8837×`** (`20.846×`) | `0.997446` |
| `16` | `2.1591` | `0.9693` | `287.76` | `231.6` | `70.1%` | `599.4 / 599.2` | `2.1587` | `6.4097` | `21.3904` | `0.9998×` (`TIE` / `0.9995×`) | **`2.9688×`** (`6.180×`) | **`9.9072×`** (`15.112×`) | `0.997482` |

---

## Key Scientific Qualifications (Full Details in [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md))

1. **Honest E38 vs E37 Roofline Parity Under `70.0 W` Power Cap:** Two optimal `float4` L2-resident CUDA RMSNorm launches cost only `~13 µs` (`~1%` of a `0.95–2.16 ms` layer). Under T4's `70.0 W` `sw_power_cap`, SM clocks throttle slightly harder on E38 (`484.9` vs `494.4 MHz` at `M = 1` `32K`; `471.5` vs `479.0 MHz` at `M = 1` `64K`), equalizing raw wall time (`0.9954×–1.0034×`, `30/30` `TIE`, `0` losses -> `E38_PARTIAL_OR_PARITY`).
2. **Statistical Sensitivity:** The 6-block bootstrap shares `3` independent seeds/inputs/device state (`0.0751%` max weighted-vs-unweighted gap). Across all `75/75` E36 & FP16 rival wins, conservative floor-rounded lower bounds remain strictly above `1.0×`: `10,000`-resample `6`-block bootstrap LCB95 `>= 1.289865×`, exact `27`-resample `3`-seed bootstrap LCB95 `>= 1.295302×`, paired `3`-seed Student-`t` CI95 lower bound `>= 1.236386×`, and raw NVML counter deltas retain `25/25` energy wins.
3. **6-Sig-Fig Rounding & Offline `gamma` Quantization Delta:** Receipt floats are serialized via `%.6g` (component W4 max rel L2 `0.000815`, standalone RMSNorm max rel L2 `0.000209`). Offline `gamma1`/`gamma2` folding into `W_qkv`/`W_g`/`W_u` shifts W4 group rounding relative to quantizing `W` alone (`>= 0.997359` direct E38-vs-E37 cosine; timed E38 vs FP16 cosine `>= 0.997245`).
4. **Thermal/Power Envelope, Zero-Default-0 Spill Gate & Single-Layer Scope:** Burn-in warmed `64°C → 78°C` (`reached_steady_temperature: false`), timed measurement spanned `75°C → 81°C` (`270/270` `sw_power_cap`, `0/270` thermal throttles, `fleet_watt_credit_w: 0.0`). The frozen script's `build_so()` default-0 PTXAS lookup is closed by the standalone validator verifying all `39/39` PTXAS entries and `31/31` runtime kernels with zero default-0. `32L` tok/s, mJ/tok, and the `7.41 GiB` 64K footprint extrapolate one synthetic layer `× 32` and omit RoPE and KV-cache append.

## Quick Offline Verification

```bash
python3 -B -O ../src/silicon_research/sm75_e38_rmsnorm_64k_validator.py --pinned --format summary
python3 -B scripts/e38_fused_rmsnorm_e37_and_64k.py --self-test
```
