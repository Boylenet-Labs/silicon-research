# Bundle 09 — SILICON E37 Fused W4A16 SwiGLU / QKV / Proj+Res + CUDA FWHT128 on Cloud Tesla T4 (`sm_75`, 32K Context)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](../LICENSE)

**Verdict:** `E37_BEATS_E36_AND_FP16` — **`90/90` `E37_WIN`** (`0` ties, `0` losses) across `{mlp_proj, layer_32k} × M ∈ {1, 2, 4, 8, 16} × {e36_int8, fp16_gqa_shared, fp16_baseline} × {wall_ms, event_ms, mj_per_tok_32L}`, `simulation_only: false`, `fleet_watt_credit_w: 0.0`, **`26/26` PTXAS + `18/18` runtime kernels verified zero register spills**.

- **Full Reproducibility Guide & Scientific Disclosures:** [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md)
- **Cryptographic Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)
- **Verbatim Live T4 Receipt:** [`receipts/e37_fused_swiglu_qkv_vs_e36_32k_receipt.json`](./receipts/e37_fused_swiglu_qkv_vs_e36_32k_receipt.json) (`507,988 B`, file SHA-256 `e6c6e968...`, canonical self-seal `ea5d48e2...`)
- **Verbatim Benchmark Script:** [`scripts/e37_fused_swiglu_qkv_vs_e36_32k.py`](./scripts/e37_fused_swiglu_qkv_vs_e36_32k.py) (`143,852 B`, SHA-256 `90324c85...`, `CUDA_SRC` `0248c5fd...`, offline `--self-test`)
- **Pure-Stdlib Offline Validator:** [`../src/silicon_research/sm75_e37_fused_swiglu_validator.py`](../src/silicon_research/sm75_e37_fused_swiglu_validator.py) ([tests](../tests/test_sm75_e37_fused_swiglu_validator.py))

---

## Measured Results Summary (`S = 32768`, 3 Seeds × 2 Reverse-Ordered Blocks = 240 Blocks, 101,429 Timed Iterations)

Every value below is re-derived directly from the `240` raw timed blocks in the verbatim receipt by `sm75_e37_fused_swiglu_validator.py`.

### Ablation A — `mlp_proj` Isolation (`QKV + O_proj+Res + SwiGLU + Down+Res`)

| `M` | `e37_fused` Wall (ms) | `e37` Mean SM Clock | `e36_int8` Wall (ms) | `fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | Wall vs E36 | Wall vs Shared FP16 | Wall vs FP16 Base | mJ/tok vs E36 | `e37` 32L tok/s | `e37` 32L mJ/tok | `e37` Eff GB/s | Worst E37 Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.5464` | `563.48 MHz` (`563 MHz`) | `0.8375` | `4.8895` | `4.7308` | `1.534×` | `8.741×` | `8.392×` | `1.528×` | `57.41` | `1159.87` | `206.60` | `0.996542` |
| `2` | `0.6676` | `616.21 MHz` (`616 MHz`) | `1.4709` | `2.0571` | `2.0590` | `2.202×` | `3.084×` | `3.088×` | `2.215×` | `94.02` | `704.11` | `169.18` | `0.996717` |
| `4` | `0.6985` | `621.26 MHz` (`621 MHz`) | `1.5215` | `2.1276` | `2.1221` | `2.177×` | `3.046×` | `3.040×` | `2.171×` | `179.84` | `373.27` | `161.80` | `0.996576` |
| `8` | `0.7468` | `589.87 MHz` (`590 MHz`) | `1.5951` | `2.2269` | `2.2248` | `2.135×` | `2.982×` | `2.981×` | `2.128×` | `336.55` | `198.02` | `151.40` | `0.996563` |
| `16` | `0.8170` | `556.35 MHz` (`556 MHz`) | `1.7086` | `2.3879` | `2.3973` | `2.092×` | `2.921×` | `2.934×` | `2.107×` | `615.14` | `107.78` | `138.36` | `0.996603` |

### Ablation B — `layer_32k` Full 32K Decoder Layer (`E36-INT8 Attn + E37 Fused W4A16 + CUDA FWHT128`)

| `M` | `e37_fused` Wall (ms) | `e37` Mean SM Clock | `e36_int8` Wall (ms) | `fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | Wall vs E36 | Wall vs Shared FP16 | Wall vs FP16 Base | mJ/tok vs E36 | `e37` 32L tok/s | `e37` 32L mJ/tok | `e37` Eff GB/s | Worst E37 Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.9203` | `527.79 MHz` (`528 MHz`) | `1.2025` | `3.9433` | `11.3198` | `1.308×` | `4.296×` | `12.319×` | `1.296×` | `34.15` | `1966.88` | `197.37` | `0.996478` |
| `2` | `1.0361` | `581.43 MHz` (`581 MHz`) | `1.8221` | `3.9494` | `11.1106` | `1.759×` | `3.820×` | `10.742×` | `1.780×` | `60.60` | `1093.34` | `175.14` | `0.996631` |
| `4` | `1.0842` | `583.67 MHz` (`584 MHz`) | `1.8926` | `4.0106` | `11.2269` | `1.745×` | `3.707×` | `10.371×` | `1.749×` | `115.82` | `574.88` | `167.35` | `0.996463` |
| `8` | `1.2420` | `562.77 MHz` (`563 MHz`) | `2.0873` | `4.0891` | `11.3507` | `1.680×` | `3.298×` | `9.149×` | `1.693×` | `202.09` | `329.53` | `146.00` | `0.996434` |
| `16` | `1.4576` | `607.50 MHz` (`608 MHz`) | `2.3944` | `4.2716` | `11.6119` | `1.643×` | `2.936×` | `7.976×` | `1.658×` | `344.66` | `192.14` | `124.50` | `0.996489` |

---

## Key Scientific Qualifications (Full Details in [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md))

1. **Statistical Sensitivity:** The 6-block bootstrap shares `3` independent seeds/inputs/device state and differs from iteration-weighted 3-seed geomeans by up to `3.67%` (`8.392×` vs `8.700×` at `M = 1` `mlp_proj` vs `fp16_baseline`). Sensitivity bounds remain strictly above `1.0×`: exact 27-resample 3-seed bootstrap LCB95 `>= 1.286119×`, paired 3-seed Student-`t` CI95 lower bound `>= 1.245065×`, and raw NVML counter deltas retain `30/30` energy wins.
2. **6-Sig-Fig Rounding:** Floats are rounded via `%.6g`, so `cosine 1.000000` means above gate threshold rather than bit-exact (direct E37-vs-E36 `max_abs_err` up to `0.000488281`).
3. **Thermal & Power Envelope:** Burn-in warmed `43°C → 60°C` (`reached_steady_temperature: false`), timed measurement spanned `60°C → 78°C` under the `70 W` software power cap (`240/240` `sw_power_cap`, `0/240` thermal throttle), and `fleet_watt_credit_w` is `0.0 W`.
4. **Spill Gate & Single-Layer Scope:** The frozen script's `build_so()` default-0 PTXAS lookup is mitigated by the standalone validator verifying all `26/26` PTXAS entries and `18/18` runtime kernels with zero default-0. `32L` throughput/energy extrapolates one synthetic layer `× 32` and omits RMSNorm, RoPE, and KV-cache append.

## Quick Offline Verification

```bash
python3 -B -O ../src/silicon_research/sm75_e37_fused_swiglu_validator.py --pinned --format summary
python3 -B scripts/e37_fused_swiglu_qkv_vs_e36_32k.py --self-test
```
