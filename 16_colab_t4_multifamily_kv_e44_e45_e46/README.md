# Bundle 16 — Cloud Tesla T4 (`sm_75`) SILICON E44 + E45 + E46: Multi-Family Attention-Sink Mean-Centering & `K3V2` `60/60` (`100%`) NIAH Generalization Across `Llama-3.2-3B`, `Qwen2.5-3B`, and `Llama-3.2-1B` (`D=64`)

Self-contained public reproducibility bundle packaging three verbatim **live cloud Tesla T4 (`sm_75`, `70.0 W` board power cap, `15,360.0 MiB` VRAM) Operation SILICON real-LLM KV-cache quantization receipts** (`status: OK` for all three runs, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`) that complete the **4-model, 2×2 real-LLM architectural factorial** alongside Bundle 15 (`E43`/`E43b`, `Qwen/Qwen2.5-1.5B-Instruct`):

- **`E44` (`E44-LLAMA32-3B-KV-T4`):** `unsloth/Llama-3.2-3B-Instruct` (`006f5dcd1393c3add266de40994ba96225e9689d`, `llama-3.2-community`, `28` layers, `24` Q / `8` KV heads, `head_dim = 128`, bias-free `k_proj`, `SILICON-E39-RADEMACHER-128`).
- **`E45` (`E45-QWEN25-3B-KV-T4`):** `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`, `qwen-research`, `36` layers, `16` Q / `2` KV heads, `head_dim = 128`, Layer-0 `k_proj.bias = 245.448`, `SILICON-E39-RADEMACHER-128`).
- **`E46` (`E46-LLAMA32-1B-D64-KV-T4`):** `unsloth/Llama-3.2-1B-Instruct` (`5a8abab4a5d6f164389b1079fb721cfab8d7126c`, `llama-3.2-community`, `16` layers, `32` Q / `8` KV heads, **`head_dim = 64`**, bias-free `k_proj`, `SILICON-E46-RADEMACHER-64`).

All three runs evaluate the `SignFWHT` KV-cache quantization family on the pinned real **`Salesforce/wikitext`** `wikitext-2-raw-v1` test split (`b08601e04326c79dfdd32d625aee71d232d685c3`) across `16` non-overlapping windows (`4,096` eval tokens, `10,000` bootstrap resamples) and `60` paired Passkey NIAH trials (`30` @ `4,096` + `30` @ `8,192`), paired with a pure-stdlib zero-assert offline validator (`mypy --strict` clean) and hermetic adversarial test suite.

> **Scope & Provenance Disclosure:** E44, E45, and E46 execute **PyTorch FP16-simulated KV quantization** via bit-exact `uint8` pack/unpack (`0` integer error across `u1`, `u2`, `u4`, `u3_2plus1`) after FP16 prefill on live Tesla T4 hardware to measure real-LLM numerical accuracy, perplexity, KL divergence, and Passkey NIAH recall; they do **not** measure custom fused CUDA kernel latency (see Bundles 12–14 for live `sm_75` CUDA decode kernels). All three JSON receipts are **100% byte-identical** to the verbatim archived live Tesla T4 captures with zero OPSEC pattern hits and exact canonical compact-ASCII `receipt_sha256` self-seals verified.

---

## Bundled Files

- [`receipts/e44_llama32_3b_kv_t4_receipt.json`](./receipts/e44_llama32_3b_kv_t4_receipt.json) — Verbatim byte-identical live Tesla T4 E44 receipt (`131,585 B`, file SHA-256 `8a629bf504163136712c117d62c79696e803f928dfc8d027dbe2dd1882d3b16b`, canonical compact-ASCII `receipt_sha256: 7673536cf7a75e0ef7d0e85f1b4d15b1728a70a05d6d5c272298cf8f773c2f49`, `script_sha256: 95e3c82c...`, `total_wall_s: 696.41`).
- [`receipts/e45_qwen25_3b_kv_t4_receipt.json`](./receipts/e45_qwen25_3b_kv_t4_receipt.json) — Verbatim byte-identical live Tesla T4 E45 receipt (`154,590 B`, file SHA-256 `112685453e165d931cb914628dd8b4b010faf0fc8234a8cb846c2a9413e21133`, canonical compact-ASCII `receipt_sha256: 8d2362c07e50917b9ba48c1701f41673db61f89a3ad4fa55bbed6d016ca9a1fe`, `script_sha256: 90d84ae2...`, `total_wall_s: 581.69`).
- [`receipts/e46_llama32_1b_d64_kv_t4_receipt.json`](./receipts/e46_llama32_1b_d64_kv_t4_receipt.json) — Verbatim byte-identical live Tesla T4 E46 receipt (`138,780 B`, file SHA-256 `16dadf613c9c06fd0088ac20c3b02f2aff435c35adaf7b05eb1d4cf14ae3f1a3`, canonical compact-ASCII `receipt_sha256: a7bacde5beb71159a066cf215e6a9d85fa80f755bd897a2c7fc723d34ebaff39`, `script_sha256: ed6f11c8...`, `total_wall_s: 328.66`).
- [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) — Strict RFC 8259 provenance, verbatim SHA-256 pins, verified headline metrics across all three models, and mandatory disclosures.
- Validator: [`../src/silicon_research/e44_e45_e46_multifamily_kv_validator.py`](../src/silicon_research/e44_e45_e46_multifamily_kv_validator.py) (pure stdlib, zero bare `assert`s, `python3 -B -O`-safe, `mypy --strict` clean).
- Test suite: [`../tests/test_bundle16_e44_e45_e46_validator.py`](../tests/test_bundle16_e44_e45_e46_validator.py) (hermetic positive & adversarial mutation tests).

---

## Headline Verified Findings

### 1. Multi-Family Geometry & Attention-Sink Mean-Centering (`E45` `245.448` Layer-0 Bias & `87.84×`/`137.69×` KL Cut)

Per-head key mean-centering (`K_c = K - mu_k`, exact under softmax invariance; directly verified on E45 to `per_layer_fp32_kl_max = 5.48933e-08`, `e2e_fp16_raw_vs_mc_logits KL = 1.31399e-05`, `top1_pct = 100.0`) eliminates bias-induced 4-bit collapse on `Qwen2.5-3B` while still improving 4-bit logit KL on bias-free `Llama-3.2` architectures:

| Run | Model (`L / Q:KV / D`) | L0 `k_proj.bias` Norm | L0 `k_raw/k_mc` RMS Collapse | `s0r0` 4-Bit `nomc` -> `mc` PPL (`KL` Ratio) | `s4r64` 4-Bit `nomc` -> `mc` PPL (`KL` Ratio) | `k_raw -> k_mc_rot` Kurtosis |
|---|---|---:|---:|---:|---:|---:|
| **E44** | `Llama-3.2-3B-Instruct` (`28L`, `24:8`, `D=128`) | `0.0` | `1.47×` | `8.79853 -> 8.80084` (**`1.09×`**) | `8.72302 -> 8.72510` (**`1.53×`**) | `10.63 -> 2.94` |
| **E45** | `Qwen2.5-3B-Instruct` (`36L`, `16:2`, `D=128`) | **`245.448`** | **`11.15×`** | `17.3986 -> 6.58353` (**`87.84×`**) | `8.80368 -> 6.55955` (**`137.69×`**) | `10.79 -> 2.93` |
| **E46** | `Llama-3.2-1B-Instruct` (`16L`, `32:8`, `D=64`) | `0.0` | `1.47×` | `10.9733 -> 10.7871` (**`1.26×`**) | `10.4995 -> 10.5069` (**`1.31×`**) | `6.85 -> 2.89` |

- On **E45 (`Qwen2.5-3B-Instruct`)**, Layer-0 `k_proj.bias` (`245.448`, `18.08×` the `13.5763` median of layers `1..35`) causes uncentered 4-bit `e39_fwht_k4v4_l2_nomc` to degrade to PPL `17.3986` (`KL = 1.01429`) in `s0r0` and PPL `8.80368` (`KL = 0.297524`) in `s4r64`; mean-centering cuts 4-bit KL by **`87.84×`** (`s0r0`, `16/16` windows, `p = 0.0`) and **`137.69×`** (`s4r64`, `16/16` windows, `p = 0.0`).
- On bias-free **E44** and **E46**, mean-centering still lowers 4-bit logit KL by **`1.09×–1.53×`** (and on E46 `s0r0` improves NLL on `11/16` windows, `p = 0.0002`, while E44 NLL contrasts cross zero `p = 0.9348 / 0.8920`).
- Matched 4-bit `SignFWHT` rotation in `s0r0` reduces KL by **`3.25×`** (E44, `16/16` windows), **`2.19×`** (E45, `14/16` windows), and **`2.14×`** (E46, `15/16` windows; all `p = 0.0`).
- Empirical pooled `k_mc_rot` `s_uip / s_l2` matches Gaussian theory (`1.5708` 1-bit, `1.1348` 2-bit, `1.0389` 3-bit) across all three models (E44: `1.56539 / 1.13168 / 1.03750`; E45: `1.56416 / 1.13140 / 1.03737`; E46 `D=64`: `1.56131 / 1.12907 / 1.03631`, with `~sqrt(2)` larger per-row std `0.1071` vs `0.0761` at 1-bit due to `D=64`).

### 2. Byte-Isomorphic `K3V2` Generalizes Across All Three Models (`60/60 = 100%` NIAH & Lower PPL/KL Than `K2V3`)

Across all three models (`84 B/kv` at `D=128`; `44 B/kv` at `D=64`), asymmetric **`e41_k3v2_uip`** achieves **`60/60` (`100.0%`, `30/30` @ 4K + `30/30` @ 8K, Wilson 95% CI `[0.939828, 1.0]`)** Passkey NIAH and strictly lower WikiText-2 PPL and KL divergence than byte-isomorphic `e41_k2v3_uip`:

| Run (`B/kv` `iso`) | `fp16_ref` PPL | `K3V2_uip` PPL (`KL`, Top-1) | `K2V3_uip` PPL (`KL`, Top-1) | `K2V3/K3V2` KL (`UIP` / `MMSE` / `s0r0`) | `K3V2_uip` NIAH | `K2V2_uip` / `K2V2_mmse` NIAH |
|---|---:|---:|---:|---:|---:|---:|
| **E44** (`84 B/kv`) | `8.71907` | **`8.67280`** (`0.01555`, `94.36%`) | `8.87270` (`0.02397`, `93.33%`) | **`1.54×`** / **`2.95×`** / **`2.81×`** | **`60/60`** | `60/60` / `59/60` |
| **E45** (`84 B/kv`) | `6.53972` | **`6.66912`** (`0.01762`, `94.41%`) | `6.70565` (`0.02874`, `92.11%`) | **`1.63×`** / **`2.70×`** / **`1.68×`** | **`60/60`** | `60/60` / `60/60` |
| **E46** (`44 B/kv`) | `10.4436` | **`10.6430`** (`0.02580`, `92.46%`) | `11.3325` (`0.08110`, `86.87%`) | **`3.14×`** / **`3.29×`** / **`4.94×`** | **`60/60`** | `60/60` / `58/60` |

- **Statistical & Regularization Disclosures:**
  - On **E44** (`s4r64`), `e41_k3v2_uip` beats `e41_k2v3_uip` on `14/16` windows (`p = 0.0`); its point PPL (`8.67280`) sits slightly below `fp16_ref` (`8.71907`, `ΔPPL = -0.04626`) due to finite-sample regularization across 16 WikiText-2 windows while `KL = 0.015550 > 0` confirms non-zero logit divergence.
  - On **E45** (`s4r64`), `e41_k3v2_uip` lowers KL by `1.63×` (`0.01762` vs `0.02874`) and point PPL (`6.66912` vs `6.70565`), while the 16-window NLL contrast (`ΔNLL = +0.005463`) crosses zero (`window p = 0.1658`, `token p = 0.2214`); in `s0r0` (`15/16` windows) and under L2/MMSE `s4r64` (`15/16` windows), `K3V2` wins at `p = 0.0`.
  - On **E46** (`D=64`, `44 B/kv`), `e41_k3v2_uip` beats `e41_k2v3_uip` on `16/16` windows (`p = 0.0`, `3.14×` lower KL in `s4r64` and `4.94×` in `s0r0`).
  - Global constant attenuation removal (`MMSE × 1.1348`) accounts for nearly all of 2-bit UIP's WikiText-2 PPL gain over L2 on E44 (`k2v3_uip vs mmse_c` window `p = 0.4818`) and E46 (`p = 0.8728`), while E45 shows a small additional per-row UIP edge (`ΔNLL = -0.004066`, `12/16` windows, `p = 0.0406`).

### 3. Honest 1-Bit `K1V1` Trade-Offs & Catastrophic `D=64` Perplexity Explosion (`E46`)

1-bit `K1V1` (`36 B/kv` at `D=128`, `20 B/kv` at `D=64`, `s4r64`) exhibits sharp architectural dependence and exposes a severe `D=64` failure mode under naive unbiased-IP / `π/2`-constant scaling:

| Run (`H_kv`, `D`, `B/kv`) | `k1v1_l2` PPL (`KL`) | `k1v1_l2_c` PPL (`KL`) | `k1v1_uip` PPL (`KL`) | `k1v1_l2` NIAH | `k1v1_uip` NIAH (McNemar `p` vs `l2`) | `neg_ctrl_zero_kv` NIAH |
|---|---:|---:|---:|---:|---:|---:|
| **E44** (`8`, `128`, `36 B`) | `13.7281` (`0.52595`) | `10.6286` (`0.24883`) | `10.6148` (`0.25091`) | **`0/60`** | **`53/60`** (`88.3%`, `p = 2.22e-16`) | `0/60` |
| **E45** (`2`, `128`, `36 B`) | `11.5762` (`0.58309`) | `10.1477` (`0.46234`) | `10.0942` (`0.45802`) | **`0/60`** | **`12/60`** (`20.0%`, `p = 0.000488`) | `0/60` |
| **E46** (`8`, `64`, `20 B`) | `19.5786` (`0.65659`) | **`120.341`** (`2.43703`) | **`115.965`** (`2.39296`) | **`0/60`** | **`3/60`** (`5.0%`, `p = 0.25` n.s.) | `0/60` |

- **Honest `E46` (`Llama-3.2-1B-Instruct`, `D=64`) negative result:** Halving `head_dim` from `128` to `64` doubles per-token 1-bit orthogonal quantization variance (`~ 1/D`), and unbiased-IP / `π/2`-constant scaling inflates orthogonal variance by `(π/2)² ≈ 2.467×`. On E46, both **`e42_k1v1_uip` (`PPL = 115.965`, `Top-1 = 35.35%`)** and **`e42_k1v1_l2_c` (`PPL = 120.341`, `Top-1 = 35.84%`)** collapse to `~11.1×–11.5×` FP16 PPL (`0/16` window wins vs `e42_k1v1_l2` `19.5786`, `p = 0.0`), while recovering only **`3/60`** (`5.0%`, `3/30` @ 4K, `0/30` @ 8K, McNemar `p = 0.25`) Passkey trials (`k1v1_l2_c` also scores `3/60`).
- **Honest `E45` (`Qwen2.5-3B`, `H_kv=2`) & `E44` (`Llama-3.2-3B`, `H_kv=8`) 1-bit limits:** On both `D=128` 3B models, `k1v1_uip` improves WikiText-2 PPL relative to `k1v1_l2` (unlike `Qwen2.5-1.5B` in Bundle 15 and `D=64` E46), yet `H_kv=2` `Qwen2.5-3B` still fails **`48/60`** (`80%`) Passkey trials (`12/60`, `9/30` @ 4K, `3/30` @ 8K) and even `H_kv=8` `Llama-3.2-3B` misses `7/60` (`53/60`). By contrast, `K3V2_uip` achieves **`60/60` (`100%`)** across all three models.

---

## Related Work

- **EDEN:** Vargaftik et al., *"EDEN: Communication-Efficient and Robust Distributed Mean Estimation for Federated Learning"*, ICML 2022.
- **RaBitQ:** Gao & Long, *"RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search"*, SIGMOD 2024.
- **RaBitQCache:** Li et al., *"RaBitQCache"*, ICML 2026.
- **TurboQuant:** Zandieh et al., *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*, 2025.

---

## Quick Offline Verification

```bash
PYTHONPATH=src python3 -B -O -m silicon_research.e44_e45_e46_multifamily_kv_validator --archived --format summary
```
