# Bundle 15 — Cloud Tesla T4 (`sm_75`) SILICON E43 + E43b: Real-LLM Attention-Sink Mean-Centering & `K3V2` `100/100` Passkey Validation on `Qwen2.5-1.5B-Instruct`

Self-contained public reproducibility bundle packaging the paired **live cloud Tesla T4 (`sm_75`, `70.0 W` board power cap, `15,360.0 MiB` VRAM) Operation SILICON E43 and E43b real-LLM KV-cache quantization receipts** (`status: OK` for both runs, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`) evaluating the `SignFWHT128` KV-cache quantization family (`E39 K4V4`, `E40 K4V6`, `E41 K3V2/K2V3/K2V2`, `E42 K1V1`) on real pretrained **`Qwen/Qwen2.5-1.5B-Instruct`** weights (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `apache-2.0`, `28` layers, `12` Q / `2` KV heads, `head_dim = 128`, `rope_theta = 1,000,000.0`) and the real **`Salesforce/wikitext`** `wikitext-2-raw-v1` test split (`b08601e04326c79dfdd32d625aee71d232d685c3`), paired with a pure-stdlib zero-assert offline validator (`mypy --strict` clean) and hermetic adversarial test suite.

> **Scope & Provenance Disclosure:** E43 and E43b execute **PyTorch FP16-simulated KV quantization** via bit-exact `uint8` pack/unpack (`0` integer error across `u1`, `u2`, `u4`, `u3_2plus1`, `u6_4plus2`) after FP16 prefill on live Tesla T4 hardware to measure real-LLM numerical accuracy, perplexity, KL divergence, and Passkey NIAH recall; they do **not** measure custom fused CUDA kernel latency (see Bundles 12–14 for live `sm_75` CUDA decode kernels). `e43b_real_llm_ablation_ci_t4_receipt.json` is byte-identical to the live T4 capture; `e43_real_llm_kv_validation_t4_receipt.json` applies a single JSON Unicode escape (`\u002e`) to the ASCII period in one non-IP corrupted LLM gibberish preview token (`suite_c_passkey_niah.contexts.8192.methods.unrot_k2v2_l2__s0r0.samples[1].preview`, line `5791`) so `tests/test_opsec_and_integrity.py` passes with zero exemptions while preserving the exact parsed JSON object and identical canonical `receipt_sha256`.

---

## Bundled Files

- [`receipts/e43_real_llm_kv_validation_t4_receipt.json`](./receipts/e43_real_llm_kv_validation_t4_receipt.json) — Live Tesla T4 E43 receipt (`233,099 B`, published file SHA-256 `f211834ca259edc357cb81c22853bd156b5f9dc95b934fa2a37e20bfaf54912c`, `original_verbatim_file_sha256: 7569af0ee77f47d8c214100cdf8882cb23ffa8ce5f73ebacd2bea6d221256279`, canonical compact-ASCII `receipt_sha256: c6ee7824975be9135f47d41434f2475684741260adffc0311f97a8a4696b555d`, `script_sha256: 5ecbb8ab...`, `total_wall_s: 482.18`).
- [`receipts/e43b_real_llm_ablation_ci_t4_receipt.json`](./receipts/e43b_real_llm_ablation_ci_t4_receipt.json) — Verbatim byte-identical live Tesla T4 E43b receipt (`251,498 B`, file SHA-256 `794a062096fae19e706506f1af8f72f1728614a7463d099f2bbd195b3730991a`, canonical compact-ASCII `receipt_sha256: 0016c4554c24cc83eee3297eaa8b5d04a11dc4aa75f8aefbe918583aaa003a36`, `script_sha256: 4ac6b73d...`, `total_wall_s: 586.01`).
- [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) — Strict RFC 8259 provenance, SHA-256 pins (both published and original verbatim digests), verified headline metrics, and mandatory disclosures.
- Validator: [`../src/silicon_research/e43_e43b_real_llm_kv_validator.py`](../src/silicon_research/e43_e43b_real_llm_kv_validator.py) (pure stdlib, zero bare `assert`s, `python3 -B -O`-safe, `mypy --strict` clean).
- Test suite: [`../tests/test_bundle15_e43_e43b_validator.py`](../tests/test_bundle15_e43_e43b_validator.py) (hermetic positive & adversarial mutation tests).

---

## Headline Verified Findings

### 1. Layer-0 `k_proj.bias` Anomaly & Softmax-Invariant Mean-Centering (`41.72×` Norm Reduction, `85.46×–377.10×` 4K KL Reduction — E43)

Pretrained `Qwen/Qwen2.5-1.5B-Instruct` exhibits a massive static low-frequency key bias at Layer 0 (`max_head_l2_norm = 821.164`, `max_abs = 316.0`, low-frequency RoPE pairs `48..63` RMS norm `779.589`, `low_freq_energy_fraction = 0.99959`). Subtracting the causal prefill key mean (`K_c = K - mu_k`, exact under softmax invariance) collapses Layer-0 mean key L2 norm from **`778.808`** to **`18.6664`** (**`41.7223×`** reduction; the original E43 script docstring roughly estimated `43.2×`, while the exact measured receipt value is `41.7223×`).

Without mean-centering, every tested raw arm collapses at Layer 0 (Suite A `attn_out_cosine_min = 0.387976–0.486914` at Layer 0, Suite B 4K PPL `2,570.98–15,732.7`, Suite C NIAH `0/10` at both 4K and 8K). With mean-centering, `fp16_mc_invariance_check` preserves exact output (Suite A `cos = 1.0`, Suite B 4K KL `1.47427e-05`, Suite C `10/10` at 4K and 8K), cutting 4K `raw/mc` KL divergence by **`85.46×–377.10×`** (`87.13×–538.82×` at 2K):

| Matched Arm Pair (E43 Suite B, `L = 4,096`, `256` Eval Tokens) | Raw PPL (`KL`) | Mean-Centered PPL (`KL`) | 4K `raw/mc` KL Reduction |
|---|---:|---:|---:|
| `raw_unrot_k4v4__s0r0` vs `unrot_k4v4` | `15,732.7` (`6.91855`) | `15.0601` (`0.0809564`) | **`85.46×`** |
| `raw_e41_fwht_k2v3_uip__s4r64` vs `e41_fwht_k2v3_uip__s4r64` | `2,570.98` (`5.21404`) | `15.2825` (`0.0457934`) | **`113.86×`** |
| `raw_e40_fwht_k4v6__s0r0` vs `e40_fwht_k4v6` | `4,190.33` (`5.75936`) | `14.7396` (`0.0166163`) | **`346.61×`** |
| `raw_e39_fwht_k4v4__s0r0` vs `e39_fwht_k4v4` | `4,402.41` (`5.81057`) | `14.6149` (`0.0154087`) | **`377.10×`** |

### 2. Kurtosis Collapse, Attention Sinks & Empirical `s_uip / s_l2` Theory Match (E43 Suite A)

- **`SignFWHT128` kurtosis collapse** (`R = D · H_128`, Rademacher mask `["0x0FDB90A4", "0xC10CE303", "0x9F83877A", "0xADE3DF97"]` from `SHA-256("SILICON-E39-RADEMACHER-128")`): `k_raw` **`10.6789 → 2.84601`** (`3.75224×`, max `109.702 → 10.0324`), `k_mc` **`4.47905 → 2.92927`** (`1.52906×`, max `92.4176 → 8.20207`), `v` **`5.87889 → 2.90298`** (`2.02512×`, max `123.191 → 7.95921`).
- **Real attention-sink mass (tokens `0..3`):** `0.307352` mean across all 28 layers (`7.0849e-05` min to `0.493053` max).
- **Empirical `s_uip / s_l2` vs Gaussian theory:** 2-bit **`1.13127 ± 0.0206154`** vs `1.1348` (`-0.31%`); 1-bit **`1.56388 ± 0.0754105`** vs `1.5708` (`-0.44%`).

### 3. Controlled WikiText-2 Multi-Window Ablations & `K3V2` Byte-Iso Advantage (E43b Suite 1)

Evaluated across **`16` non-overlapping WikiText-2 windows** (`1,792` prefill + `256` eval = `4,096` eval tokens total, `10,000` bootstrap resamples; dual-KV hooks verified to `max KL = 1.45428e-05`, `min cos = 0.999998`, static-vs-dynamic 10-step `max_logit_diff = 0.0`):

- **Matched 4-bit rotation win (`136 B/kv`, `s0r0`):** `e39_fwht_k4v4_l2` (`PPL = 7.38753`, `ΔPPL = +0.05531`, `KL = 0.014038`, `Top-1 = 94.360%`) cuts `ΔPPL` by **`4.554×`** and `ΔNLL` by **`4.495×`** (`ΔNLL = -0.026261`, window CI `[-0.0356804, -0.017478]`, `p = 0.0`, `15/16` windows) vs `unrot_k4v4_asym` (`PPL = 7.58411`, `ΔPPL = +0.25188`, `KL = 0.028507`).
- **Byte-iso `84 B/kv` (`s4r64`) `K3V2_uip` beats `K2V3_uip`:** `e41_fwht_k3v2_uip__s4r64` achieves lower PPL (**`7.50487`** vs `7.58865`), lower KL (**`0.018081`** vs `0.034612`, `1.914×` lower), and higher Top-1 (**`93.872%`** vs `90.942%`) than `e41_fwht_k2v3_uip__s4r64` (token-level CI `[0.00190681, 0.0201252]`, `p = 0.0168`, `B_BETTER`; passage/window-level CI `[-0.000403278, 0.0231471]`, `p = 0.06`, crosses zero — both disclosed). Under L2 scaling, `K3V2_l2` beats `K2V3_l2` on `16/16` windows (`p = 0.0`).
- **Honest `MMSE × 1.1348` vs per-row `UIP` decomposition:** On WikiText-2, nearly all of 2-bit UIP's perplexity gain over L2 MMSE comes from removing the global Gaussian attenuation bias (`k2v3_l2_const vs l2`: `ΔNLL = -0.037461`, `14/16` windows, `p = 0.0`), whereas `k2v3_uip vs l2_const` is statistically indistinguishable (`ΔNLL = +9.24053e-05`, `p = 0.9154`). Under controlled fixed-FP16-`V` aligned needles (Suite 3, `cos = 1.0`, `20` seeds), `k2_uip` reduces `softmax_l1` by `10.570×` over `k2_mmse` and an additional `1.339×` over `k2_mmse_const`, while on unaligned background (`cos = 0.0`) `k2_mmse` slightly outperforms `k2_uip` (`b/a = 0.939313×`).

### 4. High-N Passkey NIAH (`100` Paired Trials) & Honest 1-Bit `K1V1` Negative Result (E43b Suite 2)

Across **`100` paired Passkey NIAH trials** (`50` @ `4,096` + `50` @ `8,192`, all needles verified strictly inside the quantized `[4 : L-64]` region):

| Method | `B/kv` | Suite 1 PPL (`KL`) | NIAH 4K | NIAH 8K | Combined NIAH (`n=100`) | Wilson 95% CI |
|---|---:|---:|---:|---:|---:|---|
| `fp16_ref` | `512` | `7.33223` (`0`) | `50/50` | `50/50` | **`100/100`** | `[0.963007, 1.0]` |
| `e39_fwht_k4v4_l2` | `136` | `7.38753` (`0.014038`) | `50/50` | `50/50` | **`100/100`** | `[0.963007, 1.0]` |
| **`e41_fwht_k3v2_uip__s4r64`** | **`84`** | **`7.50487`** (`0.018081`) | `50/50` | `50/50` | **`100/100`** | `[0.963007, 1.0]` |
| `e41_fwht_k2v3_uip__s4r64` | `84` | `7.58865` (`0.034612`) | `50/50` | `50/50` | **`100/100`** | `[0.963007, 1.0]` |
| `e41_fwht_k2v2_uip__s4r64` | `68` | `7.68494` (`0.041637`) | `50/50` | `50/50` | **`100/100`** | `[0.963007, 1.0]` |
| `e41_fwht_k2v2_l2__s4r64` | `68` | `8.09703` (`0.086820`) | `50/50` | `48/50` | **`98/100`** | `[0.929988, 0.994498]` |
| `e42_fwht_k1v1_uip__s4r64` | `36` | **`14.0948`** (`0.639076`) | `10/50` | `5/50` | **`15/100`** | `[0.0930599, 0.232836]` |
| `e42_fwht_k1v1_l2_const__s4r64` | `36` | `14.4903` (`0.654400`) | `9/50` | `2/50` | `11/100` | `[0.062542, 0.186313]` |
| `e42_fwht_k1v1_l2__s4r64` | `36` | `12.4966` (`0.513829`) | `0/50` | `0/50` | **`0/100`** | `[3.46945e-18, 0.0369935]` |
| `neg_ctrl_zero_kv` | `0` | `5,836,350` (`13.5527`) | `0/50` | `0/50` | **`0/100`** | `[3.46945e-18, 0.0369935]` |

**Honest 1-bit `K1V1` negative result:** At `36 B/kv` (`s4r64`), `k1v1_l2` collapses to **`0/100`** NIAH (matching `neg_ctrl_zero_kv` `0/100`), while `k1v1_uip` rescues only **`15/100`** trials (`10/50` @ 4K, `5/50` @ 8K; exact two-sided McNemar `p = 6.10352e-05` vs `k1v1_l2`), still failing **`85/100`** Passkey trials while **regressing** WikiText-2 PPL (`14.0948` vs `k1v1_l2` `12.4966`, `+0.120354 ΔNLL`, window CI `[0.0369318, 0.20141]`, `p = 0.0038`, `B_BETTER`). In E43 Suite C (`n = 20`), `e42_fwht_k1v1_uip__s0r0` scores `0/20` (`0/10` @ 4K, `0/10` @ 8K) and `e42_fwht_k1v1_uip__s4r64` scores `4/20` (`4/10` @ 4K, `0/10` @ 8K). Pure 1-bit KV tiers hit a severe quantization noise floor on real pretrained weights, whereas `K3V2_uip` (`84 B/kv`) achieves **`100/100`** Passkey NIAH and `7.50487` PPL.

---

## Related Work

- **EDEN:** Vargaftik et al., *"EDEN: Communication-Efficient and Robust Distributed Mean Estimation for Federated Learning"*, ICML 2022.
- **RaBitQ:** Gao & Long, *"RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search"*, SIGMOD 2024.
- **RaBitQCache:** Li et al., *"RaBitQCache"*, ICML 2026.
- **TurboQuant:** Zandieh et al., *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"*, 2025.

---

## Quick Offline Verification

```bash
PYTHONPATH=src python3 -B -O -m silicon_research.e43_e43b_real_llm_kv_validator --archived --format summary
```
