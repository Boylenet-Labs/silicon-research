# Bundle 20 -- Operation SILICON E51 + E52: Zero-Calibration `sigma_perp` Heterogeneous Allocation & Byte-Iso `V2`-vs-`V1` Dissection on Cloud Tesla T4 (`sm_75`)

**Status:** Two live cloud Tesla T4 (`sm_75`, 40 SMs, `15,360.0 MiB` NVML total, `70.0 W` enforced power cap) receipts archived 100% byte-identical verbatim and offline-validated (`status: OK`, `simulation_only: false`, `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false`). Zero generator scripts are bundled; both verbatim receipts pass 0 hits against all structural OPSEC hygiene checks and match their canonical `receipt_sha256` self-seals.

Verify offline with pure stdlib (no GPU or `torch` required):
```bash
PYTHONPATH=src python3 -m silicon_research.e51_e52_hetero_v2_dissection_validator --archived
```

## 1. Frozen Evidence Artifacts & Cryptographic Seals

| Artifact | Bytes | File SHA-256 | Canonical `receipt_sha256` | Run UTC / Wall |
|---|---:|---|---|---|
| `receipts/e51_hetero_sigma_perp_k3v2_k1v1_sm75_t4_receipt.json` | 123791 | `9752d4ef106c83847836a81917f13763f723803501efe07d83768a7a19565669` | `19b14023edb4751bf50e961413bccd254d672a10d373f571a5ba2b520ca89e11` | `2026-12-26T00:09:53Z` / `534.31 s` |
| `receipts/e52_byte_iso_k3v2_k1v2_v2_dissection_sm75_t4_receipt.json` | 271349 | `08f8d91e0834e93b0ef73da2a453afdc9005505759c8e66fb3286760ec57ac97` | `b315c44b290465ccf5c06bc8297eec2dbb36971cf1e8027080d00395370f2b91` | `2026-12-26T00:42:56Z` / `655.23 s` |

### Unbundled Script & Toolchain Provenance

- **E51 unbundled script:** `e51_hetero_sigma_perp_k3v2_k1v1_sm75_t4.py`, file SHA-256 `45f5a4045e693409950fa292eb5965e5ce2ab6fbfc19d3a08513294cccdf4273`, AST-extracted `CUDA_SRC` SHA-256 `1e27f1e494eede773ca45a6d1cbd660ed41fe98010557b4f06d0ec2b3585f061`. Executed over stdin (`script_sha256_source: "cuda_src_fallback"`), so the receipt's `script_sha256` equals `cuda_src_sha256`.
- **E52 unbundled script:** `e52_byte_iso_k3v2_k1v2_v2_dissection_sm75_t4.py`, file SHA-256 `586ffb0dff7b9deead20d4691fcc2309aa105cbc3630058c4f27656790009a25`, AST-extracted `CUDA_SRC` SHA-256 `fb6b4dd8a46b9bbd3a84e1ace0f24995b27ba9ff5d6c82d2d56d37b6035a8aa1` (`script_sha256_source: "ipython_linecache_marker"`, matching the full `.py` file SHA-256).
- **Hardware & Software:** `Tesla T4` (`sm_75`, `40` SMs, driver `580.82.07`, `15,360.0 MiB` NVML total / `14,912.69 MiB` `cudaMemGetInfo` total, `70.0 W` enforced cap), Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA runtime `13.0`, `nvcc` `Build cuda_13.0.r13.0/compiler.36424714_0`.
- **Dataset:** `Salesforce/wikitext`, `wikitext-2-raw-v1/test-00000-of-00001.parquet`, SHA `b08601e04326c79dfdd32d625aee71d232d685c3`, `2,891` nonempty lines, `1,288,512` chars, `text_sha256: 430983e5a711fbc4c6576edffecacf47ff23d58f62f3923d2386d798e0a794c9`.
- **Models (`64` real transformer layers total):** `Qwen/Qwen2.5-1.5B-Instruct` (`28L`, `12Q/2KV`, `D=128`, rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) and `Qwen/Qwen2.5-3B-Instruct` (`36L`, `16Q/2KV`, `D=128`, rev `aa8e72537993ba99e69dfaafa59ed015b17504d1`).
- **Cross-Receipt Consistency:** Shared `dataset`, all static `model_meta` fields (only runtime `load_s` differs: `81.53` vs `128.63 s` on `1.5B` and `29.29` vs `29.38 s` on `3B`), per-layer `sigma_perp` values and rankings (`max_abs_diff = 0.00e+00`), and shared 4K WikiText-2 arms (`fp16_ref`, `uniform_k2v2`, `k1v1_cn_g90`) agree identically (`max_ppl_diff = 0.00e+00`, `max_per_window_nll_diff = 0.00e+00`) across E51 and E52.

## 2. Executive Split Verdict Across E51 & E52

| Experiment | Confirmed Findings | Honestly Falsified Findings | Live 32L `768K` Synthetic Residency |
|---|---|---|---|
| **E51** (`25/25` PTXAS & runtime zero-spill; `3/3` `lop3` `0.0` err; `24/24` `cos >= 0.99999`; `5/5` neg ctrl) | `48 B/kv` `hetero_top25_k3v2` 4K Passkey NIAH: **`44/48 (91.7%)`** vs byte-iso `bottom25` `37/48 (77.1%)` (`7-0`, `p=0.015625`), vs `k1v1_cn_g90` `27/48` (`17-0`, `p=1.53e-5`), vs `k1v1_uip_raw` `13/48` (`31-0`, `p=9.31e-10`). `60 B/kv` `top50` ties `68 B/kv` `uniform_k2v2` (`47/48`, `1-1`, `p=1.0`). | WikiText-2 PPL parity vs `68 B/kv` `uniform_k2v2`: `top25` (`48 B/kv`), `top37p5` (`53.14`/`54.67 B/kv`), and `top50` (`60 B/kv`) ALL lose **`0/8` windows (`p=0.0`, `B_BETTER`)** on both models; `top25` vs `bottom25` crosses zero on both models (`CI_CROSSES_ZERO`). | `8L K3V2 + 24L K1V1-s_cn` (`48.0 B/kv`, `9.000 GiB` KV, `-29.41%` vs `K2V2` OOM): **`13,878.19 / 15,360.0 MiB`** NVML (`1,481.81 MiB` free), **`6.43 tok/s`** (`M=1`), **`50.51 tok/s`** (`M=16`). Excludes `2,004.0 MiB` FP16 embeddings. |
| **E52** (`30/30` PTXAS & runtime zero-spill; `3/3` `lop3` `0.0` err; `k1v2_cn` dequant parity; `24/24` `cos >= 0.999998`; `8/8` neg ctrl) | `V2`-vs-`V1` mechanistic dissection (`36 -> 52 -> 68 B/kv`): `V1 -> V2` closes **`41.24%`** of pooled `N=16` NLL gap (`p_wilc=0.000153`, `14/16` wins) and **`46.15%`** of pooled `N=48` NIAH gap (`14-2`, `p=0.00418`); `K1 -> K2` closes **`58.76%`** NLL (`p_wilc=0.000031`, `16/16`) and **`53.85%`** NIAH (`15-1`, `p=0.000519`). All 3 `sigma_perp`-guided hetero arms (`25/50/25`, `50/50`, `64B`) hit **`48/48 (100.0%)`** NIAH (vs `37/48` inverted `50/50`, `11-0`, `p=0.000977`). | Exact-`68.0 B/kv` hetero PPL vs `uniform_k2v2`: `25/50/25_top` (`3/16` wins, pooled `p_wilc=0.00131`, `B_BETTER` on both models) and `50/50_top` (`0/16` wins, `p_wilc=0.000031`). Paired `ABCCBA` 32L `512K` latency: `uniform_k2v2` beats `25/50/25` (`+4.79%` `M=1`, `+2.70%` `M=16sp`) and `50/50` (`+9.90%` `M=1`, `+5.35%` `M=16sp`). | `32L uniform_k1v2_cn_g90` (`52.0 B/kv`, `9.750 GiB` KV): **`14,638.19 / 15,360.0 MiB`** NVML (`721.81 MiB` free), **`6.58 tok/s`** (`M=1`), **`48.59 tok/s`** (`M=16sp`). Excludes `2,004.0 MiB` FP16 embeddings. |

## 3. Mandatory Precision & Protocol Disclosures

1. **`hetero_top37p5_k3v2` exact bytes/kv vs nominal `~54B` label (E51):** Because layer counts round to integers (`round(0.375 * 28) = 10` on `Qwen2.5-1.5B` and `round(0.375 * 36) = 14` on `Qwen2.5-3B`), the exact average bytes/kv for `hetero_top37p5_k3v2` is **`53.14 B/kv`** (`53.1429` for `28L`: `10 * 84 + 18 * 36 = 1488 / 28`) on `1.5B` and **`54.67 B/kv`** (`54.6667` for `36L`: `14 * 84 + 22 * 36 = 1968 / 36`) on `3B`, even though the legacy summary key name is nominally `ppl_hetero_top37p5_54b`.
2. **`Qwen2.5-3B` `hetero_25_50_25_top` vs `uniform_k2v2` Wilcoxon vs Bootstrap (E52):** On `Qwen2.5-3B` alone (`N = 8` windows, `2/8` wins for `hetero_25_50_25_top`, `dNLL = +0.02326`, `dPPL = +0.1887`), the exact two-sided Wilcoxon signed-rank test gives **`p_wilc = 0.05469`** (`0.0546875`, slightly **above `0.05`** on `N = 8` alone; exact sign test `p_sign = 0.28906`), whereas the paired bootstrap gives **`p_boot = 0.001`** (`CI95 = [+0.00861, +0.03673]`, excluding zero). The receipt `verdict` field (`"B_BETTER"`) is explicitly defined by the paired bootstrap 95% CI excluding zero. Pooling both models (`N = 16` windows, `3/16` wins, `dNLL = +0.01795`, `CI95 = [+0.00979, +0.02633]`) yields exact Wilcoxon **`p_wilc = 0.00131`** (`0.001312255859375`), exact sign `p_sign = 0.02127`, and `p_boot = 0.0`.
3. **E51 4-Depth vs E52 6-Depth NIAH Grid Difference (`27/48` vs `21/48` on `k1v1_cn_g90`):** Both studies run `24` trials/model (`48` combined) with `cold_span = [4, 4031]`, but use different depth grids:
   - **E51** uses **`4` interior depths `[15%, 40%, 65%, 85%] x 6 seeds`** (needle span `[648, 3457]`), where `k1v1_cn_g90` (`36 B/kv`) scores **`27/48 (56.25%)`** (`14/24` on `1.5B`, `13/24` on `3B`).
   - **E52** uses **`6` depths including extreme boundaries `[5%, 23%, 41%, 59%, 77%, 95%] x 4 seeds`** (needle span `[251, 3854]`), where `uniform_k1v1_cn_g90` (`36 B/kv`) scores **`21/48 (43.75%)`** (`8/24` on `1.5B`, `13/24` on `3B`).
   Direct cross-study comparison of raw NIAH rates must account for this harder extreme-depth grid in E52.
4. **Excluded Untied FP16 Embeddings (`2,004.0 MiB`):** All Suite 3 live 32-layer runs are explicitly labeled `live_32l_synthetic_residency` (synthetic W4 weights and GPU-filled KV, omitting RoPE/MLP execution) and exclude untied Llama-3-8B FP16 `embed_tokens` (`1,002.0 MiB`) + `lm_head` (`1,002.0 MiB`) = **`2,004.0 MiB`**. Including both in FP16 yields `15,882.2 MiB` (E51 `768K`), `15,362.2 MiB` (E52 `512K`), and `16,642.2 MiB` (E52 `768K`) -- all exceeding the `15,360.0 MiB` T4 ceiling and requiring W4-quantized embeddings (`~532 MiB`) or CPU-resident embedding lookup.

## 4. Detailed Results Summary

### 4A. Zero-Calibration `sigma_perp` Layer Ranking (Identical in E51 & E52)

`sigma_perp = q_rms * k_mc_rms * sqrt(pi/2 - 1)` on a disjoint `1,024`-token warmup:
- `Qwen/Qwen2.5-1.5B-Instruct` (`28L`): min `1.1894`, mean `2.0816`, max `6.9271` (**`5.82x`**); `top25 = [0, 5, 6, 8, 13, 14, 15]` (`7/7` `tail64` overlap), `bot25 = [1, 2, 7, 17, 25, 26, 27]`.
- `Qwen/Qwen2.5-3B-Instruct` (`36L`): min `1.0786`, mean `1.7952`, max `5.0802` (**`4.71x`**); `top25 = [4, 5, 14, 15, 17, 19, 20, 24, 27]` (`8/9` `tail64` overlap), `bot25 = [1, 2, 7, 8, 29, 32, 33, 34, 35]`.

### 4B. E51 -- 4K Passkey NIAH (`4` Interior Depths x `6` Seeds) & 4K WikiText-2 PPL (`8` Windows = `2,048` Tokens)

| Arm | Exact `B/kv` (`1.5B` / `3B`) | `1.5B` NIAH / `3B` NIAH (Combined) | `1.5B` PPL / `3B` PPL (`s4r64`) |
|---|---:|---|---|
| `fp16_ref` | `512.0` | `24/24` / `24/24` (`48/48`) | `8.8182` / `7.7817` |
| `neg_ctrl_zero_cold` | `0.0` | `0/24` / `0/24` (`0/48`) | `15.4593` / `14.4454` |
| `k1v1_uip_raw` | `36.0` | `4/24` / `9/24` (`13/48`) | `21.5911` / `14.4428` |
| `k1v1_cn_g90` | `36.0` | `14/24` / `13/24` (`27/48`) | `12.6789` / `10.7332` |
| `hetero_bottom25_k3v2` | `48.0` | `14/24` / `23/24` (`37/48`) | `11.3357` / `9.2490` |
| `hetero_top25_k3v2` | `48.0` | `20/24` / `24/24` (`44/48`) | `11.2774` / `9.4428` |
| `hetero_top37p5_k3v2` (nominal `~54B`) | `53.14` / `54.67` | (PPL only) | `11.0303` / `9.2732` |
| `hetero_top50_k3v2` | `60.0` | `24/24` / `23/24` (`47/48`) | `10.4933` / `9.2321` |
| `uniform_k2v2` | `68.0` | `23/24` / `24/24` (`47/48`) | `9.2695` / `8.0201` |

E51 live 32L `768K` (`8L K3V2 + 24L K1V1-s_cn = 48.0 B/kv`, `9,216.0 MiB` KV vs `13,056.0 MiB` KV / `17,104.51 MiB` total OOM for `uniform_k2v2`): `13,878.19 MiB` NVML post-alloc (`1,481.81 MiB` free), `13,880.19 MiB` peak (`1,479.81 MiB` free), `155.42 ms` (`6.43 tok/s`, `62.18 GB/s`) at `M=1`, `316.75 ms` (`50.51 tok/s`, `30.51 GB/s`) at `M=16`.

### 4C. E52 -- `V2`-vs-`V1` Dissection, 4K Passkey NIAH (`6` Depths incl. Extremes x `4` Seeds) & 4K WikiText-2 PPL

| Arm | `B/kv` | `1.5B` NIAH / `3B` NIAH (Combined) | `1.5B` PPL / `3B` PPL (`s4r64`) |
|---|---:|---|---|
| `fp16_ref` | `512.0` | `24/24` / `24/24` (`48/48`) | `8.8182` / `7.7817` |
| `sanity_neg_ctrl_zero_cold` | `0.0` | `0/24` / `0/24` (`0/48`) | (NIAH only) |
| `uniform_k1v1_cn_g90` | `36.0` | `8/24` / `13/24` (`21/48`) | `12.6789` / `10.7332` |
| `uniform_k1v2_cn_g90` | `52.0` | `14/24` / `19/24` (`33/48`) | `11.2925` / `9.3914` |
| `hetero_64b_top25_k3v2_mid50_k2v2_bot25_k1v1` | `64.0` | `24/24` / `24/24` (`48/48`) | `9.8871` / `8.6864` |
| `hetero_50_50_bot` | `68.0` | `15/24` / `22/24` (`37/48`) | `10.3915` / `8.5585` |
| `hetero_50_50_top` | `68.0` | `24/24` / `24/24` (`48/48`) | `9.7145` / `8.4791` |
| `hetero_25_50_25_bot` | `68.0` | `24/24` / `22/24` (`46/48`) | `9.8884` / `8.2961` |
| `hetero_25_50_25_top` | `68.0` | `24/24` / `24/24` (`48/48`) | `9.3875` / `8.2088` |
| `uniform_k2v2` | `68.0` | `24/24` / `23/24` (`47/48`) | `9.2695` / `8.0201` |

E52 paired `ABCCBA` 32L `512K` (`8,704.0 MiB` KV, `13,358.19 MiB` NVML post-alloc across all 6 blocks):
- `uniform_k2v2`: `96.40 ms` (`10.37 tok/s`, `M=1`) / `209.37 ms` (`76.42 tok/s`, `M=16sp`).
- `hetero_25_50_25`: `101.01 ms` (`9.90 tok/s`, `+4.79%`) / `215.02 ms` (`74.41 tok/s`, `+2.70%`).
- `hetero_50_50`: `105.94 ms` (`9.44 tok/s`, `+9.90%`) / `220.57 ms` (`72.54 tok/s`, `+5.35%`).

E52 live 32L `768K` `uniform_k1v2_cn_g90` (`52.0 B/kv`, `9,984.0 MiB` KV): `14,638.19 MiB` NVML post-alloc (`721.81 MiB` free), `14,640.19 MiB` peak (`719.81 MiB` free), `152.08 ms` (`6.58 tok/s`, `68.84 GB/s`) at `M=1`, `329.26 ms` (`48.59 tok/s`, `31.80 GB/s`) at `M=16sp`.

## 5. Scope Limits & Honest Scientific Caveats

- **Zero watt credit & non-deployment scope:** `fleet_watt_credit_w: 0.0`, `speculative_watt_credit_w: 0.0`, `live_gpu_activation: false`. Offline validation certifies receipt integrity, zero-spill `sm_75` compilation, cross-receipt consistency, and the honest split scientific verdicts -- not production deployment approval.
- **When to use each scheme:** Use uniform `K2V2` (`68 B/kv`) whenever it fits VRAM and additive perplexity or `512K` latency is primary. For `768K` context capacity on 16 GB T4, use `48 B/kv` E51 `hetero_top25_k3v2` (`44/48` NIAH; `sigma_perp`-guided hetero) or `52 B/kv` E52 `uniform_k1v2_cn_g90` (`33/48` NIAH; uniform, **not** `sigma_perp`-guided hetero). For passkey retrieval margin at `<=512K` (`4K` measured), use `sigma_perp`-guided `top25` (`44/48`) or `hetero_64b` (`48/48`; at `768K` on a 16 GB T4, `64 B/kv` totals `16,336.51 MiB` even without excluded embeddings and exceeds `15,360.0 MiB`).
- **Context & model scope:** Real-LLM evaluations cover two `Qwen2.5` `D=128` models (`64` layers) at `4K` context (`8` WikiText-2 windows = `2,048` eval tokens, `24` Passkey NIAH trials/model) with `s4r64` hybrid windows; they do not directly measure `768K`-token real-LLM task accuracy or non-Qwen families.
- **Self-seal scope:** `receipt_sha256` proves internal canonical ASCII JSON consistency, not cryptographic GPU hardware attestation.
