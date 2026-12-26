# Boylenet Labs — Public Research & Engineering Synthesis Inventory

> **Classification:** `PUBLIC_SYNTHESIS_INVENTORY` (`Apache-2.0`)  
> **Compiled (UTC):** `2026-12-25`  
> **Scope & Anonymization:** OPSEC-scrubbed public synthesis of Boylenet Labs silicon, systems, and kernel engineering research streams. All private RFC1918 LAN addresses, partial host octets, local filesystem paths, personal names/handles, raw or reversible hardware service tags, private account balances, facility electrical circuit details, and internal governance trails have been removed. All measured scientific metrics, hardware architecture names (Tesla T4 SM75, RTX 2080 Ti SM75, Arrow Lake-S, Intel Xeon 8164, NUT USB HID), parity results, and non-confirmed/disconfirmed outcomes are preserved intact.

---

## 1. Executive Summary & Public Research Bundle Crosswalk

This inventory maps the Boylenet Labs research portfolio and indexes the **seventeen self-contained public reproducibility bundles** distributed in this repository (sixteen evidence-backed hardware/kernel/cloud bundles + one preserved non-confirmed/disconfirmed-claim bundle):

| Bundle | Directory | Claim Status | Bundled Artifacts | Focus Area |
|---|---|---|---|---|
| **Bundle 01** | [`01_turing_flash_attention_sm75/`](./01_turing_flash_attention_sm75/) | `EVIDENCE_BACKED` *(with explicit loss cases & thermal correction `10.89× -> 6.432×`)* | `5` JSON receipts | Turing `sm_75` FlashAttention 4-arm attribution (`RTX 2080 Ti` & `Tesla T4`) |
| **Bundle 02** | [`02_arrow_lake_triad_openvino_bugs/`](./02_arrow_lake_triad_openvino_bugs/) | `EVIDENCE_BACKED` *(short-window `3×32 s` + OpenVINO `#40411` & `MatMulInteger` NaN; cross-ref Bundle 04)* | `4` JSON receipts + `1` `.py` repro | Arrow Lake-S CPU + Arc Vulkan + NPU `3720` Triad & OpenVINO `2026.4.1` bugs |
| **Bundle 03** | [`03_usbc_blest_v2_mptcp_livelock/`](./03_usbc_blest_v2_mptcp_livelock/) | `EVIDENCE_BACKED` *(physical `24/24` zero-stall + separated synthetic `netns`; `1000Mb/s` `ethtool` correction)* | `5` JSON receipts | Ubuntu `7.0.0-48` MPTCP `__mptcp_add_backlog()` livelock & `usbc_blest_v2` |
| **Bundle 04** | [`04_disconfirmed_triad_soak30/`](./04_disconfirmed_triad_soak30/) | **`QUALIFIED_OR_NOT_SUPPORTED`** *(`H_D5_1` `>=2.70×` not confirmed over 30-min `PL1=45 W` soak; Erratum R1)* | `3` JSON receipts + `3` 1 Hz JSONLs | 3-node Arrow Lake Triad 30-minute soak & formal Erratum R1 forensics |
| **Bundle 05** | [`05_colab_t4_sm75_roofline_kv_specdec/`](./05_colab_t4_sm75_roofline_kv_specdec/) | `MEASURED_CLOUD_HARDWARE` *(self-verifying SHA-256 receipt + harness)* | `1` JSON receipt + `1` `.py` bench | Cloud Tesla T4 (`sm_75`) roofline, unfused single-K dequant tax & observed `gamma=5` optimum |
| **Bundle 06** | [`06_colab_t4_triton_int4_splitk_energy/`](./06_colab_t4_triton_int4_splitk_energy/) | `MEASURED_CLOUD_HARDWARE` *(3 self-verifying SHA-256 receipts + 3 Triton/PyTorch harnesses; single-run fixed-order sweeps)* | `3` JSON receipts + `3` `.py` benches | Cloud Tesla T4 (`sm_75`) fused Triton INT8/INT4 single-K (`14.68×–21.50×` vs unfused), Split-K 8-head MHA (`7.57×–7.80×` steady `32K`/`65K`) & `-80.7%` board mJ per attention-layer call |
| **Bundle 07** | [`07_colab_t4_all_cuda_32k_dual_regime/`](./07_colab_t4_all_cuda_32k_dual_regime/) | `MEASURED_CLOUD_HARDWARE` *(4 self-verifying SHA-256 receipts + stdlib roofline analyzer; `M=16` regressions preserved)* | `4` JSON receipts + analyzer | Cloud Tesla T4 (`sm_75`) E31–E34 32K dual-regime W4A16 + INT8-KV layer, clock-normalized speedups & `M=16` ceiling |
| **Bundle 08** | [`08_colab_t4_e36_int8_unified_ptx_32k/`](./08_colab_t4_e36_int8_unified_ptx_32k/) | `MEASURED_CLOUD_HARDWARE` *(`60/60` primary `E36_WIN`; `240` blocks; self-verifying receipt + verbatim harness + validator)* | `1` JSON receipt + `1` `.py` harness + validator | Cloud Tesla T4 (`sm_75`) SILICON E36-INT8 unified PTX `mma.sync.m16n8k8` + `ldmatrix` 32K attention (`0` spills) |
| **Bundle 09** | [`09_colab_t4_fused_swiglu_qkv_e37_32k/`](./09_colab_t4_fused_swiglu_qkv_e37_32k/) | `MEASURED_CLOUD_HARDWARE` *(`90/90` paired `E37_WIN`; `240` blocks; `26/26` PTXAS + `18/18` runtime zero spills)* | `1` JSON receipt + `1` `.py` harness + validator | Cloud Tesla T4 (`sm_75`) SILICON E37 fused W4A16 SwiGLU/QKV/Proj+Res + CUDA FWHT128 32K (`344.7 tok/s` at `M=16`) |
| **Bundle 10** | [`10_colab_t4_fused_rmsnorm_64k_e38/`](./10_colab_t4_fused_rmsnorm_64k_e38/) | `MEASURED_CLOUD_HARDWARE` *(`E38_PARTIAL_OR_PARITY`; `75/75` rival wins, `0` losses vs E37; `39/39` PTXAS + `31/31` runtime zero spills)* | `1` JSON receipt + `1` `.py` harness + validator | Cloud Tesla T4 (`sm_75`) SILICON E38 fused RMSNorm + 64K scaling (`23.5–231.6 tok/s`, `15.685×` M=1 in `7.41 GiB`) |
| **Bundle 11** | [`11_colab_t4_signfwht_int4_kv_128k_e39/`](./11_colab_t4_signfwht_int4_kv_128k_e39/) | `MEASURED_CLOUD_HARDWARE` *(`E39_K4V4_FULL_WIN`; `30/30` layer & `28/30` attn `WIN` vs E38, `90/90` vs FP16; `46/46` PTXAS + `30/30` runtime zero spills; empirically observed `~0.995` 4-bit V ceiling)* | `1` JSON receipt + `1` `.py` harness + validator | Cloud Tesla T4 (`sm_75`) SILICON E39 SignFWHT128 `K8V4` / `K4V4` INT4 KV + 128K decode (`23.1–200.5 tok/s` in `7.602 GiB` = `50.68%` of `15,360 MiB` VRAM; `8/8` deq `rel_l2 <= 0.000327`; top-8 mass `83.7–88.7%` 64K / `73.2–80.7%` 128K) |
| **Bundle 12** | [`12_colab_t4_k4v6_kv_256k_e40/`](./12_colab_t4_k4v6_kv_256k_e40/) | `MEASURED_CLOUD_HARDWARE` *(`E40_K4V6_NEAR_LOSSLESS_256K_BREAKTHROUGH`; `30/30` attn & `28/30` layer `WIN` vs E38 — `15` unique configs × `2` timing metrics `wall_ms` & `event_ms` from the same blocks; `61/61` PTXAS + `36/36` runtime zero spills; empirically observed `LM4-g32` ceiling/slowdown, no MIO counters; `run_32l` synthetic-residency; analytical E38 OOM)* | `1` JSON receipt + `1` `.py` harness + validator | Cloud Tesla T4 (`sm_75`) SILICON E40 `K4V6` contiguous `4+2` `lop3.b32` near-lossless KV + live 32L 256K synthetic-residency decode (`14,788.2 / 15,360 MiB` NVML vs `15,095.1 MiB` usable; excludes `2,004 MiB` FP16 embed/LM head; `12/12` deq `rel_l2 <= 0.000327`, `max_abs_err <= 0.000995`) |
| **Bundle 13** | [`13_colab_t4_sub3bit_kv_512k_e41/`](./13_colab_t4_sub3bit_kv_512k_e41/) | `MEASURED_CLOUD_HARDWARE` *(`E41_512K_SUB3BIT_FRONTIER_BREAKTHROUGH`; `240/240` headline `WIN` = `120` unique configs × `2` timing metrics `wall_ms` & `event_ms` from the same blocks, not independent replicates; `60/60` direct `WIN` = `30` unique configs × `2` metrics; `65/65` PTXAS [`e37=5, e38=10, e39=7, e40=7, e41=35` + `1` global `reduce_splitk_attn_fp16_kernel`] + `36/36` runtime zero spills; MMSE norm `cos(θ)` / aligned-logit `cos²(θ)`, `1/ρ` isotropic tradeoff; `run_32l` synthetic-residency; analytical OOMs)* | `1` JSON receipt + `1` `.py` harness + validator | Cloud Tesla T4 (`sm_75`) SILICON E41 `K2V3`/`K2V2` sub-3-bit unbiased-IP KV + live 32L `512K` synthetic-residency decode (`M=1` `8.57`/`9.51 tok/s` projected 32L (1 layer × 32, without RoPE or KV append), `9.35`/`10.20 tok/s` live 32L synthetic-residency; `M=16` shared-prefix `65.60`/`68.21 tok/s` projected 32L (1 layer × 32, without RoPE or KV append), `72.49`/`79.84 tok/s` live 32L synthetic-residency; `14,786.2`/`12,746.2 MiB` NVML vs `15,360` total / `15,095.1` usable; excludes `2,004 MiB` FP16 embed/LM head; `16/16` deq `rel_l2 <= 0.000327`, `max_abs_err <= 0.000995`; prior art: EDEN ICML 2022, RaBitQ SIGMOD 2024, RaBitQCache ICML 2026, TurboQuant 2025) |
| **Bundle 14** | [`14_colab_t4_1bit_1m_kv_e42/`](./14_colab_t4_1bit_1m_kv_e42/) | `MEASURED_CLOUD_HARDWARE` *(`status: OK`; `20/20` PTXAS zero-spill `sm_75` kernels; `zero_host_swap_verified: true`; live 1M Layer-0 fused WMMA/POPC-WMMA/hybrid `max_abs_err <= 7.57791e-08`, naive/LUT-SIMT `max_abs_err <= 4.54485e-07` and `u32` pack/unpack `0` bit errors at `n_cold = 4,096`, W4-g128 GEMV `2.86102e-06` on `512×4096` matrix; non-DRAM-bandwidth-bound `12.19%–14.32%` of T4 `320 GB/s` peak, no hardware profiler counters collected; honest real-LLM 1-bit noise floor disclosed)* | `1` JSON receipt + `1` `.py` harness + validator | Cloud Tesla T4 (`sm_75`) SILICON E42 physical live `1,048,576`-token (`1M`) 32-layer Llama-3-8B GQA cache (`13,812.43 MiB` resident tensors = `9,216.0` cold 1-bit + `512.0` hot 4K FP16 + `3,536.51` W4 weights + `532.31` W4 embed/LM + `15.61` scratch, plus `8.19 MiB` PyTorch baseline = `13,820.6 MiB` PyTorch alloc; `nvidia-smi` `13,973.0 / 15,360.0 MiB`, `pynvml` `14,420.2 / 15,360.0 MiB`, `cudaMemGetInfo` `14,912.7 MiB` usable pool, identical `939.8 MiB` free, `447.3 MiB` driver/ECC reserve; FP16 untied embed/LM `2,004 MiB` would exceed usable VRAM); projected `1L×32` `4.74`/`4.25 tok/s` vs live 32L synthetic-residency `4.04 tok/s` `popc` / `3.19 tok/s` `popc+W4` (`M=1`, `M=4/8/16` shared-prefix); live 1M CUDA needle rescue `cold_mass 0.9941 vs 0.0169`; real `Qwen2.5-1.5B` (`use_mc=True` on L2/const/UIP) 4K cold Passkey `6/20 vs 0/20` L2 (`20/20` FP16) & WikiText-2 PPL `12.071 vs 10.3296` L2 (`8.3287` FP16; `(π/2)² ≈ 2.467×` orthogonal logit variance inflation relative to L2, `π/2` relative to FP16 with FP16 queries); prior art: EDEN ICML 2022, RaBitQ SIGMOD 2024, RaBitQCache ICML 2026, TurboQuant 2025 |
| **Bundle 15** | [`15_colab_t4_real_llm_kv_e43_e43b/`](./15_colab_t4_real_llm_kv_e43_e43b/) | `MEASURED_CLOUD_HARDWARE` *(`status: OK` for both E43 and E43b; PyTorch FP16-simulated KV quantization via bit-exact `uint8` pack/unpack `0` int error after FP16 prefill, not custom CUDA kernel latency; `fleet_watt_credit_w: 0.0`; honest 1-bit `K1V1` negative result and `MMSE × 1.1348` decomposition disclosed)* | `2` JSON receipts (`E43` + `E43b`) + validator | Cloud Tesla T4 (`sm_75`) SILICON E43 + E43b real pretrained `Qwen/Qwen2.5-1.5B-Instruct` (`989aa798...`) & `Salesforce/wikitext` (`b08601e0...`) validation: Layer-0 `k_proj.bias` (`821.164`) & softmax-invariant `K - mu_k` collapse (`41.7223×` `‖k_mc‖` norm reduction, `85.46×–377.10×` 4K `raw/mc` KL reduction); kurtosis collapse (`10.68 → 2.85` `k_raw`, `5.88 → 2.90` `v`); `4.554×` matched 4-bit rotation `ΔPPL` win; byte-iso `84 B/kv` `K3V2_uip` beats `K2V3_uip` (`7.50487` vs `7.58865` PPL, `0.018081` vs `0.034612` KL, `100/100` Passkey NIAH vs `K2V2_l2` `98/100` / `K2V2_uip` `100/100`); honest 1-bit `K1V1_l2` `0/100` NIAH & `K1V1_uip` `15/100` NIAH (`p = 6.10352e-05` vs `l2`) with WikiText-2 PPL regression (`14.0948` vs `12.4966`, `p = 0.0038`); E43 receipt applies one `\u002e` JSON escape to a non-IP preview token preserving exact parsed JSON and canonical `receipt_sha256` |
| **Bundle 16** | [`16_colab_t4_multifamily_kv_e44_e45_e46/`](./16_colab_t4_multifamily_kv_e44_e45_e46/) | `MEASURED_CLOUD_HARDWARE` *(`status: OK` for E44, E45, and E46; 100% byte-identical live T4 receipts; PyTorch FP16-simulated KV quantization via bit-exact `uint8` pack/unpack `0` int error after FP16 prefill, not custom CUDA kernel latency; `fleet_watt_credit_w: 0.0`; honest E46 `D=64` 1-bit explosion, E45 `12/60` 1-bit collapse, and E45 `s4r64` NLL CI crossing zero disclosed)* | `3` verbatim JSON receipts (`E44` + `E45` + `E46`) + validator | Cloud Tesla T4 (`sm_75`) SILICON E44 + E45 + E46 multi-family real-LLM architectural factorial (`unsloth/Llama-3.2-3B-Instruct` `D=128` `H_kv=8`, `Qwen/Qwen2.5-3B-Instruct` `D=128` `H_kv=2`, `unsloth/Llama-3.2-1B-Instruct` `D=64` `H_kv=8`): E45 Layer-0 `k_proj.bias = 245.448` (`11.15×` RMS collapse) & softmax-invariant `K - mu_k` cutting uncentered 4-bit KL **`87.84×`** (`s0r0`) / **`137.69×`** (`s4r64`, `16/16` windows, `p = 0.0`), plus `1.09×–1.53×` KL reduction on bias-free Llama models; byte-iso `K3V2_uip` (`84 B/kv` `D=128`, `44 B/kv` `D=64`) hits **`60/60` (`100%`)** Passkey NIAH and beats `K2V3_uip` on PPL & KL (`1.54× / 1.63× / 3.14×` UIP KL, `2.95× / 2.70× / 3.29×` MMSE/L2 KL) across all three models; honest 1-bit `K1V1` negative results (`k1v1_l2` `0/60` across all three; `k1v1_uip` `53/60` E44, `12/60` E45, and catastrophic `D=64` E46 PPL explosion `k1v1_uip = 115.965` / `k1v1_l2_c = 120.341` vs `k1v1_l2 = 19.5786`, `3/60` NIAH, McNemar `p = 0.25`) |
| **Bundle 17** | [`17_colab_t4_k3v2_512k_sm75_e47/`](./17_colab_t4_k3v2_512k_sm75_e47/) | `MEASURED_CLOUD_HARDWARE` *(`E47_K3V2_SM75_512K_VERIFIED`; `status: COMPLETE`; `simulation_only: false`; 100% byte-identical live T4 receipt; `50/50` PTXAS + `40/40` runtime zero spills; `fleet_watt_credit_w: 0.0`; sequential Suite 2b `85°C` / `616.8 MHz` thermal throttling on `K2V3`, excluded `2,004.0 MiB` FP16 embeddings, synthetic Suite 2a/2b payloads, and honest Suite 3 `L0` cosine/MSE nuance disclosed)* | `1` verbatim JSON receipt + validator | Cloud Tesla T4 (`sm_75`) SILICON E47 compiled symmetric `2+1`-bitplane `K3V2` (`50 B` 3-bit UIP K + `34 B` 2-bit L2 V = `84 B/kv`, `10.500 GiB` @ 32L `512K`, byte-iso with `E41` `K2V3`): `50/50` PTXAS + `40/40` runtime zero spills, `6/6` dequantized-FP32 numerical parity (`cos = 1.0`, `max_abs_err <= 0.000617`, exact max `0.000616312`; `q_rot` `max_abs_err = 0.0003824234`), `20/20` negative controls rejected (`corrupt_k3_bitplane2_only` `cos = 0.3317–0.3685`), **`16/16`** paired ABBA median-time wins vs `K2V3` (`+1.55%` to `+5.45%`, `1` clock-matched `abs(Δclk) <= 10 MHz` and `2` lower-clock `Δclk < -10 MHz` on median; **`13/16`** mean/wall/event wins reversing on those 3 matched/lower-clock cells: `layer 256k M1` wall `0.9556×`, `layer 512k M1` wall `0.9750×`, `layer 512k M16` wall `0.9506×`), identical live 32L `512K` VRAM parity (`14,784.19 / 15,360.0 MiB` NVML, `575.81 MiB` free), and **`480`** real `Qwen/Qwen2.5-1.5B-Instruct` heads through compiled `sm_75` CUDA matching Python FP32 simulator to `cos >= 0.9999995` (`s0r0`) / `1.0` (`s4r64`) with **`3.72×` / `4.37×`** lower Softmax KL (`40/40` wins in both regimes) |

---

## 2. Research Paper Portfolio & Retraction Discipline

### 2.1 Active Research Tracks (Offline Designs & Staged Studies)

| Track | Title / Focus | Experimental Design Scope | Methodological Status & Open Requirements |
|---|---|---|---|
| **Paper 1** | *Prefill–Decode Disaggregation & Heterogeneous Fabric (`C1–C6`)* | `C1` logical P/D role-reversal matrix (`144` runs; physical GPU slot swap decoupled to a later swap phase), `C2a/C2b` transport ablation (`25GbE` RoCEv2 / USB-C), `C3` prefix-reuse crossover, `C4–C6` asymmetric P:D & external engine parity (`vLLM`/`SGLang`/`llama.cpp`). Core tier = `812` runs (`716` recommended alt); expanded = `1,684` runs. | Offline preregistration, Williams crossover design, planner, and discrete-event simulator replications (`DistServe` `315/315` SimPy & `SplitwiseSim` `72/72` DES — strictly `SIMULATOR_ONLY`). Silicon causality remains `NON_IDENTIFIABLE` without physical slot swap. |
| **Paper 2** | *Hybrid GPU + DDR4 MoE Offloading & ISA Effects (`T3-1..T3-4`)* | `T3-1` baseline diagnostic & token-14 logit-margin parity lock; `T3-2` hybrid MoE matrix (`3` models × `4` VRAM × `x16/x8` × NUMA); `T3-3` bare-metal **Intel Xeon 8164** AVX2 vs. AVX-512 causal proof (`perf` + `MSR_IA32_APERF`/`MPERF`); `T3-4` optional cloud Ice Lake / Sapphire Rapids validation. | Offline `moe_trace_simulator.py` and experimental protocol archived; speculative `101.75 tok/s` MoE projection explicitly excluded from confirmatory claims. |
| **Paper 3** | *Passive-GPU Thermal Identifiability & Multi-Boundary Energy Accounting (`T2-1..T2-4`)* | `T2-1` `>=900 s` multi-step thermal excitation identifiability (`κ(J_rel) < 100`); `T2-2` passive Tesla T4 (`gpu-worker-02`) `<=78°C` duty-cycle sweep; `T2-3` tight `B1–B4` energy instrumentation (`CLOCK_MONOTONIC_RAW` `energy_uj` wraparound bracketer, fan-PWM audit); `T2-4` cooldown-paced rematch (following earlier `88°C` / `85°C` thermal aborts). | Offline `energy_boundary_science.py` and `thermal_identifiability.py` archived. Prior informal `$15` baffle (`CF7`) and `+52.43%` headline explicitly **WITHDRAWN**. |
| **Paper 4** | *Hardware-Aware Performance per Watt Across Heterogeneous Enterprise and Consumer Systems* | Disjoint namespace with zero overlap from Papers 1–3; preregistered `2³` factorial (`T` policy × `P` placement × `K` kernel) within an eligible cohort; confidence interval is the sole confirmatory claim; null/negative results (`H2, H3, H7, H8`) retained as primary findings. | Design baseline only. Blocked on per-host calibrated AC wall-meter ground truth (`D10`): on-package RAPL (`pkg`/`psys`) and statistical covariance models generate hypotheses only and cannot substitute for calibrated disjoint AC metering. |

### 2.2 Consolidated Monograph (`PUB05 R4`) & Retraction Integrity
- **Artifact Reproducibility:** The consolidated internal monograph (`PUB05 R4`) pairs a standalone `40`-file `executable_artifact/` (`39/39` `SHA256SUMS.txt` verified, deterministic CPU replay across `19` outputs, `14/14` isolated tests passing with host home directory hidden).
- **Retraction Integrity:** `PUB05 R4` formally withdraws **`14` unsupported or superseded claims** from earlier drafts; older ledgers that predate `R4` reconciliation must not be cited without applying those retractions.

---

## 3. Upstream Open-Source Engineering Queue (`20` Tracked Items)

Summary of tracked upstream open-source bug fixes, patches, and validation reports across systems libraries, kernel subsystems, and inference runtimes:

| Category | ID | Upstream Target | Status | Technical Summary & Remaining Gate |
|---|---|---|---|---|
| **Validation** | `VAL-U3-01` | `OpenMathLib/OpenBLAS#6375` | `POSTED` | `12/12` fork repro passed; CI `115/115` green (do not duplicate). |
| **Patch** | `PATCH-U1-02` | `open-mpi/hwloc#845` (cgroup v2 `/../` escape) | `STAGED` | `9/9` cgroup tests pass; awaits maintainer review + DCO `Signed-off-by`. |
| **Patch** | `PATCH-U4-01` | `OpenMathLib/OpenBLAS#6302` (OpenMP `zgemm3m`/`cgemm3m` hang) | `STAGED` | `60/60` pass; awaits maintainer review and test/contributor decision. |
| **Patch** | `PATCH-U1-01` | `networkupstools/nut#3955` (reset `upsd` globals) | `DEFERRED` | Needs `make distcheck-light`, `NEWS.adoc`, and upstream maintainer engagement. |
| **Patch** | `PATCH-U1-03` | `open-mpi/hwloc#847` (`--cpukinds-legend`) | `COHORT_2` | Larger GUI diff (`+97/-6`), sequenced after `#845`. |
| **Patch** | `PATCH-U1-04` | `numactl/numactl#293` follow-up refactor | `SUPERSEDED` | `#293` landed; upstream maintainer confirmed existing copy is acceptable. |
| **Patch** | `PATCH-U1-05` | `esnet/iperf#2122` (flush pending interval) | `DEFERRED` | Needs rebuild/retest on latest HEAD (`21b735e9`). |
| **Patch** | `PATCH-U1-06` | `esnet/iperf#2123` (per-stream `stats_lock`) | `COHORT_2` | Coordinate ordering with `#2124` and `#2120`. |
| **Patch** | `PATCH-U1-07` | `esnet/iperf#2124` (UDP byte/packet accounting) | `COHORT_2` | Stacked on `#2123`. |
| **Patch** | `PATCH-U1-08` | `openucx/ucx#12307` (UD `max_sge` negotiation) | `NEEDS_BUILD` | Blocked locally by absent `libibverbs-dev` headers. |
| **Patch** | `PATCH-U2-01` | `OpenMathLib/OpenBLAS#6261` (tall-skinny SYRK) | `DEFERRED` | Known `DSWITCH_RATIO` defect + upstream drift in `setparam-ref.c`/`param.h`. |
| **Patch** | `PATCH-U2-02` | `networkupstools/nut#3931` (monotonic clock guard) | `NEEDS_BUILD` | Re-check vs. `#3708`; blocked locally by absent `libusb-1.0-dev` headers. |
| **Validation** | `VAL-U3-02` | `OpenMathLib/OpenBLAS#6373` (validation comment) | `COHORT_2` | Live CI count `116/116`; paced behind `VAL-U3-01`. |
| **Validation** | `VAL-U3-03` | `esnet/iperf#2144` (validation comment) | `DEFERRED` | CI `9/9` green; awaiting upstream review activity. |
| **Validation** | `VAL-U3-04` | `esnet/iperf#2125` (validation comment) | `COHORT_2` | Paced at 1 comment per repository. |
| **Patch** | `PATCH-U4-02` | `esnet/iperf#2120` (UDP stats data races) | `NEEDS_REBASE` | Conflicts with `#2123` and `#2124`. |
| **Patch** | `PATCH-U4-03` | `open-mpi/hwloc#762` (CPU-less NUMA placement) | `COHORT_2` | Sequenced behind `#845`. |
| **Patch** | `PATCH-U4-04` | `multipath-tcp/mptcp_net-next#626` (atomic RCU reads) | `DEFERRED` | Already assigned upstream; mailing-list workflow. |
| **Patch** | `PATCH-U4-05` | `gregkh/usb` (`usb-next`) `BZ-222348` `0001` | `KERNEL_SERIES` | Mailing-list submission; requires DCO `Signed-off-by` + `KASAN`/`KCSAN`. |
| **Patch** | `PATCH-U4-06` | `gregkh/usb` (`usb-next`) `xhci-dbc` `max_burst` `0002` | `KERNEL_SERIES` | Stacked on `0001`; same kernel mailing-list gates. |

*Previously Landed / Adjacent Status:* `4` upstream PRs merged (`numactl#293/#294`, `hwloc#887/#888`); `xbyak#282` closed cleanly; `openvinotoolkit/openvino` `MatMulInteger int32->f16` bug report & compact 67-line standalone reproducer are documented in **Bundle 02**.

---

## 4. Offline Systems Synthesis (`E1–E8` — Zero Speculative Watt Credit)

Our offline systems synthesis (`Project SILICON v3.2`, `105/105` offline unit tests) enforces a **zero-speculative-credit invariant**: every efficiency mechanism remains a hypothesis (`HYP`) with `0 W` claimed credit until validated under calibrated disjoint AC wall metering (`>=24` independent pairs, UCB gross AC `J/unit <= 0.85`, LCB throughput `>= 1.00`, separate marginal-Joule veto `<= 0`):

| ID | Workstream | Adjudicated Direction | Key Verified Findings & Constraints |
|---|---|---|---|
| **`E1`** | NPU embedding/rerank path (`[1,4,8,16]×256` static batching) | Fix adapters offline; gate batching behind parity | Defer batching behind `cos >= 0.9999` vs. `B=1` parity gate (motivated by `openvino#40411` in Bundle 02). |
| **`E2`** | GPU gateway slot & thermal admission controller | Highest priority (offline replay) | Fixes `% 4` slot-ID hash mismatch on 2-slot layouts, whole-RPC-graph worst-peer thermal veto, and fail-closed stale telemetry handling. |
| **`E3`** | Tesla T4 phase-aware dynamic power control | Retired absent telemetry census | Prefill and decode coexist under continuous batching and conflict with fixed thermal-safety power ceilings (`60 W` re-assertion). |
| **`E4`** | Compact desktop energy policy & idle residency | Re-scoped to future hardware | Simulated `45 W` all-core capping loses `17.8%` throughput; `65/90 W` cuts simulated p95 temp `97.7 -> 85.7°C` for `-0.5%`, clearing only `0.172` of outlier draws below `85°C`. Deep PC8 residency hunt retired. |
| **`E5`** | Workload placement (`E5a`) & `sched_ext` prototype (`E5b`) | `E5a` placement labels; `E5b` replay-only | `E5a`: prefer Arrow Lake SFF nodes over compact legacy nodes and exclude permanently thermal-throttled (`800 MHz` PROCHOT) units. `E5b`: custom `sched_ext` prototype (`1,209` LOC) sets `SCX_OPS_ENQ_LAST` only (`SCX_OPS_SWITCH_PARTIAL` absent) and must isolate routing daemons (`ospfd`/`bfdd`/`zebra*`) before any live test. |
| **`E6`** | Shadow fleet telemetry validation | Shadow-only (`0 W` credit) | Emits read-only comparison records with zero live actuators. |
| **`E7`** | Self-load admission gate & telemetry source separation | Offline fixtures | Keeps Redfish, textfile, and consumed power telemetry strictly separated rather than conflating uncalibrated rails. |
| **`E8`** | Read-only censuses & meter planning | Offline/RO planning only | Statistical covariance models (NNLS) produce wiring hypotheses and metering plans only — never ground-truth AC validation. |

*Explicitly Retired Claims:* Unvalidated power-capping ("cap power and go equal/faster"), `<50 ms` load-shed targets when telemetry polling is `10–15 s`, disabling ECC or switching to unverified open kernel modules for power savings, and counting scenario board-boundary deltas (`20 W/card`) as verified causal AC savings.

---

## 5. Historical Turing `SM75` Claim Audit (`v2.0` Claims Returned `FOUND NONE`)

A bounded forensic audit across historical internal logs and benchmark summaries established that **five previously circulated informal `v2.0` Turing `sm_75` speedup claims could not be matched to any raw receipt (`FOUND NONE`)** (`41` non-null FA speedup fields across `42` rows + `20` QSA fields across `20` rows; positive controls confirmed `1.90×`, `1.36×`, `12.25×`, `12.29×`):

| Historical Informal Claim | Raw Receipt Match | Forensic Audit Finding / Positive Control |
|---|---|---|
| `T4 attention S4096 3.40×` | **`FOUND NONE`** | Benchmark table `B1 D128 causal` gives `1.90×` vs. efficient SDPA (`32.67×` vs. MATH, `1.062×` vs. upstream); `D256` legacy row `15.43×`. |
| `Sparse-QSA 2048 7.54×` | **`FOUND NONE`** | Row `tq2048` actually ran `seq_len=16384` (`12.25×` vs. Triton); zero `seq_len=2048` rows exist among 20 rows. |
| `Sparse-QSA 4096 6.71×` | **`FOUND NONE`** | Table gives T4 `D256` 75%-sparse `12.29×` FP16 / `13.91×` K8V5 (error `null`) vs. Triton; `52.12×` is dense `S1024`. |
| `FlashInfer FP8 KV 5.41×` | **`FOUND NONE`** | FlashInfer `E5M2` **FAILED** on both Turing devices (`5.41` in an unrelated row was Gemma Vulkan `tok/s`). |
| `RTX 2080 Ti attention S4096 3.60×` | **`FOUND NONE`** | Kernel `B1 D128 causal` gives `1.36×` vs. efficient SDPA (`1.032×` vs. upstream); E2E `Qwen3-1.7B` `S=4096` `C/A_sdpa` (vs. `MATH` fallback) in Bundle 01 is **`3.6082×`** (`1.0611×` vs. `A_sdpa_eff`) — classic denominator conflation. |

**Resolution in This Release:** Rather than repeating unverified historical summaries, **Bundle 01** ships the exact 4-arm Turing FlashAttention receipts (with thermal purity correction `10.89× -> 6.432×`), **Bundle 05** adds a self-verifying cloud Tesla T4 (`sm_75`) roofline receipt characterizing GDDR6 bandwidth (`241.54 GB/s`), unfused single-K dequantization tax (`2.80×–6.58×`), and speculative decoding observed optimum (`gamma = 5` at `alpha = 0.80` -> `2.353×`), and **Bundle 06** closes the loop with three verbatim cloud T4 Triton `3.8.0` receipts (single-run, fixed-order sweeps) demonstrating fused INT8 single-K (`257.76 GB/s` calculated effective BW, `14.68×–21.50×` vs unfused), Packed-INT4 single-K (`-71.88%` VRAM; single-run `65K` observation `1.181×` vs INT8, `590.90 GB/s` FP16-equiv, cause unresolved because clocks were not logged), full K+V Split-K **8-head MHA (`Hq = Hk = Hv = 8`, 1:1 KV ratio — distinct from Bundle 01's 16:8 GQA)** FlashDecoding (`7.57×–7.80×` steady at `32K`/`65K`, `523.4 GB/s` FP16-equiv at `65K`; raw `15.467×` at `16K` flagged anomalous), and `-80.72%` live GPU board energy (`41.59` vs `215.71 mJ per attention-layer call`; combining Split-K parallelism with quantization, as no FP16 Split-K Triton control arm was run).

---

## 6. NUT USB HID Power Telemetry & Upstream Bug Triage

Experience instrumenting multi-UPS lab telemetry with **NUT (`2.8.4`)** over **USB HID** surfaced two distinct upstream driver/protocol failure modes worth documenting for systems researchers:

1. **Direct-Wattage vs. Load-Percentage Telemetry Asymmetry:** Across heterogeneous USB HID UPS units, only a subset exposes direct `realpower` (watts), while others expose only percentage load and nominal VA/watt rating, and some units lack USB telemetry ports altogether. Mixing uncalibrated percentage estimates with direct wattage counters breaks host-level energy attribution.
2. **Quarantined USB HID Driver Anomalies (Tracked Upstream):**
   - **Sentinel Runtime & `2.2 V` LP64 Scaling Anomaly (`networkupstools/nut#3556`):** One USB HID UPS unit reported a sentinel runtime (`125,040 s`) and `2.2 V` LP64 scaling bug, requiring quarantine from automated safety loops until raw own-unit USB HID report descriptors are captured and verified.
   - **22-Character Serial Truncation (`networkupstools/nut#3857`):** Upstream `2.8.5+` fixed-size `static char buf[20]` serial buffer truncation can silently clip 22-character USB HID serial strings, causing USB re-enumeration drift when pinning multiple UPS units by serial.

---

## 7. Cloud GPU Benchmarking & Settlement-Lag Caveats

Direct cloud GPU measurement (**Bundles 05 & 06**: measured cloud NVIDIA Tesla T4 `sm_75`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Triton `3.8.0`) validates local Turing findings on independent cloud hardware while exposing operational measurement caveats for cloud-billing telemetry:

- **Compute-Unit Settlement Lag:** Short-window CLI queries (`~20 s` post-session) can underreport cloud compute-unit consumption by `~70%` (`0.3425` delta vs. `1.1499` settled units on higher-tier accelerators) before asynchronous settlement completes.
- **Stale Telemetry Fail-Closed Rule:** Local lease watchdogs and CLI accounting caches with short TTLs (`300 s`) must fail closed rather than assume zero spend when telemetry lags.

---

## 8. Sandboxed Offline Validation & Database Recovery Lessons

Independent offline validation and database restore rehearsals established two transferable engineering invariants:

1. **Mandatory `bwrap` Isolation on Mirrored-Network WSL2 Hosts:** On WSL2 systems configured with `networkingMode=mirrored` and `hostAddressLoopback=true` that retain ambient user SSH/cloud credentials under the host home and mounted Windows filesystem, **bare `env -i` and bare `unshare -rn` are insufficient** for hermetic artifact replay. Every offline validation run should execute inside:
   ```bash
   bwrap --unshare-all --unshare-net --die-with-parent --new-session --clearenv ...
   ```
   (`bwrap 0.11.1` isolates user home, host filesystem mounts, resolver files, and `WSL_INTEROP`, returning `ENETUNREACH (101)` on outbound network attempts.)
2. **SQLite `PRAGMA integrity_check` Blind Spot:** Online read-only SQLite backups verified `4/4` restore parity (`PRAGMA integrity_check = ['ok']`, `0` FK violations), yet a pre-existing FTS5 index row-count drift (`13` vs. `10`) went undetected by both `PRAGMA integrity_check` and standard FTS5 integrity checks — demonstrating that database-level restore checks do not guarantee application-level index parity.

---

## 9. Open Methodological & Instrumentation Gaps

1. **Per-Host Calibrated AC Wall Metering (`D10`):** On-package Intel RAPL (`pkg`/`psys`) and coarse UPS load percentages cannot substitute for calibrated per-host AC wall meters in publication-grade energy efficiency claims (applies to Bundles 02 and 04 and Paper 4).
2. **Phase-Aligned Steady-State Baselines:** As proven by Bundle 04 (`QUALIFIED_OR_NOT_SUPPORTED`), comparing a steady-state `45 W` `PL1` multi-node soak against a `58 W` turbo-carryover 1-node baseline conflates horizontal scaling with Intel's short-vs-long `PL1` power trajectory.
3. **Unlicensed Third-Party Upstream Code:** Bundle 01 omits patched CUDA extension source/binaries because upstream `ssiu/flash-attention-turing` lacks a `LICENSE` file.
4. **Offline Build Header Coverage:** Upstream patches for `openucx/ucx` (`libibverbs-dev`) and `networkupstools/nut` (`libusb-1.0-dev`) require dedicated build containers with full development headers before submission.
