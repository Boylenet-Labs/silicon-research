# Boylenet Labs — Silicon & Systems Research (Public Release)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

Self-contained, OPSEC-scrubbed public research release containing **six hardware & systems reproducibility bundles** (five positive/forensic bundles plus one preserved non-confirmed/disconfirmed hypothesis bundle), a cross-program research synthesis inventory, standalone Python reproducers/benchmarks, cryptographic SHA-256 verification manifests, and an automated pure-stdlib integrity & OPSEC test suite.

---

## Research Bundles

| # | Directory | Headline Finding & Scientific Integrity Status | Bundled Artifacts |
|---|---|---|---|
| **01** | [`01_turing_flash_attention_sm75/`](./01_turing_flash_attention_sm75/) | **Turing (`sm_75`) FlashAttention 4-Arm Attribution & Thermal Artifact Forensics:** Separates PyTorch `enable_gqa=True` `MATH` fallback (`~94%` of naive speedup ratio / `97.5%–97.7%` of latency reduction) from kernel gains (54-shape standard `statistics.median` `C/A_eff = 1.39145×` 2080 Ti / `1.80675×` T4); fixes silent `CUDAGraph` (`0/6 -> 6/6`), stream-race, and input-guard (`2/7 -> 7/7`) corruption; corrects passive Tesla T4 `S=8192` thermal throttling artifact **`10.89× -> 6.432×`** (`76` rejected trials -> `0` residual hot); discloses T4 fixed execution order, `T_q=1` decode/jitter, `S=512`, and `SwPowerCap` loss cases. | `5` JSON receipts (`p0a_2080ti`, `p0a_t4`, pre-cool archive, `cudagraph_and_guards`, `ptxas_compare`) |
| **02** | [`02_arrow_lake_triad_openvino_bugs/`](./02_arrow_lake_triad_openvino_bugs/) | **Arrow Lake-S Concurrent Triad & OpenVINO `2026.4.1` Silent Numerical Bugs:** Single-node (`v1.0`) and 3-node short-window (`v1.1`, `3×32 s`, `2.960×` embed / `3.003×` LLM — *must be read with Bundle 04*) CPU + Arc Vulkan + NPU `3720` benchmarks (`RAPL`-only disclosed); Linux reproduction of `openvino#40411` (`odd(b)` row clustering); root-cause proof & compact zero-download 67-line ONNX reproducer for `MatMulInteger int32->f16` `100% NaN` (`98,304` / `589,824` NaN). | `4` JSON receipts + `repro_openvino_matmul_int32_f16_nan.py` |
| **03** | [`03_usbc_blest_v2_mptcp_livelock/`](./03_usbc_blest_v2_mptcp_livelock/) | **Ubuntu `7.0.0-48` Core MPTCP `__mptcp_add_backlog()` Livelock & `usbc_blest_v2`:** Preserves the immutable `0.002 Gbps` `CLOSE-WAIT` negative control; separates the core MPTCP backlog livelock (fixed by `SO_RCVBUF=4 MiB` and upstream `mptcp_net-next@a7ba9265ff`) from 7 scheduler/ABI fixes; achieves `24/24` stall-free physical runs (`4.322 / 3.120 Gbps` in `v2_agg`, `+26.5% / +40.7%` vs `v1`) with strict separation from synthetic `netns` runs and explicit `1000Mb/s` `ethtool` correction. | `5` JSON receipts (`3` physical + `2` synthetic `netns`) |
| **04** | [`04_disconfirmed_triad_soak30/`](./04_disconfirmed_triad_soak30/) | **Non-Confirmed / Disconfirmed Claim (`QUALIFIED_OR_NOT_SUPPORTED`) — 3-Node Arrow Lake 30-Minute Soak (`H_D5_1`):** Short-window `3.0027×` (`repeat_scaling_sent_x`) drops below the `2.70×` target under steady-state `PL1 = 45 W` equilibrium (`2.6642×` unpaused-12, `2.5692×` steady-8 `45 W`, `1.7849×` whole-window 30-bucket at `65.0%` duty cycle; peak temp `67°C` unpaused / `68°C` 1 Hz / `69°C` polls). Formal **Erratum R1** voids the raw `1.8059×` LLM collapse (`28.14%` stream-bucket undercount; per-bucket recoveries `2.4479×–2.9822×` unpaused-12 / `2.7750×–2.8559×` steady-8, `3.3677×` active-only) and loaded `394.631 W` `idle_baseline` bug without altering the `QUALIFIED_OR_NOT_SUPPORTED` verdict. | `3` JSON receipts + `3` verbatim 1 Hz numeric telemetry JSONLs |
| **05** | [`05_colab_t4_sm75_roofline_kv_specdec/`](./05_colab_t4_sm75_roofline_kv_specdec/) | **Cloud Tesla T4 (`sm_75`) Roofline, Unfused Single-K Dequant Tax & Speculative Observed `gamma = 5` Optimum:** Real measured cloud T4 hardware receipt (`CUDA 13.0`, `PyTorch 2.14.1+cu130`, self-verifying SHA-256 `72538839...`) establishing `241.54 GB/s` GDDR6 bandwidth, `36.839 TFLOPS` peak / `23.898–24.441 TFLOPS` sustained FP16 GEMM (within `70 W` static TDP envelope, without live saturation polling), **`2.80×–3.09×` (INT8) / `6.28×–6.58×` (INT4)** unfused PyTorch single-K dequant latency tax (`sub_layers = 8` timed; `536.87 MB` K-only / `1,073.74 MB` K+V at `S=8192`, `-49.22% / -71.88%` VRAM), and speculative decoding observed optimum **`gamma = 5` (`2.353×` at `alpha = 0.80`, `+0.47%` over `gamma = 6`, `+0.9%` verify overhead)**. | `receipt_colab_t4_sm75.json` + `silicon_colab_gpu_bench.py` |
| **06** | [`06_colab_t4_triton_int4_splitk_energy/`](./06_colab_t4_triton_int4_splitk_energy/) | **Cloud Tesla T4 (`sm_75`) Fused Triton INT8 / Packed-INT4 Decode Kernels, Split-K 8-Head MHA FlashDecoding (`7.57×–7.80×`) & `-80.7%` Board Energy per Attention-Layer Call:** Three verbatim self-verifying cloud T4 receipts (`Triton 3.8.0`, `CUDA 13.0`; single-run, fixed-order sweeps) closing Bundle 05's unfused tax: fused Triton INT8 single-K dot reaches **`257.76 GB/s`** calculated effective BW (`3.62×–11.46×` vs FP16, `14.68×–21.50×` vs unfused; `4096³` GEMM `0.3453 TFLOPS/W`; eager Zipf MoE `2.00×`); group-32 Packed-INT4 (`-71.88%` VRAM) trails INT8 through `32K` with a single-run `65K` observation of **`1.181×` vs INT8** (`5.427×` vs FP16, `590.90 GB/s` FP16-equiv; cause unresolved, clocks unlogged); full K+V **8-head MHA (`Hq = Hk = Hv = 8`, 1:1 KV ratio — distinct from Bundle 01's 16:8 GQA)** `Split-K = 8` FlashDecoding achieves steady **`7.57×–7.80×`** vs FP16 SDPA (`32K`/`65K`, `517.1–523.4 GB/s` FP16-equiv; raw `15.467×` at `16K` flagged anomalous) and cuts live `nvidia-smi` GPU board energy at `65K` from `215.71 mJ` to **`41.59 mJ per attention-layer call` (`5.19×` lower, `-80.72%` Joules)** *(no FP16 Split-K Triton control arm; gains combine Split-K parallelism with quantization)*. | `3` JSON receipts + `3` Triton/PyTorch `.py` harnesses |

See [`STRETCH_F_RESEARCH_INVENTORY.md`](./STRETCH_F_RESEARCH_INVENTORY.md) for the cross-program engineering synthesis, upstream open-source patch matrix, historical `SM75` claim audit, and NUT USB HID / sandboxed validation lessons.

---

## Scientific Integrity, Redaction & Licensing Policy

- **Honest Disclosure of Negative Results & Confounders:** This release explicitly preserves and highlights non-confirmed/disconfirmed outcomes (`H_D5_1` `QUALIFIED_OR_NOT_SUPPORTED` in Bundle 04), thermal throttling artifacts (`10.89× -> 6.432×` in Bundle 01), hardware label corrections (`1000Mb/s` `ethtool` vs. frozen v1 header in Bundle 03), and on-package RAPL power-measurement boundaries (Bundles 02 & 04).
- **OPSEC Scrubbing & Facility-Telemetry Stripping:** Prior to public release, all private RFC1918 LAN IPs, partial host octets, local filesystem paths, personal usernames/handles, raw or reversible hardware service tags, private account balances, and facility electrical circuit identifiers were replaced with opaque logical lab node labels (`triad-node-01..03`, `gpu-workstation-01`, `gpu-worker-01..04`, `virt-host-01..04`, `nut-monitor-01`, `build-host-cpu-01`, `ups_unit_b`, `circuit_a/b`), and unrelated facility-wide rack-circuit and host-wattage telemetry was stripped from Bundle 04's `power_guard_pre`, `raw_repeat_phases[*].power_guard_pre`, and `soak30.power_guard_polls` blocks. Where receipts were sanitized (Bundles 01 and 04), both the bundled SHA-256 and the original private-archive SHA-256 are recorded in `BUNDLE_MANIFEST.json`, while 100% of measured benchmark throughput, Triad/GPU RAPL or board telemetry, temperature, and pause-trigger values remain untouched.
- **License (`Apache-2.0`):** All documentation, manifests, receipts, test suites, and benchmark/reproducer scripts in this repository are licensed under the verbatim [Apache License 2.0](./LICENSE) (with attribution in [NOTICE](./NOTICE)). Because upstream `ssiu/flash-attention-turing` does not carry a `LICENSE` file, Bundle 01 distributes **zero** third-party CUDA source code or compiled binaries.

---

## Offline Verification & Self-Tests

All integrity, OPSEC hygiene, manifest hash, and scientific-invariant checks use Python's standard library only (zero network access, zero GPU required):

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Run the automated OPSEC, receipt-integrity, and scientific-invariant test suite
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q

# 3. Lint and check formatting of all bundled Python code
ruff check --no-cache .
ruff format --no-cache --check .
```
