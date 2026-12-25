# Bundle 04 — Reproducibility Guide: `QUALIFIED_OR_NOT_SUPPORTED` Outcome for `H_D5_1` (3-Node Arrow Lake Triad 30-Minute Soak) & Erratum R1 Forensics

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Canonical Receipt Verdict:** **`QUALIFIED_OR_NOT_SUPPORTED`** *(fails to confirm / disconfirms `H_D5_1` `threshold_scaling_x = 2.70` across evaluated soak denominators)*  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Companion Erratum & Threats to Validity:** [`DRAFT_ERRATUM_THREATS_TO_VALIDITY.md`](./DRAFT_ERRATUM_THREATS_TO_VALIDITY.md)  
> **Cross-Reference:** Directly qualifies the short-window (`3 × 32.0 s`) scaling claims in **[`../02_arrow_lake_triad_openvino_bugs/`](../02_arrow_lake_triad_openvino_bugs/REPRODUCIBILITY.md)**.  
> **Anonymization & Facility-Telemetry Stripping Notice:** Private hostnames, a NUT server IP, local filesystem paths, facility UPS/circuit ratings, internal audit model identifiers, and hardware service tags present in the original private receipts have been deterministically anonymized to logical lab labels (`triad-node-01..03`, `virt-host-01..04`, `nut-monitor-01`, `compact-node-01..05`, `ups_unit_b`, `circuit_a/b`), and unrelated facility-wide rack-circuit and host-wattage snapshots were stripped from `power_guard_pre`, all 13 `raw_repeat_phases[*].power_guard_pre` blocks, and `soak30.power_guard_polls`. Original private archive SHA-256 digests are recorded in [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json), while 100% of measured Triad benchmark throughput, Triad RAPL `pkg`/`psys`, temperature, pause-trigger, and pure-numeric 1 Hz telemetry JSONLs are preserved verbatim.

---

## 1. Bundled Receipts & 1 Hz Telemetry Logs (Self-Contained & Offline-Verifiable)

| Bundled File | Bytes | Bundled SHA-256 | Role |
|---|---:|---|---|
| `receipts/triad_exp_post_02_soak30_confirmation.json` | `522,494` | `26f41840862824cc5143509f0828168e9c80492a50e85cdcbdcfb6efe0fc4d3f` | Sanitized `EXP_D5A_TRIAD_SOAK30` confirmation receipt (`seed=1042`, `6` repeats + `1,800 s` soak; facility rack/host wattage stripped; retains P1-1 & P1-2 voided subfields) |
| `receipts/div5a_live_receipts_erratum_r1.json` | `25,152` | `8915c0f246b8770a55c915b80fa3e2276f7c06d5a7f69452f9766fd2f10b0887` | Formal Erratum R1 following independent post-run audit; voids P1-1/P1-2 fields and documents P2-1..P2-8 disclosures |
| `receipts/reg_exp_d5a_triad.json` | `7,483` | `fab7e7b060125aa4b4394cc918cdf53d1c8d3adb39af0213067ed7de879c2942` | Post-run `Gen0 CONFIRMATION` registry entry (`EXP_D5A_TRIAD_SOAK30_ERRATUM_R1`, superseding `EXP_D5A_TRIAD_SOAK30`) |
| `receipts/triad_raw/soak_1hz_triad-node-01_20261221T051636Z.jsonl` | `580,512` | `4f1a6fcda68a405478103c73bd0d031023eff6c20b7fdaa314ae902a07f3e184` | Companion 1 Hz raw numeric soak telemetry (`triad-node-01`, verbatim) |
| `receipts/triad_raw/soak_1hz_triad-node-02_20261221T051636Z.jsonl` | `579,787` | `eb046f90d2605838b9178e7a1d819d0142b926dd174e8f516e789db8720e42f3` | Companion 1 Hz raw numeric soak telemetry (`triad-node-02`, verbatim) |
| `receipts/triad_raw/soak_1hz_triad-node-03_20261221T051636Z.jsonl` | `579,567` | `3d123e7ebb4c0f4a652d85e30817dcddea70881775444e127a73a7c157a9d7ba` | Companion 1 Hz raw numeric soak telemetry (`triad-node-03`, verbatim) |

---

## 2. Hypothesis (`H_D5_1`), Registration Scope & Experimental Setup

- **Family / Hypothesis:** `FAM_D5_TRIAD_SCALING_AND_USBC` / **`H_D5_1`** — *"3-node Arrow Lake Triad sustains `>= 2.70×` (`threshold_scaling_x = 2.70`) aggregate embedding + LLM scaling over a 30-minute soak with version-pinned Ollama `0.40.18` and `>= 5` randomized repeats."*
- **Registration Timing & Denominator Disclosure:** The bundled registry record (`receipts/reg_exp_d5a_triad.json`) is stamped `2026-12-21T06:12:00Z` (post-run Erratum R1 supersession after the run started at `2026-12-21T05:16:36Z`), does not provide externally timestamped pre-run registration proof, and did not lock a single primary soak denominator beforehand. All three honest soak denominators are therefore reported side-by-side below.
- **Hardware:** `3×` Arrow Lake-S small-form-factor nodes (`triad-node-01`, `triad-node-02`, `triad-node-03`; Intel Core Ultra 5 235T, `14c` + Arc Xe-LPG + NPU `3720`, steady-state `PL1 = 45.00 W/node`; NTP offsets `-4 µs / -2 µs / +3.5 µs`).
- **Workloads & Isolation:** OpenVINO `2026.4.1` `all-MiniLM-L6-v2` FP32 (CPU `batch=6` + NPU static `batch=1`, `0 FakeQuantize`, `cos_min = 0.999997`; **model-file disclosure:** `model_onnx_sha256 = 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`, a distinct ONNX export file from Bundle 02's `759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e`) + isolated ephemeral Ollama `0.40.18` on `127.0.0.1:11435` (`Vulkan0`, `qwen2.5-coder:0.5b`, binary SHA-256 `73af1097ab335a18600a3937b4e41f16fd29ee341978fa5b3b9ef220f3ec04cd`). Existing host `ollama.service` (`0.40.12`, binary SHA-256 `e38ef99a...`) was verified untouched (`restoration_all_nodes_ok = true`, zero PID/hash/unit mutation).
- **Recorded Experiment Command (Harness scripts not distributed in this receipt archive):**
  ```bash
  python3 live_track5a2_triad.py --seed 1042 --repeats 6 --trial-window-s 32.0 \
    --soak-duration-s 1800.0 --bucket-s 60.0 --ollama-model qwen2.5-coder:0.5b \
    --ollama-port 11435 --power-poll-s 15.0
  ```

---

## 3. Core Scientific Finding: Why Short-Burst `3.0027×` Fails Over a 30-Minute Soak

Comparing the `6` balanced counterbalanced repeats (`2/2/2` solo across nodes, `3 AB / 3 BA`, `32.0 s` windows) against the `30`-minute (`1,800 s`, `30 × 60 s` buckets) soak yields the canonical receipt verdict **`QUALIFIED_OR_NOT_SUPPORTED`** on embedding throughput alone — independently of the voided LLM bucket bug:

| Regime / Denominator | Active Power (`pkg` W) | Embed Throughput (`sent/s`) | Embed Scaling vs. 1-Node Repeats (`232.19 sent/s`) | Status vs. `2.70×` Target |
|---|---:|---:|---:|:---:|
| **Short-burst `6` repeats (`32 s`, turbo carryover)** | `53.42–62.87 W/node` (`24/24` `pl1_frac=1.0`) | `696.12` (1-node mean `232.19`) | **`3.0027×`**† (`t-95% CI [2.8332, 3.1721]`) | Above target *(short window only)* |
| **Soak — `12` unpaused buckets** *(includes `4` post-pause boost buckets)* | `143.67 W` total (`47.9 W/node`) | **`618.60`** *(derived `t-95% CI [597.78, 639.43]`)* | **`2.6642×`** *(CI ratio `[2.5745×, 2.7539×]` spans `2.70×`)* | Point est. `< 2.70×` *(CI straddles)* |
| **Soak — `8` steady-state `45 W` PL1 buckets** *(post-hoc subset `#6,7,8,9,21,24,25,26`)* | **`134.98–136.36 W`** total (`45.0 W/node`) | **`596.54`** (range `595.83–599.11`) | **`2.5692×`** | **Below `2.70×` (`-0.1308×`)** |
| **Soak — `30` whole-window buckets** *(confounded by `35.0%` pause time)* | — | **`414.44`** | **`1.7849×`** | **Below `2.70×` (`-0.9151×`)** |

*† `3.0027×` is the receipt's mean of per-repeat scaling ratios (`repeat_scaling_sent_x`); the ratio of means `696.12 / 232.19` equals `2.9981×`. The unpaused-12 throughput CI `[597.78, 639.43] sent/s` is derived from the unpaused-12 bucket mean (`618.60`) and standard error (`n = 12`, `t_{0.975, 11} = 2.2010`) rather than appearing verbatim in the erratum summary.*

*Note on Post-Pause Boost Lift (`P2-1`) & Peak Temperature Scope:* Even the `2.6642×` (`618.60 sent/s`) point estimate over the `12` unpaused buckets is lifted by **`4` post-pause turbo-recovery buckets** (`#5, 18, 20, 30`: `662.73 sent/s` at `157.61–163.40 W pkg`). Once packages settle onto the sustained `45.00 W/node` `PL1` envelope (`8` steady buckets), throughput is remarkably flat (`595.83–599.11 sent/s`, `sent_drift_first5_vs_last5 = -0.204%`, `55–58°C`). Peak package temperatures by telemetry scope remain well below the `85°C` ceiling (`PROCHOT = False`): **`67.0°C`** across the `12` unpaused 60 s buckets (`soak30.summary.max_pkg_temp_c_peak`), **`68.0°C`** across full 1 Hz node soak telemetry (`soak_1hz_triad-node-02`, paused buckets `#10`/`#22`, and repeat phase `6`), and **`69.0°C`** across 15 s `power_guard_polls` (`poll #44`), demonstrating that the shortfall is a **deterministic `PL1` steady-state vs. turbo-carryover denominator mismatch (`45 W` vs `58.0 W` repeat mean)** — NOT thermal throttling.

---

## 4. Erratum R1 Forensic Audit: Disclosed P1 Voided Defects & P2 Advisories

An independent post-run audit caught **two P1 instrumentation defects** and **eight P2 advisories (`P2-1..P2-4` on the Triad soak documented here, plus `P2-5..P2-8` covering a sibling one-way USB-C KV-sized transport experiment recorded in the same erratum receipt)**, all documented cleanly in `receipts/div5a_live_receipts_erratum_r1.json`:

### 4.1 `P1-1` (VOIDED): `SoakBucketAccumulator` LLM Stream-Bucket Undercount (`-28.14%`)
- **Bug:** In `live_triad_node_worker.py`, `_on_llm_done` credited `chunk_ts` into `tok_chunk_b` only *after* each LLM request finished. Because the `1 Hz` emit loop had often already sealed and emitted that `60 s` bucket, tokens from requests spanning bucket boundaries were silently dropped.
- **Exact Verified Undercount (Embeddings Unaffected: `cpu_bucket_sum == win_total` & `npu_bucket_sum == win_total` on `3/3` nodes):**
  - `triad-node-01`: `7,313` bucketed vs `10,212` actual `win_stream_tokens` (`-2,899` lost = **`-28.39%`**)
  - `triad-node-02`: `7,635` bucketed vs `10,480` actual `win_stream_tokens` (`-2,845` lost = **`-27.15%`**)
  - `triad-node-03`: `7,261` bucketed vs `10,212` actual `win_stream_tokens` (`-2,951` lost = **`-28.90%`**)
  - **Total:** **`22,209`** bucketed vs **`30,904`** actual (`8,695` tokens lost = **`28.14%` undercount**).
- **Voided Raw Fields:** `soak30.summary.sustained_scaling_tok_x_vs_1node_repeats` (`1.8059×`), `h_d5_1_evaluation.soak30_scaling_tok_x` (`1.8059×`), `soak30.summary.llm_tok_per_s_wall` (`14.164`), `j_per_tok_gross_psys_mean` (`18.977`), `first5_vs_last5.tok_drift_pct` (`+16.506%`), `linear_slope_per_min.tok_per_s_per_min` (`+0.1431`), and per-bucket `llm_stream_tokens` / `llm_tok_per_s_wall` / `j_per_tok_*`.
- **Honest Kernel-Derived Recovery (on Unmodified Counters):** From completed-request eval counts and kernel eval rates, per-bucket soak LLM scaling spans **`2.4479×–2.9822×`** across unpaused-12 (`2.4479×` eval/60s, `2.9822×` sum-kernel, `11.49–14.00 J/tok` gross `psys`) and **`2.7750×–2.8559×`** across steady-8 `45 W` (`2.8559×` eval/60s, `2.7750×` sum-kernel, `11.43–11.77 J/tok` gross `psys`) — straddling `2.70×` (`~12 J/tok`), while the erratum's whole-active `1,170 s` `win_stream_tokens` rate (`26.41 tok/s`, excluding pause intervals) yields **`3.3677×`** (`whole_active_1170s_scaling_x_note` in `receipts/div5a_live_receipts_erratum_r1.json`). **The raw `1.8059×` was a bucket-attribution artifact, NOT a real LLM collapse.**
- **Why Verdict Is Unchanged:** Even after voiding `1.8059×`, **`H_D5_1` remains `QUALIFIED_OR_NOT_SUPPORTED`** via unaffected embedding scaling (`2.6642×` / `2.5692×` / `1.7849×`) alongside the voided primary soak LLM stream accounting.
- **Code Fix Staged for Future Runs:** `live_triad_node_worker.py` updated to `SoakBucketAccumulator` with lock-ordered chunk-emit-time attribution (`record_token_chunk`) and strict `reconcile_stream_tokens` assertion.

### 4.2 `P1-2` (VOIDED): Loaded-Phase `idle_baseline` Bug (`394.631 W` Clamping `*_inc_psys` to `0.0`)
- **Bug:** `run_triad_24engine_sweep.py:build_soak30_schedule` accidentally set `active_nodes = [triad-node-01, triad-node-02, triad-node-03]` on the `idle_baseline` step, recording a fully loaded 3-node burst (**`394.631 W psys` / `228.042 W pkg`**) as "idle" and clamping every `max(0, psys - idle_psys)` (`*_inc_psys`) field to **`0.0`**.
- **Recovered True Idle Baseline (from `12` Inactive Solo-Arm Node Observations):** **`98.02 W psys`** (`32.6717 W/node`, matching Prometheus pre-load reference `98.69 W`) and **`32.21 W pkg`**, yielding honest incremental energy **`0.3093 J/sent`** (`9.1719 J/tok`) in repeats (gross `0.4503 J/sent`, `13.3482 J/tok`) and **`0.2761 J/sent`** in soak unpaused-12 (gross `0.4345 J/sent`).
- **Code Fix Staged:** `live_track5a2_triad.py` now forces `active=[]` on `idle_baseline` with fail-closed `validate_idle_baseline_phase` rejecting active workers or `psys_w > 60 W/node` / `> 150 W` total.

### 4.3 `P2` Advisory Disclosures (`P2-1`..`P2-8`)
- **`P2-1` (Duty Cycle `65.0%`):** Only `1,170 s` of `1,800 s` were active (`630 s` paused across `11` pauses) — NOT an uninterrupted 30-minute soak.
- **`P2-2` (Pause Causes & Missing Telemetry):** Of `11` PowerGuard pauses across `121 × 15 s` polls (`12/121` polls missing `circuit_a`, `2/121` missing `circuit_b`), only **`5`** were true `ups_unit_b >= 90%` load triggers (`90–96%`); **`6`** were fail-closed missing-telemetry pauses (`5` missing virtualization host power reads on `virt-host-01`/`02`/`04` + `1` missing node `psys` read on NUT monitoring host `nut-monitor-01`). Raw pause objects lacked a `pause_reason` field (fixed via `make_pause_event` for future runs).
- **`P2-3` (Modest Arc Xe-LPG Clock Drop & Zero-MHz Samples):** Steady-state `45 W` per-node GPU clocks spanned `216.4–288.5 MHz` (mean **`257.25 MHz`** vs repeats mean `285.6 MHz`), with **`13.85%–15.81%`** of active 1 Hz samples reading `0 MHz` (`13.12%–15.42%` in steady-8) — weaker than an earlier informal "221–280 MHz discovery" claim.
- **`P2-4` ("PL2 Burst" Repeat Label Loose):** Every active repeat node-phase (`24/24`) had `throttle_pl1_frac = 1.0` at `53.42–62.87 W pkg`; repeat ratios near `3.00×` reflect turbo-budget carryover rather than unconstrained PL2 bursts.
- **`P2-5`–`P2-8` (Sibling USB-C Ring & KV-Sized Transport Receipt in Shared Erratum):** Documented verbatim inside `receipts/div5a_live_receipts_erratum_r1.json` — covering one-way `L01` KV measurement (`3.445 Gbps` forward vs `2.2185 Gbps` reverse), pseudorandom KV-sized payload generator (not live LLM KV tensors), valid 5-cell speedup range correction (`3.4041–3.5474×`, with `qwen3-8b_fp16` invalidated by `7.0454%` A/A drift), and uneven `8/2` trial order on `qwen3-1.7b_affine_k8v4`.

---

## 5. Offline Receipt Verification Command

Run from inside `04_disconfirmed_triad_soak30/`:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("BUNDLE_MANIFEST.json").read_text())
for r in m["raw_receipts"] + m["companion_1hz_logs"]:
    p = pathlib.Path(r["bundled_path"])
    assert p.stat().st_size == r["bytes"], f"size mismatch: {p}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], f"sha256 mismatch: {p}"
print("OK: 3/3 primary receipts + 3/3 1Hz raw logs verified byte-for-byte.")
EOF
```
