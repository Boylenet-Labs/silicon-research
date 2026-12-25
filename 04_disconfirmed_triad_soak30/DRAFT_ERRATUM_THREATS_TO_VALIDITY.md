# Threats to Validity & Erratum R1: Why Short-Window `3×` Arrow Lake Triad Scaling Is `QUALIFIED_OR_NOT_SUPPORTED` Over a 30-Minute Steady-State `PL1 = 45 W` Soak

> **Pinned Receipts:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json) · [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md) · [`receipts/`](./receipts/)  
> **Supersedes:** Raw un-amended summary of `EXP_D5A_TRIAD_SOAK30` (`receipts/triad_exp_post_02_soak30_confirmation.json`) via formal `DIV5A_LIVE_RECEIPTS_ERRATUM_R1` (`EXP_D5A_TRIAD_SOAK30_ERRATUM_R1`).

---

## 1. Executive Non-Confirmation Statement (`QUALIFIED_OR_NOT_SUPPORTED`)

A central risk in consumer-desktop systems benchmarking is extrapolating short counterbalanced windows (`30–32 s`) to sustained production throughput. In our companion short-window study (`../02_arrow_lake_triad_openvino_bugs/receipts/triad_3node_scaling.json`, Bundle 02), three synchronized Intel Core Ultra 5 235T nodes running concurrent CPU + Arc Vulkan + NPU 3720 inference achieved `2.960×` (`98.68%` of `3×`) embedding scaling and `3.003×` LLM scaling across `3 × 32.0 s` windows.

To test whether that scaling holds at thermal and power-limit equilibrium, we evaluated **`H_D5_1`** (`FAM_D5_TRIAD_SCALING_AND_USBC`): *three version-pinned Arrow Lake-S Triad nodes (`Ollama 0.40.18` isolated on all three nodes, OpenVINO `2026.4.1` FP32 CPU `batch=6` + NPU static `batch=1`) sustain `>= 2.70×` aggregate embedding and LLM scaling over a 30-minute (`1,800 s`) soak relative to a `6`-repeat balanced 1-node baseline.* *(Methodological disclosure: the bundled registry file `receipts/reg_exp_d5a_triad.json` is timestamped post-run at `2026-12-21T06:12:00Z` after run start `05:16:36Z` and did not lock a single primary soak denominator beforehand.)*

**Canonical Result: `H_D5_1` is `QUALIFIED_OR_NOT_SUPPORTED` (not confirmed / disconfirmed under the evaluated soak denominators).** While the `6`-repeat `32 s` baseline reproduced **`3.0027×`** mean per-repeat embedding scaling (`repeat_scaling_sent_x`, `t-95% CI [2.8332, 3.1721]`; ratio of means `696.12 / 232.19 = 2.9981×`) and **`2.9953×`** LLM scaling (`t-95% CI [2.8923, 3.0984]`), the 30-minute soak fell short of `>= 2.70×` across every evaluated embedding denominator:

| Measurement Scope | Package Power (`pkg` W) | Aggregate Embed (`sent/s`) | Scaling vs. 1-Node Repeats (`232.19 sent/s`) | Status vs. `2.70×` Target |
|---|---:|---:|---:|:---:|
| `6` Balanced Repeats (`32 s`, turbo carryover) | `53.42–62.87 W/node` | `696.12` | `3.0027×` (`repeat_scaling_sent_x`) | Above target *(short window)* |
| Soak — `12` Unpaused Buckets *(incl. `4` post-pause boost)* | `143.67 W` total | `618.60` | **`2.6642×`** *(CI `[2.5745×, 2.7539×]` spans `2.70×`)* | Point est. below `2.70×` (`-0.0358×`) |
| Soak — `8` Steady-State `45 W` PL1 Buckets *(post-hoc `#6–9, 21, 24–26`)* | `134.98–136.36 W` total | `596.54` | **`2.5692×`** | **Below `2.70×` (`-0.1308×`)** |
| Soak — All `30` Buckets *(confounded by `35.0%` pause time)* | — | `414.44` | **`1.7849×`** | **Below `2.70×` (`-0.9151×`)** |

---

## 2. Physical Mechanism: `PL1` Denominator Mismatch, Not Thermal Runaway

Telemetry from `121` 15-second polls and three `1 Hz` node logs rules out thermal throttling (`PROCHOT=False`, steady-state `45 W` package temperature `55–58°C`; peak package temperatures are **`67.0°C`** across the `12` unpaused 60 s soak buckets, **`68.0°C`** across full `1 Hz` node telemetry on `triad-node-02` and paused buckets `#10`/`#22`, and **`69.0°C`** across 15 s `power_guard_polls` — all well below the `85°C` ceiling; first-5 vs. last-5 bucket drift `-0.204%`). Instead, sustained throughput dropped below `2.70×` because of **Intel's `tau`/PL1 power-budget transition between `32 s` trials and steady-state `45 W` clamping**:

1. During the `32 s` balanced repeats, all `24/24` active node-phases ran with `throttle_pl1_frac = 1.0`, yet retained elevated turbo-carryover package power (`53.42–62.87 W/node`, 1-node mean `58.01 W pkg` / `232.19 sent/s`).
2. Once sustained continuously beyond the turbo decay window, all three Arrow Lake-S SFF nodes (`triad-node-01..03`) settled cleanly onto their **`45.00 W/node` steady-state `PL1` floor** (`134.98–136.36 W` combined across 3 nodes), locking steady-state embedding throughput tightly into `595.83–599.11 sent/s` (`mean = 596.54 sent/s`, **`2.5692×`** of the `58 W` 1-node repeat baseline).
3. Even the `12`-bucket unpaused mean (`618.60 sent/s`, `2.6642×`) was buoyed by `4` post-pause boost buckets (`#5, 18, 20, 30`: `662.73 sent/s` at `157.61–163.40 W`) following PowerGuard pauses, masking how sharply sustained throughput drops below `2.70×` (`2.5692×`) without periodic cooldown resets.

**Methodological Lesson:** Comparing a steady-state `45 W` 3-node soak against a `58 W` short-burst 1-node baseline conflates horizontal scaling efficiency with Intel's short-vs-long `PL1` power trajectory. Future confirmation protocols must match the 1-node baseline to steady-state `PL1 = 45 W` equilibrium (after pre-soaking past turbo `tau`) before evaluating horizontal scaling ratios.

---

## 3. Formal Erratum R1: Disclosed Instrumentation Defects

An independent post-run audit identified two P1 instrumentation defects in the confirmation receipt (`receipts/triad_exp_post_02_soak30_confirmation.json`) and eight P2 advisories (`P2-1..P2-4` for the Triad soak, `P2-5..P2-8` for a sibling USB-C transport run). Rather than rewriting measured fields, `receipts/div5a_live_receipts_erratum_r1.json` formally voids the corrupted subfields and documents honest recoveries:

### 3.1 Defect `P1-1` (VOIDED): `SoakBucketAccumulator` Token Undercount (`28.14%` Dropped)
- **Root Cause:** In `live_triad_node_worker.py`, `_on_llm_done` credited streamed token timestamps (`chunk_ts`) into `tok_chunk_b` only *after* request completion. Because the `1 Hz` emitter frequently closed and emitted a `60 s` bucket before an in-flight `256`-token request completed, tokens spanning bucket boundaries were silently dropped.
- **Verified Magnitude:** Across all three nodes, summed 60 s bucket counts totaled **`22,209` tokens** versus **`30,904` actual `win_stream_tokens`** — a **`28.14%` (`8,695`-token) undercount** (`triad-node-01`: `-28.39%`; `triad-node-02`: `-27.15%`; `triad-node-03`: `-28.90%`). CPU and NPU embedding bucket sums matched their window totals exactly on `3/3` nodes (`balanced_repeats` were unaffected).
- **Retracted Claim & Honest Recovery:** We formally **void** the raw soak LLM scaling figure (`1.8059×`), wall rate (`14.164 tok/s`), gross energy (`18.98 J/tok`), and drift/slope (`+16.506%` / `+0.143 tok/s/min`). Re-deriving LLM output directly from completed-request eval counts and kernel eval rates yields **`2.4479×–2.9822×`** across the `12` unpaused buckets (`2.4479×` eval/60s, `2.9822×` sum-kernel, `11.49–14.00 J/tok` gross `psys`) and **`2.7750×–2.8559×`** in the `8` steady `45 W` buckets (`2.8559×` eval/60s, `2.7750×` sum-kernel, `11.43–11.77 J/tok` gross `psys`) — straddling `2.70×` — while the erratum's whole-active `1,170 s` `win_stream_tokens` rate (`26.41 tok/s`, excluding pause intervals) gives **`3.3677×`** (`whole_active_1170s_scaling_x_note`). Thus, **`1.8059×` was a bucket-boundary accounting artifact, NOT a real Arc Vulkan LLM collapse**, while `H_D5_1` remains `QUALIFIED_OR_NOT_SUPPORTED` via the uncorrupted embedding scaling (`2.6642×` / `2.5692×` / `1.7849×`) and voided primary LLM soak stream accounting.

### 3.2 Defect `P1-2` (VOIDED): Loaded-Phase `idle_baseline` Clamping `*_inc_psys` to `0.0`
- **Root Cause:** `build_soak30_schedule()` inadvertently passed `active_nodes = [triad-node-01, triad-node-02, triad-node-03]` to the `idle_baseline` step, recording a fully loaded 3-node draw (**`394.631 W psys` / `228.042 W pkg`**) as idle and clamping every incremental `max(0, psys - idle_psys)` metric to `0.0`.
- **Recovered True Idle & Incremental Energy:** Averaging the `12` genuinely inactive node-phase observations inside the solo repeat arms recovers a true 3-node idle baseline of **`98.02 W psys`** (`32.67 W/node`, matching Prometheus pre-load `98.69 W`) and **`32.21 W pkg`**. Applying this recovered idle baseline yields **`0.3093 J/sent`** (`9.1719 J/tok`) incremental `psys` in repeats (gross `0.4503 J/sent`) and **`0.2761 J/sent`** in unpaused-12 soak (gross `0.4345 J/sent`).

---

## 4. Additional Threats to Validity (`P2-1`–`P2-8`) & Required Rerun Protocol

1. **Interrupted Duty Cycle & Mixed Pause Causes (`P2-1`, `P2-2`):** The 30-minute run executed at only **`65.0%` active duty cycle** (`1,170 s` active / `630 s` paused across `11` PowerGuard pauses). Only **`5/11`** pauses were caused by actual `ups_unit_b >= 90%` load (`90–96%`); **`6/11`** were fail-closed pauses triggered by transient missing telemetry (`5` virtualization host power polls on `virt-host-01`/`02`/`04` + `1` node `psys` poll on `nut-monitor-01`, alongside `12/121` polls missing `circuit_a` and `2/121` missing `circuit_b`). Overstating all `11` pauses as UPS overload is factually incorrect.
2. **Modest Arc Xe-LPG Clock Drop & Zero-MHz Sampling (`P2-3`):** Steady-state `45 W` per-node GPU clocks ranged `216.4–288.5 MHz` (mean `257.25 MHz` vs repeats mean `285.6 MHz`), with `13.85%–15.81%` of active 1 Hz samples reporting `0 MHz` — too noisy and modest to support strong frequency-collapse claims.
3. **Repeat Power Regime (`P2-4`) & Sibling Erratum Disclosures (`P2-5`–`P2-8`):** All `24/24` active repeat phases ran at `throttle_pl1_frac = 1.0` (`53.42–62.87 W pkg`, turbo carryover rather than unconstrained PL2 burst). The shared erratum file (`receipts/div5a_live_receipts_erratum_r1.json`) also preserves `P2-5..P2-8` for a sibling USB-C KV-sized payload transfer experiment (one-way link direction, pseudorandom payload bytes, corrected `3.4041–3.5474×` valid 5-cell range, and `8/2` trial-order imbalance on one cell).
4. **RAPL-Only Power Boundary:** All energy numbers remain on-package Intel RAPL (`pkg`/`psys`) without external calibrated AC wall-meter verification (same boundary caveat as Bundle 02).
5. **Remediation Protocol for Future Confirmatory Reruns:** Offline code fixes are staged (`SoakBucketAccumulator` emit-time attribution with `reconcile_stream_tokens`, fail-closed `validate_idle_baseline_phase`, explicit `pause_reason` logging in `make_pause_event`, and `OLLAMA_HOST`-scoped `verify_staged_binary`). Any future confirmatory re-run must pair an uninterrupted 30-minute soak in a quiet power window with a `PL1 = 45 W`-equilibrated 1-node baseline and pre-lock a single primary soak denominator in advance.
