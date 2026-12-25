# Bundle 08 — Reproducibility Guide: Cloud Tesla T4 (`sm_75`) SILICON E36-INT8 Unified PTX `mma.sync.m16n8k8` + `ldmatrix` 32K Decoder Layer (`60/60` Primary Wins)

> **Classification:** `PUBLIC_REPRODUCIBILITY_BUNDLE` (`Apache-2.0`)  
> **Manifest:** [`BUNDLE_MANIFEST.json`](./BUNDLE_MANIFEST.json)  
> **Benchmark Script (verbatim):** [`scripts/e36_validated_vs_e35_and_fp16_32k.py`](./scripts/e36_validated_vs_e35_and_fp16_32k.py) (includes offline CPU `--self-test` & `--emit-cuda`)  
> **Companion Validator:** [`../src/silicon_research/sm75_e36_int8_validator.py`](../src/silicon_research/sm75_e36_int8_validator.py) (pure standard library, zero `assert` statements; tests in [`../tests/test_sm75_e36_int8_validator.py`](../tests/test_sm75_e36_int8_validator.py))  
> **Predecessor Bundles:** [`05_colab_t4_sm75_roofline_kv_specdec/`](../05_colab_t4_sm75_roofline_kv_specdec/REPRODUCIBILITY.md) (T4 hardware roofline), [`06_colab_t4_triton_int4_splitk_energy/`](../06_colab_t4_triton_int4_splitk_energy/REPRODUCIBILITY.md) (Triton Split-K MHA), [`07_colab_t4_all_cuda_32k_dual_regime/`](../07_colab_t4_all_cuda_32k_dual_regime/REPRODUCIBILITY.md) (E31–E34 dual-regime layer & disclosed `M = 8 / 16` attention ceiling)  
> **Provenance:** Verbatim, byte-identical cloud Tesla T4 JSON receipt (`simulation_only: false`, `fleet_watt_credit_w: 0.0`) with canonical compact-JSON `receipt_sha256` self-seal (`79d64806...`), bound by SHA-256 (`ae8772ba...`) and AST-extracted `CUDA_SRC` SHA-256 (`ec5288c4...`) to the exact benchmark script bundled in `scripts/`.  
> **Power & Attestation Boundary Notice:** All energy (`mJ/tok`) and power (`W`) metrics come from NVIDIA NVML total-energy-counter GPU board telemetry (idle draw included), **not** an external calibrated AC wall meter. `fleet_watt_credit_w` is strictly `0.0 W`. The `receipt_sha256` self-seal verifies internal canonical consistency, not cryptographic GPU execution attestation.

---

## 1. Bundled Hardware Receipt, Benchmark Script & Validator

| Bundled File | Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| `receipts/e36_validated_vs_e35_and_fp16_32k_receipt.json` | `552,906` | `089063c7be4ea4cd6ccc7f2cf5d23b25dffbe542969dc93b5e10b7ac2b33a41c` | Live Tesla T4 (`sm_75`) 32K receipt (`verdict: E36_BEATS_E35_AND_FP16`, `60/60` primary wins, `30/30` secondary wins, `embedded`: `79d64806...`). |
| `scripts/e36_validated_vs_e35_and_fp16_32k.py` | `118,543` | `ae8772bac77cddaddad244ed0a80555df37cff6ca34a0ea6c6a769153c415068` | Verbatim CUDA/Triton/PyTorch benchmark harness (`receipt.script_sha256` exact match; `CUDA_SRC` SHA-256 `ec5288c4...`) + offline CPU `--self-test`. |
| `../src/silicon_research/sm75_e36_int8_validator.py` | see manifest | see manifest (`companion_analyzer.sha256`) | Pure-stdlib, `-O`-safe offline validator: re-derives every block, trial, spread, control, and all `60/60` primary + `30/30` secondary wins from raw trials. |

The live cloud Tesla T4 run executed in one continuous session from `2026-12-25T13:49:47Z` to `2026-12-25T13:55:03Z` (`5 min 16 s` wall time, `240` timed blocks, `119,199` timed iterations).

---

## 2. Hardware, Software & E36-INT8 Turing (`sm_75`) Kernel Architecture

### 2.1 Recorded Hardware & Software Conditions

| Item | Recorded value |
|---|---|
| GPU | NVIDIA `Tesla T4`, compute capability `[7, 5]` (Turing `sm_75`, `40` SMs, `15,360 MiB` VRAM, `70.0 W` board power limit, `46°C` at start) |
| Ephemeral GPU hash (`gpu_uuid_sha8`) | `d4cde0ce` (irreversible 32-bit truncated SHA-256 prefix of ephemeral cloud GPU UUID) |
| Driver / CUDA / `nvcc` | Driver `580.82.07`, PyTorch CUDA `13.0`, `nvcc V13.0.88` (`5.998 s` build with `-O3 --use_fast_math -arch=sm_75 --ptxas-options=-v`) |
| Python / PyTorch / Triton | Python `3.13.18`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, SDPA backend `mem_efficient` |
| Energy telemetry | `nvml_total_energy_counter` (`is_fallback: false`; counter probe advanced `68,416 mJ` in `1.00 s` of load) |
| Model shape | `Llama-3-8B-shaped decode layer, synthetic weights and KV cache`: `d_model = 4096`, `h_q = 32`, `h_kv = 8` (4:1 GQA), `head_dim = 128`, `d_ff = 14336`, `seq_len = 32768` |
| Draft-token sweep | `M ∈ {1, 2, 4, 8, 16}` |
| `simulation_only` / `fleet_watt_credit_w` | `false` / `0.0` |

### 2.2 How E36-INT8 Resolves Bundle 07's `M = 8 / 16` Attention Ceiling

In Bundle 07, the E34 tensor-core INT8-KV attention kernel regressed below FP16 SDPA at `M = 8` (`0.81×`) and `M = 16` (`0.46×`). The predecessor WMMA kernel (`e35_hybrid`) fixed `A_MG = 16` query rows per CTA, forcing `2` KV passes (`136.3 MB`) at `M = 8` and `4` KV passes (`272.6 MB`) at `M = 16`, while spending `30,016 B` of shared memory (including `16.6 KB` of intermediate scratchpads), `7` `__syncthreads()` barriers per 32-token tile, and a single-warp serial softmax with 4-way bank conflicts. At `M = 1`, `e35_hybrid` also fell back to the `E17` Triton kernel (4× KV re-read).

**SILICON E36-INT8** replaces both paths with a single unified Turing PTX kernel template `e36::gqa_int8_mma_stage1_kernel<WARPS_M, WARPS_N, MIN_BLOCKS>` built directly on `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` and `ldmatrix.sync.aligned.m8n8.{x2, x4, x4.trans}`:

1. **Zero KV Re-Reads Across All `M ∈ {1..16}` (`1` KV pass = `68.16 MB`):** `<1,4>` serves `M ∈ {1,2,4}` (`BM = 16`), `<2,2>` serves `M = 8` (`BM = 32`), and `<4,1>` serves `M = 16` (`BM = 64`), eliminating both multi-tile KV re-reads and the `M = 1` Triton fallback.
2. **Register-Resident `Q`, `S`, `P`, and `O` (`16,640 B` SMEM, `0` Spill Bytes):** Keeping `Q`, `S`, `P`, and `O` in registers removes all `16.6 KB` of intermediate WMMA scratchpads. Shared memory holds only XOR-swizzled `sK` (`8,192 B`), `sV` (`8,192 B`), and scale vectors `sKs`/`sVs` (`256 B`), fitting `3` blocks/SM under the 64 KB SMEM carveout (`<1,4>`: `160` regs, `<2,2>`: `161` regs) and `2` blocks/SM for `<4,1>` (`194` regs) with `0` stack, `0` spill store/load, and `0` local bytes verified by `ptxas` and the CUDA runtime.
3. **Provably 0-Bank-Conflict XOR Swizzle & 5-Instruction `PRMT + HADD2` INT8 Unpack:** `swizzle_col16(r, col16) = col16 ^ (r & 7) ^ (col16 >> 3)` is exhaustively verified conflict-free across all `768/768` warp access passes by `--self-test` (versus `640/768` conflicting passes unswizzled). Signed INT8 unpack uses XOR `0x80808080`, `__byte_perm` (`PRMT`) with `0x64`, and `__hsub2` with bias `0x6480` (`1152.0`), verified exact on `1024/1024` cases (`0/1024` with wrong bias).
4. **4-Lane Warp-Shuffle Online Softmax & 2-Barrier Double-Pipelined Loop:** All `128` threads run online softmax via two `__shfl_xor_sync` butterfly reductions per row with `exp2f` and separate `sK`/`sV` staging (`2` barriers per 32-token tile vs `7` in E35), overlapping GDDR6 `LDG.E.128` prefetches with Tensor Core `mma.sync` execution.
5. **Exact `1.00`-Wave CTA Scheduling (`0%` Wave Tail):** `NUM_SPLITS = 5 × active_blocks_per_sm` launches `120` CTAs (`15` splits × `8` KV heads) at `3` blk/SM and `80` CTAs (`10` splits × `8` KV heads) at `2` blk/SM across T4's `40` SMs.

---

## 3. Pre-Registered Measurement Protocol, Gates & Controls

### 3.1 Four Compared Arms (Same Process, Shared Seeded Inputs)

| Arm | Definition |
|---|---|
| `fp16_baseline` | PyTorch FP16 SDPA with KV expanded from `8` to `32` heads (archived baseline definition; secondary comparison) |
| `fp16_gqa_shared` | PyTorch FP16 SDPA with KV shared across GQA groups without copying (primary rival) |
| `e35_hybrid` | `M = 1`: E17 Triton SIMT; `M ≥ 2`: verbatim E35 CUDA WMMA (`1` KV pass per `16` query rows; primary rival) |
| `e36_int8` | Unified E36 CUDA `mma.sync.m16n8k8` + `ldmatrix` (`1` KV pass for every `M ∈ {1..16}`) |

Both quantized arms (`e35_hybrid` and `e36_int8`) share identical W4A16 linears, split-K reduce, SwiGLU, residual add, and FWHT kernels, and quantize their Hadamard-rotated INT8 KV cache from the same FP16 KV cache read by the SDPA arms (with the inverse Hadamard folded into `W_o` before W4 packing).

### 3.2 Randomization, Reverse-Ordering & Pre-Registered Verdict Rule

- **Seeds & blocks:** `3` seeds (`3601`, `7717`, `90210`) × `2` blocks per `(M, regime, arm)` = `240` blocks (`119,199` timed iterations total; `≥ 40` timed iterations per block, `0.2 s` warmup + `0.8 s` timed window, L2 cache flushed before every block).
- **Deterministic counterbalancing:** For each seed, `(M, regime)` groups are shuffled and arms are shuffled within each group using `random.Random(f"e36-{seed}")`, executed forward, and then executed in exact reverse order. The companion validator independently reconstructs and verifies all `240` block positions.
- **Headline metrics:** Raw `wall_ms`, raw `event_ms`, and edge-aligned NVML counter `mj_per_tok_32L` (paired geometric mean `rival / e36_int8`; `> 1.0` favors E36). Clock-adjusted `SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz` is recorded strictly as a secondary estimate and **never** enters the verdict.
- **Win/tie/loss criterion:** A cell is `E36_WIN` iff the 3-seed paired geometric mean is `>= 1.0 + noise_margin` (where `noise_margin = max(0.01, worst forward-vs-reverse block deviation of the two arms)`) **and** all 3 seeds favor E36 (`min_ratio > 1.0`). Primary verdict `E36_BEATS_E35_AND_FP16` requires **all `60/60` primary cells** (`{attention, layer} × M ∈ {1,2,4,8,16} × {e35_hybrid, fp16_gqa_shared} × {wall_ms, event_ms, mj_per_tok_32L}`) to be `E36_WIN`, zero correctness failures, and `45/45` negative controls rejected.

### 3.3 Correctness Gates & Controls (All Independently Re-Verified)

| Control Suite | Count / Scope | Verified Result |
|---|---|---|
| Positive controls | Hadamard `H² = I`, FWHT vs `H`, INT8 KV roundtrip, INT8 unpack | `pass = true`; `H² = I` max abs `5.96e-08`; FWHT max abs `9.44e-06`; INT8 KV roundtrip cosine `0.999979`; INT8 unpack **`1024/1024`** exact (`0/1024` with wrong bias) |
| Pre-timing arm checks (`S = 32768`) | `3` seeds × `5 M` × `2` regimes × `4` arms = `120` checks | **`120/120`** passed (`0` failures); worst E36 attention cosine `0.999974` (`≥ 0.9999`) |
| Direct E36-vs-E35 attention checks | `3` seeds × `5 M` = `15` checks | **`15/15`** passed (max `rel_l2_err = 0.000382`, gate `≤ 0.0045`, cosine `≥ 0.99999`) |
| Short-context E36 checks | `S ∈ {64, 1024}` × `M ∈ {1..16}` = `10` checks | **`10/10`** passed (cosine `0.999975–0.999983`) |
| Negative controls | `3` seeds × `5 M` × `3` corrupted controls = `45` checks | **`45/45`** rejected by gates (unrotated Hadamard output, unfolded `W_o`, and doubled output where cosine remains `1.0`) |
| Timed arm correctness (`S = 32768`) | `120` timed arm trials | **`120/120`** passed; worst E36 attention cosine **`0.999974`** (`max_abs = 0.002603`, `rel_l2 = 0.007180`); worst E36 layer cosine **`0.996151`** (`without_residual = 0.989220`) |

---

## 4. Complete Measured Results (All Rows, Generated by the Validator)

The tables in this section are the unedited output of:

```bash
python3 -B -O src/silicon_research/sm75_e36_int8_validator.py --pinned --format markdown
```

`tests/test_sm75_e36_int8_validator.py` fails if any generated row is missing from this file. Every value is recomputed directly from the `240` raw timed blocks.

#### E36-INT8 Head-to-Head Re-Derived Summary (`S = 32768`, 3 Seeds × 2 Reverse-Ordered Blocks)

| Regime | `M` | `e36_int8` Wall (ms) | `e35_hybrid` Wall (ms) | `fp16_gqa_shared` Wall (ms) | `fp16_baseline` Wall (ms) | Wall vs E35 | Wall vs Shared FP16 | Wall vs FP16 Base | mJ/tok vs E35 | mJ/tok vs Shared FP16 | `e36` 32L tok/s | `e36` 32L mJ/tok | `e36` Eff GB/s | Worst E36 Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | `1` | `0.3762` | `1.2828` | `1.8345` | `2.8904` | `3.410×` | `4.878×` | `7.685×` | `3.369×` | `4.971×` | `83.13` | `807.40` | `181.31` | `0.999977` |
| Attention | `2` | `0.3990` | `1.0900` | `1.8515` | `2.9082` | `2.732×` | `4.641×` | `7.290×` | `2.769×` | `4.799×` | `156.72` | `422.54` | `170.91` | `0.999977` |
| Attention | `4` | `0.4158` | `1.1043` | `1.8677` | `2.9229` | `2.657×` | `4.493×` | `7.031×` | `2.684×` | `4.680×` | `300.78` | `220.74` | `164.00` | `0.999974` |
| Attention | `8` | `0.4988` | `2.1414` | `1.8958` | `2.9466` | `4.295×` | `3.802×` | `5.909×` | `4.317×` | `3.886×` | `501.58` | `133.18` | `136.74` | `0.999976` |
| Attention | `16` | `0.6644` | `3.9585` | `2.0167` | `2.9988` | `5.960×` | `3.037×` | `4.515×` | `6.029×` | `3.117×` | `753.21` | `88.21` | `102.67` | `0.999976` |
| Layer | `1` | `1.2171` | `2.1174` | `3.9511` | `11.4169` | `1.739×` | `3.247×` | `9.381×` | `1.762×` | `3.271×` | `25.69` | `2573.39` | `148.47` | `0.996151` |
| Layer | `2` | `1.8933` | `2.4304` | `4.0086` | `11.4231` | `1.284×` | `2.118×` | `6.034×` | `1.288×` | `2.137×` | `33.02` | `2006.79` | `95.42` | `0.996476` |
| Layer | `4` | `1.9864` | `2.5008` | `4.0703` | `11.5304` | `1.260×` | `2.050×` | `5.807×` | `1.245×` | `2.025×` | `63.00` | `1064.55` | `91.03` | `0.996436` |
| Layer | `8` | `2.1478` | `3.5795` | `4.1365` | `11.5336` | `1.667×` | `1.926×` | `5.370×` | `1.675×` | `1.927×` | `116.43` | `571.86` | `84.12` | `0.996495` |
| Layer | `16` | `2.4636` | `5.6094` | `4.3548` | `11.9498` | `2.278×` | `1.768×` | `4.852×` | `2.283×` | `1.790×` | `203.11` | `324.56` | `73.37` | `0.996494` |

#### E36-INT8 Compiled Kernel Launch Plan (`nvcc` / `ptxas` + CUDA Runtime Occupancy)

| `M` | Kernel Template | Regs/Thread | Shared Bytes | Local Bytes | Max Blk/SM | Splits | CTAs | Waves | KV Passes | Spill-Free |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | `e36<1,4> 3/SM` | `160` | `16640` | `0` | `3` | `15` | `120` | `1.00` | `1` | `true` |
| `2` | `e36<1,4> 3/SM` | `160` | `16640` | `0` | `3` | `15` | `120` | `1.00` | `1` | `true` |
| `4` | `e36<1,4> 3/SM` | `160` | `16640` | `0` | `3` | `15` | `120` | `1.00` | `1` | `true` |
| `8` | `e36<2,2> 3/SM` | `161` | `16640` | `0` | `3` | `15` | `120` | `1.00` | `1` | `true` |
| `16` | `e36<4,1> 2/SM` | `194` | `16640` | `0` | `2` | `10` | `80` | `1.00` | `1` | `true` |

Key verified takeaways:
- **Primary verdict:** `E36_BEATS_E35_AND_FP16` — **`60/60` `E36_WIN`** (`0` tie, `0` loss), minimum 95% CI lower bound across all 60 cells `1.189332×`, max `|wall_ms - event_ms|` gap `0.312%`.
- **Secondary `fp16_baseline` comparison:** **`30/30` `E36_WIN`** (`0` tie, `0` loss), reaching **`9.381×`** full-layer wall speedup at `M = 1` (`1.2171 ms` vs `11.4169 ms`) and **`4.852×`** at `M = 16` (`2.4636 ms` vs `11.9498 ms`).
- **`M = 16` breakthrough vs Bundle 07:** Attention latency drops from `3.9585 ms` (`e35_hybrid`) and `2.0167 ms` (`fp16_gqa_shared`) to **`0.6644 ms`** (**`5.960×`** vs E35, **`3.037×`** vs shared FP16, **`6.029×`** lower `mJ/tok` vs E35). Full-layer latency drops to **`2.4636 ms`** (**`203.11 tok/s`** 32L extrapolated, **`324.56 mJ/tok`**, **`2.278×`** vs E35, **`1.768×`** vs shared FP16).

---

## 5. Scope Limits, Confounders & Sensitivity Disclosures

1. **Single-T4 synthetic 32K layer scope:** One cloud Tesla T4 board in one session (`3` seeds; Student-`t` 95% CIs with `2` d.o.f. do not cover board-to-board or session-to-session variance). The layer omits RMSNorm, RoPE, token embedding, LM head, sampling, draft-model latency, and KV-cache append/paging. `32L` `tok/s` and `mJ/tok` extrapolate one measured layer × `32`.
2. **Quantized layer error includes W4A16 weight error:** Both `e35_hybrid` and `e36_int8` quantize linear weights to W4A16 while the FP16 arms use unquantized FP16 weights, accounting for the `~0.9961–0.9965` layer cosine versus `0.999974–0.999977` attention cosine. No perplexity or end-to-end text-generation evaluation was run.
3. **Burn-in temperature & software power cap:** The `45.14 s` burn-in warmed the GPU from `52°C` to `68°C` without reaching steady temperature (`burn_in.reached_steady_temperature: false`). `237/240` timed blocks observed `sw_power_cap` (`70 W` TDP limit), while `0/240` blocks observed sampled thermal slowdown flags. Reverse-ordered pairing cancels linear thermal/clock drift across arms.
4. **Raw NVML counter energy sensitivity at `M = 4` layer:** Substituting raw unaligned NVML counter deltas (`mj_per_tok_32L_raw_counter_delta`) instead of the pre-registered edge-aligned counter method turns `M = 4` layer energy vs `e35_hybrid` (`1.2577×` geomean) into a `TIE` against its `27.23%` raw-counter block noise margin, although E36 still consumes less measured energy on all 3 seeds (`min_seed_ratio = 1.2326×`).
5. **Non-attributable bundled kernel changes:** E36 changes the MMA instruction (`mma.sync.m16n8k8` + `ldmatrix`), SMEM XOR-swizzle layout, 64 KB SMEM carveout, register-resident softmax, split count, and single-pass KV sharing together; this head-to-head run proves the combined gain, not the isolated contribution of any single optimization.
6. **Zero fleet watt credit & self-seal boundary:** `fleet_watt_credit_w == 0.0`. The embedded `receipt_sha256` proves canonical-JSON self-consistency after capture, not cryptographic hardware attestation.

---

## 6. Offline Verification Commands

Run from the repository root (standard library only; zero GPU, zero network):

```bash
# 1. Verify every file in the repository against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# 2. Independently re-derive all 240 blocks, controls, and 60/60 primary wins (with -O)
python3 -B -O src/silicon_research/sm75_e36_int8_validator.py --pinned --format markdown
python3 -B -O src/silicon_research/sm75_e36_int8_validator.py --pinned --format summary

# 3. Run the bundled benchmark script's CPU-only mathematical self-test (verdict, swizzle, unpack)
python3 -B 08_colab_t4_e36_int8_unified_ptx_32k/scripts/e36_validated_vs_e35_and_fp16_32k.py --self-test

# 4. Run the full test suite with and without assertions stripped from non-test code
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q
python3 -B -O -m pytest -p no:cacheprovider -q
```

The validator exits `0` on `PASS`, `1` on `HOLD`, and `2` on any malformed, tampered, or internally contradictory receipt/script input.

Manifest-only check (zero `assert` statements; `python3 -B -O`-safe), run from inside `08_colab_t4_e36_int8_unified_ptx_32k/`:

```bash
python3 -B -O - <<'EOF'
import hashlib, json, pathlib


def no_dups(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise SystemExit(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def no_nan(tok):
    raise SystemExit(f"non-finite JSON constant: {tok}")


def load_json_strict(raw):
    return json.loads(raw, object_pairs_hook=no_dups, parse_constant=no_nan)


expected_receipts = {
    "e36_validated_vs_e35_and_fp16_32k_receipt.json",
}
expected_script_path = "scripts/e36_validated_vs_e35_and_fp16_32k.py"
expected_analyzer_path = "src/silicon_research/sm75_e36_int8_validator.py"

m = load_json_strict(pathlib.Path("BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
if not isinstance(m, dict):
    raise SystemExit("manifest root must be an object")
raw_receipts = m.get("raw_receipts")
if not isinstance(raw_receipts, list):
    raise SystemExit("manifest raw_receipts must be a list")
filenames = []
for rec in raw_receipts:
    if not isinstance(rec, dict) or not isinstance(rec.get("filename"), str):
        raise SystemExit("invalid raw_receipts entry")
    name = rec["filename"]
    if rec.get("bundled_path") != f"receipts/{name}":
        raise SystemExit(
            f"unexpected bundled_path for {name}: {rec.get('bundled_path')!r}"
        )
    filenames.append(name)
if len(filenames) != len(set(filenames)):
    raise SystemExit(f"duplicate receipt entries in manifest: {sorted(filenames)}")
if len(filenames) != 1 or set(filenames) != expected_receipts:
    missing = sorted(expected_receipts - set(filenames))
    extra = sorted(set(filenames) - expected_receipts)
    raise SystemExit(f"receipt inventory mismatch: missing={missing} extra={extra}")

rec = raw_receipts[0]
raw = pathlib.Path(rec["bundled_path"]).read_bytes()
if type(rec.get("bytes")) is not int or len(raw) != rec["bytes"]:
    raise SystemExit(f"size mismatch: {rec['filename']}")
if not isinstance(rec.get("sha256"), str) or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
    raise SystemExit(f"sha256 mismatch: {rec['filename']}")
data = load_json_strict(raw)
if not isinstance(data, dict):
    raise SystemExit("receipt root must be an object")
claimed = data.pop("receipt_sha256", None)
canon = json.dumps(
    data, sort_keys=True, separators=(",", ":"), allow_nan=False
).encode("utf-8")
actual = hashlib.sha256(canon).hexdigest()
if not (
    isinstance(claimed, str) and claimed == actual == rec.get("embedded_receipt_sha256")
):
    raise SystemExit(f"embedded receipt_sha256 mismatch: {rec['filename']}")

b = m.get("companion_benchmark")
if not isinstance(b, dict) or b.get("bundled_path") != expected_script_path:
    raise SystemExit(f"unexpected companion_benchmark path: {b!r}")
b_raw = pathlib.Path(b["bundled_path"]).read_bytes()
b_sha = hashlib.sha256(b_raw).hexdigest()
if (
    type(b.get("bytes")) is not int
    or len(b_raw) != b["bytes"]
    or not isinstance(b.get("sha256"), str)
    or b_sha != b["sha256"]
    or b_sha != data.get("script_sha256")
    or b_sha != rec.get("recorded_script_sha256")
):
    raise SystemExit(f"benchmark script mismatch: {b['bundled_path']}")
cuda_sha = b.get("embedded_cuda_source_sha256")
if not (
    isinstance(cuda_sha, str)
    and len(cuda_sha) == 64
    and cuda_sha
    == data.get("cuda_source_sha256")
    == rec.get("recorded_cuda_source_sha256")
):
    raise SystemExit("cuda_source_sha256 mismatch across manifest and receipt")

a = m.get("companion_analyzer")
if not isinstance(a, dict) or a.get("repo_relative_path") != expected_analyzer_path:
    raise SystemExit(f"unexpected companion_analyzer path: {a!r}")
a_raw = (pathlib.Path("..") / a["repo_relative_path"]).read_bytes()
if (
    type(a.get("bytes")) is not int
    or len(a_raw) != a["bytes"]
    or not isinstance(a.get("sha256"), str)
    or hashlib.sha256(a_raw).hexdigest() != a["sha256"]
):
    raise SystemExit(f"analyzer mismatch: {a['repo_relative_path']}")

print("OK: Bundle 08 (1/1 receipt + self-seal + benchmark script + analyzer) verified.")
EOF
```
