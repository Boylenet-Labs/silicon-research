# Technical Bug Report for `openvinotoolkit/openvino`: `MatMulInteger` `int32->f16` Accumulator Overflow

> **Target Upstream Project:** `openvinotoolkit/openvino`  
> **Pinned Evidence:** [`receipts/arc_f16_nan_triage.json`](./receipts/arc_f16_nan_triage.json) (`SHA-256: dc5a6fcc0093f6a1a1b4bb15a3167b57e1a93e352081a200f1d4dfe5bbdcabdd`) · [`repro/repro_openvino_matmul_int32_f16_nan.py`](./repro/repro_openvino_matmul_int32_f16_nan.py) (`SHA-256: 481a1d0e39dc3d9393737db1eb81ca989f25e137861a8fd581d2dab1764d3ef7`)

---

### Proposed Issue Title

`[Bug]: f16 compression narrows MatMulInteger int32->f32 accumulator Cast to f16 prior to dequantization scale, causing 100% NaN on GPU default (f16) and CPU f16 (distinct from #40715)`

---

### OpenVINO Version & Environment

- **OpenVINO:** `2026.4.1-22982-e213a147257-releases/2026/4` (`openvino==2026.4.1`, `onnx`, `numpy==2.5.5`, `tokenizers==0.23.3`)
- **OS / Kernel:** Ubuntu `26.04.1 LTS`, Linux `7.0.0`
- **CPU:** Intel Core Ultra 5 235T (`6P+8E`, 14 cores, Arrow Lake-S)
- **GPU:** Intel Graphics (iGPU) `[8086:7d67]`, `arch=v12.70.4`, `48` EUs
- **GPU Compute Runtime:** `libze-intel-gpu1 26.05.37020.3-1`

---

### Summary of the Bug

When compiling ONNX dynamic-quantized (`MatMulInteger` -> `Cast(int32 -> f32)` -> `Mul(output_scale)`) models under OpenVINO `f16` inference compression (default on `GPU`, or explicit `INFERENCE_PRECISION_HINT=f16` on `CPU`), OpenVINO narrows the `Convert(int32 -> f32)` output cast of `MatMulInteger` into **`f16` *before* applying the dequantization `output_scale` multiplication**.

Valid unscaled `int32` dot-product accumulators routinely exceed IEEE 754 FP16 maximum (`65,504.0`). Narrowing them to `f16` before scaling overflows directly to `±Inf`, which then propagates through downstream `LayerNorm` / `DynamicQuantizeLinear` into **100% `NaN` outputs** (`98,304 / 98,304` elements at `batch=1`, `589,824 / 589,824` at `batch=6` on `Xenova/all-MiniLM-L6-v2` `model_quantized.onnx`).

---

### Why This Is Neither a GPU Driver Bug Nor a Duplicate of `#40715` (and How It Differs from `#41305`)

1. **Ruled out `intel/compute-runtime` (`neo`) driver bug:**
   - Compiling `model_quantized.onnx` on **`CPU` with `INFERENCE_PRECISION_HINT=f16`** reproduces the **exact same 100% `NaN` output** (`98,304/98,304` at `batch=1`, `589,824/589,824` at `batch=6`).
   - Compiling on **`GPU` with `INFERENCE_PRECISION_HINT=f32` or `EXECUTION_MODE_HINT=ACCURACY`** produces **`0` `NaN`s** and matches `CPU` quantized `f32` (`cos_vs_cpu_quant_f32_pooled = 1.0`, `abs_max = 5.767065`).
   - Note: passing *both* `INFERENCE_PRECISION_HINT=f16` and `EXECUTION_MODE_HINT=ACCURACY` on `GPU` still yields `98,304/98,304 NaN`.

2. **Distinct from `#40715` (shared `>65,504` `Constant` `NoClamp`):**
   - We verified that OpenVINO `2026.4.1` still reproduces the synthetic `#40715` case (`16/16 NaN` on both `CPU f16` and `GPU f16` when `exp_branch=True`).
   - However, static constant inspection of `model_quantized.onnx` (`2,150` ops) finds **only one** float constant exceeding `65,504.0`: `/Constant_1 = -3.4028235e+38`, which has a **single consumer** (`/Mul`).
   - The FP32 `model.onnx` (`896` ops) contains the **exact same** `/Constant_1 = -3.4028235e+38` and passes with `0` `NaN`s on both `GPU f16` (`cos = 0.999996`) and `CPU f16` (`cos = 1.0`).
   - Explicitly clamping `/Constant_1` to `-65,504.0` in `model_quantized.onnx` **still yields `98,304/98,304 NaN`** on both `GPU f16` and `CPU f16`.

3. **Relation to `#41305`:**
   - Belongs to the same broad defect class (unprotected FP16 overflow past `65,504.0` under `f16` compression), but hits a **distinct operator pattern**: `#41305` covers `ReduceSum`/mean patterns, whereas here `MatMulInteger` `int32` accumulators are narrowed to `f16` by `Convert(int32 -> f32)` *prior to* dequantization scaling (`Mul` by `output_scale`).

---

### Layer-by-Layer Overflow Trace (`Xenova/all-MiniLM-L6-v2`, `model_quantized.onnx`, `batch=1`, `seq=256`)

Pinned model SHA-256: `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` (`tokenizer.json`: `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`).

| Tensor / Op Tap | `CPU f32` (Valid Reference) | `CPU f16` (`HINT=f16`) | `GPU f16` (Default) |
|---|---|---|---|
| `layer.4/output/dense/MatMul_quant` (`int32`) | `[-107,629, +120,880]` (`0` Inf/NaN) | `[-104,028, +120,331]` (`0` Inf/NaN) | `[-106,095, +121,495]` (`0` Inf/NaN) |
| `layer.4/.../MatMul_output_0_output_quantized_cast` | `[-107,629, +120,880]` (`0` Inf/NaN) | **`22` Inf**, `0` NaN (`[-48256, 54848]` finite) | **`21` Inf**, `0` NaN (`[-59872, 55360]` finite) |
| `layer.4` post-`output_scale` `Mul` | `[-57.956, +40.236]` (`0` Inf/NaN) | **`22` Inf**, `0` NaN | **`21` Inf**, `0` NaN |
| `layer.4` `LayerNorm` / `DynamicQuantizeLinear` `Mul` | `[-1369.43, +2523.79]` (`0` Inf/NaN) | **`4,224` NaN** | **`4,224` NaN** |
| `layer.5/output/dense/MatMul_quant` (`int32`) | `[-156,570, +228,606]` (`0` Inf/NaN) | `[-127,363, +99,753]` (`0` Inf/NaN) | `[-129,369, +169,939]` (`0` Inf/NaN) |
| `layer.5/.../MatMul_output_0_output_quantized_cast` | `[-156,570, +228,606]` (`0` Inf/NaN) | **`2,048` Inf**, `0` NaN | **`12,288` Inf**, `0` NaN |
| Final model output `[1, 256, 384]` | `0` NaN (`abs_max=5.767`) | **`98,304 / 98,304` NaN** | **`98,304 / 98,304` NaN** |

**Causal Intervention Test:** Clamping all `36` `Convert(int32 -> f32)` `MatMul_quant` cast inputs in `model_quantized.onnx` to `[-65504, 65504]` drops `NaN`s from `100%` to **`0 / 98,304`** (`batch=1`, pooled cosine `0.985802` GPU / `0.985197` CPU vs `CPU` quant `f32`) and **`0 / 589,824`** (`batch=6`, min pooled cosine `0.988701` GPU / `0.990098` CPU), confirming that the `int32 -> f16` cast boundary is both necessary and sufficient for the failure.

---

### Minimal Standalone 67-Line Reproducer (Zero Downloads)

Bundled verbatim at [`repro/repro_openvino_matmul_int32_f16_nan.py`](./repro/repro_openvino_matmul_int32_f16_nan.py). It constructs a 2-layer ONNX `MatMulInteger` (`int8 × int8 -> int32 -> Cast(f32) -> Mul(scale)`) graph whose valid unscaled `int32` accumulator is `±122,880` (`> 65,504.0`) while the scaled FP32 output is `±1.0`:

```python
#!/usr/bin/env python3
"""Minimal repro: OpenVINO f16 compression overflows MatMulInteger int32->f16."""

import tempfile

import numpy as np
import onnx
import openvino as ov
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


def build_model(k: int = 1024, scale1: float = 1.0 / 122880.0) -> onnx.ModelProto:
    w1 = np.ones((k, 2), dtype=np.int8)
    w1[:, 1] = -1
    w2 = np.array([[100, 0], [0, 100]], dtype=np.int8)
    nodes = [
        h.make_node("MatMulInteger", ["x", "w1"], ["m1"]),
        h.make_node("Cast", ["m1"], ["f1"], to=T.FLOAT),
        h.make_node("Mul", ["f1", "s1"], ["y1"]),
        h.make_node("Cast", ["y1"], ["q2"], to=T.INT8),
        h.make_node("MatMulInteger", ["q2", "w2"], ["m2"]),
        h.make_node("Cast", ["m2"], ["f2"], to=T.FLOAT),
        h.make_node("Mul", ["f2", "s2"], ["y2"]),
        h.make_node("Add", ["y1", "y2"], ["z"]),
        h.make_node("MatMul", ["z", "wsum"], ["out"]),
    ]
    inits = [
        nh.from_array(w1, "w1"),
        nh.from_array(np.array([scale1], np.float32), "s1"),
        nh.from_array(w2, "w2"),
        nh.from_array(np.array([0.01], np.float32), "s2"),
        nh.from_array(np.array([[1.5], [1.0]], np.float32), "wsum"),
    ]
    g = h.make_graph(
        nodes,
        "mm_int32_f16_nan",
        [h.make_tensor_value_info("x", T.INT8, [1, k])],
        [
            h.make_tensor_value_info("y1", T.FLOAT, [1, 2]),
            h.make_tensor_value_info("out", T.FLOAT, [1, 1]),
        ],
        inits,
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)])


def main() -> None:
    x = np.full((1, 1024), 120, dtype=np.int8)  # int32 accum = +-122,880 (>65,504)
    core = ov.Core()
    print(f"OpenVINO {ov.__version__} | unscaled int32=+-{1024 * 120}")
    with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
        onnx.save(build_model(), f.name)
        for label, dev, cfg in [
            ("CPU f32", "CPU", {"INFERENCE_PRECISION_HINT": "f32"}),
            ("CPU f16", "CPU", {"INFERENCE_PRECISION_HINT": "f16"}),
            ("GPU default", "GPU", {}),
            ("GPU f32", "GPU", {"INFERENCE_PRECISION_HINT": "f32"}),
            ("GPU ACCURACY", "GPU", {"EXECUTION_MODE_HINT": "ACCURACY"}),
        ]:
            out = core.compile_model(f.name, dev, cfg)({"x": x})
            print(f"{label:12s} | y1={out['y1'].tolist()} out={out['out'].tolist()}")


if __name__ == "__main__":
    main()
```

#### Observed Output vs. Positive Control (`x = 50`, `±51,200 <= 65,504`)
*(Recorded from direct execution of the bundled script; not stored in a separate JSON receipt.)*
- **With `x = 120` (`±122,880 > 65,504`):**
  - `CPU f32` / `GPU f32` / `GPU ACCURACY`: `y1 = [[1.0, -1.0]]`, `out = [[1.0]]`
  - `CPU f16` / `GPU default`: `y1 = [[inf, -inf]]`, `out = [[nan]]`
- **With `x = 50` (`±51,200 <= 65,504`, `scale1 = 1.0 / 51200.0`):** All five configurations stay finite (`1.0`–`1.001953125`).

---

### Suggested Fix Direction & Current Workaround

- **Suggested Fix:** Mark `Convert(int32 -> f32)` (and its immediate dequantization `Multiply` by `output_scale`) originating from integer matrix-multiplication accumulators (`MatMulInteger` / integer `MatMul` decompositions) as **FP16-compression-protected (`fp16_compression_is_disabled`)** until after dequantization scaling has brought values back into normalized FP16 range.
- **Workaround:** Compile affected QDQ `MatMulInteger` models with `{"INFERENCE_PRECISION_HINT": "f32"}` (on `GPU` or `CPU`) or `{"EXECUTION_MODE_HINT": "ACCURACY"}` (on `GPU`, without setting `INFERENCE_PRECISION_HINT=f16`).
