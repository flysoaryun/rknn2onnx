# Reconstructing an ONNX model from an RKNN container

This document describes an evidence-driven workflow for reconstructing an
ONNX graph from an RKNN deployment container when it retains inspectable graph
metadata and raw parameter tensors.

It is not a general-purpose `rknn -> onnx` converter. RKNN Toolkit2 supports
ONNX-to-RKNN conversion but does not expose a supported reverse-export API.
Many files are quantized, fused, encrypted, compressed, stripped, or contain
target-specific compiled code. In those cases, obtain the original export
pipeline instead of guessing.

## Before starting

- Only inspect models you own or are authorized to analyze.
- Preserve the source file unchanged and record a cryptographic hash locally.
- Treat a reconstructed graph as a hypothesis until it passes numerical tests
  against the original runtime.
- Never infer a network structure merely from a plausible sequence of floats.

## Required evidence

Extract or identify the following from the container before writing any ONNX:

1. Input/output tensor count, shapes, dtypes, layouts, and quantization fields.
2. Operator order and intermediate tensor shapes.
3. Each parameter tensor's byte offset, size, dtype, and expected shape.
4. Whether weights are raw values, packed values, or quantized values.
5. Matrix orientation for each linear or convolution layer.

The best calibration source is a separate known ONNX/RKNN pair created by the
same exporter family. Use it to prove the binary layout before applying that
layout to another container.

For a candidate tensor, verify all of these on the calibration pair:

```text
container byte range -> expected dtype -> expected shape -> source ONNX tensor
```

Do not continue unless the comparison is exact where exact equality is
expected. A near match may indicate the wrong offset, dtype, transpose,
quantization scale, or layer ordering.

## Identify the graph

Build a table from the container metadata before coding:

| Layer | Operator | Input shape | Output shape | Parameter tensors | Evidence |
| --- | --- | --- | --- | --- | --- |
| 0 | Linear / Conv / etc. | `...` | `...` | `weight_0`, `bias_0` | metadata + calibration |
| 1 | Activation | `...` | `...` | none | metadata |
| ... | ... | ... | ... | ... | ... |

For example, an ordinary feed-forward network can have a pattern such as:

```text
input [batch, feature_count]
  Linear feature_count -> hidden_0
  ELU
  Linear hidden_0 -> hidden_1
  ELU
  Linear hidden_1 -> output_count
output [batch, output_count]
```

The dimensions are only an example. Use dimensions proven by the actual
container.

## Rebuild a standard MLP graph

After tensor packing and shapes have been validated, create a standard ONNX
graph. The following template is for linear layers with ELU between all
non-final layers. `weights` must be in `(out_features, in_features)` order and
`biases` in `(out_features,)` order.

```python
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

widths = [FEATURE_COUNT, HIDDEN_0, HIDDEN_1, OUTPUT_COUNT]
weights = [...]  # One array per layer, shape (out_features, in_features)
biases = [...]   # One array per layer, shape (out_features,)

assert len(weights) == len(biases) == len(widths) - 1
initializers, nodes = [], []
current = "input"
for index, (weight, bias, source_width, target_width) in enumerate(
    zip(weights, biases, widths[:-1], widths[1:], strict=True)
):
    weight = np.asarray(weight)
    bias = np.asarray(bias, dtype=np.float32)
    assert weight.shape == (target_width, source_width)
    assert bias.shape == (target_width,)
    assert np.isfinite(weight).all() and np.isfinite(bias).all()
    weight_name, bias_name = f"linear_{index}.weight", f"linear_{index}.bias"
    gemm_name = f"linear_{index}.gemm"
    initializers.extend((
        numpy_helper.from_array(weight, weight_name),
        numpy_helper.from_array(bias, bias_name),
    ))
    # Common Linear storage is (out, in); transB=1 yields input @ weight.T + bias.
    nodes.append(helper.make_node("Gemm", [current, weight_name, bias_name], [gemm_name],
                                  name=f"linear_{index}", transB=1))
    if index < len(weights) - 1:
        output = f"activation_{index}"
        nodes.append(helper.make_node("Elu", [gemm_name], [output], name=output))
        current = output
    else:
        current = gemm_name

graph = helper.make_graph(
    nodes, "reconstructed_model",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", widths[0]])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", widths[-1]])],
    initializers,
)
model = helper.make_model(graph, producer_name="reconstruction-workflow")
onnx.checker.check_model(model)
onnx.save(model, Path("reconstructed.onnx"))
```

Use the dtype established by the calibration process. Do not downcast recovered
FP32 parameters merely to reduce file size, and do not reinterpret quantized
bytes as floating-point weights.

## Dynamic batch dimension

If a graph is already correct but has a fixed batch-1 interface, it can be made
batch-dynamic only when every operator supports a free first dimension.

```python
from pathlib import Path
import onnx

source = Path("reconstructed.fixed.onnx")
destination = Path("reconstructed.dynamic.onnx")
model = onnx.load(source)
for value in (*model.graph.input, *model.graph.output):
    batch_dim = value.type.tensor_type.shape.dim[0]
    batch_dim.ClearField("dim_value")
    batch_dim.dim_param = "batch"
onnx.checker.check_model(model)
onnx.save(model, destination)
```

Inspect the graph first. A fixed batch may also appear inside `Reshape`,
`Gather`, `Flatten`, or a constant shape tensor. Updating only input/output
metadata is not enough in that case.

## Validation is mandatory

### 1. Check the ONNX file

```bash
python - <<'PY'
import onnx
model = onnx.load("reconstructed.onnx")
onnx.checker.check_model(model)
print("valid ONNX")
PY
```

### 2. Check shapes and finite output

```bash
python - <<'PY'
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("reconstructed.onnx", providers=["CPUExecutionProvider"])
input_meta = session.get_inputs()[0]
feature_count = input_meta.shape[-1]
x = np.random.default_rng(7).standard_normal((8, feature_count), dtype=np.float32)
y = session.run(None, {input_meta.name: x})[0]
assert y.shape[0] == x.shape[0]
assert np.isfinite(y).all()
print("output shape:", y.shape)
PY
```

### 3. Check fixed and dynamic variants agree

When converting only the batch descriptor, the same sample must produce the
same output in both files:

```python
assert np.array_equal(fixed_output, dynamic_output[:1])
```

### 4. Compare against the original runtime

Use an inference-only harness for the original RKNN runtime. Feed the exact
same representative input arrays to both implementations and report:

```text
mean_absolute_error = mean(abs(onnx_output - rknn_output))
root_mean_square_error = sqrt(mean((onnx_output - rknn_output) ** 2))
maximum_absolute_error = max(abs(onnx_output - rknn_output))
```

Report the worst sample and output index, not only aggregate metrics. If the
model is part of a stateful or closed-loop system, validate the full input
construction, output scaling, timing, and bounded end-to-end behavior as well.

## Common failure modes

| Symptom | Likely cause | Response |
| --- | --- | --- |
| Shape error at inference | Fixed batch remains in graph or an inferred dimension is wrong | Inspect all shape-producing nodes and constants. |
| Correct shape, wrong magnitude | Wrong byte offset, dtype, quantization, or scale | Revisit metadata and calibration evidence. |
| Correct magnitude, wrong ordering | Weight transpose or output permutation | Compare intermediate activations layer by layer. |
| Some outputs disagree | Activation placement or bias extraction is wrong | Reconstruct one layer at a time. |
| No recognizable raw weights | Compression, encryption, quantization, or compiled code | Obtain the source model/export path; do not guess. |

## Handoff checklist

1. Preserve and hash the original RKNN locally.
2. Document all metadata and inferred tensor offsets.
3. Validate packing against a known calibration pair whenever possible.
4. Reconstruct the simplest graph matching the proven operator sequence.
5. Check the ONNX graph, shapes, finite outputs, and batch behavior.
6. Compare output arrays against the original RKNN runtime.
7. Only then use the reconstructed model in a larger application.
