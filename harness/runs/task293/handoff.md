# Handoff — task293

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 103853, "points": 13.449268283294018, "params": 37, "memory": 103816, "arc_agi": {"right": 0, "wrong": 5}, "arc_gen": {"right": 0, "wrong": 262}, "error": "onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running Reshape node. Name:'safe_name_21' Status Message: /Users/runner/work/1/s/onnxruntime/core/providers/cpu/tensor/reshape_helper.h:47 onnxruntime::ReshapeHelper::ReshapeHelper(const TensorShape &, TensorShapeVector &, bool) input_shape_size == size was false. The input tensor cannot be reshaped to the requested shape. Input shape:{1,1,30}, requested shape:{1}", "target_cost": 23931, "cheaper": false}

## Attempt trail (verifier results)
- 1. compile_score: ready=None cost=None err=tool compile_score raised: 'utf-8' codec can't decode byte 0xbf in position 3: invalid start byte
- 2. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 3. compile_score: ready=False cost=None err=Node 'out' references unknown node 'result'.
- 4. compile_score: ready=False cost=103853 err=onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running Reshape node. Name:'safe_name_21' Status Message: /Users/runner/work/1/s/onnxruntime/core/providers/cpu/tensor/reshape_helper.h:47 onnxruntime::ReshapeHelper::ReshapeHelper(const TensorShape &, TensorShapeVector &, bool) input_shape_size == size was false. The input tensor cannot be reshaped to the requested shape. Input shape:{1,1,30}, requested shape:{1}