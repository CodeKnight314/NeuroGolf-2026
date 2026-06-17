# Handoff — task160

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 10654, "points": 15.726309312523055, "params": 54, "memory": 10600, "arc_agi": {"right": 0, "wrong": 3}, "arc_gen": {"right": 0, "wrong": 262}, "error": "onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. Name:'safe_name_13' Status Message: kernel_shape is not compatible with W shape. kernel_shape: {1,1} W: {1,1,3,3} channels_last: 0", "target_cost": 4585, "cheaper": false}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=10654 err=onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. Name:'safe_name_13' Status Message: kernel_shape is not compatible with W shape. kernel_shape: {1,1} W: {1,1,3,3} channels_last: 0
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_21) Op (Mul) [ShapeInferenceError] Incompatible dimensions