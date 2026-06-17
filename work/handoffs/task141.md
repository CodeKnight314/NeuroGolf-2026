# Handoff — task141

solved: False

## Synthesis

TASK 141 - X pattern through colored cell (OPTIMIZE mode, current cost 7757)

RULE (verified 265/265): Find the single non-zero cell at (r0,c0) with color k. Draw an X pattern: output[r,c] = k where |r-r0| == |c-c0|, else 0. Grid is same size as input.

NEARBY CHEAP SOLUTION: task097 (cost 910) uses a single Conv with a 10x10x3x3 kernel. This task's rule (draw X from a single cell) could potentially be a single Conv if the kernel encodes the distance-from-center diagonal pattern. But the challenge is that the source cell position is DATA-DEPENDENT, so a fixed Conv can't draw an X at an arbitrary position.

APPROACH TRIED (ONNX graph via spec JSON):
1. Compute occ mask: Slice channels 1-9, ReduceMax → (1,1,30,30)
2. Find r0: row_has=ReduceMax(occ,axis=3), r0=ReduceSum(row_has*ROW,axis=2), Squeeze → scalar
3. Find c0: same pattern → scalar
4. Build point mask at (r0,c0): Less(|ROW1D-r0|, 0.5) Cast→float Reshape→(30,1), same for COL→(1,30), MatMul→(30,30) Reshape→(1,1,30,30)
5. Extract source color: input * point_mask, ReduceSum spatial → (1,10,1,1)
6. Compute X mask: Sub(RC_SUM, r0+c0)→d1, Abs→Less(0.5)→m1; same for RC_DIFF→m2; Or(m1,m2)
7. Output: Cast(Or_mask) * src_color → (1,10,30,30)

CRITICAL OPSET-10 GOTCHA: Squeeze in opset-10 takes axes as ATTRIBUTE (not input). The spec format needs `"attrs": {"axes": [1,2,3]}` not a second input. This was the main blocker.

LESS→bool issue: Less outputs bool. Cast to FLOAT (to=1) needed before MatMul. Or works on bool inputs. Max does NOT work on bool.

FAILED GRAPH ATTEMPT: First compile_score attempt (with ReduceSum over all input channels instead of point extraction) produced wrong values (10 everywhere). Second attempt with correct logic failed at compile stage due to Squeeze input-count error.

NEXT STEPS:
1. Rebuild spec with Squeeze axes as attribute: `{"attrs": {"axes": [1,2,3]}}`
2. Ensure Cast(to=1) for FLOAT after Less before MatMul
3. All other ops verified to work: Slice, ReduceMax, ReduceSum, Mul, Add, Sub, Abs, Less, Or, Cast, MatMul, Reshape
4. Use compile_graph to test ONNX directly before writing spec
5. For cost reduction: the two large constants RC_SUM and RC_DIFF are (1,1,30,30)=900 floats each = ~7200 bytes. Consider computing them dynamically: RC_SUM = ROW + COL, RC_DIFF = ROW - COL using Add/Sub ops (adds 2 ops but saves ~7200 bytes in initializers if they can be computed rather than stored).


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_21) of operator (Max) in node (safe_name_25) is invalid.", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_21) of operator (Max) in node (safe_name_25) is invalid.
- 4. compile_score: ready=False cost=59113 err=None
- 5. compile_score: ready=False cost=None err=onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Non-zero status code returned while running Gather node. Name:'safe_name_29' Status Message: indices element out of data bounds, idx=12 must be within the inclusive range [-1,0]
- 6. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_26", Squeeze, "", -1) : ("safe_name_25": tensor(float),"safe_name_10": tensor(int64),) -> ("safe_name_26",) , Error Node(safe_name_26) with schema(::Squeeze:1) has input size 2 not in range [min=1, max=1].
- 7. compile_score: ready=False cost=103409 err=None