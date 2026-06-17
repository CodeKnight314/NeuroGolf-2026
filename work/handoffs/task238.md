# Handoff — task238

solved: False

## Synthesis
## Task 238 - Handoff

### Rule (VERIFIED CORRECT: check_rule 266/266 all_match=true)
Each input has two objects: a **frame** (rectangle made of 4 non-zero non-8 colors) and a **cross** (color 8 pattern). Output = crop to the frame's bounding box, then overlay the cross in the interior with **nearest-edge coloring**:

1. Find frame bbox (non-zero, non-8 cells) → output size (fh × fw)
2. Find cross bbox (color 8 cells)
3. **Cross fits in interior** (cross_h ≤ fh-2 AND cross_w ≤ fw-2): For each cross pixel at output (r,c), compute distances to 4 edges (d_top=r, d_bot=fh-1-r, d_left=c, d_right=fw-1-c). **Tie (count of min-distance edges > 1)** → color 8. **Unique closest** → that edge's color.
4. **Cross doesn't fit**: Fill entire interior with nearest-edge color (priority: top > bottom > left > right for tie-breaking).

### Python transform (verified)
```python
def transform(grid):
    g = np.array(grid)
    cross_mask = (g == 8)
    cr = np.where(cross_mask.any(axis=1))[0]; cc = np.where(cross_mask.any(axis=0))[0]
    cr0,cr1,cc0,cc1 = cr[0],cr[-1],cc[0],cc[-1]
    frame_mask = (g > 0) & (g != 8)
    fr = np.where(frame_mask.any(axis=1))[0]; fc = np.where(frame_mask.any(axis=0))[0]
    fr0,fr1,fc0,fc1 = fr[0],fr[-1],fc[0],fc[-1]
    fh,fw = fr1-fr0+1, fc1-fc0+1
    out = g[fr0:fr1+1, fc0:fc1+1].copy()
    cross_pat = cross_mask[cr0:cr1+1, cc0:cc1+1]
    ch,cw = cr1-cr0+1, cc1-cc0+1
    if ch <= fh-2 and cw <= fw-2:
        for r in range(ch):
            for c in range(cw):
                if cross_pat[r,c]:
                    or_,oc = 1+r, 1+c
                    dists = [or_, (fh-1)-or_, oc, (fw-1)-oc]
                    mn = min(dists)
                    if sum(d==mn for d in dists) > 1: out[or_,oc] = 8
                    else: out[or_,oc] = [out[0,oc], out[fh-1,oc], out[or_,0], out[or_,fw-1]][dists.index(mn)]
    else:
        for r in range(1,fh-1):
            for c in range(1,fw-1):
                dists = [r,(fh-1)-r,c,(fw-1)-c]
                mn = min(dists)
                ec = [out[0,c], out[fh-1,c], out[r,0], out[r,fw-1]]
                for i,d in enumerate(dists):
                    if d==mn: out[r,c]=ec[i]; break
    return out.tolist()
```

### What I tried building
Built a 268-node opset-10 JSON spec implementing this rule. Hit several compilation issues:
1. **GreaterEqual/LessEqual not in opset-10** → Fixed with Not(Less)/Not(Greater)
2. **Round not in opset-10** → Removed (Clip suffices)
3. **Type mismatch**: ArgMax returns int64, used in float Sub → Fixed with Cast to float after ArgMax+Reshape
4. **Clip inputs**: opset-10 Clip takes min/max as attributes not inputs → Fixed
5. **Reshape shape constant wrong**: `cidx1ds` had value [0] instead of [1] → Fixed
6. **oh_shape dims mismatch**: constant had dims [2] values [10,30,30] but declared dims [2] then changed values to 3-element → Need dims=[3] values=[10,30,30]

### IMMEDIATE NEXT STEP
Fix this ONE line in the spec JSON:
- `oh10_900`: change `"dims": [2]` to `"dims": [3]`, values to `[10, 30, 30]`
- Also verify `cidx1ds` has dims [1] values [1]
- Then compile_score. If runtime errors remain, use the `diff`/`hint` output to debug.

The transform logic is solid (266/266 verified). The graph construction is ~95% complete — just need to fix remaining type/shape issues in the spec. There may also be additional Reshape issues downstream; the key pattern is: all bounds from ArgMax must be Cast to float before any arithmetic, and all shape constants must have correct dims matching their values length.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Sub) bound to different types (tensor(float) and tensor(int64) in node (safe_name_99)."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node 'ge_r0' uses unknown op 'GreaterEqual'.
- 2. compile_score: ready=False cost=None err=Node 'outr' uses unknown op 'Round'.
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Sub) bound to different types (tensor(float) and tensor(int64) in node (safe_name_99).
- 4. compile_score: ready=False cost=None err=Graph has a cycle or unreachable nodes: ['fr0_f', 'fr1_f', 'fc0_f', 'fc1_f', 'cr0_f', 'cr1_f', 'cc0_f', 'cc1_f', 'fh_raw', 'fh', 'fw_raw', 'fw', 'ch_raw', 'cross_h', 'cw_raw', 'cross_w', 'fh2', 'fw2', 'gt_h', 'not_h', 'gt_w', 'not_w', 'fits', 'lt_r0', 'not_lt_r0', 'gt_r1', 'not_gt_r1', 'in_r', 'lt_c0', 'not_lt_c0', 'gt_c1', 'not_gt_c1', 'in_c', 'in_frame', 'teq_d', 'teq_a', 'teq', 'beq_d', 'beq_a', 'beq', 'leq_d', 'leq_a', 'leq', 'req_d', 'req_a', 'req', 'bor_r', 'bor_c', 'is_border', 'not_border', 'is_interior', 'out_r', 'out_c', 'fh_m1', 'd_top', 'd_bot', 'd_left', 'fw_m1', 'd_right', 'min_tb', 'min_lr', 'min_d', 'eqt_d', 'eqt_a', 'eqt', 'eqb_d', 'eqb_a', 'eqb', 'eql_d', 'eql_a', 'eql', 'eqr_d', 'eqr_a', 'eqr', 'eqt_f', 'eqb_f', 'eql_f', 'eqr_f', 'cnt', 'cnt_d', 'cnt_a', 'is_unique', 'is_tie', 'fc0p1', 'fr0p1', 'tc_ri', 'tc_ci', 'tc_idx', 'tc_idx2', 'tc_idx1d', 'tc_val', 'tc_vf', 'tc_v4', 'bc_ri', 'bc_ci', 'bc_idx', 'bc_idx2', 'bc_idx1d', 'bc_val', 'bc_vf', 'bc_v4', 'lc_ri', 'lc_ci', 'lc_idx', 'lc_idx2', 'lc_idx1d', 'lc_val', 'lc_vf', 'lc_v4', 'rc_ri', 'rc_ci', 'rc_idx', 'rc_idx2', 'rc_idx1d', 'rc_val', 'rc_vf', 'rc_v4', 'ut', 'ub', 'ul', 'ur', 'ut_f', 'ub_f', 'ul_f', 'ur_f', 'ec1', 'ec2', 'ec3', 'ec4', 'edge_col', 'tie_f', 'tie_col', 'interior_val', 'cross_r', 'cross_r2', 'cross_c', 'cross_c2', 'lt_zr', 'cr_vr', 'cr_vr2', 'cr_vr3', 'lt_zc', 'cr_vc', 'cr_vc2', 'cr_vc3', 'cr_v', 'cri', 'cci', 'cidx', 'cidx2', 'cidx_f', 'cidx_safe', 'cidx_safe2', 'cidx_i', 'cidx_1d', 'cap', 'cap_r', 'capf', 'crvf', 'cross_at', 'fit_val', 'net', 'neb', 'ntb', 'nel', 'ntbl', 'nm_t_f', 'nm_b', 'nm_b_f', 'nm_l', 'nm_l_f', 'nm_r_f', 'nfv1', 'nfv2', 'nfv3', 'nfv4', 'nfv12', 'nfv123', 'non_fit_val', 'interior_final', 'int_f', 'bdr_f', 'inf_f', 'bv', 'ic', 'cv', 'out30', 'outc', 'outi', 'out1d', 'outexp', 'eqmat', 'ohf', 'oht', 'oh3d', 'oh4d']
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_256", Clip, "", -1) : ("safe_name_255": tensor(float),"safe_name_3": tensor(float),"safe_name_7": tensor(float),) -> ("safe_name_256",) , Error Node(safe_name_256) with schema(::Clip:6) has input size 3 not in range [min=1, max=1].
- 6. compile_score: ready=False cost=None err=onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running Reshape node. Name:'safe_name_222' Status Message: /Users/runner/work/1/s/onnxruntime/core/providers/cpu/tensor/reshape_helper.h:47 onnxruntime::ReshapeHelper::ReshapeHelper(const TensorShape &, TensorShapeVector &, bool) input_shape_size == size was false. The input tensor cannot be reshaped to the requested shape. Input shape:{1,1,30,30}, requested shape:{1}
- 7. compile_score: ready=False cost=None err=Constant 'oh10_900' expects 2 value(s) for dims [2], got 3.