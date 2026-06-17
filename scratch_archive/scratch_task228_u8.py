"""task228 u8 value-chain golf (was 8870). Box-corner detect + diagonal ejecta stamp.

SPINE (stays f32, input-coupling / ReduceSum-on-input): Vf=Einsum(...,input,...), count=
ReduceSum(input), cntNZ, maxc, bcm0=Cast(Equal(count,maxc)->f32), bcm, bcP, bcf=ReduceSum(bcP).
bc=Cast(bcf) and V=Cast(Vf) are the only bridges out of the spine -> retype to u8.

THE UNLOCK (ReduceSum->ReduceMax identity): the 4 corner-colour extractions are
  TLi = ReduceSum(Mul(V, TLip), axHW),  TLip = Equal(ridx,R)*Equal(cidx,C)  [ONE row x ONE col]
so TLiv = V masked to EXACTLY ONE cell (rest 0). On a single-nonzero non-neg plane
ReduceSum == ReduceMax (and ==0 when the mask is empty / value is 0). u8 ReduceSum has NO
kernel but u8 ReduceMax DOES -> rewrite those 4 nodes to ReduceMax(axes=[2,3] attr) and the
WHOLE non-spine chain (value plane + box mask + coords + corner/ejecta masks + output assembly)
becomes u8. Single-cell invariant is STRUCTURAL (mask = single-coord row Equal x single-coord
col Equal) so the rewrite is byte-exact on hidden data, not an overfit.

count=ReduceSum(input,axHW) and bcf=ReduceSum(bcP,ax1) are NOT rewritten (count is input-
coupling f32; bcf could tie-sum across channels -> keep exact). axHW stays (count still uses it).
range_probe: every non-spine tensor is a non-neg int <=10, no negatives/NaN/fractional, so
u8 is safe; all coord Subs (cN-ridx, R1-one, ...) stay >=0. Consts ridx/cidx/one/cN/pal16 ->u8;
E10/pal/onex/pal0/chNot0 stay f32. Pure value-preserving golf -> hidden-correct.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper as nh

U8 = TensorProto.UINT8

CORNER_REDSUM = {"TLi", "TRi", "BLi", "BRi"}   # ReduceSum -> ReduceMax (single-cell masked)
CASTS_TO_U8 = {"bc", "V", "boxMask",
               "TLipfr", "TLipfc", "TRipfr", "TRipfc", "BLipfr", "BLipfc", "BRipfr", "BRipfc",
               "eBRpfr", "eBRpfc", "eBLpfr", "eBLpfc", "eTRpfr", "eTRpfc", "eTLpfr", "eTLpfc",
               "inRf", "inCf"}
U8_TENSORS = CASTS_TO_U8 | CORNER_REDSUM | {
    "brow", "bcol", "rr1", "R1", "ridxR", "rr0", "R0t", "R0", "cc1", "C1", "cidxR", "cc0",
    "C0t", "C0", "R0p", "R1m", "C0p", "C1m", "R0m", "R1p", "C0m", "C1p",
    "TLip", "TLiv", "TRip", "TRiv", "BLip", "BLiv", "BRip", "BRiv",
    "eBRp", "eBR", "eBLp", "eBL", "eTRp", "eTR", "eTLp", "eTL",
    "es1", "es2", "eject", "interior", "keep", "cleared", "outval", "outp1", "padded"}
CONSTS_U8 = {"ridx", "cidx", "one", "cN", "pal16"}


def build():
    m = onnx.load("work/best/task228.onnx")
    g = m.graph
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CASTS_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        if nd.op_type == "ReduceSum" and nd.output[0] in CORNER_REDSUM:
            # ReduceSum(data, axes_input) -> ReduceMax(data) axes=[2,3] attr (single-cell => equal)
            keepdims = 1
            for a in nd.attribute:
                if a.name == "keepdims":
                    keepdims = a.i
            data = nd.input[0]
            nd.op_type = "ReduceMax"
            nd.ClearField("input"); nd.input.append(data)
            nd.ClearField("attribute")
            nd.attribute.append(helper.make_attribute("axes", [2, 3]))
            nd.attribute.append(helper.make_attribute("keepdims", keepdims))
    keep = []
    for ini in g.initializer:
        if ini.name in CONSTS_U8:
            arr = nh.to_array(ini).astype(np.uint8)
            keep.append(helper.make_tensor(ini.name, U8, list(arr.shape), arr.flatten().tolist()))
        else:
            keep.append(ini)   # E10/pal/onex/pal0/chNot0 f32; axHW/ax1/padTo30 i64
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for vi in g.value_info:
        if vi.name in U8_TENSORS:
            vi.type.tensor_type.elem_type = U8
    return m


def onehot(grid):
    g = np.asarray(grid)
    H, W = g.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, g[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    onnx.save(m, "/tmp/ng/task228_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task228_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task228.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, "shape", gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} evaluable ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()
