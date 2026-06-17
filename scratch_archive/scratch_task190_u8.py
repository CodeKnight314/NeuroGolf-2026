"""task190 u8 value-chain golf (was 5928). 3-ZONE split (Einsum value plane + Conv/ArgMax occupancy).

V=Einsum(input,wval,E,E) f32 (input-coupling, LOCKED). Three zones bridged only by bool
(Greater/Equal/Less/And/Or outputs are dtype-free):
  ZONE A (occupancy -> Conv -> ArgMax, KEEP f16): nz->nzf, cnt2=Conv(nzf,k2), blk->blkf, prow,
    pcol feed ArgMax(pi/qi). Conv AND ArgMax have NO u8 kernel -> these stay f16. four16 matches
    cnt2 (f16). pi/qi int64 -> pf/qf=Cast f16.
  ZONE B (SIGNED coordinate arithmetic, KEEP f16): pf,qf + p1,q1,md=Sub(qf,pf),ad0,ad,pm1=Sub(
    pf,1),pp2,qm1,qp2. md & pm1/qm1 go NEGATIVE -> signed -> f16. consts iotaR/iotaC/diff/summ/
    one16/two16 stay f16 (compared to signed coords via Equal/Less/GE/LE -> operands must match).
  ZONE C (value plane, -> u8): Vh=Cast(V f32->u8 DIRECT, einsum value exact int 0-9), C=ReduceMax
    (the shape colour), the corner gather-by-mask chain vrm1_/vrm1/vrp2_/vrp2/tl_/vTL/tr_/vTR/bl_/
    vBL/br_/vBR (all Mul(value,onehot-mask)->ReduceMax = single-row/col gather, u8 ReduceMax OK),
    outMf/outV/Vp1/padded. range_probe: every value tensor non-neg int 0-9.
THRESHOLD COLLAPSE: half16=0.5 -> u8 0 (Greater(v,0.5)==Greater(v,0) for non-neg ints; used ONLY
in value-side Greater nz/TLs/TRs/BLs/BRs). SPLIT one16 (coord f16) + one16u8 (value Vp1=Add(outV,
one16)). palp1 -> u8. Mask casts rm1f/rp2f/cm1f/cp2f (bool->u8); nzf/blkf stay f16 (Conv/ArgMax).
Pure value-preserving dtype golf -> hidden-correct.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
CASTS_TO_U8 = {"Vh", "rm1f", "rp2f", "cm1f", "cp2f", "outMf"}
U8_TENSORS = {"Vh", "C", "rm1f", "rp2f", "cm1f", "cp2f",
              "vrm1_", "vrm1", "vrp2_", "vrp2", "tl_", "vTL", "tr_", "vTR",
              "bl_", "vBL", "br_", "vBR", "outMf", "outV", "Vp1", "padded"}


def build():
    m = onnx.load("work/best/task190.onnx")
    g = m.graph
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CASTS_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        if nd.output[0] == "Vp1":   # value Add uses the u8 copy of one16
            nd.input[:] = ["one16u8" if i == "one16" else i for i in nd.input]
    keep = []
    for ini in g.initializer:
        if ini.name == "half16":
            keep.append(helper.make_tensor("half16", U8, [], [0]))    # >0.5 == >0 for non-neg ints
        elif ini.name == "palp1":
            keep.append(helper.make_tensor("palp1", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)   # one16/two16/four16/iotaR/iotaC/diff/summ stay f16; wval/E f32
    keep.append(helper.make_tensor("one16u8", U8, [], [1]))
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
    onnx.save(m, "/tmp/ng/task190_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task190_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task190.json"))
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
