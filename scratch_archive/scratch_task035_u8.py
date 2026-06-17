"""task035 u8 partial golf (was 6327). Edge-projection overlay on 10x10.

LOCKS f16: Ve=Einsum(input) f32; V f16 (blk/nz/markV + many consumers); markV/lV/rV/tV/bV f16
(feed the 4 edge ReduceSums); rterm/rtop/cterm/clft f16 (ReduceMin bt/bl - NO u8 kernel). RECOVERS
u8: the proj-broadcast-assembly. proj=ReduceSum f16 -> Cast to u8 (lprojU/rprojU/tprojU/bprojU);
colLf/colRf/rowTf/rowBf=Cast(bool->u8); cL/cR/cT/cB=Mul(projU,maskU); o1/o2/overlay=Add;
ovb=Greater(overlay,halfu) BOOL; outV=Where(ovb,overlay,Vu8) [Vu8=Cast(V->u8) split]; outV4=Reshape;
oh=Equal(outV4,palU). half dual -> keep f16 + halfu; pal u8-exclusive -> recolor. oh stays bool,
output=Pad(oh) bool. 264/264 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8

PROJ = {"lproj": ("lprojU", [10, 1]), "rproj": ("rprojU", [10, 1]),
        "tproj": ("tprojU", [1, 10]), "bproj": ("bprojU", [1, 10])}


def build():
    m = onnx.load("work/best/task035.onnx")
    g = m.graph
    FLIP = {"colLf", "colRf", "rowTf", "rowBf"}     # Cast(bool->f16) -> ->u8
    REWIRE = {"cL": ["lprojU", "colLf"], "cR": ["rprojU", "colRf"],
              "cT": ["tprojU", "rowTf"], "cB": ["bprojU", "rowBf"]}
    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out in PROJ:                 # ReduceSum(f16) then cast proj -> u8
            new.append(nd)
            uname, _ = PROJ[out]
            new.append(helper.make_node("Cast", [out], [uname], to=U8))
            continue
        if out in REWIRE:               # cL/cR/cT/cB = Mul(projU, maskU)
            nd.input[:] = REWIRE[out]
            new.append(nd)
            continue
        if out == "ovb":                # Greater(overlay, half) -> halfu
            nd.input[:] = ["overlay", "halfu"]
            new.append(nd)
            continue
        if out == "outV":               # Where(ovb, overlay, V) -> Vu8; inject Vu8 first
            new.append(helper.make_node("Cast", ["V"], ["Vu8"], to=U8))
            nd.input[:] = ["ovb", "overlay", "Vu8"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name == "pal":           # u8-exclusive (oh) -> recolor in place
            arr = np.asarray(onnx.numpy_helper.to_array(ini)).astype(np.uint8)
            keep.append(helper.make_tensor("pal", U8, list(ini.dims), arr.flatten().tolist()))
        else:
            keep.append(ini)             # half stays f16 (rhasb/chasb/nz)
    keep.append(helper.make_tensor("halfu", U8, [], [0]))   # >0.5 == >0 for non-neg ints
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"colLf", "colRf", "rowTf", "rowBf", "cL", "cR", "cT", "cB",
             "o1", "o2", "overlay", "outV", "outV4"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    for nm, sh in [("lprojU", [10, 1]), ("rprojU", [10, 1]), ("tprojU", [1, 10]),
                   ("bprojU", [1, 10]), ("Vu8", [10, 10])]:
        g.value_info.append(helper.make_tensor_value_info(nm, U8, sh))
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
    onnx.save(m, "/tmp/ng/task035_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task035_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task035.json"))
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
