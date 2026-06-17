"""task154 u8 value-tail golf (was 19318). Reflection/fill task on a fixed 15x15 grid.

LOCKS (stay f16/f32): V4=Conv(input,arange) f32 [1,1,30,30] 3600B; VN=Slice(V4) f32 900B (Conv head);
the EXTENT chain (row2/col2/ir/bot/nr2/nrb/irm/top/ic/right/nc2/ncb/icm/left) stays f16 because it
uses iotaC/iotaR coords + ReduceMin (no u8 kernel) + big=100; boxf stays f16 (feeds the extent
ReduceMax->Mul iotaC); the NEGATIVE index chain (it_2e/it_raw/it_idf etc, it_raw in [-10,10]) stays
f16 (u8 Sub wraps negatives) -> Cast to int32 for the 4 Gather indices.

RECOVERS to u8 (value/mask/fill/Ref/output chain, all small ints {0..6}): VNf=Cast(VN->u8) [was f16]
-> V=Reshape u8; box/F=Equal(V_u8,c{3,6}_u8) bool; Ftopf/Fbotf/Fleftf/Frightf=Cast(bool->u8) [was
f16]; Ftopp.. =Pad(u8) (default 0); RefTop.. =Gather(u8,int32idx); s1/s2/ssum=Add(u8); tmp=Where(
out5,c6_u8,c1u_u8); outV=Where(box,c3_u8,tmp); oV4=Reshape; oVp=Pad(u8) 1800->900; output=Equal(
oVp_u8,pal_u8) bool (free). Consts: pal/c3/c6->u8; c1 DUAL (f16 Subs nr2/nc2 + u8 Where tmp) -> split
c1u; half=0.5 -> halfu=0 (THRESHOLD COLLAPSE, ssum nonneg int). 266/266 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8

CAST_TO_U8 = {"VNf", "Ftopf", "Fbotf", "Fleftf", "Frightf"}     # were Cast(.->f16); boxf NOT here
U8_VI = {"VNf", "V", "Ftopf", "Fbotf", "Fleftf", "Frightf",
         "Ftopp", "Fbotp", "Fleftp", "Frightp",
         "RefTop", "RefBot", "RefLeft", "RefRight",
         "s1", "s2", "ssum", "tmp", "outV", "oV4", "oVp"}


def build():
    m = onnx.load("work/best/task154.onnx")
    g = m.graph
    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in CAST_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "out5":               # Greater(ssum, half) -> Greater(ssum, halfu)
            nd.input[:] = ["ssum", "halfu"]
            new.append(nd)
            continue
        if out == "tmp":                # Where(out5, c6, c1) -> Where(out5, c6, c1u)
            nd.input[:] = ["out5", "c6", "c1u"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        nm = ini.name
        if nm == "pal":                 # [1..10] f16 -> u8 (u8-exclusive, feeds Equal(oVp,pal))
            keep.append(helper.make_tensor("pal", U8, list(ini.dims), list(range(1, 11))))
        elif nm == "c3":
            keep.append(helper.make_tensor("c3", U8, [], [3]))
        elif nm == "c6":
            keep.append(helper.make_tensor("c6", U8, [], [6]))
        else:
            keep.append(ini)            # c1 stays f16 (nr2/nc2 Subs); iotas/big/two/hi/c0/padlane f16
    keep.append(helper.make_tensor("c1u", U8, [], [1]))     # u8 sibling of c1 for the Where
    keep.append(helper.make_tensor("halfu", U8, [], [0]))   # >0.5 == >0 for nonneg int ssum
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in U8_VI:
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
    onnx.save(m, "/tmp/ng/task154_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task154_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task154.json"))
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
