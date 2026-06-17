"""task225 u8 value-chain golf (was 3260). Three-zone dtype split.

V = Einsum(input,wval,E,E) f32 (input-coupling, locked). The net splits into THREE zones
bridged only by bool (Equal/GE/LE/And outputs are dtype-free):
  ZONE A (occupancy -> ArgMax, KEEP f16): nz,nzf,rocc,cocc feed ArgMax (no u8 ArgMax kernel).
  ZONE B (coordinate arithmetic, KEEP f16): pf,qf + p1,q1,pm2,pm1,pp2,pp3,qm2,qm1,qp2,qp3
    (Add/Sub vs ramps iotaR/iotaC; pm*/qm* go NEGATIVE -> signed -> f16). consts two16/three16.
  ZONE C (value plane, -> u8): Vh + all Mul/ReduceMax/Add band tensors + the mask casts. Range-
    probe: every value tensor is a non-neg int in [0,10]; the value chain has NO Sub (all Subs
    are coordinate) -> no u8 underflow, no overflow. u8 Mul/Add/ReduceMax/Pad/Equal OK @14.

Cast(V->u8) exact. Mask casts rEpf/rEp1f/cEqf/cEq1f/rTopf/rBotf/cLeftf/cRightf flip to u8;
nzf/pf/qf stay f16. THRESHOLD COLLAPSE half16=0.5 -> u8 0 (Vh>0.5 == Vh>0). palp1 -> u8.
SPLIT DUAL-ROLE one16=1: coordinate (Add/Sub pf/qf, keep f16) + value (Vp1=Add(outV,one16) ->
one16u8). Pure dtype golf -> hidden-correct.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
CASTS_TO_U8 = {"Vh", "rEpf", "rEp1f", "cEqf", "cEq1f", "rTopf", "rBotf", "cLeftf", "cRightf"}
U8_TENSORS = {"Vh", "vtop_", "vtop", "vbot_", "vbot", "a_", "A", "b_", "B", "c_", "Cc",
              "d_", "Dd", "tl", "tr", "topBand", "bl", "br", "botBand", "oT", "oB",
              "outer", "outV", "Vp1", "padded",
              "rEpf", "rEp1f", "cEqf", "cEq1f", "rTopf", "rBotf", "cLeftf", "cRightf"}


def build():
    m = onnx.load("work/best/task225.onnx")
    g = m.graph
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CASTS_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        if nd.output[0] == "Vp1":  # value Add uses the u8 copy of one16
            nd.input[:] = ["one16u8" if i == "one16" else i for i in nd.input]
    keep = []
    for ini in g.initializer:
        if ini.name == "half16":
            keep.append(helper.make_tensor("half16", U8, [], [0]))   # Vh>0.5 == Vh>0
        elif ini.name == "palp1":
            keep.append(helper.make_tensor("palp1", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)  # one16/two16/three16/iotaR/iotaC stay f16; wval/E f32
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
    onnx.save(m, "/tmp/ng/task225_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task225_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task225.json"))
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
