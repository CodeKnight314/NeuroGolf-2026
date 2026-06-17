"""task013 u8 ramp-shift + Where-sentinel golf (was 9364). 3 big [1,1,30,30] planes -> u8/bool.

Baseline tail: pm99 = (term1+term2) - 99   [term1,term2 in 0..9, exactly one nonzero -> color 0..9]
               IGf  = colInf*rowInf          [f16 in-grid mask {0,1}, 1800B]
               igpm = IGf*pm99               [out-of-grid -> 0, dodges palette [-99,-90]; 1800B]
               output = Equal(igpm, palM99=[-99..-90])
The -99 offset is a NEGATIVE-ramp sentinel trick (0 = out-of-grid marker outside palette). It
blocks u8 (negatives). r136 RAMP-SHIFT: drop the offset (pm99 -> color 0..9) and rebuild the
out-of-grid sentinel additively-free via Where:
  term1U=Cast(term1->u8), term2U=Cast(term2->u8), pm99=Add(term1U,term2U)   [u8, 0..9, 900B]
  IG_bool=And(colInb,rowInb)                                                 [bool, 900B]
  igpm = Where(IG_bool, pm99, 255)                                          [u8, 900B]
  output = Equal(igpm, pal0=[0..9] u8)
The negative/fractional parity chain upstream (u_dAB in [-8,8], u_q fractional, Div/Floor) stays
f16 — the cast boundary is term1/term2 where values are already non-neg ints 0..9. Drops dead
colInf/rowInf/IGf/t1m99/c99. 5400B(3x1800 f16) -> 2700B(2x900 u8 + 900 bool). Byte-exact:
shift is value-preserving (Equal shift-invariant), 255 sentinel never matches 0..9.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
BOOL = TensorProto.BOOL


def build():
    m = onnx.load("work/best/task013.onnx")
    g = m.graph
    new_nodes = []
    for nd in g.node:
        out = nd.output[0]
        if out == "t1m99":            # drop the -99 Sub
            continue
        if out in ("colInf", "rowInf", "IGf"):  # dead after Where rewrite
            continue
        if out == "term1":
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["term1"], ["term1U"], to=U8))
            continue
        if out == "term2":
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["term2"], ["term2U"], to=U8))
            continue
        if out == "pm99":             # Add(t1m99,term2) -> Add(term1U,term2U), u8
            nd.input[:] = ["term1U", "term2U"]
            new_nodes.append(nd)
            continue
        if out == "igpm":             # Mul(IGf,pm99) -> Where(IG_bool,pm99,c255)
            new_nodes.append(helper.make_node("And", ["colInb", "rowInb"], ["IG_bool"]))
            nd.op_type = "Where"
            nd.input[:] = ["IG_bool", "pm99", "c255"]
            new_nodes.append(nd)
            continue
        new_nodes.append(nd)
    g.ClearField("node")
    g.node.extend(new_nodes)

    keep = []
    for ini in g.initializer:
        if ini.name == "c99":
            continue                  # dropped
        if ini.name == "palM99":
            keep.append(helper.make_tensor("palM99", U8, [1, 10, 1, 1], list(range(0, 10))))
        else:
            keep.append(ini)
    keep.append(helper.make_tensor("c255", U8, [], [255]))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # value_info: drop removed tensors, add new, retype the two big planes
    drop = {"t1m99", "colInf", "rowInf", "IGf"}
    vis = [vi for vi in g.value_info if vi.name not in drop]
    g.ClearField("value_info")
    for vi in vis:
        if vi.name in ("pm99", "igpm"):
            vi.type.tensor_type.elem_type = U8
        g.value_info.append(vi)
    g.value_info.append(helper.make_tensor_value_info("term1U", U8, [1, 1, 1, 30]))
    g.value_info.append(helper.make_tensor_value_info("term2U", U8, [1, 1, 30, 1]))
    g.value_info.append(helper.make_tensor_value_info("IG_bool", BOOL, [1, 1, 30, 30]))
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
    onnx.save(m, "/tmp/ng/task013_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task013_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task013.json"))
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
