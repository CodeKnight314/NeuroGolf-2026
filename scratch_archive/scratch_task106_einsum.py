"""task106 golf (was 1164). Rule: 2x upscale (each cell -> 2x2 block) of a 2x2 or 3x3 input
-> output (2H)x(2W) in {4x4, 6x6}. Dtype/structure-preserving surgical rewrite of
work/best/task106.onnx: the proven downstream (extent detect, Concat gather DATA = [9 cells,
255], the 1 Where 2-way size select, GatherElements, re-onehot Equal(palette), Pad->output)
is BYTE-IDENTICAL. Only the value-plane front end is swapped cheaper.

LEVER (value plane, same as task114): Slice_0 crop [1,10,3,3] f32 (360B) + ArgMax i64 (72B) ->
  vp = Einsum('nchw,c,Hh,Ww->nHW', input, arange(10), eye3x30, eye3x30) -> [1,3,3] f32 (36B)
  -> Cast u8 -> Reshape [1,1,3,3] = Cast_0_output. For a one-hot input sum_c c*onehot == ArgMax
  color (all-zero/color0 -> 0); verified 0/266 mismatch. ONE shared eye[3,30] (selects rows/cols
  0,1,2 = the top-left 3x3 crop) serves both axes (90 params). Cast-before-reshape.

No index lever here: task106 has a SINGLE Where (2-way size select) which is already minimal
(a Gather of a [2,36] table would cost MORE: gather out 144B + reshape 144B > the 144B Where).
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
F32 = TensorProto.FLOAT
SRC = "work/best/task106.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph

    arange = np.arange(10, dtype=np.float32)
    eye = np.zeros((3, 30), np.float32)
    eye[0, 0] = eye[1, 1] = eye[2, 2] = 1.0
    new_inits = {
        "ng_arange": arange,
        "ng_eye": eye,
        "ng_shape113": np.array([1, 1, 3, 3], np.int64),
    }
    drop_init = {"Constant_0_output", "Constant_1_output"}   # Slice_0 starts/ends (exclusive)
    keep = [it for it in g.initializer if it.name not in drop_init]
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for nm, arr in new_inits.items():
        g.initializer.append(numpy_helper.from_array(arr, nm))

    front = [
        helper.make_node("Einsum", ["input", "ng_arange", "ng_eye", "ng_eye"], ["ng_vp3"],
                         equation="nchw,c,Hh,Ww->nHW"),
        helper.make_node("Cast", ["ng_vp3"], ["ng_vp3u"], to=U8),
        helper.make_node("Reshape", ["ng_vp3u", "ng_shape113"], ["Cast_0_output"], allowzero=0),
    ]
    drop_node_out = {"Slice_0_output", "ArgMax_0_reduced"}
    rebuilt = []
    for nd in g.node:
        o = nd.output[0]
        if o == "Cast_0_output":      # old Slice->ArgMax->Cast color plane: drop (front[] rebuilds)
            continue
        if o in drop_node_out:
            continue
        rebuilt.append(nd)
    g.ClearField("node")
    g.node.extend(list(front) + rebuilt)

    drop_vi = {"Slice_0_output", "ArgMax_0_reduced"}
    vis = [vi for vi in g.value_info if vi.name not in drop_vi]
    g.ClearField("value_info")
    g.value_info.extend(vis)
    have = {vi.name for vi in g.value_info}
    for nm, tp, shp in [("ng_vp3", F32, [1, 3, 3]), ("ng_vp3u", U8, [1, 3, 3])]:
        if nm not in have:
            g.value_info.append(helper.make_tensor_value_info(nm, tp, shp))
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    os.makedirs("/tmp/ng", exist_ok=True)
    out = "/tmp/ng/task106_einsum.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task106.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()
