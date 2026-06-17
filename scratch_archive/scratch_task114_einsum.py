"""task114 golf (was 1249). Rule = replicate-pad by 1 (edge) + zero the 4 corners,
variable 2-3 grids -> output (H+2)x(W+2). Dtype/structure-preserving surgical rewrite of
work/best/task114.onnx: the proven downstream (extent detect, gather data, GatherElements,
re-onehot, Pad) is UNTOUCHED byte-for-byte; only two front pieces are swapped cheaper.

LEVER 1 (value plane): the f32 crop Slice_0 [1,10,3,3] (360B) + ArgMax i64 (72B) ->
  vp = Einsum('nchw,c,Hh,Ww->nHW', input, arange(10), eye3x30, eye3x30) -> [1,3,3] f32 (36B)
  -> Cast u8 -> Reshape [1,1,3,3] = Cast_0_output (identical color plane: for a one-hot input
  sum_c c*onehot == ArgMax color, all-zero/color0 -> 0; verified 0/266 mismatch). ONE shared
  eye[3,30] (rows/cols 0,1,2) serves both axes (90 params, not 180). Cast-before-reshape.

LEVER 2 (index select): the 2-level Where mux (3x i32 [1,1,25] = 300B) selecting among 4
  precomputed index arrays C13..C16 by (h3,w3) -> a single Gather of a [4,25] table.
  sel = 3 - 2*h3 - w3 (u8) maps (H3,W3)->0=C13, (H3,W2)->1=C14, (H2,W3)->2=C15, (H2,W2)->3=C16.
  h3/w3 are the existing u8 extent results Reshape_1/2_reshaped (the old bool Cast_2/Cast_4 are
  dropped). Gather indices must be int32 -> one Cast(sel->i32). Save ~95B + 2 fewer planes.

Everything else (Concat data [vp0..8, 255, 0], Slice_1/2 extent, Equal/Not/ReduceMax, the
GatherElements + Reshape_3 + Equal(palette) + Pad->output) is preserved verbatim.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
F32 = TensorProto.FLOAT
I32 = TensorProto.INT32

SRC = "work/best/task114.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph
    ini = {it.name: numpy_helper.to_array(it) for it in g.initializer}

    # ---- new initializers ----
    arange = np.arange(10, dtype=np.float32)                 # channel -> color weight
    eye = np.zeros((3, 30), np.float32)
    eye[0, 0] = eye[1, 1] = eye[2, 2] = 1.0                  # select rows/cols 0,1,2
    T = np.stack([ini["Constant_13_output"].reshape(25),
                  ini["Constant_14_output"].reshape(25),
                  ini["Constant_15_output"].reshape(25),
                  ini["Constant_16_output"].reshape(25)]).astype(np.int32)   # [4,25]
    new_inits = {
        "ng_arange": arange,
        "ng_eye": eye,
        "ng_idxtable": T,
        "ng_c2": np.array([2], np.uint8),
        "ng_c3": np.array([3], np.uint8),
        "ng_shape113": np.array([1, 1, 3, 3], np.int64),
        "ng_shape1125": np.array([1, 1, 25], np.int64),
    }

    drop_init = {"Constant_0_output", "Constant_1_output",
                 "Constant_13_output", "Constant_14_output",
                 "Constant_15_output", "Constant_16_output"}
    keep = [it for it in g.initializer if it.name not in drop_init]
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for nm, arr in new_inits.items():
        g.initializer.append(numpy_helper.from_array(arr, nm))

    # ---- new front-end + index nodes ----
    front = [
        helper.make_node("Einsum", ["input", "ng_arange", "ng_eye", "ng_eye"], ["ng_vp3"],
                         equation="nchw,c,Hh,Ww->nHW"),
        helper.make_node("Cast", ["ng_vp3"], ["ng_vp3u"], to=U8),
        helper.make_node("Reshape", ["ng_vp3u", "ng_shape113"], ["Cast_0_output"], allowzero=0),
    ]
    index = [
        helper.make_node("Mul", ["Reshape_1_reshaped", "ng_c2"], ["ng_selA"]),       # 2*h3
        helper.make_node("Add", ["ng_selA", "Reshape_2_reshaped"], ["ng_selB"]),     # 2*h3 + w3
        helper.make_node("Sub", ["ng_c3", "ng_selB"], ["ng_selC"]),                  # 3 - (2*h3+w3)
        helper.make_node("Cast", ["ng_selC"], ["ng_sel_i32"], to=I32),
        helper.make_node("Gather", ["ng_idxtable", "ng_sel_i32"], ["ng_gidx"], axis=0),
        helper.make_node("Reshape", ["ng_gidx", "ng_shape1125"], ["Where_2_output"], allowzero=0),
    ]

    drop_node_out = {"Slice_0_output", "ArgMax_0_reduced", "Cast_2_output",
                     "Cast_4_output", "Where_0_output", "Where_1_output", "Where_2_output"}
    # the old Cast that produced Cast_0_output is dropped (front[] re-creates it)
    rebuilt = []
    for nd in g.node:
        o = nd.output[0]
        if o == "Cast_0_output":      # old Slice->ArgMax->Cast color plane: drop (front[] rebuilds)
            continue
        if o in drop_node_out:
            continue
        rebuilt.append(nd)
    # assemble in topological order: front-end, then everything up to GatherElements, inject index before it
    out_nodes = list(front)
    for nd in rebuilt:
        if nd.op_type == "GatherElements":
            out_nodes.extend(index)
        out_nodes.append(nd)
    g.ClearField("node")
    g.node.extend(out_nodes)

    # ---- value_info: drop stale, add new (static shapes required) ----
    drop_vi = {"Slice_0_output", "ArgMax_0_reduced", "Cast_2_output", "Cast_4_output",
               "Where_0_output", "Where_1_output", "Where_2_output"}
    vis = [vi for vi in g.value_info if vi.name not in drop_vi]
    g.ClearField("value_info")
    g.value_info.extend(vis)
    add_vi = [
        ("ng_vp3", F32, [1, 3, 3]),
        ("ng_vp3u", U8, [1, 3, 3]),
        ("ng_selA", U8, [1]),
        ("ng_selB", U8, [1]),
        ("ng_selC", U8, [1]),
        ("ng_sel_i32", I32, [1]),
        ("ng_gidx", I32, [1, 25]),
        ("Where_2_output", I32, [1, 1, 25]),
    ]
    have = {vi.name for vi in g.value_info}
    for nm, tp, shp in add_vi:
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
    out = "/tmp/ng/task114_einsum.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task114.json"))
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
