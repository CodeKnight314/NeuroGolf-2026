"""task069 golf (was 14344). Rule: 10x10 grid has one TEMPLATE (connected non-0 non-8
colored shape) + K copies of its FOOTPRINT drawn in color 8. Output: stamp template
values onto every 8-copy (footprint-aligned), erase original template. Stamps never overlap.

LEVER (structural one-hot -> value-plane collapse). The current net (14344) works in the
FULL 10-channel one-hot domain: five [1,10,10,10] tensors (2000-4000B each) for the crop,
template, stamp, and a background-fill Conv. But the whole pipeline (Conv correlation +
ConvTranspose stamp) is LINEAR, so it collapses to a 1-channel value plane:
  - vp = Einsum value plane [1,1,10,10] (each cell = its color 0..9) -- replaces the
    [1,10,10,10] one-hot crop (4000B f32 + 2000B f16 -> ~400+200B).
  - M = (vp==8) 8-copy mask; F = (vp!=0)&(vp!=8) template footprint; tmpl = vp*F values.
  - C = Conv(M, F, pad9) correlation; peaks = Equal(C, sum F); S = ConvTranspose(peaks, tmpl)
    -> a [1,1,10,10] VALUE plane of stamps (ConvTranspose linear in weight => value of the
    one-hot stamp; stamps never overlap => each cell gets exactly one template value).
  - OUTPUT = S only. Template is erased (no peak stamps its own location => S=0 there);
    background = value 0 (implicit). So NO background-fill Conv is needed -- that whole
    [1,10,10,10] 2000B plane vanishes.
  - Re-onehot: Pad S->[1,1,30,30] with cval=100 (NOT in palette[0..9]) so the pad band
    Equal-matches no channel (-> all-zero out-of-grid, matching expected). Equal(palette)
    -> output, free. (the task364 r162 one-hot-collapse trick.)

All five fat [1,10,10,10] planes -> [1,1,10,10] (10x smaller) + drop the bg Conv. ~14344 -> ~5.3K.
Float-locked: Einsum/Conv/ConvTranspose/ReduceSum (no u8 kernel) stay f16; only the final
padded value plane goes u8 (values 0..9, cval 100 < 256).
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
U8 = TensorProto.UINT8
BOOL = TensorProto.BOOL

inits, nodes, vis = [], [], []


def ini(arr, name):
    inits.append(numpy_helper.from_array(arr, name))
    return name


def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(helper.make_node(op, ins, [outs], **attrs))
    if outs != "output":
        vis.append(helper.make_tensor_value_info(outs, tp, shape))
    return outs


def build():
    # --- constants ---
    ini(np.arange(10, dtype=np.float32), "arange")            # channel -> color weight
    eye = np.zeros((10, 30), np.float32)
    for i in range(10):
        eye[i, i] = 1.0                                       # select grid rows/cols 0..9
    ini(eye, "eye")
    ini(np.array([1, 1, 10, 10], np.int64), "sh11010")
    ini(np.array(8.0, np.float16), "c8")                      # 0-d scalar
    ini(np.array(0.5, np.float16), "c05")
    ini(np.array(1.0, np.float16), "one")
    ini(np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "padsHW")
    ini(np.array(100, np.uint8), "cval100")                   # 0-d, not in palette
    ini(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "palette")

    # --- value plane (Einsum: crop 10x10 + collapse channels to color value) ---
    n("Einsum", ["input", "arange", "eye", "eye"], "vp3", [1, 10, 10], F32,
      equation="nchw,c,Hh,Ww->nHW")
    n("Cast", ["vp3"], "vph", [1, 10, 10], F16, to=F16)
    n("Reshape", ["vph", "sh11010"], "vp", [1, 1, 10, 10], F16, allowzero=0)

    # --- masks ---
    n("Equal", ["vp", "c8"], "Mb", [1, 1, 10, 10], BOOL)          # 8-copies
    n("Cast", ["Mb"], "Mf", [1, 1, 10, 10], F16, to=F16)
    n("Greater", ["vp", "c05"], "nbb", [1, 1, 10, 10], BOOL)      # vp != 0
    n("Cast", ["nbb"], "nbf", [1, 1, 10, 10], F16, to=F16)
    n("Sub", ["one", "Mf"], "oneM", [1, 1, 10, 10], F16)          # 1 - M  (vp != 8)
    n("Mul", ["nbf", "oneM"], "F", [1, 1, 10, 10], F16)           # footprint = (vp!=0)&(vp!=8)
    n("Mul", ["vp", "F"], "tmpl", [1, 1, 10, 10], F16)            # template values

    # --- correlate 8-copies against footprint -> exact-fit peaks ---
    n("Conv", ["Mf", "F"], "C", [1, 1, 19, 19], F16, pads=[9, 9, 9, 9])
    n("ReduceSum", ["F"], "N", [1, 1, 1, 1], F16, keepdims=1)
    n("Equal", ["C", "N"], "pkb", [1, 1, 19, 19], BOOL)
    n("Cast", ["pkb"], "pkf", [1, 1, 19, 19], F16, to=F16)

    # --- stamp template values at every peak (one ConvTranspose) ---
    n("ConvTranspose", ["pkf", "tmpl"], "S", [1, 1, 10, 10], F16, pads=[9, 9, 9, 9])

    # --- re-onehot: pad with sentinel 100 (no palette match), Equal -> output (free) ---
    n("Cast", ["S"], "Su", [1, 1, 10, 10], U8, to=U8)
    n("Pad", ["Su", "padsHW", "cval100"], "Sp", [1, 1, 30, 30], U8, mode="constant")
    n("Equal", ["Sp", "palette"], "output", [1, 10, 30, 30], BOOL)

    g = helper.make_graph(nodes, "task069_vplane",
                          [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                          [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
                          inits, value_info=vis)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    m.ir_version = 7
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
    out = "/tmp/ng/task069_vplane.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task069.json"))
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
