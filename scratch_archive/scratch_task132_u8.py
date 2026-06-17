"""task132 u8 VALUE+COORD+PRESENCE-CHAIN golf (was 12029). NON-wall task. dtype-only replica.

Net: row/col presence (ReduceMax of one-hot input) -> per-channel fill extents (iota/rev ramps
+ ReduceMax + Sub + GE/LE -> bool fill masks) -> a single Einsum valp=Einsum(rfk,cfk) builds the
color value plane -> Where(ingrid, valp, 99) -> Pad(sent 200) -> Equal(palette) -> output.

The ONLY no-u8-kernel op is the single Einsum (valp). EVERYTHING else (ReduceMax x8, Mul, Slice,
Sub, GE/LE, And, Where, Greater, Pad, Equal) has a u8 kernel. So:
  - KEEP f32: rowpresR/colpresR (ReduceMax of f32 `input` => input-coupling locked).
  - KEEP f16 (Einsum island, Einsum needs float operands): rff, cff, rfk0, rfk, cfk, valp + const kw.
  - CONVERT to u8: the presence chain (rowpresRh/colpresRh = Cast(rowpresR->u8) since {0,1};
    rowpres0/colpres0/rowpres/colpres), the coord chain (rmul/rmax/rrev/rmm/rmin + col twins,
    all non-neg ints <=14), the "any" chain (rowanyR/rowany0/rowany/col twins/ingf {0,1}), and
    the value tail (insert valp_u8=Cast(valp->u8) [valp in 0..9]; masked=Where(ingrid,valp_u8,
    c99); mv4). DROP the redundant mvu8=Cast(mv4->u8) (mv4 is now u8) -> Pad reads mv4 directly.
  - bool stays bool: rge/rle/cge/cle/rowfill/colfill/ingrid.

Consts -> u8: chmask, iotaR/revR/iotaC/revC ([0..14]/[14..0]), Nm1(14), c99(99), half16 0.5->0
  (integer-equivalent: Greater(ingf in {0,1}, 0.5) == Greater(ingf, 0)). kw stays f16.

range_probe: ALL value/coord/presence planes non-neg int <=99 (u8-safe). Structural: one-hot
input => {0,1} presence; ramps 0..14; colors 0..9; sentinels 99/200 < 256. No negatives =>
no Cast(f32->u8) saturation. Save ~2900B (12029 -> ~9100).
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8

# value_info tensors to retype -> u8 (valp_u8 added as a new node output)
U8_TENSORS = [
    "rowpresRh", "colpresRh", "rowpres0", "colpres0", "rowpres", "colpres",
    "rmul", "rmax", "rrev", "rmm", "rmin",
    "cmul", "cmax", "crev", "cmm", "cmin",
    "rowanyR", "rowany0", "rowany", "colanyR", "colany0", "colany", "ingf",
    "masked", "mv4",
]
# consts -> u8 (value preserved except half16 0.5 -> integer-equivalent 0)
CONST_U8 = {
    "chmask": None, "iotaR": None, "revR": None, "iotaC": None, "revC": None,
    "Nm1": None, "c99": None, "half16": np.array(0, np.uint8),
}


def build():
    m = onnx.load("work/best/task132.onnx")
    g = m.graph

    # ---- consts -> u8 ----
    keep = []
    for it in g.initializer:
        if it.name in CONST_U8:
            ov = CONST_U8[it.name]
            if ov is None:
                a = numpy_helper.to_array(it)
                assert np.all(a == np.round(a)) and a.min() >= 0 and a.max() <= 255, (it.name, a.min(), a.max())
                ov = a.astype(np.uint8)
            keep.append(numpy_helper.from_array(ov, it.name))
        else:
            keep.append(it)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # ---- nodes: flip the two input-coupling Casts to u8, insert valp_u8, rewire Where + Pad, drop mvu8 ----
    new = []
    for nd in g.node:
        o = nd.output[0]
        if nd.op_type == "Cast" and o in ("rowpresRh", "colpresRh"):   # Cast(f32 {0,1} -> u8)
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd); continue
        if o == "masked":               # Where(ingrid, valp, c99): cast valp -> u8 first
            new.append(helper.make_node("Cast", ["valp"], ["valp_u8"], to=U8))
            nd.input[1] = "valp_u8"     # valp -> valp_u8 (c99 now u8 via const retype)
            new.append(nd); continue
        if nd.op_type == "Cast" and o == "mvu8":   # drop: mv4 is already u8
            continue
        if nd.op_type == "Pad" and o == "mpad":    # rewire Pad to read mv4 (was mvu8)
            nd.input[0] = "mv4"
            new.append(nd); continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    # ---- value_info: retype -> u8, add valp_u8, drop mvu8 ----
    vis = []
    for vi in g.value_info:
        if vi.name == "mvu8":
            continue                    # dropped
        if vi.name in U8_TENSORS:
            vi.type.tensor_type.elem_type = U8
        vis.append(vi)
    g.ClearField("value_info")
    g.value_info.extend(vis)
    g.value_info.append(helper.make_tensor_value_info("valp_u8", U8, [1, 15, 15]))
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
    out = "/tmp/ng/task132_u8.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task132.json"))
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
