"""Generic r141 ONE-HOT OUTPUT COLLAPSE. For a net ending:
  Equal(value[1,1,h,w], palette[1,10,1,1]) -> Y[1,10,h,w]  then  Pad(Y, pads)->output
rewrite as: Pad(value -> [1,1,30,30], sentinel S) -> Equal(palette) -> output (FREE),
eliminating the fat [1,10,h,w] one-hot Y. S is chosen NOT in the palette (so the padded band
-> Equal=all-false=empty, matching the old bool-Pad value 0). Byte-exact self-check is the gate.

Usage: python3 work/collapse_onehot.py <tid> [--save path]
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

NP = {1: np.float32, 10: np.float16, 2: np.uint8, 6: np.int32, 7: np.int64}


def convert(tid, src=None):
    src = src or f"work/best/task{tid}.onnx"
    m = onnx.load(src)
    g = m.graph
    prod = {o: nd for nd in g.node for o in nd.output}
    vit = {vi.name: vi for vi in g.value_info}
    inits = {i.name: i for i in g.initializer}

    pad = next((nd for nd in g.node if nd.op_type == "Pad" and nd.output and nd.output[0] == "output"), None)
    if pad is None:
        print(f"REFUSE task{tid}: no Pad->output"); return None
    y = pad.input[0]
    eq = prod.get(y)
    if not eq or eq.op_type != "Equal":
        print(f"REFUSE task{tid}: Pad input not Equal"); return None
    ydt = vit[y].type.tensor_type.elem_type

    # identify value plane ([1,1,h,w]) vs palette ([1,10,1,1])
    def shp(n):
        return [d.dim_value for d in vit[n].type.tensor_type.shape.dim] if n in vit else None
    a, b = eq.input[0], eq.input[1]
    val, pal = (a, b) if (shp(a) and shp(a)[1] == 1) else (b, a)
    vs = shp(val)
    if not vs or len(vs) != 4 or vs[1] != 1:
        print(f"REFUSE task{tid}: value plane not [1,1,h,w] ({vs})"); return None
    vdt = vit[val].type.tensor_type.elem_type

    # palette values -> choose sentinel not present
    palvals = set()
    if pal in inits:
        palvals = set(np.round(numpy_helper.to_array(inits[pal]).flatten()).astype(int).tolist())
    sentinel = 100
    while sentinel in palvals:
        sentinel += 1
    cvname = f"i_cval{sentinel}"
    cval = numpy_helper.from_array(np.array(sentinel, NP.get(vdt, np.float16)), cvname)
    g.initializer.append(cval)

    keep = [n for n in g.node if n is not eq and n is not pad]
    pads_in = pad.input[1]
    extra = [pad.input[2]] if len(pad.input) > 2 else []  # carry mode? we override cval
    new_pad = helper.make_node("Pad", [val, pads_in, cvname], [val + "_p"], mode="constant")
    new_eq = helper.make_node("Equal", [val + "_p", pal], ["output"])
    g.ClearField("node")
    g.node.extend(keep + [new_pad, new_eq])

    vis = [vi for vi in g.value_info if vi.name != y]
    g.ClearField("value_info")
    g.value_info.extend(vis)
    g.value_info.append(helper.make_tensor_value_info(val + "_p", vdt, [1, 1, 30, 30]))
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    tid = int(sys.argv[1])
    out = f"/tmp/ng/task{tid}_collapse.onnx"
    if "--save" in sys.argv:
        out = sys.argv[sys.argv.index("--save") + 1]
    m = convert(tid)
    if m is None:
        sys.exit(2)
    onnx.checker.check_model(m)
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for ex in exs:
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
    print(f"task{tid} byte-exact: {ev - bad}/{ev}")
    if bad:
        print("  -> MISMATCH, not safe"); sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print(f"  cost={r.get('cost')} points={r.get('points'):.3f} ready={r.get('ready')} -> {out}")


if __name__ == "__main__":
    main()
