"""task244: NxN grid of BxB uniform blocks (size s) separated by single-color
stripe rows/cols; output = BxB matrix of block fill colors FLIPPED
horizontally. Verified 266/266 numpy (uniform rows == stripes exactly,
B<=4 observed, s in 2..5; net sized for B<=5).

s = ArgMax(row is uniform: ReduceMax over channels of row profile == H);
B = (H+1)/(s+1); two chained computed-index Gathers sample each block's
top-left cell (cols first, flip folded into cidx; out-of-range slots point
at col/row 29 which is always empty since N<=29); free Pad finish.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

I64 = TP.INT64
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt = 0


def ini(arr, dtype=np.float32, name=None):
    global cnt
    nm = name or f"i{cnt}"
    cnt += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt
    nm = out or f"t{cnt}"
    cnt += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


ax3 = ini([3], np.int64); ax123 = ini([1, 2, 3], np.int64)
c1 = ini([1.0]); c29 = ini([29.0]); c0 = ini([0.0])
iota6 = ini(np.arange(6, dtype=np.float32).reshape(1, 1, 1, 6))
shp6 = ini([6], np.int64)
pads = ini([0, 0, 0, 0, 0, 0, 24, 24], np.int64)

# --- H, s, B ---
tot = n("ReduceSum", ["input", ax123], (1, 1, 1, 1), keepdims=1)
Hf = n("Sqrt", [tot], (1, 1, 1, 1))
rprof = n("ReduceSum", ["input", ax3], (1, 10, 30, 1), keepdims=1)
rmax = n("ReduceMax", [rprof], (1, 1, 30, 1), axes=[1], keepdims=1)
uni = n("Equal", [rmax, Hf], (1, 1, 30, 1), BOOL)
unif = n("Cast", [uni], (1, 1, 30, 1), to=TP.FLOAT)
si = n("ArgMax", [unif], (1, 1, 1, 1), I64, axis=2, keepdims=1)
sf = n("Cast", [si], (1, 1, 1, 1), to=TP.FLOAT)
s1 = n("Add", [sf, c1], (1, 1, 1, 1))
H1 = n("Add", [Hf, c1], (1, 1, 1, 1))
Bf = n("Div", [H1, s1], (1, 1, 1, 1))

# --- index vectors (6 slots) ---
# cidx[J] = (B-1-J)*(s+1) if J<B else 29   (flip folded in)
Bm1 = n("Sub", [Bf, c1], (1, 1, 1, 1))
rj = n("Sub", [Bm1, iota6], (1, 1, 1, 6))
cx = n("Mul", [rj, s1], (1, 1, 1, 6))
jlt = n("Less", [iota6, Bf], (1, 1, 1, 6), BOOL)
cw = n("Where", [jlt, cx, c29], (1, 1, 1, 6))
ci = n("Cast", [cw], (1, 1, 1, 6), I64, to=I64)
cidx = n("Reshape", [ci, shp6], (6,), I64)
# ridx[I] = min(I*(s+1), 29)  (beyond grid rows are empty anyway)
rx = n("Mul", [iota6, s1], (1, 1, 1, 6))
rc = n("Clip", [rx, c0, c29], (1, 1, 1, 6))
ri = n("Cast", [rc], (1, 1, 1, 6), I64, to=I64)
ridx = n("Reshape", [ri, shp6], (6,), I64)

# --- sample block top-left cells ---
g1 = n("Gather", ["input", cidx], (1, 10, 30, 6), axis=3)
g2 = n("Gather", [g1, ridx], (1, 10, 6, 6), axis=2)
n("Pad", [g2, pads], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task244",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task244_blocks.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task244_blocks.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task244.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task244_blocks.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
