"""task019: 2x block-tile with diagonal-8 dilation (numpy 267/267).
Output = input tiled 2x2; then every EMPTY cell that has a
diagonally-adjacent NONZERO-colour cell (in the tiled grid, crossing
tile seams) becomes colour 8. Input never contains 8. Output is
2H x 2W (<= 30x30).

Construction (value-plane, no per-channel tiling):
- V0 = color+1 value plane = Conv(input, arange(1,11)) -> in-grid cell
  = colour+1 (1..10), out-of-grid = 0. Cast f16.
- tile by index Gather: rowIdx = iota - H*(iota>=H); for r<2H this is
  r%H, for r>=2H it indexes an OUT-OF-GRID row (V0=0) so the region
  beyond 2Hx2W is auto-zeroed (no mask needed). same for cols.
- colorMask = Vt>1.5; diag-neighbour count = Conv(colorMask, [[1,0,1],
  [0,0,0],[1,0,1]]); is8 = (Vt==1, i.e. empty in-grid) & (diag>0).
- Vfinal = Where(is8, 9, Vt); output = Equal(Vfinal, arange(1,11)).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I64 = TP.INT64
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
M = 30


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


S = (1, 1, M, M)
SS = (1, 1, 1, 1)

convW = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
diagK = ini(np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=np.float16
            ).reshape(1, 1, 3, 3), np.float16)
pal = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
iotaI = ini(np.arange(M, dtype=np.int64), np.int64)
half = ini(np.float16(0.5), np.float16)
c1_5 = ini(np.float16(1.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
c9h = ini(np.float16(9.0), np.float16)
ax2 = ini([2], np.int64)
ax3 = ini([3], np.int64)
sh1 = ini([1], np.int64)

# ---- value+1 plane, cast to f16 --------------------------------------
V0 = n("Cast", [n("Conv", ["input", convW], S, F32)], S, F16, to=F16)

# ---- grid height/width (scalars) -------------------------------------
u_row = n("ReduceMax", ["input"], (1, 1, M, 1), F32, axes=[1, 3], keepdims=1)
u_col = n("ReduceMax", ["input"], (1, 1, 1, M), F32, axes=[1, 2], keepdims=1)
Hi = n("Reshape", [n("Cast", [n("ReduceSum", [u_row, ax2], SS, F32,
        keepdims=1)], SS, I64, to=I64), sh1], (1,), I64)
Wi = n("Reshape", [n("Cast", [n("ReduceSum", [u_col, ax3], SS, F32,
        keepdims=1)], SS, I64, to=I64), sh1], (1,), I64)

# ---- tiling indices: iota - dim*(iota>=dim) --------------------------
rowIdx = n("Sub", [iotaI, n("Mul", [Hi, n("Cast", [n("GreaterOrEqual",
           [iotaI, Hi], (M,), BOOL)], (M,), I64, to=I64)], (M,), I64)], (M,), I64)
colIdx = n("Sub", [iotaI, n("Mul", [Wi, n("Cast", [n("GreaterOrEqual",
           [iotaI, Wi], (M,), BOOL)], (M,), I64, to=I64)], (M,), I64)], (M,), I64)
Vt = n("Gather", [n("Gather", [V0, rowIdx], S, F16, axis=2), colIdx], S, F16,
       axis=3)

# ---- diagonal-8 dilation ---------------------------------------------
cmf = n("Cast", [n("Greater", [Vt, c1_5], S, BOOL)], S, F16, to=F16)
diag = n("Conv", [cmf, diagK], S, F16, pads=[1, 1, 1, 1])
is8 = n("And", [n("Equal", [Vt, oneh], S, BOOL),
                n("Greater", [diag, half], S, BOOL)], S, BOOL)
Vfin = n("Where", [is8, c9h, Vt], S, F16)
n("Equal", [Vfin, pal], (1, 10, M, M), BOOL, out="output")

graph = H.make_graph(
    nodes, "task019",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, M, M))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, M, M))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task019_scale8.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task019_scale8.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task019.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            exp = onehot(ex["output"])
            if not ((out.astype(np.float32) > 0.0) == (exp > 0.0)).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task019_scale8.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
