"""task333: 2x2 3-square ray connectors (numpy-verified 265/265).
10x10; dots sharing a row/col with the square get a connecting ray
(between square and dot, exclusive) in the dot's color; <=1 dot per
half-line (probed).

Golf vs banked (24585): 10-frame V1 einsum; prefix/suffix reach via
triangular MatMuls (f16, 10x10 tris); per-direction ray = Min(cumA,1)
* Min(cumB,1); color via value-carrying row/col vectors (ReduceSum of
Vdot masked to the half-line); 4 direction contributions Add-combined
(rays never overlap); paint masked to empty cells.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
N = 10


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


E10 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
U = ini(np.triu(np.ones((N, N), np.float16)), np.float16)
L = ini(np.tril(np.ones((N, N), np.float16)), np.float16)
halfh = ini(np.float16(0.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
c15h = ini(np.float16(1.5), np.float16)
c4h = ini(np.float16(4.0), np.float16)
ax3 = ini([3], np.int64)
ax2 = ini([2], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)

S1 = (1, 1, N, N)

V = n("Einsum", [E10, "input", E10, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

threeb = n("Equal", [Vh, c4h], S1, BOOL)
three16 = n("Cast", [threeb], S1, F16, to=F16)
dotb = n("And", [n("Greater", [Vh, c15h], S1, BOOL),
                 n("Not", [threeb], S1, BOOL)], S1, BOOL)
dot16 = n("Cast", [dotb], S1, F16, to=F16)
Vdot = n("Mul", [Vh, dot16], S1, F16)


def mm(A, B, left=False):
    return (n("MatMul", [A, B], S1, F16) if not left
            else n("MatMul", [B, A], S1, F16))


def mini(x):
    return n("Min", [x, oneh], S1, F16)


RAYV = None
# (square-reach matmul, dot-reach matmul, reduce axis/shape)
for s_args, d_args, rax, vshape in (
        ((three16, U), (dot16, L), ax3, (1, 1, N, 1)),   # right rays
        ((three16, L), (dot16, U), ax3, (1, 1, N, 1)),   # left rays
        ((three16, L, True), (dot16, U, True), ax2, (1, 1, 1, N)),  # down
        ((three16, U, True), (dot16, L, True), ax2, (1, 1, 1, N))):  # up
    cs = mini(mm(*s_args))
    cd = mini(mm(*d_args))
    seg = n("Mul", [cs, cd], S1, F16)
    vvec = n("ReduceSum", [n("Mul", [Vdot, cs], S1, F16), rax],
             vshape, F16, keepdims=1)
    contrib = n("Mul", [seg, vvec], S1, F16)
    RAYV = contrib if RAYV is None else n("Add", [RAYV, contrib], S1,
                                          F16)

rayb = n("Greater", [RAYV, halfh], S1, BOOL)
emptyb = n("Equal", [Vh, oneh], S1, BOOL)
mask = n("And", [rayb, emptyb], S1, BOOL)
VO = n("Where", [mask, RAYV, Vh], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task333",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task333_rays.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task333_rays.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task333.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task333_rays.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
