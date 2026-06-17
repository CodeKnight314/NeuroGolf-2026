"""task163: 4-marker block teleport (numpy-verified 267/267). 11x11
3x3 lattice (5-lines at rows/cols 3,7). The unique 4-cell sits in
source block B = (r4//4, c4//4) at local position L = (r4%4, c4%4);
output = empty lattice + source block content copied to block L.

Golf vs banked (23949): 11-frame V1 einsum; 4-position via flat
ArgMax + Div/Mod; shift delta = 4*(L-B); source-masked V plane moved
by TWO wrap Gathers (Mod idx) — wrap artifacts provably impossible
(masked source rows only reachable at true targets); lattice from
iota Equals; Max(shifted, 1) restores empties.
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
N = 11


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


E11 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
oneh = ini(np.float16(1.0), np.float16)
c5h = ini(np.float16(5.0), np.float16)
c6h = ini(np.float16(6.0), np.float16)
c3hf = ini(np.float16(3.0), np.float16)
c7hf = ini(np.float16(7.0), np.float16)
c4i = ini(np.int64(4), np.int64)
c11i = ini(np.int64(11), np.int64)
ar11i = ini(np.arange(N, dtype=np.int64), np.int64)
sh121 = ini([121], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)
iotaRf = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
             np.float16)
iotaCf = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
             np.float16)

S1 = (1, 1, N, N)

V = n("Einsum", [E11, "input", E11, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

four16 = n("Cast", [n("Equal", [Vh, c5h], S1, BOOL)], S1, F16, to=F16)
fidx = n("ArgMax", [n("Reshape", [four16, sh121], (121,), F16)],
         (1,), I64, axis=0, keepdims=1)
r4 = n("Div", [fidx, c11i], (1,), I64)
c4 = n("Mod", [fidx, c11i], (1,), I64)


def blocal(p):
    B = n("Div", [p, c4i], (1,), I64)
    L = n("Mod", [p, c4i], (1,), I64)
    d = n("Mul", [n("Sub", [L, B], (1,), I64), c4i], (1,), I64)
    B0 = n("Mul", [B, c4i], (1,), I64)
    return d, B0


dr, Br0 = blocal(r4)
dc, Bc0 = blocal(c4)


Br0f = n("Cast", [Br0], (1,), F16, to=F16)
Bc0f = n("Cast", [Bc0], (1,), F16, to=F16)
rin = n("And", [n("GreaterOrEqual", [iotaRf, Br0f], (1, 1, N, 1),
                  BOOL),
                n("Less", [iotaRf, n("Add", [Br0f, c3hf], (1,), F16)],
                  (1, 1, N, 1), BOOL)], (1, 1, N, 1), BOOL)
cin = n("And", [n("GreaterOrEqual", [iotaCf, Bc0f], (1, 1, 1, N),
                  BOOL),
                n("Less", [iotaCf, n("Add", [Bc0f, c3hf], (1,), F16)],
                  (1, 1, 1, N), BOOL)], (1, 1, 1, N), BOOL)
srcm = n("Cast", [n("And", [rin, cin], S1, BOOL)], S1, F16, to=F16)
Vsrc = n("Mul", [Vh, srcm], S1, F16)

idxr = n("Mod", [n("Sub", [ar11i, dr], (N,), I64), c11i], (N,), I64)
idxc = n("Mod", [n("Sub", [ar11i, dc], (N,), I64), c11i], (N,), I64)
G1 = n("Gather", [Vsrc, idxr], S1, F16, axis=2)
shifted = n("Gather", [G1, idxc], S1, F16, axis=3)

lat = n("Or", [n("Or", [n("Equal", [iotaRf, c3hf], (1, 1, N, 1),
                          BOOL),
                        n("Equal", [iotaRf, c7hf], (1, 1, N, 1),
                          BOOL)], (1, 1, N, 1), BOOL),
               n("Or", [n("Equal", [iotaCf, c3hf], (1, 1, 1, N),
                          BOOL),
                        n("Equal", [iotaCf, c7hf], (1, 1, 1, N),
                          BOOL)], (1, 1, 1, N), BOOL)], S1, BOOL)
VO = n("Where", [lat, c6h, n("Max", [shifted, oneh], S1, F16)], S1,
       F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task163",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task163_teleport.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task163_teleport.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task163.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task163_teleport.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
