"""task199 v3: single cell (r,c,v); 4-chevron above (col parity match),
v falls to (r+1,c). Whole output = ONE broadcast Greater(A,B):
A (1,10,30,1) = einsum("xi,xc,y,z->yciz", S3, C3) with per-channel row
codes (ch0/ch4/chv selectors; chv dynamic), B (1,10,1,30) likewise with
col codes. Values pre-shifted so unselected channels (A=0) never fire
(B >= 8.5). v is never 0 or 4 in this task (checked). 266/266.

Row codes (+9): ch0: i<=r:9, r+1:10, r+2..H-1:11, >=H:0.
                ch4: i<=r:10 else 8.   chv: i==r+1(<H):10 else 0.
Col codes (+9): ch0: j==c:10.5, par:9.5, mis:8.5, >=W:20.
                ch4: par(in-grid):9 else 11.   chv: j==c:9 else 20.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


nz10 = ini([0.0] + [1.0] * 9)
chio = ini(np.arange(10, dtype=np.float32))
iota30 = ini(np.arange(30, dtype=np.float32))
i30 = ini(np.arange(30, dtype=np.float32))
par30 = ini((np.arange(30) % 2).astype(np.float32))
oh0h = ini(np.eye(10, dtype=np.float16)[0].reshape(1, 10), np.float16)
oh4h = ini(np.eye(10, dtype=np.float16)[4].reshape(1, 10), np.float16)
chalf = ini([0.5])
c1f = ini([1.0])
c2f = ini([2.0])
onefh = ini([1.0], np.float16)
k9h = ini([9.0], np.float16)
k10h = ini([10.0], np.float16)
k11h = ini([11.0], np.float16)
k8h = ini([8.0], np.float16)
k0h = ini([0.0], np.float16)
k105h = ini([10.5], np.float16)
k95h = ini([9.5], np.float16)
k85h = ini([8.5], np.float16)
k20h = ini([20.0], np.float16)
sh110 = ini([1, 10], np.int64)
ax0v = ini([0], np.int64)

# scalars
rf = n("Einsum", ["input", nz10, iota30], (1,), equation="bchw,c,h->b")
cf = n("Einsum", ["input", nz10, iota30], (1,), equation="bchw,c,w->b")
vf = n("Einsum", ["input", chio], (1,), equation="bchw,c->b")
occr = n("Einsum", ["input"], (30,), equation="bchw->h")
occc = n("Einsum", ["input"], (30,), equation="bchw->w")
rocb = n("Greater", [occr, chalf], (30,), BOOL)
cocb = n("Greater", [occc, chalf], (30,), BOOL)
pc = n("Sub", [cf, n("Mul", [n("Floor", [n("Mul", [cf, chalf], (1,))],
                              (1,)), c2f], (1,))], (1,))

# row condition bools (30,)
ler = n("LessOrEqual", [i30, rf], (30,), BOOL)
rp1 = n("Add", [rf, c1f], (1,))
eqr1 = n("And", [n("Equal", [i30, rp1], (30,), BOOL), rocb], (30,), BOOL)
# col condition bools (30,)
eqc = n("Equal", [i30, cf], (30,), BOOL)
parm = n("And", [n("Equal", [par30, pc], (30,), BOOL), cocb], (30,), BOOL)

# row codes (+9), each (30,) f16
s0 = n("Where", [ler, k9h,
                 n("Where", [eqr1, k10h,
                             n("Where", [rocb, k11h, k0h], (30,), F16)],
                    (30,), F16)], (30,), F16)
s4 = n("Where", [ler, k10h, k8h], (30,), F16)
sv = n("Where", [eqr1, k10h, k0h], (30,), F16)
# col codes (+9), each (30,) f16
t0 = n("Where", [n("Not", [cocb], (30,), BOOL), k20h,
                 n("Where", [eqc, k105h,
                             n("Where", [parm, k95h, k85h], (30,), F16)],
                    (30,), F16)], (30,), F16)
t4 = n("Where", [parm, k9h, k11h], (30,), F16)
tv = n("Where", [eqc, k9h, k20h], (30,), F16)

# channel selectors C3 (3,10) f16: rows = [ch0, ch4, chv]
ohv = n("Cast", [n("Equal", [chio, vf], (10,), BOOL)], (10,), F16,
        to=F16)
ohv2 = n("Reshape", [ohv, sh110], (1, 10), F16)
C3 = n("Concat", [oh0h, oh4h, ohv2], (3, 10), F16, axis=0)

sh330 = ini([3, 30], np.int64)
S3 = n("Reshape", [n("Concat", [s0, s4, sv], (90,), F16, axis=0), sh330],
       (3, 30), F16)
T3 = n("Reshape", [n("Concat", [t0, t4, tv], (90,), F16, axis=0), sh330],
       (3, 30), F16)

A = n("Einsum", [S3, C3, onefh, onefh], (1, 10, 30, 1), F16,
      equation="xi,xc,y,z->yciz")
B = n("Einsum", [T3, C3, onefh, onefh], (1, 10, 1, 30), F16,
      equation="xj,xc,y,z->yczj")
n("Greater", [A, B], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task199",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task199_greater.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task199_greater.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task199.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30:
                continue
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task199_greater.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
