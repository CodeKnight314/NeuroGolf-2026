"""task175 v2: 21x21 closed-form diagonal bands (16454 -> ~6.7K).
- IV plane (1,1,21,21) einsum; diagonal color S = ReduceMax of the
  diag VECTOR einsum "bchw,ih,iw,c->i" (E21 twice, repeated subscript).
- diag override folded into the LUT: jIdx diag cells = 15, LUT16 =
  Concat(band table, S) — no eye mask, no Where.
- NaN-Pad to (30,30) replaces the +100 sentinel plane; Equal free.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


N = 21
E21 = ini(np.eye(N, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
onef = ini([1.0])
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
          np.float16)
r_ = np.arange(N)[:, None]
c_ = np.arange(N)[None, :]
jc = (np.abs(r_ - c_) // (np.minimum(r_, c_) + 2)).astype(np.int64)
jc[np.arange(N), np.arange(N)] = 15
jIdx = ini(jc, np.int64)
jiota = ini(np.arange(15, dtype=np.float16), np.float16)
c2h = ini([2.0], np.float16)
c1h = ini([1.0], np.float16)
nanh = ini([np.nan], np.float16)
pads4 = ini([0, 0, 30 - N, 30 - N], np.int64)

IV = n("Einsum", [E21, "input", E21, chio, onef], (1, 1, N, N),
       equation="ih,bchw,jw,c,x->bxij")
IVh = n("Cast", [IV], (1, 1, N, N), F16, to=F16)
dgv = n("Einsum", ["input", E21, E21, chio], (N,),
        equation="bchw,ih,iw,c->i")
S = n("Cast", [n("ReduceMax", [dgv], (1,), axes=[0], keepdims=1)],
      (1,), F16, to=F16)
M = n("ReduceMax", [IVh], (1,), F16, axes=[0, 1, 2, 3], keepdims=0)
nodes.pop(); vinfo.pop(); cnt -= 1
M2 = n("ReduceMax", [IVh], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
sh1 = ini([1], np.int64)
M = n("Reshape", [M2, sh1], (1,), F16)

Sm2 = n("Sub", [S, c2h], (1,), F16)
t = n("Add", [jiota, Sm2], (15,), F16)
f = n("Floor", [n("Div", [t, M], (15,), F16)], (15,), F16)
w = n("Sub", [t, n("Mul", [f, M], (15,), F16)], (15,), F16)
col = n("Add", [w, c1h], (15,), F16)
tbl = n("Concat", [col, S], (16,), F16, axis=0)
G = n("Gather", [tbl, jIdx], (N, N), F16, axis=0)
V30 = n("Pad", [G, pads4, nanh], (30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task175",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task175_bands2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task175_bands2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task175.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task175_bands2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
