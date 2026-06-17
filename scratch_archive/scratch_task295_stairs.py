"""task295: 1xW input, left run of k cells color val; output (W/2)xW, row r =
k+r leading val cells. Verified 268/268.

v-plane: v = Clip(val*(k+r-c), 0, val) + 100*[r>=W/2] + 100*[c>=W];
Equal(v, palette) -> bool output free. Four (1,1,30,30) f16 tensors total.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


ax23 = ini([2, 3], np.int64); ax1 = ini([1], np.int64); ax3 = ini([3], np.int64)
ax12 = ini([1, 2], np.int64)
half = ini([0.5]); halfc = ini([0.5])
nzf = ini(np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1))
vals = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
zero16 = ini(np.array(0, np.float16), np.float16)
c100 = ini([100.0], np.float16)
riota16 = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1), np.float16)
ciota16 = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), np.float16)
palx = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1))
cn = n("Mul", [counts, nzf], (1, 10, 1, 1))
k4 = n("ReduceSum", [cn, ax1], (1, 1, 1, 1))
pres = n("Greater", [cn, half], (1, 10, 1, 1), TP.BOOL)
pf = n("Cast", [pres], (1, 10, 1, 1), to=TP.FLOAT)
pv = n("Mul", [pf, vals], (1, 10, 1, 1))
val4 = n("ReduceSum", [pv, ax1], (1, 1, 1, 1))
csum = n("ReduceSum", ["input", ax12], (1, 1, 1, 30))
cp = n("Greater", [csum, halfc], (1, 1, 1, 30), TP.BOOL)
cpf = n("Cast", [cp], (1, 1, 1, 30), to=TP.FLOAT)
Wn = n("ReduceSum", [cpf, ax3], (1, 1, 1, 1))
Wh = n("Mul", [Wn, half], (1, 1, 1, 1))

k16 = n("Cast", [k4], (1, 1, 1, 1), F16, to=F16)
val16 = n("Cast", [val4], (1, 1, 1, 1), F16, to=F16)
W16 = n("Cast", [Wn], (1, 1, 1, 1), F16, to=F16)
Wh16 = n("Cast", [Wh], (1, 1, 1, 1), F16, to=F16)
val0 = n("Reshape", [val16, ini([1], np.int64)], (1,), F16)

kr = n("Add", [k16, riota16], (1, 1, 30, 1), F16)
kv = n("Mul", [kr, val16], (1, 1, 30, 1), F16)
civ = n("Mul", [ciota16, val16], (1, 1, 1, 30), F16)
t1 = n("Sub", [kv, civ], (1, 1, 30, 30), F16)
t2 = n("Clip", [t1, zero16, val0], (1, 1, 30, 30), F16)
rge = n("GreaterOrEqual", [riota16, Wh16], (1, 1, 30, 1), TP.BOOL)
rgef = n("Cast", [rge], (1, 1, 30, 1), F16, to=F16)
B = n("Mul", [rgef, c100], (1, 1, 30, 1), F16)
cge = n("GreaterOrEqual", [ciota16, W16], (1, 1, 1, 30), TP.BOOL)
cgef = n("Cast", [cge], (1, 1, 1, 30), F16, to=F16)
C = n("Mul", [cgef, c100], (1, 1, 1, 30), F16)
v2 = n("Add", [t2, B], (1, 1, 30, 30), F16)
v3 = n("Add", [v2, C], (1, 1, 30, 30), F16)
n("Equal", [v3, palx], (1, 10, 30, 30), TP.BOOL, out="output")

graph = H.make_graph(
    nodes, "task295",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task295_stairs.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task295_stairs.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task295.json"))
    bad = tot = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task295_stairs.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
