"""task183: inner 8-pattern (between 1-walls) recolored by quadrant corner
colors; output = inner size (H-4 square, sizes 2/4/6).

Corner one-hot vectors read dynamically (MatMul with last-row/col one-hots);
color field = nested Where over quadrant half-masks on (1,10,6,*) f16;
out6 = Where(mask8, cf, ch0*region); Pad -> free output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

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


F16 = TP.FLOAT16
ax13 = ini([1, 3], np.int64)
ax2 = ini([2], np.int64)
half_ = ini([0.5])
iota30r = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
iota30c = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
onef = ini([1.0])
fourf = ini([4.0])
halff = ini([0.5])
iota6r = ini(np.arange(6, dtype=np.float32).reshape(1, 1, 6, 1))
iota6c = ini(np.arange(6, dtype=np.float32).reshape(1, 1, 1, 6))
ch0 = np.zeros((1, 10, 1, 1), np.float16); ch0[0, 0] = 1
ch0i = ini(ch0, np.float16)
s00 = ini([0, 0, 0], np.int64); e00 = ini([1, 1, 1], np.int64); ax013 = ini([0, 2, 3], np.int64)
s8 = ini([8, 2, 2], np.int64); e8 = ini([9, 8, 8], np.int64); ax123 = ini([1, 2, 3], np.int64)
sc0 = ini([0], np.int64); ec0 = ini([1], np.int64); ax3i = ini([3], np.int64)
sr0 = ini([0], np.int64); er0 = ini([1], np.int64); ax2i = ini([2], np.int64)
padsP = ini([0, 0, 0, 0, 0, 0, 24, 24], np.int64)

rowsum = n("ReduceSum", ["input", ax13], (1, 1, 30, 1))
rowp = n("Greater", [rowsum, half_], (1, 1, 30, 1), TP.BOOL)
rowpf = n("Cast", [rowp], (1, 1, 30, 1), to=TP.FLOAT)
Hn = n("ReduceSum", [rowpf, ax2], (1, 1, 1, 1))
Hm1 = n("Sub", [Hn, onef], (1, 1, 1, 1))
lastr = n("Equal", [iota30r, Hm1], (1, 1, 30, 1), TP.BOOL)
lastrf = n("Cast", [lastr], (1, 1, 30, 1), to=TP.FLOAT)
lastcT = n("Equal", [iota30c, Hm1], (1, 1, 1, 30), TP.BOOL)
lastcTf = n("Cast", [lastcT], (1, 1, 1, 30), to=TP.FLOAT)

edgecol = n("MatMul", ["input", lastrf], (1, 10, 30, 1))
colslice0 = n("Slice", ["input", sc0, ec0, ax3i], (1, 10, 30, 1))
TL = n("Slice", [colslice0, sr0, er0, ax2i], (1, 10, 1, 1))
TR = n("Slice", [edgecol, sr0, er0, ax2i], (1, 10, 1, 1))
BL = n("MatMul", [lastcTf, colslice0], (1, 10, 1, 1))
BR = n("MatMul", [lastcTf, edgecol], (1, 10, 1, 1))
TL16 = n("Cast", [TL], (1, 10, 1, 1), F16, to=F16)
TR16 = n("Cast", [TR], (1, 10, 1, 1), F16, to=F16)
BL16 = n("Cast", [BL], (1, 10, 1, 1), F16, to=F16)
BR16 = n("Cast", [BR], (1, 10, 1, 1), F16, to=F16)

n4 = n("Sub", [Hn, fourf], (1, 1, 1, 1))
hf = n("Mul", [n4, halff], (1, 1, 1, 1))
qrow = n("Less", [iota6r, hf], (1, 1, 6, 1), TP.BOOL)
qcol = n("Less", [iota6c, hf], (1, 1, 1, 6), TP.BOOL)
leftf = n("Where", [qrow, TL16, BL16], (1, 10, 6, 1), F16)
rightf = n("Where", [qrow, TR16, BR16], (1, 10, 6, 1), F16)
cf = n("Where", [qcol, leftf, rightf], (1, 10, 6, 6), F16)

m8 = n("Slice", ["input", s8, e8, ax123], (1, 1, 6, 6))
m8b = n("Greater", [m8, half_], (1, 1, 6, 6), TP.BOOL)
rl = n("Less", [iota6r, n4], (1, 1, 6, 1), TP.BOOL)
cl = n("Less", [iota6c, n4], (1, 1, 1, 6), TP.BOOL)
reg = n("And", [rl, cl], (1, 1, 6, 6), TP.BOOL)
regf = n("Cast", [reg], (1, 1, 6, 6), F16, to=F16)
bgf = n("Mul", [ch0i, regf], (1, 10, 6, 6), F16)
out6 = n("Where", [m8b, cf, bgf], (1, 10, 6, 6), F16)
n("Pad", [out6, padsP], (1, 10, 30, 30), F16, out="output")

graph = H.make_graph(
    nodes, "task183",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", F16, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task183_quad.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task183_quad.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task183.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task183_quad.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
