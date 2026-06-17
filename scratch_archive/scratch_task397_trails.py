"""task397: each 2x2 colored block drips a trail of 3s below it, length =
number of DISTINCT colors in the block (1..4), cols = block cols. Verified
266/266 numpy; grids always 10x10; no clips/overlaps/adjacent blocks in data.

Crop ch1-9 to 10x10 f16. Per-channel window presence = MaxPool 2x2
(pads right/bottom); distinct count kpl = Conv(ones over ch). Anchor =
Equal(Conv(occ, 2x2 ones), 4) (zero-padding kills edge windows). A = anchor *
kpl carries k. Trail: for t=1..4, B_t = (A >= t) shifted down by t+1 via
1-column Convs; sum, expand right 1 col, threshold. V = IV + 3*trail;
Pad(value=100); Equal palette bool out.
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


ax123 = ini([1, 2, 3], np.int64)
st = ini([1, 0, 0], np.int64); en = ini([10, 10, 10], np.int64)
ones9 = ini(np.ones((1, 9, 1, 1), np.float16), np.float16)
vals9 = ini(np.arange(1, 10, dtype=np.float16).reshape(1, 9, 1, 1), np.float16)
k22 = ini(np.ones((1, 1, 2, 2), np.float16), np.float16)
c4h = ini([4.0], np.float16)
c3h = ini([3.0], np.float16)
padv = ini(np.float16(100.0), np.float16)
pads = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

inc = n("Slice", ["input", st, en, ax123], (1, 9, 10, 10))
inh = n("Cast", [inc], (1, 9, 10, 10), F16, to=F16)
bp = n("MaxPool", [inh], (1, 9, 10, 10), F16, kernel_shape=[2, 2],
       pads=[0, 0, 1, 1])
kpl = n("Conv", [bp, ones9], (1, 1, 10, 10), F16)
occ = n("Conv", [inh, ones9], (1, 1, 10, 10), F16)
IV = n("Conv", [inh, vals9], (1, 1, 10, 10), F16)
s4 = n("Conv", [occ, k22], (1, 1, 10, 10), F16, pads=[0, 0, 1, 1])
blkb = n("Equal", [s4, c4h], (1, 1, 10, 10), BOOL)
blkf = n("Cast", [blkb], (1, 1, 10, 10), F16, to=F16)
A = n("Mul", [blkf, kpl], (1, 1, 10, 10), F16)

# trail seeds: (A >= t), t=1..4, as 4 channels; one Conv shifts channel t
# down by t+1 AND expands right 1 col (kernel row at height 4-t, both cols)
thr4 = ini(np.array([0.5, 1.5, 2.5, 3.5], np.float16).reshape(1, 4, 1, 1),
           np.float16)
gb4 = n("Greater", [A, thr4], (1, 4, 10, 10), BOOL)
gf4 = n("Cast", [gb4], (1, 4, 10, 10), F16, to=F16)
Wd = np.zeros((1, 4, 6, 2), np.float16)
for tt in range(4):
    Wd[0, tt, 3 - tt, :] = 1
Wdrip = ini(Wd, np.float16)
S = n("Conv", [gf4, Wdrip], (1, 1, 10, 10), F16, pads=[5, 1, 0, 0])
c1h = ini([1.0], np.float16)
S1 = n("Min", [S, c1h], (1, 1, 10, 10), F16)
t3 = n("Mul", [S1, c3h], (1, 1, 10, 10), F16)
V = n("Add", [IV, t3], (1, 1, 10, 10), F16)
Vp = n("Pad", [V, pads, padv], (1, 1, 30, 30), F16)
n("Equal", [Vp, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task397",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task397_trails.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task397_trails.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task397.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task397_trails.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
