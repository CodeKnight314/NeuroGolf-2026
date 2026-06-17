"""task360: 10x9 with a vertical 5-line at col 4; output 10x4 = left half
overlaid with the MIRRORED right half (max union; zero conflicts in data).
Verified 266/266. Fixed sizes -> no sentinels, no N reads.

Two (1,10,10,4) slices -> chiota Convs -> f16 -> const rev4 Gather flip ->
Max -> Equal at 10x4 (400B) + free bool-Pad.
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


sL = ini([0, 0, 0], np.int64); eL = ini([10, 10, 4], np.int64)
sR = ini([0, 0, 5], np.int64); eR = ini([10, 10, 9], np.int64)
ax123 = ini([1, 2, 3], np.int64)
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
rev4 = ini([3, 2, 1, 0], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 20, 26], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

L = n("Slice", ["input", sL, eL, ax123], (1, 10, 10, 4))
R = n("Slice", ["input", sR, eR, ax123], (1, 10, 10, 4))
vL = n("Conv", [L, chiW], (1, 1, 10, 4))
vR = n("Conv", [R, chiW], (1, 1, 10, 4))
vLh = n("Cast", [vL], (1, 1, 10, 4), F16, to=F16)
vRh = n("Cast", [vR], (1, 1, 10, 4), F16, to=F16)
vRf = n("Gather", [vRh, rev4], (1, 1, 10, 4), F16, axis=3)
V = n("Max", [vLh, vRf], (1, 1, 10, 4), F16)
eq = n("Equal", [V, pal], (1, 10, 10, 4), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task360",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task360_fold.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task360_fold.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task360.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task360_fold.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
