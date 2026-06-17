"""task180 (bbox-crop family): priority-resolution of overlapping color planes
on a 4x4 crop, then Pad to 30. Direct fp16 demote of the banked f32 net.

Rule (transcribed from the byte-exact banked net, opset10):
  crop channels 4,5,6,9 over rows/cols 0:4  (one-hot indicator planes)
  rem5=1-p5; mask6=p6*rem5; rem6=rem5-mask6; mask9=p9*rem6;
  rem9=rem6-mask9; mask4=p4*rem9; ch0=rem9-mask4
  out channels = [ch0,0,0,0, mask4, p5, mask6,0,0, mask9]; Pad spatial 4->30.
Golf: all working planes + concat in fp16 (was f32) -> ~halves memory.
Banked cost 1388; target ~972.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16, F32, I64 = TP.FLOAT16, TP.FLOAT, TP.INT64
nodes, inits, vinfo = [], [], []
cnt_ = 0


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=F16, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


axes = ini([1, 2, 3], np.int64, "axes")
ones = ini([1.0], np.float16, "ones_h")
zeros = ini(np.zeros((1, 1, 4, 4), np.float16), np.float16, "zeros_h")
pads = ini([0, 0, 0, 0, 0, 0, 26, 26], np.int64, "pads")
padv = ini(np.float16(0.0), np.float16, "padv")


def plane(start, end, tag):
    s = ini(start, np.int64, f"s_{tag}")
    e = ini(end, np.int64, f"e_{tag}")
    f = n("Slice", ["input", s, e, axes], [1, 1, 4, 4], F32, out=f"{tag}_f")
    return n("Cast", [f], [1, 1, 4, 4], F16, out=f"{tag}_h", to=F16)


# quadrants of an 8x8 input: p4=TL, p5=TR, p6=BL, p9=BR (exact from banked net)
p4 = plane([4, 0, 0], [5, 4, 4], "p4")
p5 = plane([5, 0, 4], [6, 4, 8], "p5")
p6 = plane([6, 4, 0], [7, 8, 4], "p6")
p9 = plane([9, 4, 4], [10, 8, 8], "p9")

rem5 = n("Sub", [ones, p5], [1, 1, 4, 4], out="rem5")
mask6 = n("Mul", [p6, rem5], [1, 1, 4, 4], out="mask6")
rem6 = n("Sub", [rem5, mask6], [1, 1, 4, 4], out="rem6")
mask9 = n("Mul", [p9, rem6], [1, 1, 4, 4], out="mask9")
rem9 = n("Sub", [rem6, mask9], [1, 1, 4, 4], out="rem9")
mask4 = n("Mul", [p4, rem9], [1, 1, 4, 4], out="mask4")
ch0 = n("Sub", [rem9, mask4], [1, 1, 4, 4], out="ch0")

cat = n("Concat", [ch0, zeros, zeros, zeros, mask4, p5, mask6, zeros, zeros, mask9],
        [1, 10, 4, 4], F16, out="cat", axis=1)
n("Pad", [cat, pads, padv], [1, 10, 30, 30], F16, out="output")

graph = H.make_graph(
    nodes, "task180",
    [H.make_tensor_value_info("input", F32, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", F16, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task180_f16.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task180_f16.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task180.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) > 0.0).astype(np.float32).__eq__(
                    onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task180_f16.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
