"""task295 v2: 1xW input, left run of k cells color val; output (W/2)xW,
row r = k+r leading val cells. Verified 268/268.

ONE broadcast Greater(A, B) builds the whole one-hot picture (no v-plane,
no Equal): cell(ch,r,c) = A[ch,r] > B[ch,c] with per-channel signed slopes:
  val: A=k+r,        B=c+2000[c>=W]   -> lit iff c < k+r (and c < W)
  ch0: A=-(k+r)+0.5, B=-c+2000[c>=W]  -> lit iff k+r <= c < W
  oth: A=-1000,      B=0/2000         -> never
  bad rows (r >= W/2): A -= 2000 (additive, OUTSIDE the sign Mul) -> never.
A = w1*krow + (b - rsent); B = w1*ciota + csent; w1 = oneval - one0;
b = [0.5, -1000*9] + 1000*oneval. Output = Greater(A,B) itself (FREE,
broadcast (1,10,30,1)x(1,10,1,30)); row sentinel covers r in [W/2, 30).
Scalars k, k*val, W from three tiny Einsums over the free input.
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


R = 30  # full canvas: Greater IS the free output (no Pad)
nz10 = ini([0.0] + [1.0] * 9)
chio = ini(np.arange(10, dtype=np.float32))
chiov = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
one0h = ini(np.array([1] + [0] * 9, np.float16).reshape(1, 10, 1, 1),
            np.float16)
b0ch = ini(np.array([0.5] + [0.0] * 9, np.float16).reshape(1, 10, 1, 1),
           np.float16)
cnanh = ini([np.nan], np.float16)
ch05 = ini([0.5])
iRr = ini(np.arange(R, dtype=np.float16).reshape(1, 1, R, 1), np.float16)
iRrf = ini(np.arange(R, dtype=np.float32).reshape(1, 1, R, 1))
iCc = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), np.float16)
iCcf = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))

# scalars from free-input einsums
kf = n("Einsum", ["input", nz10], (1,), equation="bchw,c->b")
kvf = n("Einsum", ["input", chio], (1,), equation="bchw,c->b")
Wf = n("Einsum", ["input"], (1,), equation="bchw->b")
valf = n("Div", [kvf, kf], (1,))
valv = n("Reshape", [valf, ini([1, 1, 1, 1], np.int64)], (1, 1, 1, 1))

# per-channel slope/bias from one-hot of val
ovb = n("Equal", [chiov, valv], (1, 10, 1, 1), BOOL)
ovh = n("Cast", [ovb], (1, 10, 1, 1), F16, to=F16)
w1h = n("Sub", [ovh, one0h], (1, 10, 1, 1), F16)

# row side: krow = k + r, NaN on rows >= W/2 (NaN survives *0 and
# Greater(NaN, x) is always false -> row sentinel for every channel)
kh = n("Cast", [kf], (1,), F16, to=F16)
krow = n("Add", [iRr, kh], (1, 1, R, 1), F16)
Hpf = n("Mul", [Wf, ch05], (1,))
rgeb = n("GreaterOrEqual", [iRrf, Hpf], (1, 1, R, 1), BOOL)
krown = n("Where", [rgeb, cnanh, krow], (1, 1, R, 1), F16)
A1 = n("Mul", [krown, w1h], (1, 10, R, 1), F16)
A = n("Add", [A1, b0ch], (1, 10, R, 1), F16)

# col side: B = w1*c, NaN on cols >= W; inert channels: 0 > 0 = false
cgeb = n("GreaterOrEqual", [iCcf, Wf], (1, 1, 1, 30), BOOL)
B1 = n("Mul", [iCc, w1h], (1, 10, 1, 30), F16)
B = n("Where", [cgeb, cnanh, B1], (1, 10, 1, 30), F16)

n("Greater", [A, B], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task295",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task295_stairsv2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task295_stairsv2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task295.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30 or max(np.array(ex["output"]).shape) > 30:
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task295_stairsv2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
