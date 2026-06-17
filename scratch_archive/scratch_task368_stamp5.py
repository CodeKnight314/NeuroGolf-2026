"""task368: 10x10 grid with one multicolor template shape and 1-2 solid
5-blocks of the same bbox size; output = each 5-block replaced by the
template pattern. Verified 265/265 (templates 3x3/3x4/4x3 -> 4x4 window).

- value plane: Conv(input, chiota) (3600B, only big tensor) -> 10x10 slice
  -> f16.
- anchors = Relu(Conv(m5, [[0,-1,0],[-1,1,0],[0,0,0]])) — exact 0/1 TL
  corners, no Equal.
- template kernel: bbox of (1-m5)*val via Min-clip profile ArgMaxes;
  dynamic Slice (1,1,4,4) of the f16 value plane, masked to true extent
  (over-read junk would stamp garbage).
- stamps = ConvTranspose(anchors, kernel) — places UNFLIPPED at each
  anchor; slice back to 10x10.
- V = (1-m5)*val10 + stamps; Pad(value=100) (grid always 10x10, the pad IS
  the sentinel); free Equal output.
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


G = 10
E10 = ini(np.eye(10, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
onef32 = ini([1.0])
s00 = ini([0, 0], np.int64); eGG = ini([G, G], np.int64)
ax23v = ini([2, 3], np.int64)
s5c = ini([5, 0, 0], np.int64); e5c = ini([6, G, G], np.int64)
ax123 = ini([1, 2, 3], np.int64)
oneh = ini([1.0], np.float16)
Kc = np.zeros((1, 1, 3, 3), np.float16)
Kc[0, 0, 1, 1] = 1; Kc[0, 0, 0, 1] = -1; Kc[0, 0, 1, 0] = -1
Kci = ini(Kc, np.float16)
c1f = ini([1.0])
sh1 = ini([1], np.int64)
ext44 = ini([4, 4], np.int64)
i4r = ini(np.arange(4, dtype=np.float16).reshape(1, 1, 4, 1), np.float16)
i4c = ini(np.arange(4, dtype=np.float16).reshape(1, 1, 1, 4), np.float16)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - G, 30 - G], np.int64)
c100s = ini(np.float16(100.0), np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

val10 = n("Einsum", [E10, "input", E10, chio, onef32], (1, 1, G, G),
           equation="ih,bchw,jw,c,x->bxij")
val10h = n("Cast", [val10], (1, 1, G, G), F16, to=F16)
m5 = n("Slice", ["input", s5c, e5c, ax123], (1, 1, G, G))
m5h = n("Cast", [m5], (1, 1, G, G), F16, to=F16)
keep = n("Sub", [oneh, m5h], (1, 1, G, G), F16)
tval = n("Mul", [val10h, keep], (1, 1, G, G), F16)   # template-only values
anch = n("Relu", [n("Conv", [m5h, Kci], (1, 1, G, G), F16,
                    pads=[1, 1, 1, 1])], (1, 1, G, G), F16)

# template bbox + extent
trp = n("ReduceMax", [tval], (1, 1, G, 1), F16, axes=[3], keepdims=1)
tcp = n("ReduceMax", [tval], (1, 1, 1, G), F16, axes=[2], keepdims=1)
trc = n("Min", [trp, oneh], (1, 1, G, 1), F16)
tcc = n("Min", [tcp, oneh], (1, 1, 1, G), F16)
t0 = n("ArgMax", [trc], (1, 1, 1, 1), I64, axis=2, keepdims=1)
t1 = n("ArgMax", [trc], (1, 1, 1, 1), I64, axis=2, keepdims=1,
       select_last_index=1)
u0 = n("ArgMax", [tcc], (1, 1, 1, 1), I64, axis=3, keepdims=1)
u1 = n("ArgMax", [tcc], (1, 1, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
t0f = n("Cast", [t0], (1, 1, 1, 1), to=F32)
t1f = n("Cast", [t1], (1, 1, 1, 1), to=F32)
u0f = n("Cast", [u0], (1, 1, 1, 1), to=F32)
u1f = n("Cast", [u1], (1, 1, 1, 1), to=F32)
thf = n("Add", [n("Sub", [t1f, t0f], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
twf = n("Add", [n("Sub", [u1f, u0f], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
thh = n("Cast", [thf], (1, 1, 1, 1), F16, to=F16)
twh = n("Cast", [twf], (1, 1, 1, 1), F16, to=F16)
t0i = n("Reshape", [t0, sh1], (1,), I64)
u0i = n("Reshape", [u0, sh1], (1,), I64)
st = n("Concat", [t0i, u0i], (2,), I64, axis=0)
en = n("Add", [st, ext44], (2,), I64)
tvpad = n("Pad", [tval, ini([0, 0, 0, 0, 0, 0, 4, 4], np.int64)],
          (1, 1, 14, 14), F16)
tk0 = n("Slice", [tvpad, st, en, ax23v], (1, 1, 4, 4), F16)
mrh = n("Cast", [n("Less", [i4r, thh], (1, 1, 4, 1), BOOL)], (1, 1, 4, 1),
        F16, to=F16)
mch = n("Cast", [n("Less", [i4c, twh], (1, 1, 1, 4), BOOL)], (1, 1, 1, 4),
        F16, to=F16)
tk1 = n("Mul", [tk0, mrh], (1, 1, 4, 4), F16)
tk = n("Mul", [tk1, mch], (1, 1, 4, 4), F16)

stamps13 = n("ConvTranspose", [anch, tk], (1, 1, 13, 13), F16)
stamps = n("Slice", [stamps13, s00, eGG, ax23v], (1, 1, G, G), F16)
V = n("Add", [tval, stamps], (1, 1, G, G), F16)
V30 = n("Pad", [V, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task368",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task368_stamp5.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task368_stamp5.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task368.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task368_stamp5.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
