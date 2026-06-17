"""task187: wall segments (one color) on 0; sealed 0-rooms become 2,
escapable 0s become 3, walls keep their color. 266/266.

Visibility-seeded escape flood: seed = 0-cells NOT wall-visible in all
4 directions (plus everything outside); 8 plus-conv steps (max needed
locally: 5). Per step: Conv(esc, 0.5*plus) * zf — half-kernel keeps f16
bounded (2.5^8 << 65504, decay 0.5^8 >> subnormal), Greater(esc,0) at
the end is exact. Visibility via firstwall/lastwall VECTOR thresholds
(ReduceMax of signed-iota Where planes), not running-max planes.
Finish: VN = Where(z, 2/3, VPh) + NaN out-grid, Equal output. 26-canvas.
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


N = 26
E26 = ini(np.eye(N, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
aN = np.arange(N, dtype=np.float32)
iNch = ini(aN.reshape(N, 1).astype(np.float16), np.float16)
iNrh = ini(aN.reshape(1, N).astype(np.float16), np.float16)
chalf = ini([0.5])
halfh = ini([0.5], np.float16)
zeroh = ini([0.0], np.float16)
c2h = ini([2.0], np.float16)
c3h = ini([3.0], np.float16)
nanh = ini([np.nan], np.float16)
plusK = ini(np.array([[0, .5, 0], [.5, .5, .5], [0, .5, 0]],
                     np.float16).reshape(1, 1, 3, 3), np.float16)
sh4 = ini([1, 1, N, N], np.int64)

VP = n("Einsum", [E26, "input", E26, chio], (N, N),
       equation="ih,bchw,jw,c->ij")
VPh = n("Cast", [VP], (N, N), F16, to=F16)
wallb = n("Greater", [VPh, halfh], (N, N), BOOL)

occr = n("Einsum", ["input"], (30,), equation="bchw->h")
occc = n("Einsum", ["input"], (30,), equation="bchw->w")
rocb = n("Greater", [occr, chalf], (30,), BOOL)
cocb = n("Greater", [occc, chalf], (30,), BOOL)
st0 = ini([0], np.int64)
enN = ini([N], np.int64)
ax0 = ini([0], np.int64)
shN1 = ini([N, 1], np.int64)
sh1N = ini([1, N], np.int64)
rN = n("Reshape", [n("Slice", [rocb, st0, enN, ax0], (N,), BOOL), shN1],
       (N, 1), BOOL)
cN = n("Reshape", [n("Slice", [cocb, st0, enN, ax0], (N,), BOOL), sh1N],
       (1, N), BOOL)
ing = n("And", [rN, cN], (N, N), BOOL)
zb = n("And", [ing, n("Not", [wallb], (N, N), BOOL)], (N, N), BOOL)
zb4 = n("Reshape", [zb, sh4], (1, 1, N, N), BOOL)
zf4 = n("Cast", [zb4], (1, 1, N, N), F16, to=F16)

# visibility thresholds: first/last wall per col/row via ArgMax
I64 = TP.INT64
wallf = n("Cast", [wallb], (N, N), F16, to=F16)
fwc = n("Cast", [n("ArgMax", [wallf], (1, N), I64, axis=0,
                   keepdims=1)], (1, N), F16, to=F16)
lwc = n("Cast", [n("ArgMax", [wallf], (1, N), I64, axis=0, keepdims=1,
                   select_last_index=1)], (1, N), F16, to=F16)
fwr = n("Cast", [n("ArgMax", [wallf], (N, 1), I64, axis=1,
                   keepdims=1)], (N, 1), F16, to=F16)
lwr = n("Cast", [n("ArgMax", [wallf], (N, 1), I64, axis=1, keepdims=1,
                   select_last_index=1)], (N, 1), F16, to=F16)
chas = n("Greater", [n("ReduceMax", [wallf], (1, N), F16, axes=[0],
                       keepdims=1)], (1, N), BOOL)
nodes.pop(); vinfo.pop(); cnt -= 1
chas0 = n("ReduceMax", [wallf], (1, N), F16, axes=[0], keepdims=1)
chas = n("Greater", [chas0, halfh], (1, N), BOOL)
rhas0 = n("ReduceMax", [wallf], (N, 1), F16, axes=[1], keepdims=1)
rhas = n("Greater", [rhas0, halfh], (N, 1), BOOL)
visu = n("GreaterOrEqual", [iNch, fwc], (N, N), BOOL)
visd = n("LessOrEqual", [iNch, lwc], (N, N), BOOL)
visl = n("GreaterOrEqual", [iNrh, fwr], (N, N), BOOL)
visr = n("LessOrEqual", [iNrh, lwr], (N, N), BOOL)
vish = n("And", [n("And", [visu, visd], (N, N), BOOL), chas],
         (N, N), BOOL)
visv = n("And", [n("And", [visl, visr], (N, N), BOOL), rhas],
         (N, N), BOOL)
vis = n("And", [vish, visv], (N, N), BOOL)
seedb4 = n("Reshape", [n("And", [zb, n("Not", [vis], (N, N), BOOL)],
                         (N, N), BOOL), sh4], (1, 1, N, N), BOOL)
escf = n("Cast", [seedb4], (1, 1, N, N), F16, to=F16)

for _ in range(6):
    cv = n("Conv", [escf, plusK], (1, 1, N, N), F16, pads=[1, 1, 1, 1])
    escf = n("Mul", [cv, zf4], (1, 1, N, N), F16)

escb = n("Greater", [escf, zeroh], (1, 1, N, N), BOOL)
fill = n("Where", [escb, c3h, c2h], (1, 1, N, N), F16)
VN0 = n("Where", [zb, fill, VPh], (1, 1, N, N), F16)
VN = n("Where", [ing, VN0, nanh], (1, 1, N, N), F16)
padsV4 = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)
VN30 = n("Pad", [VN, padsV4, nanh], (1, 1, 30, 30), F16)
n("Equal", [chioh, VN30], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task187",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task187_rooms.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task187_rooms.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task187.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task187_rooms.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
