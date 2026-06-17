"""task382: an 8-pattern on one edge row/col falls across the grid; each
2-marker (in the opposite-side edge column/row) shifts it one step
(cumulative, from the pattern edge outward, direction away from the marker
side). Markers stay. Verified 266/266 numpy; grids <= 20x20.

Classify: rowcase iff all markers share col 0 or col W-1 (else colcase =
transposed). Normalize masks by conditional Transpose+Where (f16 Where);
pattern row selected by Gather(prow = (1-top)*(H'-1)); shift vector s =
Where(top, CumSum, reverse-CumSum) of marker-row flags; out row r =
Gather(P0vec, clamp(ciota - dir*s)) * bounds; overlay 2s with Max;
denormalize with the same conditional Transpose. 100 sentinels; Equal
palette at 20x20; bool-Pad free output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I32 = TP.INT32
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


K = 20
perm = [0, 1, 3, 2]
ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax2i = ini([2], np.int64)
s8 = ini([8, 0, 0], np.int64); e8 = ini([9, K, K], np.int64)
s2 = ini([2, 0, 0], np.int64); e2 = ini([3, K, K], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
chalf = ini([0.5], np.float16)
oneh = ini([1.0], np.float16); twoh = ini([2.0], np.float16)
c8h = ini([8.0], np.float16)
zeroh = ini([0.0], np.float16)
cKm1 = ini([float(K - 1)], np.float16)
c100h = ini([100.0], np.float16)
sh1 = ini([1], np.int64)
shK = ini([K], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

m8 = n("Slice", ["input", s8, e8, ax123], (1, 1, K, K))
m8h = n("Cast", [m8], (1, 1, K, K), F16, to=F16)
m2 = n("Slice", ["input", s2, e2, ax123], (1, 1, K, K))
m2h = n("Cast", [m2], (1, 1, K, K), F16, to=F16)

# grid dims
rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hn = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wn = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
Hh = n("Cast", [Hn], (1, 1, 1, 1), F16, to=F16)
Wh = n("Cast", [Wn], (1, 1, 1, 1), F16, to=F16)

# rowcase: markers confined to col 0 or col W-1
mcp = n("ReduceMax", [m2h], (1, 1, 1, K), F16, axes=[2], keepdims=1)
mc0 = n("ArgMax", [mcp], (1, 1, 1, 1), I64, axis=3, keepdims=1)
mc1 = n("ArgMax", [mcp], (1, 1, 1, 1), I64, axis=3, keepdims=1,
        select_last_index=1)
mc0h = n("Cast", [mc0], (1, 1, 1, 1), F16, to=F16)
mc1h = n("Cast", [mc1], (1, 1, 1, 1), F16, to=F16)
same = n("Equal", [mc0h, mc1h], (1, 1, 1, 1), BOOL)
at0 = n("Less", [mc0h, chalf], (1, 1, 1, 1), BOOL)
Wm1 = n("Sub", [Wh, oneh], (1, 1, 1, 1), F16)
atW = n("GreaterOrEqual", [mc1h, Wm1], (1, 1, 1, 1), BOOL)
edge = n("Or", [at0, atW], (1, 1, 1, 1), BOOL)
rowb = n("And", [same, edge], (1, 1, 1, 1), BOOL)

# normalized masks and dims
m8T = n("Transpose", [m8h], (1, 1, K, K), F16, perm=perm)
m2T = n("Transpose", [m2h], (1, 1, K, K), F16, perm=perm)
m8n = n("Where", [rowb, m8h, m8T], (1, 1, K, K), F16)
m2n = n("Where", [rowb, m2h, m2T], (1, 1, K, K), F16)
Hp = n("Where", [rowb, Hh, Wh], (1, 1, 1, 1), F16)
Wp = n("Where", [rowb, Wh, Hh], (1, 1, 1, 1), F16)

# pattern row: top if row0 of m8n has an 8
row0 = n("Slice", [m8n, ini([0], np.int64), ini([1], np.int64), ax2i],
         (1, 1, 1, K), F16)
t8 = n("ReduceMax", [row0], (1, 1, 1, 1), F16, axes=[3], keepdims=1)
topb = n("Greater", [t8, chalf], (1, 1, 1, 1), BOOL)
topf = n("Cast", [topb], (1, 1, 1, 1), F16, to=F16)
Hm1 = n("Sub", [Hp, oneh], (1, 1, 1, 1), F16)
prow = n("Mul", [n("Sub", [oneh, topf], (1, 1, 1, 1), F16), Hm1],
         (1, 1, 1, 1), F16)
prowi = n("Reshape", [n("Cast", [prow], (1, 1, 1, 1), I64, to=I64), sh1],
          (1,), I64)
P0 = n("Gather", [m8n, prowi], (1, 1, 1, K), F16, axis=2)
P0v = n("Reshape", [P0, shK], (K,), F16)

# shift vector
mrow = n("ReduceMax", [m2n], (1, 1, K, 1), F16, axes=[3], keepdims=1)
mrf = n("Cast", [mrow], (1, 1, K, 1), to=F32)
sf = n("CumSum", [mrf, ax2i], (1, 1, K, 1))
sb = n("CumSum", [mrf, ax2i], (1, 1, K, 1), reverse=1)
sw = n("Where", [topb, sf, sb], (1, 1, K, 1))
swh = n("Cast", [sw], (1, 1, K, 1), F16, to=F16)

# direction: +1 if markers at col 0 (normalized), -1 if at right edge
ncp = n("ReduceMax", [m2n], (1, 1, 1, K), F16, axes=[2], keepdims=1)
nc0 = n("ArgMax", [ncp], (1, 1, 1, 1), I64, axis=3, keepdims=1)
nc0h = n("Cast", [nc0], (1, 1, 1, 1), F16, to=F16)
dl = n("Less", [nc0h, chalf], (1, 1, 1, 1), BOOL)
dlf = n("Cast", [dl], (1, 1, 1, 1), F16, to=F16)
dirf = n("Sub", [n("Mul", [dlf, twoh], (1, 1, 1, 1), F16), oneh],
        (1, 1, 1, 1), F16)

ds = n("Mul", [swh, dirf], (1, 1, K, 1), F16)
cc = n("Sub", [ciK, ds], (1, 1, K, K), F16)
b1 = n("GreaterOrEqual", [cc, zeroh], (1, 1, K, K), BOOL)
b2 = n("Less", [cc, Wp], (1, 1, K, K), BOOL)
bb = n("And", [b1, b2], (1, 1, K, K), BOOL)
bf = n("Cast", [bb], (1, 1, K, K), F16, to=F16)
ccc = n("Clip", [cc, zeroh, cKm1], (1, 1, K, K), F16)
idx = n("Cast", [ccc], (1, 1, K, K), I32, to=I32)
G = n("Gather", [P0v, idx], (1, 1, K, K), F16, axis=0)
G8 = n("Mul", [G, c8h], (1, 1, K, K), F16)
Vm = n("Mul", [G8, bf], (1, 1, K, K), F16)
Vk = n("Max", [Vm, n("Mul", [m2n, twoh], (1, 1, K, K), F16)],
       (1, 1, K, K), F16)
VT = n("Transpose", [Vk], (1, 1, K, K), F16, perm=perm)
V = n("Where", [rowb, Vk, VT], (1, 1, K, K), F16)

rgb = n("GreaterOrEqual", [iK, Hh], (1, 1, K, 1), BOOL)
rgf = n("Cast", [rgb], (1, 1, K, 1), F16, to=F16)
rg100 = n("Mul", [rgf, c100h], (1, 1, K, 1), F16)
cgb = n("GreaterOrEqual", [ciK, Wh], (1, 1, 1, K), BOOL)
cgf = n("Cast", [cgb], (1, 1, 1, K), F16, to=F16)
cg100 = n("Mul", [cgf, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, rg100], (1, 1, K, K), F16)
V2 = n("Add", [V1, cg100], (1, 1, K, K), F16)
eq = n("Equal", [V2, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task382",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task382_fallshift.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task382_fallshift.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task382.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task382_fallshift.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
