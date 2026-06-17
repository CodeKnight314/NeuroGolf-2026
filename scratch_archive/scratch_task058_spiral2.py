"""task058 v2: spiral from N (9515 -> ~3.7K).
Two structural cuts vs v1:
- special&~exception collapses to a 1-D vector along the r=c+1
  diagonal: spec = Equal(iota_r (20,1), scv (20,)) where scv = c+1 on
  qualifying cols else -99 — ONE plane replaces four (LE/And/Equal/And).
- finish = Where(wall30, onehot3, "input") FREE output: the all-zero
  input's ch0 plane IS the in-grid mask, so no value plane, no Pad-100,
  no Equal palette. wall30 = bool Pad of And(wall, ing).
Planes: leq, par, spec, wall, wallg (400B each) + wall30 (900B).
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


K = 20
ih = ini(np.arange(K, dtype=np.float16), np.float16)
ihr = ini(np.arange(K, dtype=np.float16).reshape(K, 1), np.float16)
ip1h = ini((np.arange(K) + 1).astype(np.float16), np.float16)
shiftidx = ini(np.r_[np.arange(1, K), 0], np.int64)
e3c = ini(np.eye(10, dtype=np.float32)[3].reshape(1, 10, 1, 1))
c2f = ini([2.0])
c4f = ini([4.0])
cqf = ini([0.25])
chf = ini([0.5])
m5f = ini([-5.0])
c1h = ini([1.0], np.float16)
c2h = ini([2.0], np.float16)
chh = ini([0.5], np.float16)
m99h = ini([-99.0], np.float16)
shK1 = ini([K, 1], np.int64)
padsb = ini([0, 0, 30 - K, 30 - K], np.int64)
axA = ini([1, 2, 3], np.int64)

cntv = n("ReduceSum", ["input", axA], (1,), keepdims=0)
Nf = n("Sqrt", [cntv], (1,))
Nh = n("Cast", [Nf], (1,), F16, to=F16)
N1h = n("Sub", [Nh, c1h], (1,), F16)

# rm = min(i, N-1-i)  (junk beyond grid is masked later)
rev = n("Sub", [N1h, ih], (K,), F16)
leqv = n("LessOrEqual", [ih, rev], (K,), BOOL)
rmv = n("Where", [leqv, ih, rev], (K,), F16)
rmr = n("Reshape", [rmv, shK1], (K, 1), F16)

# parity of rm: even?
fr = n("Sub", [rmv, n("Mul", [n("Floor", [n("Mul", [rmv, chh], (K,),
      F16)], (K,), F16), c2h], (K,), F16)], (K,), F16)
# peven as f16 0/1 (ORT CPU has no bool-branch Where)
pevf = n("Sub", [c1h, fr], (K,), F16)
pevr = n("Reshape", [pevf, shK1], (K, 1), F16)

rlt = n("Less", [ih, Nh], (K,), BOOL)
rltr = n("Reshape", [rlt, shK1], (K, 1), BOOL)
ing = n("And", [rltr, rlt], (K, K), BOOL)

leq = n("LessOrEqual", [rmr, rmv], (K, K), BOOL)
parf = n("Where", [leq, pevr, pevf], (K, K), F16)
par = n("Greater", [parf, chh], (K, K), BOOL)

# special 1-D: c <= rm(c+1) & c <= (N-1)/2 & c <= N-2 & c != hprime
rmsh = n("Gather", [rmv, shiftidx], (K,), F16, axis=0)
sc1 = n("LessOrEqual", [ih, rmsh], (K,), BOOL)
halfv = n("Mul", [N1h, chh], (1,), F16)
sc2 = n("LessOrEqual", [ih, halfv], (K,), BOOL)
N2h = n("Sub", [Nh, c2h], (1,), F16)
sc3 = n("LessOrEqual", [ih, N2h], (K,), BOOL)
# hprime = (N-2)/2 if N%4==2 else -5
q4 = n("Floor", [n("Mul", [Nf, cqf], (1,))], (1,))
m4 = n("Sub", [Nf, n("Mul", [q4, c4f], (1,))], (1,))
is2 = n("Equal", [m4, c2f], (1,), BOOL)
hpa = n("Mul", [n("Sub", [Nf, c2f], (1,)), chf], (1,))
hpf = n("Where", [is2, hpa, m5f], (1,))
hph = n("Cast", [hpf], (1,), F16, to=F16)
sc4 = n("Not", [n("Equal", [ih, hph], (K,), BOOL)], (K,), BOOL)
sv = n("And", [n("And", [sc1, sc2], (K,), BOOL),
               n("And", [sc3, sc4], (K,), BOOL)], (K,), BOOL)
scv = n("Where", [sv, ip1h, m99h], (K,), F16)
spec = n("Equal", [ihr, scv], (K, K), BOOL)

wall = n("Xor", [par, spec], (K, K), BOOL)
wallg = n("And", [wall, ing], (K, K), BOOL)
w30 = n("Pad", [wallg, padsb], (30, 30), BOOL)
n("Where", [w30, e3c, "input"], (1, 10, 30, 30), F32, out="output")

graph = H.make_graph(
    nodes, "task058",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task058_spiral2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task058_spiral2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task058.json"))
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
    # synthetic: every N in 5..20 against the closed form
    def closed(N):
        r, c = np.indices((N, N))
        mm = np.minimum.reduce([r, c, N - 1 - r, N - 1 - c])
        special = (c == mm) & (r == mm + 1)
        exception = (N % 4 == 2) & (mm == (N - 2) // 2)
        return (mm % 2 == 0) ^ (special & ~exception)
    ok = True
    for N in range(5, 21):
        g = np.zeros((N, N), int)
        out = sess.run(None, {"input": onehot(g)})[0][0]
        w = closed(N)
        exp = np.zeros((10, 30, 30), np.float32)
        exp[0, :N, :N] = ~w
        exp[3, :N, :N] = w
        if not (out == exp).all():
            ok = False
            print("N FAIL", N)
    print("synthetic N 5..20:", "OK" if ok else "FAIL")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task058_spiral2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
