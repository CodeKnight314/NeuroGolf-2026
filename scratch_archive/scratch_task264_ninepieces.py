"""task264: nine 3x3 pieces scattered (5s + accent cells; one piece all-5s);
output 9x9 = pieces assembled in a 3x3 arrangement, each placed by its
accent direction (sign of accent-bbox-mid minus piece center), all-5 piece
at the center. Verified 265/265.

- piece centers: F = Relu(Conv(occ, ones3x3, -8)) (occ = (1-ch0)*ingrid).
- spatial enumeration WITHOUT per-piece planes: keys = F * (16r+c+1);
  ONE TopK(k=9) on the flattened keys gives all 9 center positions as
  scalars (accent colors REPEAT across pieces, so channel iteration fails).
- per piece: divmod position; (1,10,3,3) input crop -> chiota Conv tile;
  direction = sign(accent-bbox-mid - 1) with the empty-accent piece routed
  to (1,1); dynamic-pads Pad to (1,1,9,9); Add. Equal at 9x9 + free
  bool-Pad, no sentinels.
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


def n(op, ins, outs, shape, tp=TP.FLOAT, **attrs):
    """outs: None for auto single output, or list of names."""
    global cnt
    if outs is None:
        nm = f"t{cnt}"
        cnt += 1
        nodes.append(H.make_node(op, ins, [nm], **attrs))
        if isinstance(shape, tuple):
            vinfo.append(H.make_tensor_value_info(nm, tp, shape))
        return nm
    nodes.append(H.make_node(op, ins, outs, **attrs))
    for o, (sh, t_) in zip(outs, shape):
        if o != "output":
            vinfo.append(H.make_tensor_value_info(o, t_, sh))
    return outs


def n1(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt
    nm = out or f"t{cnt}"
    cnt += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


G = 16
s0c = ini([0, 0, 0], np.int64); e0c = ini([1, G, G], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax23 = ini([2, 3], np.int64)
oneh = ini([1.0], np.float16)
ones33 = ini(np.ones((1, 1, 3, 3), np.float16), np.float16)
bm8 = ini([-8.0], np.float16)
fp16 = ini((np.arange(G)[:, None] * 16 + np.arange(G)[None, :] + 1)
           .reshape(1, 1, G, G).astype(np.float16), np.float16)
sh256 = ini([1, 1, 1, G * G], np.int64)
k9 = ini([9], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
c1f = ini([1.0]); c16f = ini([16.0]); chalf = ini([0.5]); zf = ini([0.0])
c2f = ini([2.0]); c3f = ini([3.0]); c6f = ini([6.0])
c5h = ini([5.0], np.float16)
sh1 = ini([1], np.int64)
ext1033 = ini([10, 3, 3], np.int64)
zi = ini([0], np.int64)
z2 = ini([0, 0], np.int64)
i16rh = ini(np.arange(G, dtype=np.float16).reshape(1, 1, G, 1), np.float16)
i16ch = ini(np.arange(G, dtype=np.float16).reshape(1, 1, 1, G), np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 21, 21], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# occ with in-grid gating
rocc = n1("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n1("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hf = n1("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wf = n1("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
Hh = n1("Cast", [Hf], (1, 1, 1, 1), F16, to=F16)
Wh = n1("Cast", [Wf], (1, 1, 1, 1), F16, to=F16)
rltf = n1("Cast", [n1("Less", [i16rh, Hh], (1, 1, G, 1), BOOL)],
          (1, 1, G, 1), F16, to=F16)
cltf = n1("Cast", [n1("Less", [i16ch, Wh], (1, 1, 1, G), BOOL)],
          (1, 1, 1, G), F16, to=F16)
inm = n1("Mul", [rltf, cltf], (1, 1, G, G), F16)
ch0 = n1("Slice", ["input", s0c, e0c, ax123], (1, 1, G, G))
ch0h = n1("Cast", [ch0], (1, 1, G, G), F16, to=F16)
nz = n1("Sub", [oneh, ch0h], (1, 1, G, G), F16)
occh = n1("Mul", [nz, inm], (1, 1, G, G), F16)
F_ = n1("Relu", [n1("Conv", [occh, ones33, bm8], (1, 1, G, G), F16,
                    pads=[1, 1, 1, 1])], (1, 1, G, G), F16)
keys = n1("Mul", [F_, fp16], (1, 1, G, G), F16)
keysr = n1("Reshape", [keys, sh256], (1, 1, 1, G * G), F16)
keysf = n1("Cast", [keysr], (1, 1, 1, G * G), to=F32)
tv, ti = n("TopK", [keysf, k9], ["tkv", "tki"],
           [((1, 1, 1, 9), F32), ((1, 1, 1, 9), I64)], axis=3)

V = None
for k in range(9):
    kc = ini([k], np.int64)
    pf0 = n1("Gather", [tv, kc], (1, 1, 1, 1), axis=3)
    p = n1("Sub", [pf0, c1f], (1, 1, 1, 1))
    pcr = n1("Floor", [n1("Div", [p, c16f], (1, 1, 1, 1))], (1, 1, 1, 1))
    pcc = n1("Sub", [p, n1("Mul", [pcr, c16f], (1, 1, 1, 1))], (1, 1, 1, 1))
    r0 = n1("Sub", [pcr, c1f], (1, 1, 1, 1))
    c0 = n1("Sub", [pcc, c1f], (1, 1, 1, 1))

    def i1(x):
        return n1("Reshape", [n1("Cast", [x], (1, 1, 1, 1), I64, to=I64),
                              sh1], (1,), I64)

    st = n1("Concat", [zi, i1(r0), i1(c0)], (3,), I64, axis=0)
    en = n1("Add", [st, ext1033], (3,), I64)
    crop = n1("Slice", ["input", st, en, ax123], (1, 10, 3, 3))
    v3 = n1("Conv", [crop, chiota], (1, 1, 3, 3))
    v3h = n1("Cast", [v3], (1, 1, 3, 3), F16, to=F16)
    accb = n1("Not", [n1("Equal", [v3h, c5h], (1, 1, 3, 3), BOOL)],
              (1, 1, 3, 3), BOOL)
    accf = n1("Cast", [accb], (1, 1, 3, 3), to=F32)
    cnta = n1("ReduceSum", [accf, ax23], (1, 1, 1, 1), keepdims=1)
    hasb = n1("Greater", [cnta, chalf], (1, 1, 1, 1), BOOL)
    rp = n1("ReduceMax", [accf], (1, 1, 3, 1), axes=[3], keepdims=1)
    cp = n1("ReduceMax", [accf], (1, 1, 1, 3), axes=[2], keepdims=1)
    a0 = n1("Cast", [n1("ArgMax", [rp], (1, 1, 1, 1), I64, axis=2,
                        keepdims=1)], (1, 1, 1, 1), to=F32)
    a1 = n1("Cast", [n1("ArgMax", [rp], (1, 1, 1, 1), I64, axis=2,
                        keepdims=1, select_last_index=1)], (1, 1, 1, 1),
            to=F32)
    b0 = n1("Cast", [n1("ArgMax", [cp], (1, 1, 1, 1), I64, axis=3,
                        keepdims=1)], (1, 1, 1, 1), to=F32)
    b1 = n1("Cast", [n1("ArgMax", [cp], (1, 1, 1, 1), I64, axis=3,
                        keepdims=1, select_last_index=1)], (1, 1, 1, 1),
            to=F32)
    am = n1("Sub", [n1("Add", [a0, a1], (1, 1, 1, 1)), c2f], (1, 1, 1, 1))
    bm = n1("Sub", [n1("Add", [b0, b1], (1, 1, 1, 1)), c2f], (1, 1, 1, 1))
    av0 = n1("Add", [n1("Sign", [am], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
    bv0 = n1("Add", [n1("Sign", [bm], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
    av = n1("Where", [hasb, av0, c1f], (1, 1, 1, 1))
    bv = n1("Where", [hasb, bv0, c1f], (1, 1, 1, 1))
    top = n1("Mul", [av, c3f], (1, 1, 1, 1))
    lef = n1("Mul", [bv, c3f], (1, 1, 1, 1))
    bot = n1("Sub", [c6f, top], (1, 1, 1, 1))
    rig = n1("Sub", [c6f, lef], (1, 1, 1, 1))
    pads = n1("Concat", [z2, i1(top), i1(lef), z2, i1(bot), i1(rig)],
              (8,), I64, axis=0)
    placed = n1("Pad", [v3h, pads], (1, 1, 9, 9), F16)
    V = placed if V is None else n1("Add", [V, placed], (1, 1, 9, 9), F16)

eq = n1("Equal", [V, pal], (1, 10, 9, 9), BOOL)
n1("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task264",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task264_ninepieces.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task264_ninepieces.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task264.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task264_ninepieces.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
