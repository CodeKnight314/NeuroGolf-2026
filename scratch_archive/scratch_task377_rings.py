"""task377: concentric rectangles (possibly uneven thickness/offset, mostly
non-square grids) -> canonical (2N-1)x(2N-1) concentric square of the layer
colors. Verified 266/266.

Decomposition (numpy-verified):
- adjacent-row content change <-> band boundary; rband = CumSum(changes);
  TR = total changes = 2N-2; rdepth = min(rband, TR-rband). Same for cols.
- layer(r,c) = min(rdepth(r), cdepth(c)); colors read along cstar = first
  col with cdepth == N-1 (passes through all layers).

Cost moves (Einsum hidden-set confirmed r25):
- cross(r) = <row r, row r-1> via Einsum("bchw,bcgw,gh->bh", input, input,
  Sh) with Sh the 900-param subdiagonal shift -> (1,30) 120B. Row change =
  cross < W. Same Sh reused for cols.
- column color read via Einsum("bchw,xw,c->bh", input, sel, chiota10)
  where sel = OneHot(cstar) -> (1,30) 120B (replaces a 1200B Slice).
- colors LUT (16,) via ScatterND: in-grid rows write colors[rdepth],
  out-of-grid rows write junk slot 14; slot 15 = 100 sentinel (init).
- output: depth plane d=min(r,c,S-1-r,S-1-c) from f16 iotas; d<0 -> slot
  15; Gather(LUT) -> Equal at 11x11 + free bool-Pad.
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


K = 11  # max canvas: N<=6 -> S<=11
Sh = np.zeros((30, 30), np.float32)
for i in range(29):
    Sh[i, i + 1] = 1.0
Shi = ini(Sh)
chio = ini(np.arange(10, dtype=np.float32))
ax0 = ini(np.int64(0), np.int64)
chalf = ini([0.5])
c1f = ini([1.0])
cm05 = ini([-0.5])
ch05 = ini([0.5])
c14 = ini([14.0])
c15h = ini([15.0], np.float16)
cm05h = ini([-0.5], np.float16)
dep30 = ini(np.float32(30.0))
val01 = ini([0.0, 1.0])
sh301 = ini([30, 1], np.int64)
sh30 = ini([30], np.int64)
lut0 = ini([0.0] * 15 + [100.0], np.float16)
iKr = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iKc = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)

# occupancy (any channel, incl ch0 -> in-grid mask), straight to (30,)
ro = n("ReduceMax", ["input"], (30,), axes=[0, 1, 3], keepdims=0)
co = n("ReduceMax", ["input"], (30,), axes=[0, 1, 2], keepdims=0)
ax0v = ini([0], np.int64)
Wf = n("ReduceSum", [co, ax0v], (1,), keepdims=1)
Hf = n("ReduceSum", [ro, ax0v], (1,), keepdims=1)
mask0 = ini(np.array([0] + [1] * 29, bool), bool)


def side(cross_eq):
    # cross(h) = <line h, line h-1>; b is size-1 and summed away
    return n("Einsum", ["input", "input", Shi], (30,), equation=cross_eq)


crr = side("bchw,bcgw,gh->h")
crc = side("bchw,bchv,vw->w")


def bands(cr, occv, dimf):
    # change where cross < dim; mask row 0 (no prev) and out-of-grid rows
    # (occ=0 also masks the in-grid->out-of-grid transition at r=H)
    occb = n("Greater", [occv, chalf], (30,), BOOL)
    chg = n("Less", [cr, n("Sub", [dimf, chalf], (1,))], (30,), BOOL)
    chgm = n("And", [n("And", [chg, occb], (30,), BOOL), mask0],
             (30,), BOOL)
    chgf = n("Cast", [chgm], (30,), to=F32)
    band = n("CumSum", [chgf, ax0], (30,))
    T = n("ReduceMax", [band], (1,), axes=[0], keepdims=1)
    depth = n("Min", [band, n("Sub", [T, band], (30,))], (30,))
    return depth, T, occb


rdepth, TR, roccb = bands(crr, ro, Wf)
cdepth, TC, coccb = bands(crc, co, Hf)

# cstar = first col at full depth N-1 = first argmax of cdepth
cstar = n("ArgMax", [cdepth], (1,), I64, axis=0, keepdims=1)
cstarf = n("Cast", [cstar], (1,), to=F32)
sel = n("OneHot", [cstarf, dep30, val01], (1, 30), axis=-1)
vcol = n("Einsum", ["input", sel, chio], (30,), equation="bchw,xw,c->h")
vc30 = n("Cast", [vcol], (30,), F16, to=F16)

# LUT[d] = colors[d]; out-of-grid rows -> junk slot 14; slot 15 stays 100
idxf = n("Where", [roccb, rdepth, c14], (30,))
idx2 = n("Cast", [n("Reshape", [idxf, sh301], (30, 1))], (30, 1), I64,
         to=I64)
lut = n("ScatterND", [lut0, idx2, vc30], (16,), F16)

# canvas: depth plane, sentinel where out of S x S; S-1 = TR = 2N-2
Sm1 = n("Cast", [TR], (1,), F16, to=F16)
dro = n("Min", [iKr, n("Sub", [Sm1, iKr], (1, 1, K, 1), F16)],
        (1, 1, K, 1), F16)
dco = n("Min", [iKc, n("Sub", [Sm1, iKc], (1, 1, 1, K), F16)],
        (1, 1, 1, K), F16)
d = n("Min", [dro, dco], (1, 1, K, K), F16)
didx = n("Where", [n("Less", [d, cm05h], (1, 1, K, K), BOOL), c15h, d],
         (1, 1, K, K), F16)
didxi = n("Cast", [didx], (1, 1, K, K), I32, to=I32)
V = n("Gather", [lut, didxi], (1, 1, K, K), F16, axis=0)
eq = n("Equal", [V, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task377",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task377_rings.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task377_rings.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task377.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task377_rings.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
