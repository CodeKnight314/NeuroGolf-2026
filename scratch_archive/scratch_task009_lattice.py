"""task009: lattice between-fill (semantics = banked 12-node model,
which is already elegant — this is a pure plumbing golf). Period-3
lattice (10x10 nodes); per color, fill lattice nodes lying BETWEEN
two same-color nodes in a row or column (prefix-AND-suffix via
triangular MatMuls, Min = both sides, Max row/col); paint each filled
node as a 2x2 block at stride 3 (banked's Wexp = +ch_c/-ch0 2x2).

Golf vs banked (58372): collapse fills to a VALUE plane (einsum with
arange) BEFORE expansion: ConvTranspose (1,1,2,2) ones on the f16
value plane (1800B) replaces the (1,9,30,30) f32 expansion (32400B);
pal-Equal assembly replaces Add-to-input multi-channel surgery.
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
cnt_ = 0
N = 30


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


# value+ingrid folded into ONE Conv: Conv(x,[0..9]) + Conv(x,ones) = Conv(x,[1..10]) (Conv is linear)
vp1W = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1))
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
Lm = ini(np.tril(np.ones((10, 10), np.float16)), np.float16)
Um = ini(np.triu(np.ones((10, 10), np.float16)), np.float16)
Lrow = ini(np.tril(np.ones((10, 10), np.float16)).reshape(1, 1, 10,
           10), np.float16)
Urow = ini(np.triu(np.ones((10, 10), np.float16)).reshape(1, 1, 10,
           10), np.float16)
ar9 = ini(np.arange(1, 10, dtype=np.float16), np.float16)
k22 = ini(np.ones((1, 1, 2, 2), np.float16), np.float16)
ss = ini([1, 0, 0], np.int64)
se = ini([10, 30, 30], np.int64)
sa = ini([1, 2, 3], np.int64)
st = ini([1, 3, 3], np.int64)
halfh = ini(np.float16(0.5), np.float16)

vp1 = n("Conv", ["input", vp1W], (1, 1, N, N))            # value+1 in-grid / 0 off-grid
vp1h = n("Cast", [vp1], (1, 1, N, N), F16, to=F16)

cells_f = n("Slice", ["input", ss, se, sa, st], (1, 9, 10, 10), F32)
cells = n("Cast", [cells_f], (1, 9, 10, 10), F16, to=F16)
pre_c = n("MatMul", [cells, Um], (1, 9, 10, 10), F16)
suf_c = n("MatMul", [cells, Lm], (1, 9, 10, 10), F16)
colf = n("Min", [pre_c, suf_c], (1, 9, 10, 10), F16)
pre_r = n("MatMul", [Lrow, cells], (1, 9, 10, 10), F16)
suf_r = n("MatMul", [Urow, cells], (1, 9, 10, 10), F16)
rowf = n("Min", [pre_r, suf_r], (1, 9, 10, 10), F16)
fill = n("Max", [rowf, colf], (1, 9, 10, 10), F16)
fb = n("Greater", [fill, halfh], (1, 9, 10, 10), BOOL)
f16_ = n("Cast", [fb], (1, 9, 10, 10), F16, to=F16)
fillv = n("Einsum", [f16_, ar9], (1, 10, 10), F16,
          equation="bchw,c->bhw")
fillv4 = n("Reshape", [fillv, ini([1, 1, 10, 10], np.int64)],
           (1, 1, 10, 10), F16)
up = n("ConvTranspose", [fillv4, k22], (1, 1, N, N), F16,
       strides=[3, 3], output_padding=[1, 1])
# in-grid empty cell <=> vp1 == 1 (value 0 + the folded +1); off-grid vp1==0, in-grid non-empty >=2
emp = n("Cast", [n("Equal", [vp1h, ini(np.float16(1.0), np.float16)],
                   (1, 1, N, N), BOOL)], (1, 1, N, N), F16, to=F16)
upe = n("Mul", [up, emp], (1, 1, N, N), F16)
V2 = n("Add", [vp1h, upe], (1, 1, N, N), F16)            # (value+1) + fill; off-grid stays 0
n("Equal", [V2, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task009",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task009_lattice.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task009_lattice.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task009.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task009_lattice.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
