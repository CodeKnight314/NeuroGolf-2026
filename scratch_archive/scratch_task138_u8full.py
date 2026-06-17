"""task138: FULL f16->u8 (color sub-DAG + coordinate sub-DAG) via ramp-shift.

Extends scratch_task138_u8color.py. The coordinate planes (t65/66/70/71/75/76/80/81 +
reductions t67/72/77/82) stay f16 only because their ramps are NEGATIVE (i5,i7 = -(0..25))
and the no-match sentinel i14 = -100. Both are a removable trick: ReduceMax / LessOrEqual
are invariant under a monotone-increasing shift of the ramp, so shift every ramp to be
non-negative and the sentinel to 0:
    i4' = i4 + 1   (rows +dir,  0..25 -> 1..26)
    i6' = i6 + 1   (cols +dir,  0..25 -> 1..26)
    i5' = i5 + 26  (rows -dir, -25..0 -> 1..26, i.e. 26 - r)
    i7' = i7 + 26  (cols -dir, -25..0 -> 1..26, i.e. 26 - c)
    i14' = 0       (sentinel, < every real ramp value 1..26 -> still loses ReduceMax)
Proof masks unchanged: t68 = LessOrEqual(i4, ReduceMax(... i4 ...)); adding the same +k to
the painted ramp and the compared ramp leaves <= identical, and no-match (sentinel) still
yields all-False since min ramp (1) > sentinel (0). Same for the -dir via i5'=k - r.
Everything (color + coordinate) is now integer 0..26 with u8-safe ops -> cast to u8.

Plus the color sub-DAG from the color pass (t20 + Gather/Where/Pad children, NaN fill -> 99).
"""
import json, sys
import numpy as np
import onnx
from onnx import TensorProto as TP, numpy_helper

U8 = TP.UINT8
m = onnx.load("work/best/task138.onnx")
g = m.graph
inits = {i.name: i for i in g.initializer}

# 1) flip the Cast t19->t20: f16 -> u8 (master color value plane)
for nd in g.node:
    if nd.op_type == "Cast" and nd.output[0] == "t20":
        for a in nd.attribute:
            if a.name == "to":
                a.i = U8

# 2) recolor constants to u8
def swap(name, arr_u8):
    g.initializer.remove(inits[name])
    g.initializer.append(numpy_helper.from_array(arr_u8.astype(np.uint8), name))

# color-chain constants
swap("i3", numpy_helper.to_array(inits["i3"]))             # palette [0..9]
swap("i15", np.array([0]))                                 # fill 0
swap("i16", np.array([99]))                               # out-of-grid sentinel (was NaN)
# coordinate-chain ramps: shift non-negative, then u8
swap("i4", numpy_helper.to_array(inits["i4"]) + 1)         # rows +dir  -> 1..26
swap("i6", numpy_helper.to_array(inits["i6"]) + 1)         # cols +dir  -> 1..26
swap("i5", numpy_helper.to_array(inits["i5"]) + 26)        # rows -dir  -> 1..26
swap("i7", numpy_helper.to_array(inits["i7"]) + 26)        # cols -dir  -> 1..26
swap("i14", numpy_helper.to_array(inits["i14"]) * 0)       # sentinel -100 -> 0

# 3) value_info -> u8 on BOTH the color planes and the coordinate planes
U8_PLANES = {
    # color sub-DAG
    "t20", "t51", "t52", "t53", "t54", "t55", "t56", "t57",
    "t84", "t85", "t86", "t87", "t98", "t99", "t100", "t107", "t108",
    # coordinate sub-DAG (ramps now 0..26)
    "t65", "t66", "t67", "t70", "t71", "t72", "t75", "t76", "t77", "t80", "t81", "t82",
}
for v in g.value_info:
    if v.name in U8_PLANES:
        v.type.tensor_type.elem_type = U8

onnx.checker.check_model(m)
onnx.save(m, "/tmp/ng/task138_u8full.onnx")


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task138_u8full.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task138.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            exp = onehot(ex["output"])
            if not (((out.astype(np.float32) > 0.0) == (exp > 0.0)).all()):
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task138_u8full.onnx"), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
