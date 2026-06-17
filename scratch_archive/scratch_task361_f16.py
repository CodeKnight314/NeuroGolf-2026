# task361 FULL f32->f16 demotion, unlocked by opset 13->14 (f16 AveragePool/Max/MatMul).
# FIXED 10x10, WALL. Value+selector net: Conv(ci color) -> Greater(M mask) -> AveragePool 3x3/2x2
# (P3/Q morphology) -> position ReduceSums -> INT32 selector arith (rotation-matrix Equal tests)
# -> Fr4/Fc4/A4/B4 -> MatMul/Max rotations -> re-onehot -> Pad.
#
# The ~20 single-channel f32 [1,1,10,10] value planes are colors {0..9} / {0,1} masks / counts ->
# f16-EXACT. AveragePool outputs are f16-SAFE: only count==9 (3x3 avg=1.0, exact) and count==4
# (2x2 quarters exact) matter at the Greater(.,almost_one=0.9999) threshold. bias_cast=0.1 is a
# truncation nudge before Cast-to-int; int+0.0999 still truncates to the same int -> safe (266 verifies).
# x_color_10 [1,9,10,10] 3600 + ci stay f32 (input-reader floor + Conv output); W_ci stays f32.
# KEEP the int32 selector chain int (Cast to=6, int Equal/Sub/Add/Mul). 12712 f32 -> ~half.
import os, sys, json
import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

SRC = "work/best/task361.onnx"
OUT = "/tmp/ng/task361_f16.onnx"

# f32 constants that flow into the f16 value chain (NOT W_ci, the Conv weight -> stays f32)
F16_CONST = {"half", "almost_one", "r_grid_f", "c_grid_f", "one_s", "two_s",
             "bias_cast", "_boolmask_where_zero"}


def build():
    m = onnx.load(SRC)
    g = m.graph
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = 14
    # 1) value-chain Casts to=1(f32) -> to=10(f16). int casts are to=6 (untouched).
    flipped = 0
    for nd in g.node:
        if nd.op_type == "Cast":
            for a in nd.attribute:
                if a.name == "to" and a.i == T.FLOAT:
                    a.i = T.FLOAT16; flipped += 1
    print(f"flipped {flipped} Cast to=FLOAT -> FLOAT16")
    # 2) demote f32 constants (except W_ci) -> f16. SPECIAL: almost_one=0.9999 rounds UP to 1.0
    # in f16 -> Greater(full_count_avg=1.0, 1.0)=False breaks detection. Use 0.95: cleanly between
    # the partial-count max (8/9=0.889, 3/4=0.75) and the full-count avg (~1.0) for both AvgPool
    # kernels -> byte-identical detection, robust to f16 AvgPool reciprocal rounding.
    nc = 0
    for i, init in enumerate(g.initializer):
        if init.name in F16_CONST:
            if init.name == "almost_one":
                a = np.array([0.95], np.float16).reshape(numpy_helper.to_array(init).shape)
            else:
                a = numpy_helper.to_array(init).astype(np.float16)
            g.initializer[i].CopyFrom(numpy_helper.from_array(a, init.name))
            nc += 1
    print(f"demoted {nc}/{len(F16_CONST)} consts to f16")
    # 3) insert ci_h = Cast(ci->f16) after the Conv; reroute ci's other consumers to ci_h
    new = []
    for nd in g.node:
        new.append(nd)
        if nd.op_type == "Conv" and nd.output[0] == "ci":
            new.append(helper.make_node("Cast", ["ci"], ["ci_h"], to=T.FLOAT16))
    g.ClearField("node"); g.node.extend(new)
    rer = 0
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] == "ci_h":
            continue
        for j, inp in enumerate(nd.input):
            if inp == "ci":
                nd.input[j] = "ci_h"; rer += 1
    print(f"rerouted {rer} ci consumers -> ci_h")
    # 4) clear value_info + re-infer so f16 propagates (x_color_10/ci stay f32 from Conv)
    g.ClearField("value_info")
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    os.makedirs("/tmp/ng", exist_ok=True)
    onnx.save(m, OUT)
    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task361.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()
