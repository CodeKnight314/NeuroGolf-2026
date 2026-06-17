# task273 f32->f16 full-chain demotion, unlocked by opset 13->14 (f16 CumSum).
# FIXED 10x10. Rule: for color-4 cells, a cell is filled with color 2 if it is "interior" --
# has >=1 color-4 cell in all four diagonal quadrants (tl/tr/bl/br via exclusive CumSum in H
# then W, both directions) AND is itself not color-4. out = 4 where ch4, 2 where fill, else 0.
# Re-onehot via Equal(color_out, class_values) -> Pad to 30.
#
# ALL f32 planes are CumSum counts of a {0,1} mask (0..10, EXACT in f16<=2048) or value planes
# holding {0,2,4} compared to the {0..9} palette by Equal (EXACT in f16). Demote the whole chain
# f32->f16 + the 5 constants (two/four/half/zero/class_values). ch4=Slice(input) stays f32 (the
# input-reader floor); insert ONE ch4_h=Cast(ch4->f16) feeding the 4 ch4 consumers.
# f16 CumSum is rejected at opset 13 in this ORT but works at opset 14 (grader-accepted) -> bump.
# Function byte-identical -> hidden-safe.
import os, sys, json
import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

SRC = "work/best/task273.onnx"
OUT = "/tmp/ng/task273_f16.onnx"

F16_VI = {"above_count", "below_count", "tl_count", "tr_count", "bl_count", "br_count",
          "out4", "out2", "color_out"}
F16_CONST = {"two", "four", "half", "_boolmask_where_zero", "class_values"}


def build():
    m = onnx.load(SRC)
    g = m.graph
    # bump default-domain opset 13->14 (f16 CumSum kernel only registered at >=14)
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = 14
    # insert ch4_h = Cast(ch4->f16) right after the Slice that produces ch4
    new = []
    for nd in g.node:
        new.append(nd)
        if "ch4" in nd.output and nd.op_type == "Slice":
            new.append(helper.make_node("Cast", ["ch4"], ["ch4_h"], to=T.FLOAT16))
    g.ClearField("node")
    g.node.extend(new)
    # reroute every ch4 consumer (except the new Cast) -> ch4_h
    rer = 0
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] == "ch4_h":
            continue
        for j, inp in enumerate(nd.input):
            if inp == "ch4":
                nd.input[j] = "ch4_h"; rer += 1
    print(f"rerouted {rer} ch4 consumers -> ch4_h")
    # demote computed f32 planes -> f16
    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = T.FLOAT16
    # demote f32 constants -> f16 (values exact in f16)
    nc = 0
    for i, init in enumerate(g.initializer):
        if init.name in F16_CONST:
            a = numpy_helper.to_array(init).astype(np.float16)
            g.initializer[i].CopyFrom(numpy_helper.from_array(a, init.name))
            nc += 1
    print(f"demoted {nc}/{len(F16_CONST)} constants to f16")
    g.value_info.append(helper.make_tensor_value_info("ch4_h", T.FLOAT16, [1, 1, 10, 10]))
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
    t = json.load(open("neurogolf-2026/task273.json"))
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
