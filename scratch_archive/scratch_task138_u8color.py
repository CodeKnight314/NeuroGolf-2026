"""task138: SURGICAL f16->u8 on the COLOR sub-DAG only (frame-crop + dot-beams).

The banked net (34353, opset14, 91 nodes) splits cleanly into two value chains:
  COORDINATE planes  t65/66/70/71/75/76/80/81 : carry the ramps i4..i7 = +/-(0..25)
      and the sentinel i14 = -100. NEGATIVE values -> CANNOT be u8. They only feed
      ReduceMax -> LessOrEqual -> bool masks, so leave them f16 untouched.
  COLOR planes  t20 (=Cast of the Einsum value plane, colors 0..9, out-of-grid 0) and
      everything Gathered/Where'd/Pad'd from it: t51..t57, t84..t87, t98, t99, t100,
      t107, t108.  These hold ONLY integers 0..9 plus the out-of-grid fill i16 = NaN.
      Every op on them is u8-safe (Gather/Equal/Where/Pad). Cast the whole color
      sub-DAG to u8 and swap the NaN fill for a u8 sentinel 99 (>palette, matches
      nothing in Equal -> identical all-zero out-of-grid). Byte-exact preserving.

Edits: flip Cast(t19->t20) to=FLOAT16 -> to=UINT8; recolor i3(palette 0..9), i15(0),
i16(NaN->99) to u8; set u8 value_info on the 17 color planes. ~7KB saved.
"""
import json, sys
import numpy as np
import onnx
from onnx import TensorProto as TP, numpy_helper, helper as H

U8, F16 = TP.UINT8, TP.FLOAT16
m = onnx.load("work/best/task138.onnx")
g = m.graph
inits = {i.name: i for i in g.initializer}

# 1) flip the Cast that produces the master value plane t20: f16 -> u8
for nd in g.node:
    if nd.op_type == "Cast" and nd.output[0] == "t20":
        for a in nd.attribute:
            if a.name == "to":
                a.i = U8

# 2) recolor the three color-chain constants to u8
def swap(name, arr_u8):
    g.initializer.remove(inits[name])
    g.initializer.append(numpy_helper.from_array(arr_u8, name))

swap("i3", numpy_helper.to_array(inits["i3"]).astype(np.uint8))   # palette [0..9] (1,10,1,1)
swap("i15", np.array([0], np.uint8))                              # fill 0
swap("i16", np.array([99], np.uint8))                            # out-of-grid sentinel (was NaN)

# 3) value_info: flip elem_type to u8 on the color sub-DAG (preserve shapes)
U8_PLANES = {"t20", "t51", "t52", "t53", "t54", "t55", "t56", "t57",
             "t84", "t85", "t86", "t87", "t98", "t99", "t100", "t107", "t108"}
for v in g.value_info:
    if v.name in U8_PLANES:
        v.type.tensor_type.elem_type = U8

onnx.checker.check_model(m)
onnx.save(m, "/tmp/ng/task138_u8color.onnx")


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task138_u8color.onnx", providers=["CPUExecutionProvider"])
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task138_u8color.onnx"), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
