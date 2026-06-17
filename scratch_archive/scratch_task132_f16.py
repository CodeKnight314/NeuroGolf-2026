"""task132 f16 + one-hot-output collapse (was 15163). Row/col span-fill rectangle reconstruct.

Construction kept VERBATIM (same Slice/Mul/ReduceMax bbox span, same Einsum value plane). Two
levers:
1. f16 the row/col PRESENCE branches. rowpresR/colpresR = ReduceMax(input) are input-coupling
   f32 (locked); cast each ONCE to f16, then every downstream tensor (Slice/Mul/span/fill,
   rowany/colany/ingf) is f16. All values are integers 0..14 or {0,1} => f16-exact. (The value
   plane valp/masked was ALREADY f16 in the baseline.)
2. ONE-HOT OUTPUT COLLAPSE. Baseline: oh = Equal(masked4 f16, pal) -> bool [1,10,15,15]=2250,
   then output = Pad(oh). The 10-channel Equal expands BEFORE the pad. Instead pad the single
   VALUE plane (u8) then Equal AFTER: mvu8 = Cast(masked4,u8) [1,1,15,15]; mpad = Pad(mvu8,
   sentinel 200) [1,1,30,30] u8 900; output = Equal(mpad, pal_u8) (free). oh (2250) -> 225+900.
   The out-of-grid sentinel is changed -1 -> 99 (Where value) so the f16->u8 Cast is clean
   (no negative-wrap dependence); 99 and 200 both dodge palette {0..9}, byte-identical.

est cost ~12.3K (+0.2). Byte-exact dtype/output-path golf of the verified baseline.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


def build():
    nodes, inits, vinfo = [], [], []

    def ini(name, arr, tp):
        arr = np.asarray(arr)
        inits.append(helper.make_tensor(name, tp, arr.shape, arr.flatten().tolist()))
        return name

    def n(op, ins, out, shape, tp, **attrs):
        nodes.append(helper.make_node(op, ins, [out], **attrs))
        if out != "output":
            vinfo.append(helper.make_tensor_value_info(out, tp, shape))
        return out

    # consts (all f16 now except i64 shapes / u8 palette+sentinel)
    ini("chmask", np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1], np.float16).reshape(1, 10, 1, 1), F16)
    ini("kw", np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), F16)
    ini("iotaR", np.arange(15, dtype=np.float16).reshape(1, 1, 15, 1), F16)
    ini("revR", np.arange(14, -1, -1, dtype=np.float16).reshape(1, 1, 15, 1), F16)
    ini("iotaC", np.arange(15, dtype=np.float16).reshape(1, 1, 1, 15), F16)
    ini("revC", np.arange(14, -1, -1, dtype=np.float16).reshape(1, 1, 1, 15), F16)
    ini("Nm1", np.float16(14.0), F16)
    ini("half16", np.float16(0.5), F16)
    ini("c99", np.float16(99.0), F16)
    ini("pal_u8", np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), U8)
    ini("sent200", np.uint8(200), U8)
    ini("s0", [0], I64); ini("eN", [15], I64); ini("ax2", [2], I64); ini("ax3", [3], I64)
    ini("shR3", [1, 10, 15], I64); ini("sh11NN", [1, 1, 15, 15], I64)
    ini("shRany", [1, 15, 1], I64); ini("shCany", [1, 1, 15], I64)
    ini("pad30", [0, 0, 0, 0, 0, 0, 15, 15], I64)

    # presence (input-coupling f32 -> cast f16 once)
    n("ReduceMax", ["input"], "rowpresR", [1, 10, 30, 1], F32, axes=[3], keepdims=1)
    n("Cast", ["rowpresR"], "rowpresRh", [1, 10, 30, 1], F16, to=F16)
    n("ReduceMax", ["input"], "colpresR", [1, 10, 1, 30], F32, axes=[2], keepdims=1)
    n("Cast", ["colpresR"], "colpresRh", [1, 10, 1, 30], F16, to=F16)
    n("Slice", ["rowpresRh", "s0", "eN", "ax2"], "rowpres0", [1, 10, 15, 1], F16)
    n("Slice", ["colpresRh", "s0", "eN", "ax3"], "colpres0", [1, 10, 1, 15], F16)
    n("Mul", ["rowpres0", "chmask"], "rowpres", [1, 10, 15, 1], F16)
    n("Mul", ["colpres0", "chmask"], "colpres", [1, 10, 1, 15], F16)

    # row span [rmin, rmax]
    n("Mul", ["iotaR", "rowpres"], "rmul", [1, 10, 15, 1], F16)
    n("ReduceMax", ["rmul"], "rmax", [1, 10, 1, 1], F16, axes=[2], keepdims=1)
    n("Mul", ["revR", "rowpres"], "rrev", [1, 10, 15, 1], F16)
    n("ReduceMax", ["rrev"], "rmm", [1, 10, 1, 1], F16, axes=[2], keepdims=1)
    n("Sub", ["Nm1", "rmm"], "rmin", [1, 10, 1, 1], F16)
    n("GreaterOrEqual", ["iotaR", "rmin"], "rge", [1, 10, 15, 1], BOOL)
    n("LessOrEqual", ["iotaR", "rmax"], "rle", [1, 10, 15, 1], BOOL)
    n("And", ["rge", "rle"], "rowfill", [1, 10, 15, 1], BOOL)

    # col span [cmin, cmax]
    n("Mul", ["iotaC", "colpres"], "cmul", [1, 10, 1, 15], F16)
    n("ReduceMax", ["cmul"], "cmax", [1, 10, 1, 1], F16, axes=[3], keepdims=1)
    n("Mul", ["revC", "colpres"], "crev", [1, 10, 1, 15], F16)
    n("ReduceMax", ["crev"], "cmm", [1, 10, 1, 1], F16, axes=[3], keepdims=1)
    n("Sub", ["Nm1", "cmm"], "cmin", [1, 10, 1, 1], F16)
    n("GreaterOrEqual", ["iotaC", "cmin"], "cge", [1, 10, 1, 15], BOOL)
    n("LessOrEqual", ["iotaC", "cmax"], "cle", [1, 10, 1, 15], BOOL)
    n("And", ["cge", "cle"], "colfill", [1, 10, 1, 15], BOOL)

    # value plane via per-channel outer product (f16, as in baseline)
    n("Cast", ["rowfill"], "rff", [1, 10, 15, 1], F16, to=F16)
    n("Cast", ["colfill"], "cff", [1, 10, 1, 15], F16, to=F16)
    n("Mul", ["rff", "kw"], "rfk0", [1, 10, 15, 1], F16)
    n("Reshape", ["rfk0", "shR3"], "rfk", [1, 10, 15], F16)
    n("Reshape", ["cff", "shR3"], "cfk", [1, 10, 15], F16)
    n("Einsum", ["rfk", "cfk"], "valp", [1, 15, 15], F16, equation="akr,akc->arc")

    # in-grid mask
    n("ReduceMax", ["rowpresRh"], "rowanyR", [1, 1, 30, 1], F16, axes=[1], keepdims=1)
    n("Slice", ["rowanyR", "s0", "eN", "ax2"], "rowany0", [1, 1, 15, 1], F16)
    n("Reshape", ["rowany0", "shRany"], "rowany", [1, 15, 1], F16)
    n("ReduceMax", ["colpresRh"], "colanyR", [1, 1, 1, 30], F16, axes=[1], keepdims=1)
    n("Slice", ["colanyR", "s0", "eN", "ax3"], "colany0", [1, 1, 1, 15], F16)
    n("Reshape", ["colany0", "shCany"], "colany", [1, 1, 15], F16)
    n("Mul", ["rowany", "colany"], "ingf", [1, 15, 15], F16)
    n("Greater", ["ingf", "half16"], "ingrid", [1, 15, 15], BOOL)

    # value plane + COLLAPSE: pad u8 value, Equal after -> free output
    n("Where", ["ingrid", "valp", "c99"], "masked", [1, 15, 15], F16)
    n("Reshape", ["masked", "sh11NN"], "mv4", [1, 1, 15, 15], F16)
    n("Cast", ["mv4"], "mvu8", [1, 1, 15, 15], U8, to=U8)
    n("Pad", ["mvu8", "pad30", "sent200"], "mpad", [1, 1, 30, 30], U8, mode="constant")
    n("Equal", ["mpad", "pal_u8"], "output", [1, 10, 30, 30], BOOL)

    graph = helper.make_graph(
        nodes, "task132_f16",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
        initializer=inits, value_info=vinfo)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 7
    return model


def onehot(g):
    g = np.asarray(g)
    H, W = g.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, g[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    onnx.save(m, "/tmp/ng/task132_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task132_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task132.json"))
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
                print("MISMATCH ex", k, "shape", gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} evaluable ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()
