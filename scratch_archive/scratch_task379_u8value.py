"""task379 u8 VALUE-CHAIN golf (was 42008).

The value path to output is PURE Where/Reshape/Transpose/Pad/Equal (all u8-kernel-safe),
fed by Cast(VN->f16). Every Conv/Einsum/CumSum/ReduceSum/ReduceMax sits on the BOOL-MASK
side (dtype-free) -> the value chain is cleanly u8-able (range_probe: V/Vw/oV* all int 0..9).

Flip Cast(VN -> UINT8); retype the 12 value-chain planes f16->u8 (VNf,V,Vt,Vw,oV1,oV2,oVw,
oVt,oVf,oVm,oV4,oVp = 12448B -> 6224B). Consts: c9/c3/pal -> u8 (only used on the u8 side).
SPLIT dual-use consts:
  half (0.5) -> keep f16 for the 8 float Greaters (wr/hlf/ww/DApre/DBpre/belowc/abovec/ringc)
              + half_u8=0 for M=Greater(V,.) and Mw=Greater(Vw,.)  [Greater(int,0)==Greater(int,0.5)]
  c0 (0)     -> keep f16 for T/Tu (Einsum operands) + c0_u8=0 for oVm=Where(M,oVf,c0)
No u8 arithmetic (no Add/Sub/Mul) on the value chain -> no opset bump needed (already 14).
Saves ~6224B -> ~35784 (+~0.16). Morphology byte-identical; hidden-safe (function-preserving).
"""
import json
import sys
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
VALUE_U8 = ["VNf", "V", "Vt", "Vw", "oV1", "oV2", "oVw", "oVt", "oVf", "oVm", "oV4", "oVp"]
CONSTS_FULL_U8 = {"c9", "c3", "pal"}  # only used on the u8 value side


def build():
    m = onnx.load("work/best/task379.onnx")
    g = m.graph

    # --- initializers: full-u8 consts + split dual-use (half, c0) ---
    new_inits = []
    for it in g.initializer:
        if it.name in CONSTS_FULL_U8:
            arr = numpy_helper.to_array(it)
            assert np.all(arr == np.round(arr)) and arr.min() >= 0 and arr.max() <= 255, \
                (it.name, arr.min(), arr.max())
            new_inits.append(numpy_helper.from_array(arr.astype(np.uint8), it.name))
        else:
            new_inits.append(it)
    g.ClearField("initializer")
    g.initializer.extend(new_inits)
    # split copies (uint8 0); Greater(int,0)==Greater(int,0.5), Where else-branch 0==0
    g.initializer.append(numpy_helper.from_array(np.array(0, np.uint8), "half_u8"))
    g.initializer.append(numpy_helper.from_array(np.array(0, np.uint8), "c0_u8"))

    # --- flip Cast(VN -> VNf) to UINT8; check Pad constant_value is u8-safe ---
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] == "VNf":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        if nd.op_type == "Pad" and nd.output[0] == "oVp":
            # Pad(data, pads[, constant_value, axes]); default cval 0 -> u8-safe
            if len(nd.input) >= 3 and nd.input[2]:
                cv = nd.input[2]
                cvarr = next((numpy_helper.to_array(i) for i in g.initializer if i.name == cv), None)
                if cvarr is not None:
                    assert cvarr.min() >= 0 and cvarr.max() <= 255 and np.all(cvarr == np.round(cvarr)), \
                        ("pad cval not u8-safe", cvarr)
                    # retype the pad constant to u8 in place
                    g.initializer.remove(next(i for i in g.initializer if i.name == cv))
                    g.initializer.append(numpy_helper.from_array(cvarr.astype(np.uint8), cv))

    # --- rewire the 3 dual-use edges to the u8 split copies ---
    def rewire(out_name, idx, newin):
        nd = next(n for n in g.node if n.output[0] == out_name)
        assert nd.input[idx] in ("half", "c0"), (out_name, nd.input[idx])
        nd.input[idx] = newin
    rewire("M", 1, "half_u8")    # M = Greater(V, half)
    rewire("Mw", 1, "half_u8")   # Mw = Greater(Vw, half)
    rewire("oVm", 2, "c0_u8")    # oVm = Where(M, oVf, c0)

    # --- retype value-chain value_info -> u8 ---
    for vi in g.value_info:
        if vi.name in VALUE_U8:
            vi.type.tensor_type.elem_type = U8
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
    onnx.checker.check_model(m)
    os.makedirs("/tmp/ng", exist_ok=True)
    out = "/tmp/ng/task379_u8value.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task379.json"))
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
