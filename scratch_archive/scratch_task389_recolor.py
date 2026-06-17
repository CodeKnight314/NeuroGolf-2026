"""task389 — '5-region -> other color X, X-region -> 0' == channel 3-cycle (Trick #1).

Verified 266/266: color 5 always present, exactly one other non-0 color X, no bg 0.
Rule recolor: 5->X, X->0. As Gather(input, perm, axis=1): perm is identity except
perm[0]=X (X-region -> background), perm[X]=5 (5-region -> X), perm[5]=0 (drain the
now-empty 5 channel into the guaranteed-empty channel 0). Output is the graph output (free).
No (10,10) planes -> cheaper than the size-rank recolors. Current banked 1510.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto as TP, helper

os.makedirs("/tmp/ng", exist_ok=True)
F16, I64 = TP.FLOAT16, TP.INT64


def cst(n, a, dt):
    a = np.asarray(a)
    return helper.make_tensor(n, dt, a.shape, a.flatten().tolist())


def build():
    valid = np.ones(10); valid[0] = 0; valid[5] = 0           # exclude colors 0 and 5 from X
    is0 = np.zeros(10, bool); is0[0] = True
    is5 = np.zeros(10, bool); is5[5] = True
    init = [
        cst('ax023', [0, 2, 3], I64),
        cst('zerof', [0.0], TP.FLOAT),
        cst('colf', np.arange(10), F16),
        cst('valid', valid, F16),
        cst('ax0', [0], I64),
        cst('is0', is0, TP.BOOL),
        cst('is5', is5, TP.BOOL),
        cst('zeroh', [0], F16),
        cst('fiveh', [5], F16),
    ]
    n = [
        helper.make_node('ReduceSum', ['input', 'ax023'], ['cnt10'], keepdims=0),     # (10,) f32
        helper.make_node('Greater', ['cnt10', 'zerof'], ['presb']),                   # (10,) bool
        helper.make_node('Cast', ['presb'], ['presf'], to=F16),
        helper.make_node('Mul', ['colf', 'presf'], ['cp']),
        helper.make_node('Mul', ['cp', 'valid'], ['contrib']),                        # c * present * valid
        helper.make_node('ReduceSum', ['contrib', 'ax0'], ['Xv'], keepdims=1),        # (1,) = X
        helper.make_node('Where', ['is0', 'Xv', 'colf'], ['p1']),                     # perm[0] = X
        helper.make_node('Where', ['is5', 'zeroh', 'p1'], ['p2']),                    # perm[5] = 0
        helper.make_node('Equal', ['colf', 'Xv'], ['eqX']),                           # true at index X
        helper.make_node('Where', ['eqX', 'fiveh', 'p2'], ['p3']),                    # perm[X] = 5
        helper.make_node('Cast', ['p3'], ['permi'], to=I64),
        helper.make_node('Gather', ['input', 'permi'], ['output'], axis=1),
    ]
    x = helper.make_tensor_value_info('input', TP.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info('output', TP.FLOAT, [1, 10, 30, 30])
    mm = helper.make_model(helper.make_graph(n, 't389', [x], [y], init),
                           ir_version=7, opset_imports=[helper.make_opsetid('', 14)])
    return onnx.shape_inference.infer_shapes(mm, strict_mode=True)


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    m = build()
    path = "/tmp/ng/task389_recolor.onnx"
    onnx.save(m, path)
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task389.json"))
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
    r = scorer.evaluate(onnx.load(path), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
