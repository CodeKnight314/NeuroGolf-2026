"""task203 f16 push: same recolor logic, derived chain in f16 (2868 -> ~1868).

The (10,10) planes lt/ltp/eq/match/matchc dominate cost as f32 (~2000B). Every value in
the derived chain is a small exact integer (counts<=900<2048, ranks<=9), so f16 is
byte-exact. Keep cnt4/cnt_row/cnt_col f32 (ReduceSum of the f32 input) and the two
comparisons (Less/Greater output bool either way); cast bool->f16 and run the rest f16.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto as TP, helper

os.makedirs("/tmp/ng", exist_ok=True)
F16 = TP.FLOAT16


def cst(n, a, dt):
    a = np.asarray(a)
    return helper.make_tensor(n, dt, a.shape, a.flatten().tolist())


def build():
    init = [
        cst('ax23', [2, 3], TP.INT64), cst('zero_f', 0.0, TP.FLOAT),
        cst('one_f', 1.0, F16),
        cst('notbg', np.r_[0, np.ones(9)].reshape(1, 10).astype('f4'), F16),
        cst('colf_row', np.arange(10).reshape(1, 10), F16),
        cst('colf', np.arange(10), F16),
        cst('sh10', [10], TP.INT64), cst('sh10_1', [10, 1], TP.INT64),
        cst('sh1_10', [1, 10], TP.INT64), cst('ax1c', [1], TP.INT64),
    ]
    n = [
        helper.make_node('ReduceSum', ['input', 'ax23'], ['cnt4'], keepdims=1),        # f32
        helper.make_node('Reshape', ['cnt4', 'sh10_1'], ['cnt_col']),                  # f32
        helper.make_node('Reshape', ['cnt4', 'sh1_10'], ['cnt_row']),                  # f32
        helper.make_node('Greater', ['cnt_row', 'zero_f'], ['pres_b']),
        helper.make_node('Cast', ['pres_b'], ['pres0'], to=F16),
        helper.make_node('Mul', ['pres0', 'notbg'], ['presf']),                        # f16 (1,10)
        helper.make_node('Less', ['cnt_row', 'cnt_col'], ['lt_b']),
        helper.make_node('Cast', ['lt_b'], ['lt'], to=F16),                            # f16 (10,10)
        helper.make_node('Mul', ['lt', 'presf'], ['ltp']),                             # f16 (10,10)
        helper.make_node('ReduceSum', ['ltp', 'ax1c'], ['r_asc_row'], keepdims=1),
        helper.make_node('Reshape', ['r_asc_row', 'sh1_10'], ['r_asc']),
        helper.make_node('ReduceSum', ['presf', 'ax1c'], ['ksum'], keepdims=1),
        helper.make_node('Sub', ['ksum', 'one_f'], ['km1']),
        helper.make_node('Sub', ['km1', 'r_asc'], ['target_row']),
        helper.make_node('Reshape', ['target_row', 'sh10_1'], ['target_col']),
        helper.make_node('Equal', ['r_asc', 'target_col'], ['eq_b']),
        helper.make_node('Cast', ['eq_b'], ['eq'], to=F16),                            # f16 (10,10)
        helper.make_node('Mul', ['eq', 'presf'], ['match']),                           # f16 (10,10)
        helper.make_node('Mul', ['match', 'colf_row'], ['matchc']),                    # f16 (10,10)
        helper.make_node('ReduceSum', ['matchc', 'ax1c'], ['partner_col'], keepdims=1),
        helper.make_node('Reshape', ['partner_col', 'sh10'], ['partner']),
        helper.make_node('Reshape', ['presf', 'sh10'], ['presf10']),
        helper.make_node('Cast', ['presf10'], ['pres_b10'], to=TP.BOOL),
        helper.make_node('Where', ['pres_b10', 'partner', 'colf'], ['remap_f']),
        helper.make_node('Cast', ['remap_f'], ['remap_i'], to=TP.INT64),
        helper.make_node('Gather', ['input', 'remap_i'], ['output'], axis=1),
    ]
    x = helper.make_tensor_value_info('input', TP.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info('output', TP.FLOAT, [1, 10, 30, 30])
    mm = helper.make_model(helper.make_graph(n, 't203f16', [x], [y], init),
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
    path = "/tmp/ng/task203_f16.onnx"
    onnx.save(m, path)
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task203.json"))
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
