# task017 RE-ONEHOT-TAIL-COLLAPSE (lever I). Surgical rewrite of the verified net:
# old tail:  Equal(selected_p9, palette[0..9]) -> output21_bool [1,10,21,21] bool (4410B)
#            Pad(output21_bool, out_pads, False) -> output [1,10,30,30]
# new tail:  Pad(selected_p9, out_pads, cval=100) -> value30 [1,1,30,30] u8 (900B)
#            Equal(value30, palette[0..9]) -> output  (writes "output" directly = FREE)
# Byte-IDENTICAL: in-grid region same Equal; padded region both all-zero (original Pad-False;
# mine value 100 -> Equal vs {0..9} all-False). Pure function-preserving => must pass 266/266.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

SRC = "work/best/task017.onnx"; OUT = "/tmp/ng/task017_reonehot.onnx"; OLD = 30218
m = onnx.load(SRC); g = m.graph

eq_node = next(n for n in g.node if n.op_type == "Equal" and n.output[0] == "output21_bool")
pad_node = next(n for n in g.node if n.op_type == "Pad" and n.output[0] == "output")
sel = eq_node.input[0]        # selected_p9  u8 [1,1,21,21]
palette = eq_node.input[1]    # color_values u8 [1,10,1,1] = [0..9]
out_pads = pad_node.input[1]  # i64[8] = [0,0,0,0,0,0,9,9]
g.node.remove(eq_node); g.node.remove(pad_node)

g.initializer.append(numpy_helper.from_array(np.uint8(100), "pad_sentinel100"))
g.node.append(helper.make_node("Pad", [sel, out_pads, "pad_sentinel100"], ["value30"],
                               mode="constant", name="pad_value30"))
g.node.append(helper.make_node("Equal", ["value30", palette], ["output"], name="reonehot"))

# declare value30 (harmless; scorer maxes static/profiler). keep output bool [1,10,30,30].
g.value_info.append(helper.make_tensor_value_info("value30", TP.UINT8, [1, 1, 30, 30]))
g.output[0].type.tensor_type.elem_type = TP.BOOL
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
print("saved", OUT)


def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task017.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
ok = sum(np.array_equal(sess.run(["output"], {"input": onehot(e["input"])})[0] > 0.0,
                        onehot(e["output"]) > 0.0) for e in exs)
print("DISABLE_ALL exact %d/%d" % (ok, len(exs)))
if ok == len(exs):
    res = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
    c = res.get("cost")
    print("cost", c, "ready", res.get("ready"),
          ("| %d -> gain +%.3f" % (OLD, math.log(OLD) - math.log(c))) if c else "cost=None")
