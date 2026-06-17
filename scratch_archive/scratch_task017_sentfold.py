"""task17 structural fold (lever O-ii: fold the shared nonzero mask into the Equal via sentinel).

Each of 5 periods computes: pN_eq=Equal(pN_label21, input_label21); pN_ok=And(pN_eq, nonzero);
pN_ok_f=Cast(pN_ok). nonzero = Greater(input_label21, 0) = (label != 0), SHARED across all 5.
pN_label21 in {0..9} (Gather of ReduceMax of label blocks). Sentinel the SHARED operand once:
  bg = Equal(input_label21, 0); sent = Where(bg, 100, input_label21)   # 0 -> 100 (off-palette)
then pN_eq' = Equal(pN_label21, sent):
  nonzero cell (L>0): sent=L -> (pN_label21==L) == old pN_ok      (And True)
  bg cell    (L==0):  sent=100 -> (pN_label21==100)=False == old pN_ok  (And False, pN_label21<=9)
byte-identical. Drops 5 And planes (pN_ok, 5x441) + nonzero (441); adds bg + sent (2x441).
Net -1764B. Function-preserving -> hidden-safe. Surgical edit of work/best/task017.onnx.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, TensorProto as TP

SRC = "work/best/task017.onnx"; OUT = "/tmp/ng/task017_sentfold.onnx"
m = onnx.load(SRC); g = m.graph
PERIODS = ["p5", "p6", "p7", "p8", "p9"]
DROP_OUT = {"input_nonzero21_bool"} | {p + "_ok" for p in PERIODS}

# sanity: confirm the structure we rely on
def find(out):
    return next(nd for nd in g.node if out in nd.output)
grt = find("input_nonzero21_bool")
assert grt.op_type == "Greater" and list(grt.input) == ["input_label21", "zero_u8"], grt
for p in PERIODS:
    eq = find(p + "_eq"); andn = find(p + "_ok"); cst = find(p + "_ok_f")
    assert eq.op_type == "Equal" and list(eq.input) == [p + "_label21", "input_label21"], eq
    assert andn.op_type == "And" and list(andn.input) == [p + "_eq", "input_nonzero21_bool"], andn
    assert cst.op_type == "Cast" and list(cst.input) == [p + "_ok"], cst

# rebuild node list: drop the Greater + 5 Ands; insert bg/sent right after input_label21 Slice;
# rewire the 5 Equals (-> sent) and the 5 Casts (-> pN_eq direct).
new_nodes = []
for nd in g.node:
    if nd.output[0] in DROP_OUT:
        continue
    if nd.op_type == "Equal" and nd.output[0].endswith("_eq") and list(nd.input)[1] == "input_label21":
        del nd.input[:]; nd.input.extend([nd.output[0][:-3] + "_label21", "input_label21_sent"])
    if nd.op_type == "Cast" and nd.output[0].endswith("_ok_f"):
        del nd.input[:]; nd.input.extend([nd.output[0][:-5] + "_eq"])
    new_nodes.append(nd)
    if nd.output[0] == "input_label21":   # inject the sentinel pair right here (topo-valid)
        new_nodes.append(H.make_node("Equal", ["input_label21", "zero_u8"], ["bg_mask21"], name="bg_mask21"))
        new_nodes.append(H.make_node("Where", ["bg_mask21", "pad_sentinel100", "input_label21"],
                                     ["input_label21_sent"], name="input_label21_sent"))
del g.node[:]; g.node.extend(new_nodes)

# value_info: drop dead names, add the two new ones
keep_vi = [vi for vi in g.value_info if vi.name not in DROP_OUT]
del g.value_info[:]; g.value_info.extend(keep_vi)
g.value_info.append(H.make_tensor_value_info("bg_mask21", TP.BOOL, [1, 1, 21, 21]))
g.value_info.append(H.make_tensor_value_info("input_label21_sent", TP.UINT8, [1, 1, 21, 21]))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "(was 66... check)")

# ---- verify byte-identical 266/266 + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task017.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); h, w = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10):
        x[0, c, :h, :w] = (a[:h, :w] == c)
    return x
right = 0
for ex in exs:
    out = sess.run(None, {"input": onehot(ex["input"])})[0]
    if np.array_equal(out > 0.0, onehot(ex["output"]) > 0.5): right += 1
print("exact %d/%d" % (right, len(exs)))
res = SC.evaluate(m, task, run_examples=True)
print("cost", res.get("cost"), "points", res.get("points"), "ready", res.get("ready"))
