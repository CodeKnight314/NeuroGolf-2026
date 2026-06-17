"""task232 crop-front (lever N-EXT, same as t357): V4 = Conv1x1(input, wconv=[1..10]) is a
[1,1,30,30] f32 value+1 plane (3600B, dominant) whose SOLE consumer is Slice to a static 16x16.
Fold channel-weighted-sum + spatial-crop into ONE einsum
  eg = Einsum('nchw,c,hp,wq->npq', input, wconv10=[1..10], crop16, crop16)   # crop=eye(30,16) shared
then Cast->f16 and feed the EXISTING Reshape (shNN=[16,16]) -> V. Byte-identical (16x16 frame is
already committed by the banked Slice csN=[16,16]; out-of-frame input is 0). Drops V4(3600)+VN(1024)
+VNf(512) for eg(1024)+eg_h(512). Downstream (ingrid/dot/ArgMax/Mod zigzag/Pad) UNTOUCHED.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task232.onnx"; OUT = "/tmp/ng/task232_cropfront.onnx"
m = onnx.load(SRC); g = m.graph

n_conv = next(nd for nd in g.node if nd.output[0] == "V4")
n_slice = next(nd for nd in g.node if nd.output[0] == "VN")
n_castf = next(nd for nd in g.node if nd.output[0] == "VNf")
n_resh = next(nd for nd in g.node if nd.output[0] == "V")
assert n_conv.op_type == "Conv" and list(n_conv.input)[0] == "input"
assert n_slice.op_type == "Slice" and list(n_slice.input)[0] == "V4"
assert n_castf.op_type == "Cast" and list(n_castf.input) == ["VN"]
assert n_resh.op_type == "Reshape" and list(n_resh.input)[0] == "VNf"

# new inits: shared [30,16] crop (eye) + channel weights [1..10]
g.initializer.append(NH.from_array(np.eye(30, 16, dtype=np.float32), "crop16"))
g.initializer.append(NH.from_array(np.array([1,2,3,4,5,6,7,8,9,10], np.float32), "wconv10"))

# new front: Einsum (channel-weighted sum + crop) -> eg [1,16,16] f32 ; Cast -> eg_h f16
eg = H.make_node("Einsum", ["input", "wconv10", "crop16", "crop16"], ["eg"], name="eg",
                 equation="nchw,c,hp,wq->npq")
egh = H.make_node("Cast", ["eg"], ["eg_h"], name="eg_h", to=int(TP.FLOAT16))

# rewire the existing Reshape to consume eg_h (skip VN/VNf); remove Conv/Slice/Cast-VNf
n_resh.input[0] = "eg_h"
g.node.remove(n_conv); g.node.remove(n_slice); g.node.remove(n_castf)
g.node.insert(0, egh); g.node.insert(0, eg)

# drop initializers now unused (params count all inits)
used = set()
for nd in g.node: used.update(nd.input)
dropped = [t.name for t in g.initializer if t.name not in used]
keep = [t for t in g.initializer if t.name in used]
del g.initializer[:]; g.initializer.extend(keep)
print("dropped unused inits:", dropped)   # expect wconv, cs0, csN, cax23

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical + cost ----
sys.path.insert(0, "lab"); import scorer as SC; import onnxruntime as ort
task = json.load(open("neurogolf-2026/task232.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); h, w = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): x[0, c, :h, :w] = (a[:h, :w] == c)
    return x
right = 0
for ex in exs:
    out = sess.run(None, {"input": onehot(ex["input"])})[0]
    if np.array_equal(out > 0.0, onehot(ex["output"]) > 0.5): right += 1
print("exact %d/%d" % (right, len(exs)))
res = SC.evaluate(m, task, run_examples=True)
print("cost", res.get("cost"), "points", res.get("points"), "ready", res.get("ready"))
