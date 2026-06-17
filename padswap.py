# Pad<->Equal swap. Many nets end:  Pad(valueplane[1,1,N,N]) -> vp30[1,1,30,30]
#   then Equal(vp30, palette[1,10,1,1]) -> output[1,10,30,30].
# The padded 30x30 value plane is a named intermediate (900*itemsize B). Swapping to
#   Equal(valueplane[1,1,N,N], palette) -> eq[1,10,N,N] bool ; Pad(eq) -> output (free)
# removes that plane, replacing it with a 10*N*N bool. Net win iff 10*N^2 < 900*itemsize.
# The same pads array works (channel pad already 0); output stays bool. Pad const -> False.
# Usage: python3 padswap.py <TASK> <OLDCOST>
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0, "lab"); import scorer

TASK = int(sys.argv[1]); OLD = int(sys.argv[2])
SRC = "work/best/task%03d.onnx" % TASK; OUT = "/tmp/ng/task%03d_padswap.onnx" % TASK

m = onnx.load(SRC); g = m.graph
mi = shape_inference.infer_shapes(m)
shp = {vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim]
       for vi in list(mi.graph.value_info) + list(g.input) + list(g.output)}

# locate Pad P feeding Equal E that writes 'output'
pad_by_out = {nd.output[0]: nd for nd in g.node if nd.op_type == "Pad"}
E = next((nd for nd in g.node if nd.op_type == "Equal" and "output" in nd.output), None)
assert E is not None, "no Equal->output"
padded = E.input[0]
P = pad_by_out.get(padded)
assert P is not None, "Equal input not from a Pad"
pre = P.input[0]                       # pre-pad value plane [1,1,N,N]
pal = E.input[1]                       # palette [1,10,1,1]
ps = shp[pre]
assert len(ps) == 4 and ps[1] == 1, "pre-pad not [1,1,N,N]: %s" % ps

# new tensor names
eq_name = "eqNN"
# 1) Equal(pre, pal) -> eqNN  [1,10,N,N] bool
E.input[0] = pre
E.output[0] = eq_name
# 2) Pad(eqNN, pads, [constval]) -> output ; make const bool False
newpad = helper.make_node("Pad", [eq_name] + list(P.input[1:]), ["output"],
                          name="padswap", mode=P.attribute and next(
                              (a.s.decode() for a in P.attribute if a.name == "mode"), "constant")
                          or "constant")
# fix constant_value input (3rd) to bool False if present
if len(newpad.input) >= 3 and newpad.input[2]:
    bf = "padswap_false"
    g.initializer.append(numpy_helper.from_array(np.array(False), bf))
    newpad.input[2] = bf

# remove old Pad + old Equal-as-output, insert new Equal (already mutated) then new Pad.
# E is mutated in place (now produces eqNN). Drop P, append newpad after E.
keep = [nd for nd in g.node if nd is not P]
del g.node[:]; g.node.extend(keep)
# ensure E precedes newpad: E already exists; just append newpad at end
g.node.append(newpad)

# value_info: drop padded; add eqNN [1,10,N,N] bool
vis = [vi for vi in g.value_info if vi.name != padded]
del g.value_info[:]; g.value_info.extend(vis)
g.value_info.append(helper.make_tensor_value_info(eq_name, TP.BOOL, [1, 10, ps[2], ps[3]]))

onnx.checker.check_model(m)
del g.value_info[:]
m = shape_inference.infer_shapes(m)
onnx.save(m, OUT)
print("saved", OUT, "pre", ps)


def onehot(grid):
    a = np.zeros((1, 10, 30, 30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row): a[0, v, r, c] = 1.0
    return a

task = json.load(open("neurogolf-2026/task%03d.json" % TASK))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
    ok = sum(np.array_equal(sess.run(["output"], {"input": onehot(e["input"])})[0] > 0.0,
                            onehot(e["output"]) > 0.0) for e in exs)
    print("DISABLE_ALL exact %d/%d" % (ok, len(exs)))
    if ok == len(exs):
        res = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
        c = res.get("cost")
        print("cost", c, "ready", res.get("ready"),
              ("| %d -> gain +%.3f" % (OLD, math.log(OLD) - math.log(c))) if c else "cost=None")
except Exception as e:
    print("RUN FAILED:", str(e)[:200])
