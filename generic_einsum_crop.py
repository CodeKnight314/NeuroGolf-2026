"""Generic Einsum-crop fold: kill a fat f32 [1,10,Gh,Gw] channel-crop that only feeds a 1x1
arange Conv (channel-collapse to a color value plane). The Conv can't crop, so the net pays
10*Gh*Gw*4 bytes for a crop it immediately collapses. Replace  Slice(input)->crop ; Conv(crop,
arange[1,10,1,1])->val[1,1,Gh,Gw]  with one  Einsum('nchw,c,Hh,Ww->nHW', input, arange10,
eyeH, eyeW) -> [1,Gh,Gw] ; Reshape -> val[1,1,Gh,Gw]  (eyes select the cropped rows/cols).
Byte-identical: Conv 1x1 with arange weights == sum_c c*onehot == Einsum value plane. The
gate is the safety net. Usage: python3 generic_einsum_crop.py <N>"""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

N = int(sys.argv[1]); SRC = f"work/best/task{N:03d}.onnx"; OUT = f"/tmp/ng/task{N:03d}_einc.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC); g = m.graph
inits = {t.name: t for t in g.initializer}
prod = {o: nd for nd in g.node for o in nd.output}

# find Conv(weight=[1,10,1,1], data=STATIC Slice(input)) -> any 1x1 channel-collapse.
# The Einsum reproduces sum_c w[c]*onehot for ANY weight vector (arange [0..9], [1..10], etc).
conv = slc = None; convw = None
for nd in g.node:
    if nd.op_type == "Conv" and len(nd.input) >= 2 and nd.input[1] in inits:
        wa = nh.to_array(inits[nd.input[1]])
        if wa.shape == (1, 10, 1, 1):
            src = prod.get(nd.input[0])
            if (src is not None and src.op_type == "Slice" and src.input[0] == "input"
                    and src.input[1] in inits and src.input[2] in inits):  # static crop only
                conv, slc, convw = nd, src, wa.flatten().astype(np.float32); break
assert conv is not None, "no static Slice(input)->Conv[1,10,1,1] channel-collapse found"
# the crop must feed ONLY the conv, else removing the Slice breaks other consumers AND the
# fat crop would survive anyway (no memory win).
crop_cons = [nd2 for nd2 in g.node if slc.output[0] in nd2.input]
assert len(crop_cons) == 1 and crop_cons[0] is conv, \
    f"crop {slc.output[0]} also feeds {[c.op_type for c in crop_cons if c is not conv]} - not foldable"
print(f"T{N}: conv weights = {convw.tolist()}")
convout = conv.output[0]
vi = {v.name: v for v in g.value_info}
# derive crop region from the (static) Slice; Gh,Gw come from the region, NOT value_info
# (some nets omit a value_info for the conv output and rely on shape inference).
starts = nh.to_array(inits[slc.input[1]]); ends = nh.to_array(inits[slc.input[2]])
axes = nh.to_array(inits[slc.input[3]]) if len(slc.input) > 3 and slc.input[3] in inits else np.arange(len(starts))
reg = {int(a): (int(s), int(e)) for a, s, e in zip(axes, starts, ends)}
h0, h1 = reg.get(2, (0, 30)); w0, w1 = reg.get(3, (0, 30))
Gh, Gw = h1 - h0, w1 - w0
if convout in vi:  # sanity check against value_info when present
    csh = [d.dim_value for d in vi[convout].type.tensor_type.shape.dim]
    assert csh == [1, 1, Gh, Gw], f"conv-out vi {csh} != region [1,1,{Gh},{Gw}]"
print(f"T{N}: crop rows {h0}:{h1} cols {w0}:{w1} -> val[1,{Gh},{Gw}] convout={convout}")

def eye(G, o0):
    e = np.zeros((G, 30), np.float32); e[np.arange(G), np.arange(o0, o0 + G)] = 1.0; return e

share = (Gh == Gw and h0 == w0)
g.initializer.append(nh.from_array(convw, "ng_arange10"))
g.initializer.append(nh.from_array(eye(Gh, h0), "ng_eyeH"))
eyeW_name = "ng_eyeH" if share else "ng_eyeW"
if not share:
    g.initializer.append(nh.from_array(eye(Gw, w0), "ng_eyeW"))
g.initializer.append(nh.from_array(np.array([1, 1, Gh, Gw], np.int64), "ng_sh"))

# remove the Slice and Conv nodes; splice in Einsum + Reshape at the Conv's position
ci = next(i for i, nd in enumerate(g.node) if nd is conv)
g.node.remove(conv)
g.node.remove(slc)
eins = helper.make_node("Einsum", ["input", "ng_arange10", "ng_eyeH", eyeW_name], ["ng_val"],
                        equation="nchw,c,Hh,Ww->nHW")
rsh = helper.make_node("Reshape", ["ng_val", "ng_sh"], [convout])
# insert near front (after any nodes that don't depend on it; safe to put at index 0)
g.node.insert(0, rsh); g.node.insert(0, eins)
g.value_info.append(helper.make_tensor_value_info("ng_val", TP.FLOAT, [1, Gh, Gw]))
if convout not in vi and convout != "output":  # ensure the reshape output has a static shape
    g.value_info.append(helper.make_tensor_value_info(convout, TP.FLOAT, [1, 1, Gh, Gw]))
# drop the old crop's value_info
keepvi = [v for v in g.value_info if v.name != slc.output[0]]
del g.value_info[:]; g.value_info.extend(keepvi)

# prune initializers no longer referenced by any node
used = {i for nd in g.node for i in nd.input}
keepini = [t for t in g.initializer if t.name in used]
del g.initializer[:]; g.initializer.extend(keepini)

onnx.save(m, OUT); print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open(f"neurogolf-2026/task{N:03d}.json"))
import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a = np.array(grid, np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10): t[0, c, :H, :W] = (a == c)
    return t
ok = tot = 0; firstbad = None
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        out = sess.run(None, {"input": onehot(ex["input"])})[0]
        exp = np.array(ex["output"], np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10): eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo): ok += 1
        elif firstbad is None: firstbad = f"{split}#{tot}"
print(f"exact {ok}/{tot} firstbad={firstbad}")
sys.path.insert(0, "lab"); import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "pts", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
