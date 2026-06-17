# task154 crop-rightsize-front: replace Conv(input)->V4[1,1,30,30] f32 (3600B) + Slice->VN[1,1,15,15]
# with ONE 4-operand Einsum that channel-collapses (arange1..10) AND crops top-left 15x15 in a single
# pass, never materializing the full-frame f32 plane. Reuse one [15,30] crop matrix for both axes.
# Fixed 15x15 grid on all 266 examples (verified). Byte-identical function -> hidden-safe.
import numpy as np, onnx, json
from onnx import helper as H, TensorProto as TP, numpy_helper as NH, shape_inference
import onnxruntime as ort
import sys; sys.path.insert(0, "lab"); import scorer

SRC = "work/best/task154.onnx"
OUT = "/tmp/ng/task154_eincrop.onnx"
m = onnx.load(SRC)
g = m.graph

# --- remove the Conv/Slice/Cast/Reshape value-plane front end ---
DROP_NODES = set()
for nd in g.node:
    if nd.op_type == "Conv" and "V4" in nd.output: DROP_NODES.add(nd.name or "Conv")
    if nd.op_type == "Slice" and "VN" in nd.output: DROP_NODES.add(nd.name or "Slice")
    if nd.op_type == "Cast" and list(nd.input)==["VN"]: DROP_NODES.add(id(nd))
    if nd.op_type == "Reshape" and list(nd.input)[:1]==["VNf"]: DROP_NODES.add(id(nd))

keep = []
for nd in g.node:
    drop = ((nd.op_type=="Conv" and "V4" in nd.output) or
            (nd.op_type=="Slice" and "VN" in nd.output) or
            (nd.op_type=="Cast" and list(nd.input)==["VN"]) or
            (nd.op_type=="Reshape" and list(nd.input)[:1]==["VNf"]))
    if not drop: keep.append(nd)

# --- new front end: Einsum(input,w,crop,crop)->ENval[15,15] f32 ; Cast->V[15,15] u8 ---
w = NH.from_array(np.arange(1,11).astype(np.float32), "w_arange")
crop = np.zeros((15,30), np.float32)
for k in range(15): crop[k,k] = 1.0
cropi = NH.from_array(crop, "crop1530")
ein = H.make_node("Einsum", ["input","w_arange","crop1530","crop1530"], ["ENval"],
                  equation="bcij,c,ki,lj->kl", name="ein_valcrop")
castV = H.make_node("Cast", ["ENval"], ["V"], to=int(TP.UINT8), name="cast_EN_V")

# --- prune now-unused initializers (wconv + slice/reshape consts), add the new two ---
new_nodes = [ein, castV] + keep
used = set()
for nd in new_nodes:
    used.update(nd.input)
inits = [w, cropi] + [i for i in g.initializer if i.name in used]

# --- rebuild value_info: drop V4/VN/VNf; add ENval; keep the rest ---
vis = [vi for vi in g.value_info if vi.name not in ("V4","VN","VNf")]
vis.append(H.make_tensor_value_info("ENval", TP.FLOAT, [15,15]))
# V already declared as u8[15,15] in value_info (Reshape output) -> keep it

ng = H.make_graph(new_nodes, g.name, list(g.input), list(g.output), inits, value_info=vis)
nm = H.make_model(ng, opset_imports=list(m.opset_import), ir_version=m.ir_version)
nm = shape_inference.infer_shapes(nm)
onnx.save(nm, OUT)
print("saved", OUT, "nodes", len(nm.graph.node), "inits", len(nm.graph.initializer))

# --- verify byte-exact over ALL examples (gate-mode: DISABLE_ALL) ---
task = json.load(open("neurogolf-2026/task154.json"))
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
def onehot(grid):
    a=np.array(grid); x=np.zeros((1,10,30,30),np.float32)
    for c in range(10): x[0,c,:a.shape[0],:a.shape[1]] = (a==c)
    return x, a.shape
ok=tot=0
for split in ("train","test","arc-gen"):
    for ex in task.get(split,[]):
        x,(h,wd)=onehot(ex["input"]); exp=np.array(ex["output"])
        y=sess.run(None,{"input":x})[0][0]  # [10,30,30] bool
        pred=np.argmax(y[:, :h, :wd], axis=0)
        # output threshold >0; reconstruct grid
        sel=(y>0)
        gp=np.zeros((h,wd),int)
        for c in range(10): gp[sel[c,:h,:wd]]=c
        tot+=1; ok+= int(np.array_equal(gp, exp))
print(f"byte-exact {ok}/{tot}")
res = scorer.evaluate(OUT, task, run_examples=True)
print("cost",res["cost"],"points",round(res["points"],4),"ready",res["ready"])
