# t215: Slice(input)->row3c (1,9,1,30) f32 1080B  ->  ReduceSum(keepdims=0)->psum scalar.
# The slice (channels 1..9, row 3, all cols) + full ReduceSum is a pure linear reduction; fuse
# both into one Einsum that contracts channels (chanmask 1..9), row (rowmask onehot row 3) and W:
#   psum = Einsum('ncHW,c,H->', input, chanmask, rowmask)   (sum over c,H,W weighted by masks)
# Eliminates the 1080B slice plane for chanmask(10)+rowmask(30) = 40 params. opset 10->12 (Einsum).
import numpy as np, onnx, json, math, sys
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=215; OLD=2184
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_rf.onnx"%T
m=onnx.load(SRC); g=m.graph
sl=next(n for n in g.node if n.op_type=="Slice" and n.input[0]=="input")
rs=next(n for n in g.node if n.op_type=="ReduceSum" and n.input[0]==sl.output[0])
psum=rs.output[0]
g.node.remove(sl); g.node.remove(rs)
def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
chanmask=np.zeros(10,np.float32); chanmask[1:10]=1.0   # channels 1..9
rowmask=np.zeros(30,np.float32); rowmask[3]=1.0        # row 3
ini(chanmask,np.float32,"rf_cmask"); ini(rowmask,np.float32,"rf_rmask")
g.node.append(helper.make_node("Einsum",["input","rf_cmask","rf_rmask"],[psum],
    equation="ncHW,c,H->",name="rf_ein"))
for op in m.opset_import:
    if op.domain in("","ai.onnx") and op.version<12: op.version=12
avail=set(i.name for i in g.initializer)|{ip.name for ip in g.input}
ordered=[]; rem=list(g.node)
while rem:
    prog=False
    for nd in list(rem):
        if all((x in avail or x=="") for x in nd.input):
            ordered.append(nd); rem.remove(nd)
            for o in nd.output: avail.add(o)
            prog=True
    if not prog: raise RuntimeError("cycle")
del g.node[:]; g.node.extend(ordered); del g.value_info[:]
onnx.checker.check_model(m); m=shape_inference.infer_shapes(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
ok=sum(np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0) for e in exs)
print("exact %d/%d"%(ok,len(exs)))
if ok==len(exs):
    r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
    print("cost",cst,"ready",r.get("ready"),("| %d -> +%.3f"%(OLD,math.log(OLD)-math.log(cst))) if cst else "")
