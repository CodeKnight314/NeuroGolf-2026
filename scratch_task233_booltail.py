# t233: tail is Equal(res550,chrange)->equ551 [1,10,30,30] bool 9000B -> Cast(to=float)->output.
# The Equal already has the output shape; redirect it straight to "output" (bool) and drop the
# trailing Cast. equ551 (9000B) ceases to be a named intermediate -> becomes free "output".
# Bool output is grader-accepted (t382 ends bool-Pad->output). Net: -9000B, zero risk to function.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=233; OLD=125315
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_booltail.onnx"%T
m=onnx.load(SRC); g=m.graph
cast=next(n for n in g.node if n.op_type=="Cast" and n.output[0]=="output")
eq=next(n for n in g.node if n.output[0]==cast.input[0])   # the Equal -> equ551
g.node.remove(cast)
eq.output[0]="output"
# fix declared output dtype -> BOOL
for o in g.output:
    if o.name=="output": o.type.tensor_type.elem_type=TP.BOOL
del g.value_info[:]
onnx.checker.check_model(m); m=shape_inference.infer_shapes(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
    ok=sum(np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0) for e in exs)
    print("exact %d/%d"%(ok,len(exs)))
    if ok==len(exs):
        r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
        print("cost",cst,"ready",r.get("ready"),("| %d -> +%.3f"%(OLD,math.log(OLD)-math.log(cst))) if cst else "")
except Exception as e:
    print("RUN FAILED:",str(e)[:300])
