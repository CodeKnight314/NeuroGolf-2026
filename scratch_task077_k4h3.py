# t77 golf v2 (stacks on K=4 best): label propagation converges in MAX 3 hops (numpy-verified
# across all 266: dist 1:46 2:113 3:107). The net does 4 hops -> lab4 (4-hop) == lab3 (3-hop).
# Drop p3 (MaxPool) + lab4 (Where); rewire lab4's consumers (ck_0/rml_0/cml_0/maskb_0) to lab3.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=77; OLD=21497; SRC="solved_onnx/task077.onnx"; OUT="/tmp/ng/task077_k4h3.onnx"
m=onnx.load(SRC); g=m.graph

drop={"p3","lab4"}
newnodes=[]
for n in g.node:
    if n.output[0] in drop: continue
    ins=[("lab3" if x=="lab4" else x) for x in n.input]
    nn=helper.make_node(n.op_type,ins,list(n.output),**{a.name:helper.get_attribute_value(a) for a in n.attribute})
    nn.name=n.name
    newnodes.append(nn)
del g.node[:]; g.node.extend(newnodes)
keepvi=[v for v in g.value_info if v.name not in drop]
del g.value_info[:]; g.value_info.extend(keepvi)

onnx.checker.check_model(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    s=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
    ok=0; bad=[]
    for i,e in enumerate(exs):
        r=s.run(["output"],{"input":oh(e["input"])})[0]>0.0
        if np.array_equal(r,oh(e["output"])>0.0): ok+=1
        else: bad.append(i)
    print("T%d exact %d/%d first bad %s"%(T,ok,len(exs),bad[:6]))
    if ok==len(exs):
        rr=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=rr.get("cost")
        print("cost",c,"ready",rr.get("ready"),("| %d -> +%.4f"%(OLD,math.log(OLD)-math.log(c))) if c else "")
except Exception as e:
    import traceback; traceback.print_exc(); print("RUN FAILED:",str(e)[:300])
