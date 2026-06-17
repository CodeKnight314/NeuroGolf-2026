# t376 golf: index tensors are int64 (8B/elem) but values are tiny (<=30). Gather accepts
# int32 indices, and params are dtype-INVARIANT element counts -> retype TABLE->int32 (idx
# becomes int32: 240->120B) and Cast active->int32 (active_i 240->120B). Save 240B.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=376; OLD=1539; SRC="work/best/task376.onnx"; OUT="/tmp/ng/task376_i32.onnx"
m=onnx.load(SRC); g=m.graph
d={i.name:numpy_helper.to_array(i) for i in g.initializer}
# TABLE int64 -> int32
keepini=[i for i in g.initializer if i.name!="TABLE"]
del g.initializer[:]; g.initializer.extend(keepini)
g.initializer.append(numpy_helper.from_array(d["TABLE"].astype(np.int32),"TABLE"))
# Cast active -> active_i : to=int32 (was 7=int64)
for n in g.node:
    if n.op_type=="Cast" and n.output[0]=="active_i":
        for a in n.attribute:
            if a.name=="to": a.i=TP.INT32
# declare value_info at int32 so scorer measures the smaller sizes
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
vi("active_i",[1,1,30,1],TP.INT32); vi("H1",[],TP.INT32); vi("idx",[30],TP.INT32)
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
