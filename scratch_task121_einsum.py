# t121 head golf: i3/i4 [1,10,1,30]/[1,10,30,1] = 600 params -> [10]-param Einsum
# selectors. ArgMax(count) semantics preserved (same count vector). Downstream wants
# 4D [1,1,1,1] for broadcast, so reshape the ArgMax (keepdims=1 -> [1,1]) to [1,1,1,1].
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=121; OLD=1909; SRC="work/best/task121.onnx"; OUT="/tmp/ng/task121_einsum.onnx"
m=onnx.load(SRC); g=m.graph
d={i.name:numpy_helper.to_array(i) for i in g.initializer}
selr=d["i3"][0,:,0,0].astype(np.float32); selc=d["i4"][0,:,0,0].astype(np.float32)

drop={"t13","t14","t15","t16"}
keep=[n for n in g.node if n.output[0] not in drop]
del g.node[:]; g.node.extend(keep)
dead={"i3","i4"}
keepini=[i for i in g.initializer if i.name not in dead]
del g.initializer[:]; g.initializer.extend(keepini)
keepvi=[v for v in g.value_info if v.name not in (drop|{"t15","t16"})]
del g.value_info[:]; g.value_info.extend(keepvi)

g.initializer.append(numpy_helper.from_array(selr,"selr"))
g.initializer.append(numpy_helper.from_array(selc,"selc"))
g.initializer.append(numpy_helper.from_array(np.array([1,1,1,1],np.int64),"sh1111"))
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
head=[
 helper.make_node("Einsum",["input","selr"],["rsum"],equation="nchw,c->nh"),
 helper.make_node("Einsum",["input","selc"],["csum"],equation="nchw,c->nw"),
 helper.make_node("ArgMax",["rsum"],["r2"],axis=1,keepdims=1),
 helper.make_node("ArgMax",["csum"],["c2"],axis=1,keepdims=1),
 helper.make_node("Reshape",["r2","sh1111"],["t15"]),
 helper.make_node("Reshape",["c2","sh1111"],["t16"]),
]
vi("rsum",[1,30],TP.FLOAT); vi("csum",[1,30],TP.FLOAT)
vi("r2",[1,1],TP.INT64); vi("c2",[1,1],TP.INT64)
vi("t15",[1,1,1,1],TP.INT64); vi("t16",[1,1,1,1],TP.INT64)
for i,nd in enumerate(head): g.node.insert(i,nd)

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
    print("exact %d/%d first bad %s"%(ok,len(exs),bad[:6]))
    if ok==len(exs):
        rr=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=rr.get("cost")
        print("cost",c,"ready",rr.get("ready"),("| %d -> +%.4f"%(OLD,math.log(OLD)-math.log(c))) if c else "")
except Exception as e:
    import traceback; traceback.print_exc(); print("RUN FAILED:",str(e)[:300])
