# t57 head golf: wr [1,10,1,30] + wc [1,10,30,1] = 600 params are channel-weighted
# full-span sums (row/col occupancy). Replace each with a [10]-param Einsum selector:
#   rsum = Einsum('nchw,c->nh', input, selr)   # selr = wr[0,:,0,0]
#   csum = Einsum('nchw,c->nw', input, selc)   # selc = wc[0,:,0,0]
# ArgMax axis=1 keepdims=0 gives r0f/c0f [1] directly -> drops the two Reshapes too.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=57; OLD=1679; SRC="work/best/task057.onnx"; OUT="/tmp/ng/task057_einsum.onnx"
m=onnx.load(SRC); g=m.graph
d={i.name:numpy_helper.to_array(i) for i in g.initializer}
selr=d["wr"][0,:,0,0].astype(np.float32); selc=d["wc"][0,:,0,0].astype(np.float32)

drop={"rowsum","colsum","rowp_bool","colp_bool","rowp_u8","colp_u8","r0","c0","r0f","c0f"}
keep=[n for n in g.node if n.output[0] not in drop]
del g.node[:]; g.node.extend(keep)
dead={"wr","wc","shape1"}
keepini=[i for i in g.initializer if i.name not in dead]
del g.initializer[:]; g.initializer.extend(keepini)
# remove only the dropped head's value_info; KEEP the rest (Slice crop3 etc. are
# hand-declared static — shape inference can't re-derive the data-dependent Slice).
keepvi=[v for v in g.value_info if v.name not in (drop|{"r0f","c0f"})]
del g.value_info[:]; g.value_info.extend(keepvi)

g.initializer.append(numpy_helper.from_array(selr,"selr"))
g.initializer.append(numpy_helper.from_array(selc,"selc"))
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
head=[
 helper.make_node("Einsum",["input","selr"],["rsum"],equation="nchw,c->nh"),
 helper.make_node("Einsum",["input","selc"],["csum"],equation="nchw,c->nw"),
 helper.make_node("Greater",["rsum","zero_f"],["rb"]),
 helper.make_node("Greater",["csum","zero_f"],["cb"]),
 helper.make_node("Cast",["rb"],["ru"],to=2),
 helper.make_node("Cast",["cb"],["cu"],to=2),
 helper.make_node("ArgMax",["ru"],["r0f"],axis=1,keepdims=0),
 helper.make_node("ArgMax",["cu"],["c0f"],axis=1,keepdims=0),
]
vi("rsum",[1,30],TP.FLOAT); vi("csum",[1,30],TP.FLOAT)
vi("rb",[1,30],TP.BOOL); vi("cb",[1,30],TP.BOOL)
vi("ru",[1,30],TP.UINT8); vi("cu",[1,30],TP.UINT8)
vi("r0f",[1],TP.INT64); vi("c0f",[1],TP.INT64)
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
