# t109 head golf: the per-row non-background count (rowfig) is built via a full
# colsum [1,10,30,1] f32 (1200B) -> ReduceSum -> Slice(ch0) -> Sub chain. That whole
# 4-tensor chain (colsum 1200 + rowcount_all 120 + rowcount_ch0 120 + rowfig 120) only
# feeds one ArgMax (the fold row k). Replace it with a single channel-masked Einsum:
#   rowfig = Einsum('nchw,c->nh', input, [0,1,1,1,1,1,1,1,1,1])  -> [1,30] f32 (120B)
# i.e. sum over channels 1..9 and over w = #non-bg cells per row. ArgMax axis=1 -> k.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=109; OLD=11346; SRC="work/best/task109.onnx"; OUT="/tmp/ng/task109_rowfig.onnx"
m=onnx.load(SRC); g=m.graph

drop={"colsum","rowcount_all","rowcount_ch0","rowfig","k_amx","k"}
keep=[n for n in g.node if n.output[0] not in drop]
del g.node[:]; g.node.extend(keep)
keepvi=[v for v in g.value_info if v.name not in drop]
del g.value_info[:]; g.value_info.extend(keepvi)
# remove now-dead inits (s0/e1/ax1 = Slice params, shp1 = k reshape). keep everything else.
dead={"s0","e1","ax1","shp1"}
keepini=[i for i in g.initializer if i.name not in dead]
del g.initializer[:]; g.initializer.extend(keepini)

def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))

# channel mask: zero for background ch0, one for colors 1..9
ini(np.array([0,1,1,1,1,1,1,1,1,1],np.float32),np.float32,"mask19")
# new head: rowfig[1,30] then ArgMax over the 30 rows -> k[1]
rf=helper.make_node("Einsum",["input","mask19"],["rowfig"],equation="nchw,c->nh")
vi("rowfig",[1,30],TP.FLOAT)
ax=helper.make_node("ArgMax",["rowfig"],["k"],axis=1,keepdims=0)
vi("k",[1],TP.INT64)
# prepend so producers precede consumers (downstream Mul(k,two) etc. already exist)
g.node.insert(0,ax); g.node.insert(0,rf)

m=shape_inference.infer_shapes(m); onnx.checker.check_model(m); onnx.save(m,OUT)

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
