# t109 output golf (on top of rowfig win): the output corner is built as
#   mm = MatMul(W[10,2], base[2,144])        # [10,144] f16 = 2880B
#   corner = Reshape(mm, [1,10,12,12])        # [1,10,12,12] f16 = 2880B
# two full 2880B planes carrying identical data. Fold into ONE batched Einsum that
# writes corner directly from base reshaped to [1,2,12,12]:
#   base4  = Reshape(base, [1,2,12,12])       # 576B
#   corner = Einsum('oc,ncHW->noHW', W, base4)  -> [1,10,12,12]
# removes the 2880B mm tensor, adds only base4 (576B).
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=109; OLD=9904; SRC="work/best/task109.onnx"; OUT="/tmp/ng/task109_einsum.onnx"
m=onnx.load(SRC); g=m.graph

drop={"mm","corner"}
keep=[n for n in g.node if n.output[0] not in drop]
del g.node[:]; g.node.extend(keep)
keepvi=[v for v in g.value_info if v.name not in drop]
del g.value_info[:]; g.value_info.extend(keepvi)
deadini={"shp101212"}  # old mm->corner reshape shape, now unused
keepini=[i for i in g.initializer if i.name not in deadini]
del g.initializer[:]; g.initializer.extend(keepini)

def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))

ini(np.array([1,2,12,12],np.int64),np.int64,"shp1212_4")
rs=helper.make_node("Reshape",["base","shp1212_4"],["base4"]); vi("base4",[1,2,12,12],TP.FLOAT16)
es=helper.make_node("Einsum",["W","base4"],["corner"],equation="oc,ncHW->noHW")
vi("corner",[1,10,12,12],TP.FLOAT16)
# insert right before the Pad (which consumes corner); append in dependency order at end
g.node.append(rs); g.node.append(es)
# move the Pad node (output) to the very end so corner precedes it
padn=[n for n in g.node if 'output' in n.output][0]
g.node.remove(padn); g.node.append(padn)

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
