# t353 head golf: i0/i1 are [2,10,1,30]/[2,10,30,1] = 600 params each, multi-channel
# (O=2) full-span channel-weighted axis-sums. Replace with a [2,10] Einsum selector:
#   t9 = Einsum('nchw,kc->nkh', input, sel)  -> [1,2,30] ; Reshape to [1,2,30,1] (=orig)
# downstream (ArgMax over rows/cols) byte-identical.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=353; OLD=2066; SRC="work/best/task353.onnx"; OUT="/tmp/ng/task353_einsum.onnx"
m=onnx.load(SRC); g=m.graph
d={i.name:numpy_helper.to_array(i) for i in g.initializer}
sel_r=d["i0"][:,:,0,0].astype(np.float32)   # [2,10]  (row conv, kernel [1,30])
sel_c=d["i1"][:,:,0,0].astype(np.float32)   # [2,10]  (col conv, kernel [30,1])

drop={"t9","t10"}
keep=[n for n in g.node if n.output[0] not in drop]
del g.node[:]; g.node.extend(keep)
keepini=[i for i in g.initializer if i.name not in {"i0","i1"}]
del g.initializer[:]; g.initializer.extend(keepini)
# keep value_info (t9/t10 shapes unchanged); add tmp shapes
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
g.initializer.append(numpy_helper.from_array(sel_r,"sel_r"))
g.initializer.append(numpy_helper.from_array(sel_c,"sel_c"))
g.initializer.append(numpy_helper.from_array(np.array([1,2,30,1],np.int64),"sh_r"))
g.initializer.append(numpy_helper.from_array(np.array([1,2,1,30],np.int64),"sh_c"))
head=[
 helper.make_node("Einsum",["input","sel_r"],["tmp_r"],equation="nchw,kc->nkh"),
 helper.make_node("Reshape",["tmp_r","sh_r"],["t9"]),
 helper.make_node("Einsum",["input","sel_c"],["tmp_c"],equation="nchw,kc->nkw"),
 helper.make_node("Reshape",["tmp_c","sh_c"],["t10"]),
]
vi("tmp_r",[1,2,30],TP.FLOAT); vi("tmp_c",[1,2,30],TP.FLOAT)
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
