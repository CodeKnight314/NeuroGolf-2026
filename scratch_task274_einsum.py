# t274 head golf: W_rows [2,10,1,30] = 600 params is just channel-select x all-ones
# across width (out-ch0 = sum over ch8 cols, out-ch1 = sum over ch5 cols). Replace the
# Conv with a 20-param Einsum selector:  rowsum = Einsum('nchw,kc->nkh', input, sel)
# where sel[0,8]=1, sel[1,5]=1. Output [1,2,30] (was [1,2,30,1]); ArgMax axis stays 2,
# squeeze now drops only axis 2.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=274; OLD=1385; SRC="work/best/task274.onnx"; OUT="/tmp/ng/task274_einsum.onnx"
m=onnx.load(SRC); g=m.graph

# drop the Conv (rowsum) and its weight; rebuild head
keep=[n for n in g.node if n.output[0]!="rowsum"]
del g.node[:]; g.node.extend(keep)
dead={"W_rows","sq23"}
keepini=[i for i in g.initializer if i.name not in dead]
del g.initializer[:]; g.initializer.extend(keepini)
del g.value_info[:]   # let shape inference rebuild

sel=np.zeros((2,10),np.float32); sel[0,8]=1.0; sel[1,5]=1.0
g.initializer.append(numpy_helper.from_array(sel,"sel"))
g.initializer.append(numpy_helper.from_array(np.array([2],np.int64),"sq2"))
es=helper.make_node("Einsum",["input","sel"],["rowsum"],equation="nchw,kc->nkh")
g.node.insert(0,es)
# repoint the Squeeze that produced firsts2 to use the new axis init [2]
for n in g.node:
    if n.output[0]=="firsts2":
        n.input[1]="sq2"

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
