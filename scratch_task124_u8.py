# t124 golf: oh = OneHot(...) is a {0,1} one-hot f16 [1,10,10,10] (1000B) feeding Pad->output.
# OneHot output dtype follows oh_vals -> retype oh_vals [0,1] to uint8 so 'oh' is uint8 (500B).
# Pad default const 0 (uint8 ok); retype graph output to uint8 (scorer thresholds >0.0).
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=124; OLD=6131; SRC="work/best/task124.onnx"; OUT="/tmp/ng/task124_u8.onnx"
m=onnx.load(SRC); g=m.graph
keepini=[i for i in g.initializer if i.name!="oh_vals"]
del g.initializer[:]; g.initializer.extend(keepini)
g.initializer.append(numpy_helper.from_array(np.array([0,1],np.uint8),"oh_vals"))
# update/add value_info for 'oh' -> uint8
keepvi=[v for v in g.value_info if v.name!="oh"]
del g.value_info[:]; g.value_info.extend(keepvi)
g.value_info.append(helper.make_tensor_value_info("oh",TP.UINT8,[1,10,10,10]))
g.output[0].type.tensor_type.elem_type=TP.UINT8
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
