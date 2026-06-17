# t104 golf: post-MatMul chain (mask_flat->mask9->ch0->out_4ch) carries EXACT {0,1}
# (ind is one-hot {0,1}, mask_mat is {0,1}, so MatMul row-select is {0,1}). Demote that
# chain f16 -> uint8: out_4ch [1,4,9,9] 648B->324B, mask9/ch0 162B->81B each.
# Keep MatMul in f16; insert a Cast(mask_flat->u8) right after it.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=104; OLD=1747; SRC="work/best/task104.onnx"; OUT="/tmp/ng/task104_u8.onnx"
m=onnx.load(SRC); g=m.graph
d={i.name:numpy_helper.to_array(i) for i in g.initializer}

# retype zeros2 init -> uint8, add one_u8 const (keep one_f: used by not_top/not_left)
keepini=[i for i in g.initializer if i.name!="zeros2"]
del g.initializer[:]; g.initializer.extend(keepini)
g.initializer.append(numpy_helper.from_array(d["zeros2"].astype(np.uint8),"zeros2"))
g.initializer.append(numpy_helper.from_array(np.array(0,np.uint8),"zero_u8"))

# rebuild node list: insert Cast after MatMul, retype downstream, swap pad_val handling
newnodes=[]
for nd in g.node:
    if nd.op_type=="MatMul" and nd.output[0]=="mask_flat":
        newnodes.append(nd)  # MatMul -> mask_flat (f16)
        newnodes.append(helper.make_node("Cast",["mask_flat"],["mask_flat_u8"],to=TP.UINT8))
    elif nd.output[0]=="mask9":   # Reshape mask_flat -> mask9 : read from u8
        newnodes.append(helper.make_node("Reshape",["mask_flat_u8","m_shape"],["mask9"]))
    elif nd.output[0]=="ch0":     # ch0 = 1-mask = (mask9==0) ; u8 Sub unsupported
        newnodes.append(helper.make_node("Equal",["mask9","zero_u8"],["ch0_b"]))
        newnodes.append(helper.make_node("Cast",["ch0_b"],["ch0"],to=TP.UINT8))
    else:
        newnodes.append(nd)
del g.node[:]; g.node.extend(newnodes)

# pad_val init is float 0.0; Pad needs constant_value matching data dtype (uint8 now)
keepini=[i for i in g.initializer if i.name!="pad_val"]
del g.initializer[:]; g.initializer.extend(keepini)
g.initializer.append(numpy_helper.from_array(np.array(0,np.uint8),"pad_val"))

# declare value_info at uint8 (net had none; ensures scorer measures the smaller size)
def vi(nm,shp): g.value_info.append(helper.make_tensor_value_info(nm,TP.UINT8,shp))
vi("mask_flat_u8",[1,81]); vi("mask9",[1,1,9,9]); vi("ch0",[1,1,9,9]); vi("out_4ch",[1,4,9,9])
# Pad now emits uint8 -> retype graph output (scorer thresholds >0.0, dtype-agnostic)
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
