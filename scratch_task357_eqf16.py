# t357 golf: dc_f is INTEGER-valued (-9..9, probe-verified). So the marker plane
#   marker_b = And(Less(dc,0.5), Greater(dc,-0.5))  ==  Equal(dc_f, 0)
# Replace Less+Greater+And (3 nodes, 2 bool [1,1,10,10] intermediates @100B) with one Equal
# (-200B). PLUS demote dc_f f32->f16 (integers, f16-exact): 400->200B, add tiny target_c_f16
# cast (+20B). Net ~ -380B. eg/in_grid_f stay f32 (Einsum input-boundary floor).
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=357; OLD=3671; SRC="work/best/task357.onnx"; OUT="/tmp/ng/task357_eqf16.onnx"
m=onnx.load(SRC); g=m.graph
d={i.name:numpy_helper.to_array(i) for i in g.initializer}

# retype pos_c -> f16 (so dc_f Sub is f16-in->f16-out); add zero_f16 const for Equal
drop_ini={"pos_c","marker_b_neg_half"}  # neg_half no longer used
keepini=[i for i in g.initializer if i.name not in drop_ini]
del g.initializer[:]; g.initializer.extend(keepini)
g.initializer.append(numpy_helper.from_array(d["pos_c"].astype(np.float16),"pos_c"))
g.initializer.append(numpy_helper.from_array(np.array(0,np.float16),"zero_f16"))

newnodes=[]
for nd in g.node:
    if nd.op_type=="Sub" and nd.output[0]=="dc_f":
        # cast target_c_f -> f16, then Sub(pos_c_f16, target_c_f16) -> dc_f (f16)
        newnodes.append(helper.make_node("Cast",["target_c_f"],["target_c_f16"],to=TP.FLOAT16))
        newnodes.append(helper.make_node("Sub",["pos_c","target_c_f16"],["dc_f"]))
    elif nd.output[0]=="marker_b_upper":   # Less(dc_f, half) -> drop
        continue
    elif nd.output[0]=="marker_b_lower":   # Greater(dc_f, neg_half) -> drop
        continue
    elif nd.op_type=="And" and nd.output[0]=="marker_b":  # And(upper,lower) -> Equal(dc_f,0)
        newnodes.append(helper.make_node("Equal",["dc_f","zero_f16"],["marker_b"]))
    else:
        newnodes.append(nd)
del g.node[:]; g.node.extend(newnodes)

# value_info: dc_f/target_c_f16 -> f16; drop the removed bool planes
drop_vi={"marker_b_upper","marker_b_lower","dc_f","target_c_f16"}
keepvi=[v for v in g.value_info if v.name not in drop_vi]
del g.value_info[:]; g.value_info.extend(keepvi)
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
vi("target_c_f16",[1,1,10,1],TP.FLOAT16); vi("dc_f",[1,1,10,10],TP.FLOAT16)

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
