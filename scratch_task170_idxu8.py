# t170: demote the idx value-plane island from int32 -> uint8. idx_i32 (=Cast(idx_f), color
# 0..9) is a [1,1,30,30] int32 plane (3600B) used only as: Greater(>0), Equal(==gdom), and
# Gather DATA. Its forward chain pal_rows->pal4d->palette->lab_in->label->lab4 are all small
# (4x4) integer planes <=99. None need int32. Demote idx_i32 (3600->900) and its chain to uint8.
# CumSum chain (dm_i32/cs0/cs/II) stays int32 (CumSum has no uint8 type support).
# _pos99(=99) is SHARED with 4 coordinate Wheres (int32 _coord); clone a uint8 copy for the
# island Where only. zero_i32 and levels are island-only -> retype in place.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=170; OLD=38952
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_idxu8.onnx"%T
m=onnx.load(SRC); g=m.graph

# 1) Casts producing idx_i32 and gdom_i32 -> uint8
for n in g.node:
    if n.op_type=="Cast" and n.output[0] in ("idx_i32","gdom_i32"):
        for a in n.attribute:
            if a.name=="to": a.i=TP.UINT8

# 2) retype island-only int32 inits to uint8
def retype(nm):
    it=next(i for i in g.initializer if i.name==nm)
    arr=numpy_helper.to_array(it).astype(np.uint8)
    it.CopyFrom(numpy_helper.from_array(arr,nm))
retype("zero_i32"); retype("levels")

# 3) clone uint8 _pos99 for the island Where(ingrid,lab_in,_pos99)->label only
g.initializer.append(numpy_helper.from_array(np.array([99],np.uint8),"_pos99_u8"))
for n in g.node:
    if n.op_type=="Where" and n.output[0]=="label":
        for k,x in enumerate(n.input):
            if x=="_pos99": n.input[k]="_pos99_u8"

del g.value_info[:]
onnx.checker.check_model(m); m=shape_inference.infer_shapes(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
ok=0
for e in exs:
    try: ok+=np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0)
    except Exception as ex: print("RUN ERR",str(ex)[:120]); break
print("exact %d/%d"%(ok,len(exs)))
if ok==len(exs):
    r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
    print("cost",cst,"ready",r.get("ready"),("| %d -> +%.3f"%(OLD,math.log(OLD)-math.log(cst))) if cst else "")
