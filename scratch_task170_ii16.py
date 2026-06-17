# t170 round-2: demote the integral-image island int32 -> int16. II=Pad(cs) [32,32] (4096B) is
# consumed only as Gather DATA; the whole box-sum chain II->II_rows->II_corners->corner Slices
# ->Sub/Add->bsum is integer arithmetic with values <=900 (fits int16, 2B). cs itself is a CumSum
# OUTPUT (must stay int32 — CumSum has no int16 type). So Cast(cs->int16) right before the Pad,
# and Cast(bsum->int32) right before Mul(bsum,two_i32) where it re-meets int32 consts. The middle
# (II, II_rows, II_corners, A/Cbl/Btl/D, t1, t2, bsum) propagates int16 -> II 4096->2048 etc.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=170; OLD=35650
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_ii16.onnx"%T
m=onnx.load(SRC); g=m.graph

# 1) Cast(cs -> int16) before Pad(cs)->II
pad=next(n for n in g.node if n.op_type=="Pad" and n.input[0]=="cs")
g.node.append(helper.make_node("Cast",["cs"],["cs16"],to=TP.INT16,name="cs_to16"))
pad.input[0]="cs16"
# 2) Cast(bsum -> int32) before Mul(bsum, two_i32)
mul=next(n for n in g.node if n.op_type=="Mul" and "bsum" in n.input and "two_i32" in n.input)
g.node.append(helper.make_node("Cast",["bsum"],["bsum_i32"],to=TP.INT32,name="bsum_to32"))
for k,x in enumerate(mul.input):
    if x=="bsum": mul.input[k]="bsum_i32"

# topo-sort (appended casts may be out of order)
avail=set(i.name for i in g.initializer)|{ip.name for ip in g.input}
ordered=[]; rem=list(g.node)
while rem:
    prog=False
    for nd in list(rem):
        if all((x in avail or x=="") for x in nd.input):
            ordered.append(nd); rem.remove(nd)
            for o in nd.output: avail.add(o)
            prog=True
    if not prog: raise RuntimeError("cycle: "+str([n.op_type for n in rem][:6]))
del g.node[:]; g.node.extend(ordered)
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
try:
    sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
    ok=0
    for e in exs:
        ok+=np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0)
    print("exact %d/%d"%(ok,len(exs)))
    if ok==len(exs):
        r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
        print("cost",cst,"ready",r.get("ready"),("| %d -> +%.3f"%(OLD,math.log(OLD)-math.log(cst))) if cst else "")
except Exception as ex:
    print("RUN FAILED:",str(ex)[:250])
