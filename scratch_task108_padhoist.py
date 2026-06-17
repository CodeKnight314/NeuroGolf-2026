# t108 Pad-hoist: Pad(inner5 f32, ..., park_code) -> compact9 f32 (324B) -> Cast u8.
# Pad GROWS the plane (25->81), so hoisting the Cast above the Pad shrinks the larger padded
# plane to u8 and only adds a tiny u8 cast of the 25-elem input + the scalar fill value.
# Both the data input (inner5) and the constant_value input (park_code) must be cast to u8.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=108; OLD=1795
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_ph.onnx"%T
m=onnx.load(SRC); g=m.graph
prod={o:n for n in g.node for o in n.output}
pad=next(n for n in g.node if n.op_type=="Pad" and n.output[0]=="compact9")
cast=next(n for n in g.node if n.op_type=="Cast" and n.input[0]=="compact9")
to=next(a.i for a in cast.attribute if a.name=="to")          # UINT8
data=pad.input[0]            # inner5  (f32)
fill=pad.input[2]            # park_code (f32 scalar)
orig_out=cast.output[0]      # compact9_u8 (downstream-consumed)
# new casts feeding the pad
data_c=data+"_u8"; fill_c=fill+"_u8"
g.node.append(helper.make_node("Cast",[data],[data_c],to=to,name="ph_cast_data"))
g.node.append(helper.make_node("Cast",[fill],[fill_c],to=to,name="ph_cast_fill"))
pad.input[0]=data_c; pad.input[2]=fill_c; pad.output[0]=orig_out   # Pad now emits the u8 plane directly
g.node.remove(cast)          # old compact9->compact9_u8 cast gone; compact9 f32 plane eliminated
# topological re-sort (Kahn)
avail=set(i.name for i in g.initializer)|{ip.name for ip in g.input}
ordered=[]; rem=list(g.node)
while rem:
    prog=False
    for nd in list(rem):
        if all((x in avail or x=="") for x in nd.input):
            ordered.append(nd); rem.remove(nd)
            for o in nd.output: avail.add(o);
            prog=True
    if not prog: raise RuntimeError("cycle: "+str([n.op_type for n in rem][:6]))
del g.node[:]; g.node.extend(ordered)
# fix value_info: drop compact9 (gone) & orig_out (redeclare u8); declare the new cast planes
vis=[vi for vi in g.value_info if vi.name not in ("compact9",orig_out,data_c,fill_c)]
del g.value_info[:]; g.value_info.extend(vis)
del g.value_info[:]
onnx.checker.check_model(m)
m=shape_inference.infer_shapes(m); onnx.save(m,OUT)
def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for cc,v in enumerate(row): a[0,v,r,cc]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
ok=sum(np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0) for e in exs)
print("exact %d/%d"%(ok,len(exs)))
if ok==len(exs):
    r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
    print("cost",cst,"ready",r.get("ready"),("| %d -> +%.3f"%(OLD,math.log(OLD)-math.log(cst))) if cst else "None")
