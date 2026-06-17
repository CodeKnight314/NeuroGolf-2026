# t41 value-plane rebuild: the net's dominant cost is a_f = Slice(input) -> (1,9,10,10) f32 3600B
# (the input-coupling floor). Replace it with the V1-domain value-plane scaffold:
#   V = Einsum('nchw,c,Hh,Ww->nHW', input, arange10, eyeH, eyeW) -> (1,10,10) f32 400B  (crop+collapse,
#       no 30x30 intermediate); Reshape -> (1,1,10,10); onehot9_u8 = Cast(Equal(V,[1..9]),u8) (1,9,10,10).
# Feed onehot9_u8 to the existing ArgMax/ArgMax(last)/ReduceMax span-fill chain (unchanged).
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=41; OLD=10680
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_vp.onnx"%T
m=onnx.load(SRC); g=m.graph

# remove the f32 slice
slc=next(n for n in g.node if n.output[0]=="a_f")
g.node.remove(slc)
# drop now-unused slice consts (st/en/ax) -- harmless if left, but trim for params
keep_ini=[i for i in g.initializer if i.name not in ("st","en","ax")]
del g.initializer[:]; g.initializer.extend(keep_ini)

def ini(arr,dt,nm):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr,dt),nm))

# value-plane crop+collapse: select rows/cols 0..9 of the 30x30 frame, collapse 10 channels to color
eye=np.zeros((10,30),np.float32); eye[np.arange(10),np.arange(10)]=1.0
ini(np.arange(10),np.float32,"cvec")      # channel color weights 0..9
ini(eye,np.float32,"eyeHW")               # (10,30) selects first 10 rows/cols (shared H & W)
ini(np.arange(1,10).reshape(1,9,1,1),np.float32,"pal9")  # color palette 1..9
ini(np.uint8(0),np.uint8,"zero_u8b")
# Einsum -> (1,10,10) value plane ; Reshape -> (1,1,10,10)
g.node.append(helper.make_node("Einsum",["input","cvec","eyeHW","eyeHW"],["Vhw"],
                               equation="nchw,c,Hh,Ww->nHW",name="vp_einsum"))
ini(np.array([1,1,10,10],np.int64),np.int64,"vp_shape")
g.node.append(helper.make_node("Reshape",["Vhw","vp_shape"],["V4"],name="vp_reshape"))
g.node.append(helper.make_node("Equal",["V4","pal9"],["oh_b"],name="vp_eq"))      # (1,9,10,10) bool
g.node.append(helper.make_node("Cast",["oh_b"],["oh_u8"],to=TP.UINT8,name="vp_cast"))  # u8 for ArgMax/ReduceMax

# repoint the three consumers of a_f to oh_u8
for n in g.node:
    for k in range(len(n.input)):
        if n.input[k]=="a_f": n.input[k]="oh_u8"
# rmax is now u8 -> its Greater(rmax, zero_f) must compare against a u8 zero
gr=next(n for n in g.node if n.output[0]=="hasb")
gr.input[1]="zero_u8b"

# value_info will be re-inferred; clear and topo-sort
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
onnx.checker.check_model(m)
m=shape_inference.infer_shapes(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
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
