# t109: inpc = Slice(input)->(1,10,6,6) f32 (1440B, top-left 6x6 crop, all 10 channels) is the
# input-coupling floor. It feeds ONLY two consumers, both reconstructible from `input` directly:
#   occc = ReduceMax(inpc, axis=1, keepdims=1)  [1,1,6,6]  (occupancy = max over one-hot channels)
#   ch0c = Slice(inpc, channel 0)               [1,1,6,6]  (background plane)
# For a one-hot input, max-over-channels == SUM-over-channels (exactly one channel set, or all-zero
# out-of-grid). So fuse both into small Einsums that never materialize the 1440B 10-channel plane:
#   occc = Einsum('nchw,Hh,Ww->nHW', input, eyeH, eyeW)            (sum channels)
#   ch0c = Einsum('nchw,c,Hh,Ww->nHW', input, e0vec, eyeH, eyeW)   (channel 0 only)
# Net: -1440B (inpc) + ~190 params (eye[6,30] shared + e0vec[10]). opset 10->12 (Einsum) + legacy Pad.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=109; OLD=12299
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_occ.onnx"%T
m=onnx.load(SRC); g=m.graph

def arr(nm):
    it=next((i for i in g.initializer if i.name==nm),None)
    return numpy_helper.to_array(it) if it is not None else None

sl=next(n for n in g.node if n.output[0]=="inpc")
# crop geometry: st=[0,0] en=[6,6] ax=[2,3] -> rows 0:6, cols 0:6 (top-left 6x6)
st=arr(sl.input[1]); en=arr(sl.input[2]); ax=arr(sl.input[3])
rng={int(a):(int(st[k]),int(en[k])) for k,a in enumerate(ax)}
r0,r1=rng.get(2,(0,30)); w0,w1=rng.get(3,(0,30))
rows=np.arange(r0,r1); cols=np.arange(w0,w1); H=len(rows); W=len(cols)
rm=next(n for n in g.node if n.op_type=="ReduceMax" and "inpc" in n.input)   # -> occc
ch0_slice=next(n for n in g.node if n.op_type=="Slice" and "inpc" in n.input) # -> ch0c
occ_out=rm.output[0]; ch0_out=ch0_slice.output[0]

g.node.remove(sl); g.node.remove(rm); g.node.remove(ch0_slice)
def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
pre="of%d_"%T
eyeH=np.zeros((H,30),np.float32); eyeH[np.arange(H),rows]=1.0
eyeW=np.zeros((W,30),np.float32); eyeW[np.arange(W),cols]=1.0
if np.array_equal(eyeH,eyeW): ini(eyeH,np.float32,pre+"eye"); eH=eW=pre+"eye"
else: ini(eyeH,np.float32,pre+"eyeH"); ini(eyeW,np.float32,pre+"eyeW"); eH,eW=pre+"eyeH",pre+"eyeW"
e0=np.zeros(10,np.float32); e0[0]=1.0; ini(e0,np.float32,pre+"e0")
ini(np.array([1,1,H,W],np.int64),np.int64,pre+"shp")
# occ (sum over channels) and ch0 (channel 0) as (1,H,W) then reshape to (1,1,H,W)
g.node.append(helper.make_node("Einsum",["input",eH,eW],[pre+"occ3"],equation="nchw,Hh,Ww->nHW",name=pre+"occE"))
g.node.append(helper.make_node("Reshape",[pre+"occ3",pre+"shp"],[occ_out],name=pre+"occR"))
g.node.append(helper.make_node("Einsum",["input",pre+"e0",eH,eW],[pre+"c03"],equation="nchw,c,Hh,Ww->nHW",name=pre+"c0E"))
g.node.append(helper.make_node("Reshape",[pre+"c03",pre+"shp"],[ch0_out],name=pre+"c0R"))

# opset migration 10->12 + legacy attr-form Pad/Clip -> input-form
cur=max([o.version for o in m.opset_import if o.domain in("","ai.onnx")] or [0]); target=max(12,cur)
NPDT={TP.FLOAT:np.float32,TP.FLOAT16:np.float16,TP.UINT8:np.uint8,TP.INT32:np.int32,TP.INT64:np.int64,TP.BOOL:np.bool_}
if target>cur:
    mi2=shape_inference.infer_shapes(m)
    dt={vi.name:vi.type.tensor_type.elem_type for vi in list(mi2.graph.value_info)+list(mi2.graph.input)}
    for i in g.initializer: dt[i.name]=i.data_type
    for n in list(g.node):
        if n.op_type=="Pad" and len(n.input)==1:
            pads=None; val=0.0; keep=[]
            for a in n.attribute:
                if a.name=="pads": pads=list(a.ints)
                elif a.name=="value": val=a.f
                elif a.name=="mode": keep.append(a)
            vdt=NPDT.get(dt.get(n.input[0],TP.FLOAT),np.float32)
            pn=pre+"pad_%s"%n.output[0]
            ini(np.array(pads,np.int64),np.int64,pn+"_p"); ini(np.array(val,vdt),vdt,pn+"_v")
            n.input.append(pn+"_p"); n.input.append(pn+"_v"); del n.attribute[:]; n.attribute.extend(keep)
        elif n.op_type=="Clip" and len(n.input)==1 and any(a.name in("min","max") for a in n.attribute):
            cdt=NPDT.get(dt.get(n.input[0],TP.FLOAT),np.float32)
            mn=next((a.f for a in n.attribute if a.name=="min"),None); mx=next((a.f for a in n.attribute if a.name=="max"),None)
            cn=pre+"clip_%s"%n.output[0]; ini(np.array(mn,cdt),cdt,cn+"_lo"); ini(np.array(mx,cdt),cdt,cn+"_hi")
            n.input.append(cn+"_lo"); n.input.append(cn+"_hi"); del n.attribute[:]
    for op in m.opset_import:
        if op.domain in("","ai.onnx"): op.version=target

# topo-sort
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
del g.node[:]; g.node.extend(ordered); del g.value_info[:]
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
    ok=sum(np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0) for e in exs)
    print("exact %d/%d (H=%d W=%d crop r%d:%d c%d:%d opset %d->%d)"%(ok,len(exs),H,W,r0,r1,w0,w1,cur,target))
    if ok==len(exs):
        r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
        print("cost",cst,"ready",r.get("ready"),("| %d -> +%.3f"%(OLD,math.log(OLD)-math.log(cst))) if cst else "")
except Exception as e:
    print("RUN FAILED:",str(e)[:300])
