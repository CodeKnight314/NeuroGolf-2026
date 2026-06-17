# Value-plane rebuild lever: a net that does Slice(input) -> (1,C,h,w) f32 one-hot plane pays the
# input-coupling f32 floor (C*h*w*4 B) for what is really 0/1 data used per-channel. Replace the
# slice with the V1-domain scaffold: V = Einsum('nchw,c,Hh,Ww->nHW', input, arange10, eyeH, eyeW)
# (crop+collapse to a (1,1,h,w) f32 value plane, no big intermediate), then re-onehot as u8 via
# Equal(V, palette[c0:c1]). Feed the u8 onehot to the slice's consumers (ArgMax/ReduceMax/Greater/
# And/... all work on u8 0/1 data identically). Byte-exact verified under the gate's DISABLE_ALL.
# Win iff  C*h*w*4  >  (h*w*4 [V] + C*h*w*1 [bool] + C*h*w*1 [u8])  +  params(eyeH+eyeW+cvec+pal).
# Usage: python3 valueplane.py <TASK>
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=int(sys.argv[1])
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_vp.onnx"%T
m=onnx.load(SRC); g=m.graph
mi=shape_inference.infer_shapes(m)
shp={vi.name:[d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in mi.graph.value_info}

# locate the Slice(input) producing a multi-channel f32 plane
slc=None
for n in g.node:
    if n.op_type=="Slice" and n.input[0]=="input":
        s=shp.get(n.output[0],[])
        if len(s)==4 and s[1]>1: slc=n; break
if slc is None: print("no Slice(input) multi-channel plane"); sys.exit(0)
P=slc.output[0]; s=shp[P]; C,H,W=s[1],s[2],s[3]

# resolve slice starts/ends from its init inputs: Slice(data, starts, ends, axes[, steps])
def arr(nm):
    it=next((i for i in g.initializer if i.name==nm),None)
    return numpy_helper.to_array(it) if it is not None else None
st=arr(slc.input[1]); en=arr(slc.input[2]); ax=arr(slc.input[3]) if len(slc.input)>3 else np.array([0,1,2,3])
rng={int(a):(int(st[k]),int(en[k])) for k,a in enumerate(ax)}
c0,c1=rng.get(1,(0,10)); r0,r1=rng.get(2,(0,30)); w0,w1=rng.get(3,(0,30))
assert c1-c0==C and r1-r0==H and w1-w0==W, (c0,c1,r0,r1,w0,w1,C,H,W)

g.node.remove(slc)
def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
eyeH=np.zeros((H,30),np.float32); eyeH[np.arange(H),np.arange(r0,r1)]=1.0
eyeW=np.zeros((W,30),np.float32); eyeW[np.arange(W),np.arange(w0,w1)]=1.0
pre="vp%d_"%T
ini(np.arange(10),np.float32,pre+"cvec")
ini(np.arange(c0,c1).reshape(1,C,1,1),np.float32,pre+"pal")
if np.array_equal(eyeH,eyeW):
    ini(eyeH,np.float32,pre+"eye"); eH=eW=pre+"eye"
else:
    ini(eyeH,np.float32,pre+"eyeH"); ini(eyeW,np.float32,pre+"eyeW"); eH=pre+"eyeH"; eW=pre+"eyeW"
ini(np.array([1,1,H,W],np.int64),np.int64,pre+"shp")
g.node.append(helper.make_node("Einsum",["input",pre+"cvec",eH,eW],[pre+"Vhw"],equation="nchw,c,Hh,Ww->nHW",name=pre+"ein"))
g.node.append(helper.make_node("Reshape",[pre+"Vhw",pre+"shp"],[pre+"V4"],name=pre+"rsh"))
g.node.append(helper.make_node("Equal",[pre+"V4",pre+"pal"],[pre+"ohb"],name=pre+"eq"))
g.node.append(helper.make_node("Cast",[pre+"ohb"],[pre+"ohu8"],to=TP.UINT8,name=pre+"cast"))
for n in g.node:
    for k in range(len(n.input)):
        if n.input[k]==P: n.input[k]=pre+"ohu8"

# bump opset to 14 if needed (Einsum requires >=12; grader accepts opset 14)
for op in m.opset_import:
    if op.domain in ("","ai.onnx") and op.version<14: op.version=14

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
try:
    sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
    ok=sum(np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0) for e in exs)
    print("exact %d/%d (C=%d H=%d W=%d ch[%d:%d])"%(ok,len(exs),C,H,W,c0,c1))
    if ok==len(exs):
        r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
        print("cost",cst,"ready",r.get("ready"))
except Exception as e:
    print("RUN FAILED:",str(e)[:200])
