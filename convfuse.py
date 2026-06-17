# convfuse.py — fuse Slice(input)->(1,C,h,w) f32 followed by a 1x1 Conv (weight (K,C,1,1), stride 1,
# pad 0, dilation 1, groups 1) into a single Einsum. The 1x1 Conv is a per-cell linear combination
# of channels = exactly the V1-domain value-plane collapse; fusing eliminates the big f32 slice
# plane (C*h*w*4 B) entirely with NO downstream type change (the Conv output keeps its shape/dtype).
#   ci = Einsum('ncHW,kc,hH,wW->nkhw', input, w[k,c], eyeH(h,30), eyeW(w,30))   (+bias Add if present)
# Win = C*h*w*4 (slice plane removed) - (h*30 + w*30) params (eyes); Conv weight (K*C params) reused.
# Requires the slice to feed ONLY the Conv. Usage: python3 convfuse.py <TASK> ; writes _cf.onnx
import numpy as np, onnx, json, sys
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=int(sys.argv[1])
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_cf.onnx"%T
m=onnx.load(SRC); g=m.graph
mi=shape_inference.infer_shapes(m)
shp={vi.name:[d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in mi.graph.value_info}

def arr(nm):
    it=next((i for i in g.initializer if i.name==nm),None)
    return numpy_helper.to_array(it) if it is not None else None

# find Slice(input)->(1,C,h,w) feeding exactly one Conv with (K,C,1,1) weight
cand=None
for sl in g.node:
    if sl.op_type!="Slice" or sl.input[0]!="input": continue
    s=shp.get(sl.output[0],[])
    if len(s)!=4 or s[1]<=1: continue
    P=sl.output[0]
    cons=[n for n in g.node for x in n.input if x==P]
    if len(cons)!=1 or cons[0].op_type!="Conv": continue
    conv=cons[0]
    w=arr(conv.input[1])
    if w is None or w.ndim!=4 or w.shape[2:]!=(1,1): continue
    at={a.name:a for a in conv.attribute}
    if at.get("group") and at["group"].i!=1: continue
    pads=list(at["pads"].ints) if "pads" in at else [0,0,0,0]
    strides=list(at["strides"].ints) if "strides" in at else [1,1]
    dil=list(at["dilations"].ints) if "dilations" in at else [1,1]
    if any(pads) or strides!=[1,1] or dil!=[1,1]: continue
    cand=(sl,conv,w); break
if cand is None: print("no Slice(input)->1x1Conv fusion candidate"); sys.exit(0)
sl,conv,w=cand
P=sl.output[0]; s=shp[P]; C,H,W=s[1],s[2],s[3]; K=w.shape[0]
st=arr(sl.input[1]); en=arr(sl.input[2])
ax=arr(sl.input[3]) if len(sl.input)>3 else np.array([0,1,2,3])
stp=arr(sl.input[4]) if len(sl.input)>4 else np.ones(len(ax),int)
if st is None or en is None: print("non-static slice"); sys.exit(0)
rng={int(a):(int(st[k]),int(en[k]),int(stp[k])) for k,a in enumerate(ax)}
c0,c1,cs=rng.get(1,(0,10,1)); r0,r1,rs=rng.get(2,(0,30,1)); w0,w1,ws=rng.get(3,(0,30,1))
rows=np.arange(r0,r1,rs); cols=np.arange(w0,w1,ws); chans=np.arange(c0,c1,cs)
assert len(chans)==C and len(rows)==H and len(cols)==W

conv_out=conv.output[0]; bias=arr(conv.input[2]) if len(conv.input)>2 else None
g.node.remove(sl); g.node.remove(conv)
def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
pre="cf%d_"%T
# weight: Conv consumed the SLICED plane (channels `chans`) with weight (K,C_sliced,1,1). The
# Einsum contracts over all 10 input channels, so scatter the weight columns to the `chans`
# positions of a full length-10 vector (zeros elsewhere).
wkc=np.zeros((K,10),np.float32); wkc[:,chans]=w.reshape(K,C)
ini(wkc.astype(np.float32),np.float32,pre+"w")
eyeH=np.zeros((H,30),np.float32); eyeH[np.arange(H),rows]=1.0
eyeW=np.zeros((W,30),np.float32); eyeW[np.arange(W),cols]=1.0
if np.array_equal(eyeH,eyeW): ini(eyeH,np.float32,pre+"eye"); eH=eW=pre+"eye"
else: ini(eyeH,np.float32,pre+"eyeH"); ini(eyeW,np.float32,pre+"eyeW"); eH=pre+"eyeH"; eW=pre+"eyeW"
ein_out = conv_out if bias is None else pre+"ein"
g.node.append(helper.make_node("Einsum",["input",pre+"w",eH,eW],[ein_out],
    equation="ncHW,kc,hH,wW->nkhw",name=pre+"ein"))
if bias is not None:
    ini(bias.reshape(1,K,1,1).astype(np.float32),np.float32,pre+"b")
    g.node.append(helper.make_node("Add",[ein_out,pre+"b"],[conv_out],name=pre+"bias"))

avail=set(i.name for i in g.initializer)|{ip.name for ip in g.input}
ordered=[]; rem=list(g.node)
while rem:
    prog=False
    for nd in list(rem):
        if all((x in avail or x=="") for x in nd.input):
            ordered.append(nd); rem.remove(nd)
            for o in nd.output: avail.add(o)
            prog=True
    if not prog: raise RuntimeError("cycle")
del g.node[:]; g.node.extend(ordered)
del g.value_info[:]
# Einsum needs opset>=12
cur=max([o.version for o in m.opset_import if o.domain in("","ai.onnx")] or [0])
if cur<12:
    for op in m.opset_import:
        if op.domain in("","ai.onnx"): op.version=12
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
    print("exact %d/%d (C=%d H=%d W=%d K=%d)"%(ok,len(exs),C,H,W,K))
    if ok==len(exs):
        r=scorer.evaluate(onnx.load(OUT),task,run_examples=True)
        print("cost",r.get("cost"),"ready",r.get("ready"))
except Exception as e:
    print("RUN FAILED:",str(e)[:250])
