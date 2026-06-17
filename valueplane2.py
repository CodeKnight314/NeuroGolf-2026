# valueplane2.py — value-plane rebuild lever, gen-2: handles STRIDED slices (steps) and migrates
# the graph to opset 12 (minimum for Einsum) when it is below, converting legacy attribute-form
# Pad (opset<11: pads/value as attributes, 1 input) into the input-form Pad opset 11+ requires.
# Same core as valueplane.py: replace Slice(input)->(1,C,h,w) f32 one-hot with
#   V = Einsum('nchw,c,Hh,Ww->nHW', input, arange10, eyeH, eyeW)  (crop+collapse, no big plane)
#   -> Reshape (1,1,h,w) -> Equal(V, palette[c0:c1:cstep]) -> Cast u8, fed to slice consumers.
# cvec is ALWAYS arange(10) (input is full 10-channel one-hot); the channel slice is realized
# purely by the Equal palette, so strided/offset channel ranges cost nothing extra.
# Win iff  C*h*w*4 (orig) > h*w*4 [V] + h*w*4 [V4] + C*h*w*1 [bool] + C*h*w*1 [u8] + params.
# Usage: python3 valueplane2.py <TASK>   ; writes /tmp/ng/task%03d_vp.onnx
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=int(sys.argv[1])
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_vp.onnx"%T
m=onnx.load(SRC); g=m.graph
mi=shape_inference.infer_shapes(m)
shp={vi.name:[d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in mi.graph.value_info}

slc=None
for n in g.node:
    if n.op_type=="Slice" and n.input[0]=="input":
        s=shp.get(n.output[0],[])
        if len(s)==4 and s[1]>1: slc=n; break
if slc is None: print("no Slice(input) multi-channel plane"); sys.exit(0)
P=slc.output[0]; s=shp[P]; C,H,W=s[1],s[2],s[3]

def arr(nm):
    it=next((i for i in g.initializer if i.name==nm),None)
    return numpy_helper.to_array(it) if it is not None else None
st=arr(slc.input[1]); en=arr(slc.input[2])
ax=arr(slc.input[3]) if len(slc.input)>3 else np.array([0,1,2,3])
stp=arr(slc.input[4]) if len(slc.input)>4 else np.ones(len(ax),int)
if st is None or en is None: print("non-static slice (computed starts/ends)"); sys.exit(0)
rng={int(a):(int(st[k]),int(en[k]),int(stp[k])) for k,a in enumerate(ax)}
c0,c1,cs=rng.get(1,(0,10,1)); r0,r1,rs=rng.get(2,(0,30,1)); w0,w1,ws=rng.get(3,(0,30,1))
rows=np.arange(r0,r1,rs); cols=np.arange(w0,w1,ws); chans=np.arange(c0,c1,cs)
assert len(chans)==C and len(rows)==H and len(cols)==W, (len(chans),len(rows),len(cols),C,H,W)

g.node.remove(slc)
def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
eyeH=np.zeros((H,30),np.float32); eyeH[np.arange(H),rows]=1.0
eyeW=np.zeros((W,30),np.float32); eyeW[np.arange(W),cols]=1.0
pre="vp%d_"%T
# occupancy correction: when channel 0 is in the palette, empty cells (V=0) collide with true
# black (color 0). Add occ = sum-of-channels (1 if occupied, 0 if empty) and shift palette +1, so
# empty cells (V+occ=0) never match palette [c0+1..]. No correction needed when c0>0.
occ_fix = (c0==0)
ini(np.arange(10),np.float32,pre+"cvec")
palv=chans.astype(np.float32)+(1.0 if occ_fix else 0.0)
ini(palv.reshape(1,C,1,1),np.float32,pre+"pal")
if np.array_equal(eyeH,eyeW):
    ini(eyeH,np.float32,pre+"eye"); eH=eW=pre+"eye"
else:
    ini(eyeH,np.float32,pre+"eyeH"); ini(eyeW,np.float32,pre+"eyeW"); eH=pre+"eyeH"; eW=pre+"eyeW"
ini(np.array([1,1,H,W],np.int64),np.int64,pre+"shp")
g.node.append(helper.make_node("Einsum",["input",pre+"cvec",eH,eW],[pre+"Vhw"],equation="nchw,c,Hh,Ww->nHW",name=pre+"ein"))
if occ_fix:
    g.node.append(helper.make_node("Einsum",["input",eH,eW],[pre+"occ"],equation="nchw,Hh,Ww->nHW",name=pre+"occ"))
    g.node.append(helper.make_node("Add",[pre+"Vhw",pre+"occ"],[pre+"Vsum"],name=pre+"add"))
    vsrc=pre+"Vsum"
else:
    vsrc=pre+"Vhw"
g.node.append(helper.make_node("Reshape",[vsrc,pre+"shp"],[pre+"V4"],name=pre+"rsh"))
g.node.append(helper.make_node("Equal",[pre+"V4",pre+"pal"],[pre+"ohb"],name=pre+"eq"))
g.node.append(helper.make_node("Cast",[pre+"ohb"],[pre+"ohu8"],to=TP.UINT8,name=pre+"cast"))
for n in g.node:
    for k in range(len(n.input)):
        if n.input[k]==P: n.input[k]=pre+"ohu8"

# opset migration: Einsum needs >=12. Bump to max(12, cur) and convert legacy Pad attr-form.
cur=max([o.version for o in m.opset_import if o.domain in("","ai.onnx")] or [0])
target=max(12,cur)
NPDT={TP.FLOAT:np.float32,TP.FLOAT16:np.float16,TP.UINT8:np.uint8,TP.INT32:np.int32,TP.INT64:np.int64,TP.BOOL:np.bool_}
if target>cur:
    # dtype of every tensor (for matching the Pad value const to its data input)
    mi2=shape_inference.infer_shapes(m)
    dt={vi.name:vi.type.tensor_type.elem_type for vi in list(mi2.graph.value_info)+list(mi2.graph.input)}
    for i in g.initializer: dt[i.name]=i.data_type
    for n in list(g.node):
        if n.op_type=="Pad" and len(n.input)==1:
            # opset<11 attr-form: pull pads/value attrs into inputs
            pads=None; val=0.0; mode="constant"; keep=[]
            for a in n.attribute:
                if a.name=="pads": pads=list(a.ints)
                elif a.name=="value": val=a.f
                elif a.name=="mode": mode=a.s.decode() if isinstance(a.s,bytes) else a.s; keep.append(a)
            vdt=NPDT.get(dt.get(n.input[0],TP.FLOAT),np.float32)
            pn=pre+"pad_%s"%n.output[0]
            ini(np.array(pads,np.int64),np.int64,pn+"_p")
            ini(np.array(val,vdt),vdt,pn+"_v")
            n.input.append(pn+"_p"); n.input.append(pn+"_v")
            del n.attribute[:]; n.attribute.extend(keep)
        elif n.op_type=="Clip" and len(n.input)==1 and any(a.name in("min","max") for a in n.attribute):
            # opset<11 attr-form Clip{min,max} -> input-form Clip(x, min, max)
            cdt=NPDT.get(dt.get(n.input[0],TP.FLOAT),np.float32)
            mn=next((a.f for a in n.attribute if a.name=="min"),None)
            mx=next((a.f for a in n.attribute if a.name=="max"),None)
            cn=pre+"clip_%s"%n.output[0]
            ini(np.array(mn,cdt),cdt,cn+"_lo"); ini(np.array(mx,cdt),cdt,cn+"_hi")
            n.input.append(cn+"_lo"); n.input.append(cn+"_hi")
            del n.attribute[:]
    for op in m.opset_import:
        if op.domain in("","ai.onnx"): op.version=target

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
    print("exact %d/%d (C=%d H=%d W=%d ch[%d:%d:%d] opset %d->%d)"%(ok,len(exs),C,H,W,c0,c1,cs,cur,target))
    if ok==len(exs):
        r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); cst=r.get("cost")
        print("cost",cst,"ready",r.get("ready"))
except Exception as e:
    print("RUN FAILED:",str(e)[:300])
