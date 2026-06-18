import onnx, numpy as np, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab")
SRC="work/best/task243.onnx"; OUT="/tmp/ng/task243_u8max.onnx"; SHIM="/tmp/ng/task243_u8max_shim.onnx"
m=onnx.load(SRC); g=m.graph
prod={o:n for n in g.node for o in n.output}
# find 28 Greater+Where(Max) pairs
maxpairs=[]   # (greater_node, where_node, a, b, outname)
for n in g.node:
    if n.op_type=='Where':
        cond,a,b=n.input
        cn=prod.get(cond)
        if cn is not None and cn.op_type=='Greater' and list(cn.input)==[a,b]:
            maxpairs.append((cn,n,a,b,n.output[0]))
drop_nodes=set()
gt_outs=set()
for cn,wn,a,b,out in maxpairs:
    drop_nodes.add(id(cn)); drop_nodes.add(id(wn)); gt_outs.add(cn.output[0])
# build new node list
newnodes=[]
for n in g.node:
    if id(n) in drop_nodes: continue
    newnodes.append(n)
# add Max nodes (replace each Where output)
for i,(cn,wn,a,b,out) in enumerate(maxpairs):
    mx=helper.make_node('Max',[a,b],[out],name='max_%d'%i)
    newnodes.append(mx)
# topological: Max must come after producers of a,b. Re-sort by simple dependency.
# Easiest: rebuild order respecting deps via Kahn.
allout={o:n for n in newnodes for o in n.output}
inits={i.name for i in g.initializer}
avail=set(['input'])|inits
ordered=[]; remaining=list(newnodes)
while remaining:
    progressed=False
    for n in list(remaining):
        if all((inp in avail or inp=='' ) for inp in n.input):
            ordered.append(n); 
            for o in n.output: avail.add(o)
            remaining.remove(n); progressed=True
    if not progressed:
        print("CYCLE/missing:",[(n.op_type,list(n.input)) for n in remaining[:3]]); sys.exit(1)
del g.node[:]; g.node.extend(ordered)
# drop value_info for removed Greater outputs
keep=[v for v in g.value_info if v.name not in gt_outs]
del g.value_info[:]; g.value_info.extend(keep)
onnx.checker.check_model(m)
onnx.save(m, OUT)
print("submitted net saved:",OUT," nodes",len(g.node))

# ---- build int32 shim for local verification (Cast around each Max) ----
ms=onnx.load(OUT); gs=ms.graph
vimap={v.name:v for v in list(gs.value_info)}
shim_nodes=[]
for n in gs.node:
    if n.op_type=='Max':
        a,b=n.input; out=n.output[0]
        ai,bi,oi=a+'_i32',b+'_i32',out+'_i32'
        shim_nodes.append(helper.make_node('Cast',[a],[ai],to=TP.INT32))
        shim_nodes.append(helper.make_node('Cast',[b],[bi],to=TP.INT32))
        shim_nodes.append(helper.make_node('Max',[ai,bi],[oi]))
        shim_nodes.append(helper.make_node('Cast',[oi],[out],to=TP.UINT8))
    else:
        shim_nodes.append(n)
del gs.node[:]; gs.node.extend(shim_nodes)
# remove value_info for shimmed Max outputs (let shape inference fill) and drop strict requirement
del gs.value_info[:]
onnx.save(ms, SHIM)

# verify byte-exact 265/265 on shim
def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task243.json"))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s=ort.InferenceSession(SHIM, so, providers=["CPUExecutionProvider"])
ok=0; bad=[]
for i,e in enumerate(exs):
    r=s.run(["output"],{"input":oh(e["input"])})[0]>0.0
    if np.array_equal(r, oh(e["output"])>0.0): ok+=1
    else: bad.append(i)
print("SHIM byte-exact %d/%d  first bad %s"%(ok,len(exs),bad[:5]))

# compute static cost of SUBMITTED net (tight value_info => static == true)
def static_cost(model):
    gg=shape_inference.infer_shapes(model, strict_mode=True).graph
    vi={v.name:v for v in list(gg.value_info)+list(gg.input)+list(gg.output)}
    ITS={1:4,2:1,6:4,7:8,9:1,10:2,11:8,3:1,5:2,4:2}
    mem=0
    seen=set()
    for n in gg.node:
        for o in n.output:
            if o in ('input','output') or not o or o in seen: continue
            seen.add(o)
            if o not in vi: 
                print("  no vi for",o); continue
            tt=vi[o].type.tensor_type; el=1
            for d in tt.shape.dim: el*=d.dim_value
            mem+=el*ITS.get(tt.elem_type,4)
    params=sum(int(np.prod(i.dims)) for i in gg.initializer)
    return params, mem, params+mem
p,mem,cost=static_cost(onnx.load(OUT))
OLD=71059
print("SUBMITTED static: params %d mem %d cost %d  | %d -> +%.4f"%(p,mem,cost,OLD,math.log(OLD)-math.log(cost)))
