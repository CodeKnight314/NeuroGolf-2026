# Cast-hoist lever: when a net has  PROD -> Slice -> Cast(to smaller dtype),
# move the Cast above the Slice so the (expensive, often f32) sliced plane shrinks to the
# crop region in the smaller dtype. Byte-exact (elementwise Cast commutes with Slice).
# Net win iff (removed sliced-plane bytes) > (added full-size cast-plane bytes).
# Usage: python3 casthoist.py <TASK> <OLDCOST>
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
TASK=int(sys.argv[1]); OLD=int(sys.argv[2])
SRC="work/best/task%03d.onnx"%TASK; OUT="/tmp/ng/task%03d_ch.onnx"%TASK
ISZ={TP.FLOAT:4,TP.FLOAT16:2,TP.UINT8:1,TP.BOOL:1,TP.INT32:4,TP.INT64:8}
# single-data-input ops whose data plane is input[0] and that commute byte-exactly with an
# elementwise Cast (pure data movement / selection / reshape -- no dtype-dependent arithmetic).
# Transpose/Reshape/Squeeze/Unsqueeze/Flatten are size-preserving (hoist is an unconditional win
# when the rearranged plane is in a bigger dtype); Slice/Gather may shrink (verify gain>0).
COMMUTE={"Slice","Transpose","Reshape","Squeeze","Unsqueeze","Flatten","Gather","GatherElements","Tile","Expand","Identity"}
m=onnx.load(SRC); g=m.graph
mi=shape_inference.infer_shapes(m)
dt={vi.name:vi.type.tensor_type.elem_type for vi in mi.graph.value_info}
shp={vi.name:[d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in mi.graph.value_info}
prod={o:n for n in g.node for o in n.output}
best=None
for cast in [n for n in g.node if n.op_type=="Cast"]:
    sl=prod.get(cast.input[0])
    if not sl or sl.op_type not in COMMUTE: continue
    sin=sl.input[0]                      # plane being rearranged (data input)
    sout=sl.output[0]                    # rearranged plane (named intermediate, to be eliminated)
    # sout must feed ONLY this cast, else eliminating it orphans the other consumers
    if sum(1 for nd in g.node for x in nd.input if x==sout)>1: continue
    to=next((a.i for a in cast.attribute if a.name=="to"),None)
    if to not in ISZ: continue
    din=dt.get(sin); 
    if din not in ISZ: continue
    # only profitable if sliced plane is in a bigger dtype than 'to'
    if ISZ.get(din,4) <= ISZ.get(to,4): continue
    sin_sz=int(np.prod(shp.get(sin,[]) or [1]))
    sout_sz=int(np.prod(shp.get(sout,[]) or [1]))
    removed = sout_sz*ISZ[din]                  # old f32 sliced plane disappears
    added   = sin_sz*ISZ[to]                    # new small-dtype full plane (cast before slice)
    # but if sin already named & costed at din, we keep it; new cast plane is extra.
    gain_bytes = removed - added
    print("  Cast %s after Slice(%s->%s): remove %dB add %dB net %+dB"%(cast.output[0],sin,sout,removed,added,gain_bytes))
    if best is None or gain_bytes>best[0]:
        best=(gain_bytes,cast,sl,sin,sout,to,din)
if not best or best[0]<=0:
    print("no profitable cast-hoist"); sys.exit(0)
_,cast,sl,sin,sout,to,din=best
orig_out=cast.output[0]                  # downstream-consumed name (small dtype) -- must be preserved
casted=sin+"_ch"
cast.input[0]=sin; cast.output[0]=casted          # Cast(sin) -> sin_ch  [full plane, small dtype]
sl.input[0]=casted; sl.output[0]=orig_out         # Slice(sin_ch) -> orig downstream name
# the old sliced plane 'sout' (big dtype) is now eliminated entirely
# reorder by a proper topological sort (Kahn) over the mutated node set
nodes=list(g.node)
avail=set(i.name for i in g.initializer)|{ip.name for ip in g.input}
ordered=[]; rem=list(nodes)
while rem:
    progress=False
    for nd in list(rem):
        if all((x in avail or x=="") for x in nd.input):
            ordered.append(nd); rem.remove(nd)
            for o in nd.output: avail.add(o)
            progress=True
    if not progress:
        raise RuntimeError("cycle / unresolved inputs: "+str([n.op_type for n in rem][:5]))
del g.node[:]; g.node.extend(ordered)
vis=[vi for vi in g.value_info if vi.name not in (casted,sout,orig_out)]
del g.value_info[:]; g.value_info.extend(vis)
g.value_info.append(helper.make_tensor_value_info(casted,to,shp.get(sin)))   # full plane, small dtype
g.value_info.append(helper.make_tensor_value_info(orig_out,to,shp.get(sout)))# crop region, small dtype
onnx.checker.check_model(m)
del g.value_info[:]; m=shape_inference.infer_shapes(m); onnx.save(m,OUT)
def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%TASK))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
    ok=sum(np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0) for e in exs)
    print("exact %d/%d"%(ok,len(exs)))
    if ok==len(exs):
        r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=r.get("cost")
        print("cost",c,"ready",r.get("ready"),("| %d -> gain +%.3f"%(OLD,math.log(OLD)-math.log(c))) if c else "None")
except Exception as e:
    print("RUN FAILED:",str(e)[:200])
