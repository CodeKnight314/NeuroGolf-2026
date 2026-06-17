# t367 margin-removal: spread is 5x [MaxPool3x3 * z] but note says pocket dims <= 5
# (chebyshev diameter 4) -> 4 hops suffice. The 5th hop (t150->t151->t152) is margin.
# t152's sole consumer is Cast->ng_c_t152_f16. Drop MaxPool t151 + Mul t152, rewire
# Cast to read t150. Verify byte-exact 266/266.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=367; OLD=56676; SRC="work/best/task367.onnx"; OUT="/tmp/ng/task367_hop4.onnx"
m=onnx.load(SRC); g=m.graph

# First: probe whether t150 == t152 across all examples (margin really a no-op)
def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])

# build probe model exposing t150 and t152
mp=onnx.load(SRC); gp=mp.graph
for nm in ("t150","t152"):
    gp.output.append(helper.make_tensor_value_info(nm, TP.UINT8, [1,1,20,20]))
onnx.save(mp,"/tmp/ng/t367_probe.onnx")
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sp=ort.InferenceSession("/tmp/ng/t367_probe.onnx",so,providers=["CPUExecutionProvider"])
maxdiff=0
for e in exs:
    a,b=sp.run(["t150","t152"],{"input":oh(e["input"])})
    maxdiff=max(maxdiff,int(np.abs(a.astype(np.float32)-b.astype(np.float32)).max()))
print("PROBE max|t150-t152| over %d ex = %d  (0 => 5th hop is no-op)"%(len(exs),maxdiff))

# build trimmed net
newnodes=[]
for n in g.node:
    if n.output and n.output[0] in ("t151","t152"): continue
    ins=[("t150" if x=="t152" else x) for x in n.input]
    nn=helper.make_node(n.op_type,ins,list(n.output),**{a.name:helper.get_attribute_value(a) for a in n.attribute})
    nn.name=n.name
    newnodes.append(nn)
del g.node[:]; g.node.extend(newnodes)
keepvi=[v for v in g.value_info if v.name not in ("t151","t152")]
del g.value_info[:]; g.value_info.extend(keepvi)
onnx.checker.check_model(m); onnx.save(m,OUT)

s=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
ok=0; bad=[]
for i,e in enumerate(exs):
    r=s.run(["output"],{"input":oh(e["input"])})[0]>0.0
    if np.array_equal(r,oh(e["output"])>0.0): ok+=1
    else: bad.append(i)
print("T%d exact %d/%d first bad %s"%(T,ok,len(exs),bad[:6]))
if ok==len(exs):
    rr=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=rr.get("cost")
    print("cost",c,"ready",rr.get("ready"),("| %d -> +%.4f"%(OLD,math.log(OLD)-math.log(c))) if c else "")
