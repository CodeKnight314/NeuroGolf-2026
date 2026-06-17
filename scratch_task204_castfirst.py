import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
SRC="work/best/task204.onnx"; OUT="/tmp/ng/task204_castfirst.onnx"
m=onnx.load(SRC); g=m.graph
conv=next(n for n in g.node if n.op_type=="Conv")
slc =next(n for n in g.node if n.op_type=="Slice" and n.input[0]=="Cf")
cast=next(n for n in g.node if n.op_type=="Cast" and n.input[0]=="Cf_c")
# rewire: Cast(Cf->Cfu8) ; Slice(Cfu8 -> C)
cast.input[0]="Cf"; cast.output[0]="Cfu8"
slc.input[0]="Cfu8"; slc.output[0]="C"
# reorder nodes: Cast must come before Slice. rebuild node list in topo-ish order.
nodes=[n for n in g.node]
nodes.remove(cast); nodes.remove(slc)
ci=nodes.index(conv)
nodes.insert(ci+1, cast); nodes.insert(ci+2, slc)
del g.node[:]; g.node.extend(nodes)
# fix value_info: drop Cf_c, declare Cfu8 [1,1,30,30] u8, C stays [1,1,20,20] u8
vis=[vi for vi in g.value_info if vi.name not in ("Cf_c","C")]
del g.value_info[:]; g.value_info.extend(vis)
g.value_info.append(helper.make_tensor_value_info("Cfu8",TP.UINT8,[1,1,30,30]))
g.value_info.append(helper.make_tensor_value_info("C",TP.UINT8,[1,1,20,20]))
onnx.checker.check_model(m)
del g.value_info[:]; m=shape_inference.infer_shapes(m); onnx.save(m,OUT)
def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task204.json"))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
ok=sum(np.array_equal(sess.run(["output"],{"input":oh(e["input"])})[0]>0.0, oh(e["output"])>0.0) for e in exs)
print("exact %d/%d"%(ok,len(exs)))
if ok==len(exs):
    r=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=r.get("cost")
    print("cost",c,"ready",r.get("ready"),"| 20166 -> gain +%.3f"%(math.log(20166)-math.log(c)) if c else "None")
