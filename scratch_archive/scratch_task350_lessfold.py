# task350 golf: fold Greater(t9,i3)+Not(t10) -> single Less(t9,i3).
# t9 in {0,1} (one-hot ch1). Not(t9>0.5) == (t9<0.5) byte-exact. Drops bool plane t10 (624B).
import sys, onnx
from onnx import helper
sys.path.insert(0, "lab"); import scorer
import numpy as np, onnxruntime as ort, json

SRC="work/best/task350.onnx"; OUT="/tmp/ng/task350_lessfold.onnx"
m=onnx.load(SRC); g=m.graph

def find(out):
    return [nd for nd in g.node if out in nd.output][0]
n_gt = find("t10")
n_not= find("t24")
assert n_gt.op_type=="Greater" and n_not.op_type=="Not", (n_gt.op_type, n_not.op_type)
t9, i3 = n_gt.input[0], n_gt.input[1]

g.node.remove(n_gt); g.node.remove(n_not)
less = helper.make_node("Less", [t9, i3], ["t24"], name="less_bg")
idx = next(i for i,nd in enumerate(g.node) if "t23" in nd.output)
g.node.insert(idx+1, less)

keep=[vi for vi in g.value_info if vi.name!="t10"]
del g.value_info[:]
g.value_info.extend(keep)

onnx.checker.check_model(m)
onnx.save(m, OUT)

task=json.load(open("neurogolf-2026/task350.json"))
sess=ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
def onehot(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
ok=tot=0
for k in ("train","test","arc-gen"):
    for ex in task.get(k,[]):
        tot+=1
        out=sess.run(None,{"input":onehot(ex["input"])})[0]
        if np.array_equal((out>0.0),(onehot(ex["output"])>0.0)): ok+=1
print(f"byte-exact {ok}/{tot}")
r=scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost",r["cost"],"points",round(r["points"],4),"ready",r["ready"])
