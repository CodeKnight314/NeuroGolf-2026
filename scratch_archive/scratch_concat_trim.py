# General: Concat([real_0..K-1, zero x (10-K)]) -> [1,10,H,W] -> Pad. Trailing zeros only.
# Trim Concat to K channels; Pad adds (10-K) channels. Only if rep is all-zero & trailing.
import sys, json, numpy as np, onnx, onnxruntime as ort, copy
from onnx import numpy_helper
from collections import Counter
sys.path.insert(0,"lab"); import scorer
TID=int(sys.argv[1]); OUT=f"/tmp/ng/task{TID:03d}_ctrim.onnx"
m=onnx.load(f"work/best/task{TID:03d}.onnx"); g=m.graph
cc=next(nd for nd in g.node if nd.op_type=="Concat" and len(nd.input)>=4 and Counter(nd.input).most_common(1)[0][1]>=3)
rep=Counter(cc.input).most_common(1)[0][0]
pos=[i for i,x in enumerate(cc.input) if x==rep]; nonrep=[i for i,x in enumerate(cc.input) if x!=rep]
nIn=len(cc.input); K=len(nonrep)
assert nonrep==list(range(K)) and pos==list(range(K,nIn)), f"not trailing: nonrep={nonrep}"
# verify rep all-zero across ALL examples
task=json.load(open(f"neurogolf-2026/task{TID:03d}.json"))
def onehot(grid):
    a=np.asarray(grid);H,W=a.shape;x=np.zeros((1,10,30,30),np.float32)
    for r in range(min(H,30)):
        for c in range(min(W,30)): x[0,a[r,c],r,c]=1.0
    return x
def expected(grid):
    a=np.asarray(grid);H,W=a.shape;y=np.zeros((1,10,30,30),bool)
    for r in range(min(H,30)):
        for c in range(min(W,30)): y[0,a[r,c],r,c]=True
    return y
m2=copy.deepcopy(m)
if rep not in {o.name for o in m2.graph.output}: m2.graph.output.append(onnx.helper.make_empty_tensor_value_info(rep))
s2=ort.InferenceSession(m2.SerializeToString(),providers=["CPUExecutionProvider"])
allz=all((np.asarray(s2.run([rep],{"input":onehot(ex["input"])})[0])==0).all()
         for grp in ("train","test","arc-gen") if grp in task for ex in task[grp])
assert allz, "rep not always zero"
# trim Concat
del cc.input[K:]
for vi in g.value_info:
    if vi.name==cc.output[0]: vi.type.tensor_type.shape.dim[1].dim_value=K
pad=next(nd for nd in g.node if nd.op_type=="Pad")
ini=next(i for i in g.initializer if i.name==pad.input[1])
arr=numpy_helper.to_array(ini).copy(); arr[5]=nIn-K   # end-channel pad
ini.CopyFrom(numpy_helper.from_array(arr.astype(np.int64),ini.name))
# drop rep producer if now unused
if not any(rep in nd.input for nd in g.node):
    for nd in [n for n in g.node if rep in n.output]: g.node.remove(nd)
    keepvi=[vi for vi in g.value_info if vi.name!=rep]; del g.value_info[:]; g.value_info.extend(keepvi)
onnx.checker.check_model(m); onnx.save(m,OUT)
sess=ort.InferenceSession(OUT,providers=["CPUExecutionProvider"])
ok=tot=0
for grp in ("train","test","arc-gen"):
    if grp not in task: continue
    for ex in task[grp]:
        pred=np.asarray(sess.run(None,{"input":onehot(ex["input"])})[0])>0.0
        ok+=int(np.array_equal(pred,expected(ex["output"]))); tot+=1
print(f"t{TID} K={K} byte-exact: {ok}/{tot}")
r=scorer.evaluate(onnx.load(OUT),task,run_examples=True)
print(f"cost={r.get('cost')} pts={round(r.get('points',0),4)} ready={r.get('ready')}")
