# t136/t160 share: Concat([out0,out1,out2, zero_b x7])->out10_b[1,10,10,10] then Pad.
# zero_b=And(Not(out1|out2),out1)=FALSE; ch3-9 always empty. Concat 3 ch -> Pad adds 7.
import sys, json, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
sys.path.insert(0,"lab"); import scorer
TID=int(sys.argv[1]); NAME=sys.argv[2]
SRC=f"work/best/task{TID:03d}.onnx"; OUT=f"/tmp/ng/task{TID:03d}_{NAME}.onnx"
m=onnx.load(SRC); g=m.graph
concat=next(nd for nd in g.node if nd.op_type=="Concat" and len(nd.input)==10)
keep=list(concat.input[:3]); zb=concat.input[3]
assert all(x==zb for x in concat.input[3:]), concat.input
# shrink Concat to 3 channels
del concat.input[3:]
# update its output value_info to [1,3,10,10]
oc=concat.output[0]
for vi in g.value_info:
    if vi.name==oc:
        vi.type.tensor_type.shape.dim[1].dim_value=3
# fix Pad: add 7 channels at end (begin c=0, end c=7)
pad=next(nd for nd in g.node if nd.op_type=="Pad")
padname=pad.input[1]
ini=next(i for i in g.initializer if i.name==padname)
arr=numpy_helper.to_array(ini).copy(); arr[5]=7  # end-channel pad 0->7
ini.CopyFrom(numpy_helper.from_array(arr.astype(np.int64),padname))
# remove now-dead zero_b producer (And) if zb no longer used anywhere
still_used=any(zb in nd.input for nd in g.node)
if not still_used:
    dead=[nd for nd in g.node if zb in nd.output]
    for nd in dead: g.node.remove(nd)
    keepvi=[vi for vi in g.value_info if vi.name!=zb]
    del g.value_info[:]; g.value_info.extend(keepvi)
onnx.checker.check_model(m); onnx.save(m,OUT)
# verify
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
sess=ort.InferenceSession(OUT,providers=["CPUExecutionProvider"])
ok=tot=0
for grp in [k for k in ("train","test","arc-gen") if k in task]:
    for ex in task[grp]:
        pred=np.asarray(sess.run(None,{"input":onehot(ex["input"])})[0])>0.0
        ok+=int(np.array_equal(pred,expected(ex["output"]))); tot+=1
print(f"t{TID} byte-exact: {ok}/{tot}")
r=scorer.evaluate(onnx.load(OUT),task,run_examples=True)
print(f"cost={r.get('cost')} pts={round(r.get('points',0),4)} ready={r.get('ready')}")
