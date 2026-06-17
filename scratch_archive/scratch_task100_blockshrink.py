# t100: output grids are 2x2; block2x2[1,1,30,30] stores the pattern but only top-left
# 2x2 is nonzero (900 params mostly waste). Shrink to [1,1,2,2] + Pad spatial 2->30.
import sys, json, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper, helper, TensorProto as TP
sys.path.insert(0,"lab"); import scorer
SRC="work/best/task100.onnx"; OUT="/tmp/ng/task100_blockshrink.onnx"
m=onnx.load(SRC); g=m.graph
opset=next((o.version for o in m.opset_import if o.domain in ("","ai.onnx")),14)
print("opset",opset)
C={i.name:numpy_helper.to_array(i) for i in g.initializer}
b=C['block2x2']                              # [1,1,30,30]
assert np.all(b[:,:,2:,:]==0) and np.all(b[:,:,:,2:]==0), "nonzero outside top-left 2x2"
small=b[:,:,:2,:2].copy()
print("2x2 block vals:", small.flatten())
for i in g.initializer:
    if i.name=='block2x2':
        i.CopyFrom(numpy_helper.from_array(small.astype(np.float32),'block2x2'))
mul=next(nd for nd in g.node if nd.op_type=="Mul" and 'output' in nd.output)
mul.output[0]='out_2x2'
g.value_info.append(helper.make_tensor_value_info('out_2x2',TP.FLOAT,[1,10,2,2]))
# add Pad spatial 2->30 (e_h=28,e_w=28). match opset Pad form.
if opset>=11:
    g.initializer.append(numpy_helper.from_array(np.array([0,0,0,0,0,0,28,28],np.int64),'pad_2x2'))
    g.node.append(helper.make_node('Pad',['out_2x2','pad_2x2'],['output'],mode='constant'))
else:
    g.node.append(helper.make_node('Pad',['out_2x2'],['output'],mode='constant',
                                    pads=[0,0,0,0,0,0,28,28],value=0.0))
onnx.checker.check_model(m); onnx.save(m,OUT)
task=json.load(open("neurogolf-2026/task100.json"))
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
print(f"t100 byte-exact: {ok}/{tot}")
r=scorer.evaluate(onnx.load(OUT),task,run_examples=True)
print(f"cost={r.get('cost')} pts={round(r.get('points',0),4)} ready={r.get('ready')}")
