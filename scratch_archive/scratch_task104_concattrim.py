# t104: Concat(ch0_9, zeros_2ch, mask9, zeros_6ch)->[1,10,9,9] then Pad spatial 9->30.
# zeros_6ch is a TRAILING all-zero block (6 ch) -> trim it, make Pad add 6 ch at end.
import sys, json, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
sys.path.insert(0,"lab"); import scorer
SRC="work/best/task104.onnx"; OUT="/tmp/ng/task104_concattrim.onnx"
m=onnx.load(SRC); g=m.graph
C={i.name:numpy_helper.to_array(i) for i in g.initializer}
assert 'zeros_6ch' in C and np.all(C['zeros_6ch']==0), "zeros_6ch not all-zero"
concat=next(nd for nd in g.node if nd.op_type=="Concat")
assert list(concat.input)==['ch0_9','zeros_2ch','mask9','zeros_6ch'], list(concat.input)
del concat.input[3]                       # drop trailing zeros_6ch  -> [ch0_9,zeros_2ch,mask9]
co=concat.output[0]
for vi in g.value_info:
    if vi.name==co: vi.type.tensor_type.shape.dim[1].dim_value=4
# fix Pad: add 6 channels at end. Handle attribute-form OR input-form pads.
pad=next(nd for nd in g.node if nd.op_type=="Pad")
pads_attr=next((a for a in pad.attribute if a.name=="pads"), None)
if pads_attr is not None:
    p=list(pads_attr.ints); p[5]=6                 # e_c -> 6
    del pads_attr.ints[:]; pads_attr.ints.extend(p)
    print("pads attr ->", p)
else:
    ini=next(i for i in g.initializer if i.name==pad.input[1])
    arr=numpy_helper.to_array(ini).copy(); arr[5]=6
    ini.CopyFrom(numpy_helper.from_array(arr.astype(np.int64),ini.name))
    print("pads input ->", arr.tolist())
# drop now-unused zeros_6ch init
if not any('zeros_6ch' in nd.input for nd in g.node):
    keep=[i for i in g.initializer if i.name!='zeros_6ch']
    del g.initializer[:]; g.initializer.extend(keep)
onnx.checker.check_model(m); onnx.save(m,OUT)
# verify byte-exact
task=json.load(open("neurogolf-2026/task104.json"))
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
print(f"t104 byte-exact: {ok}/{tot}")
r=scorer.evaluate(onnx.load(OUT),task,run_examples=True)
print(f"cost={r.get('cost')} pts={round(r.get('points',0),4)} ready={r.get('ready')}")
