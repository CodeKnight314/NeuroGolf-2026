# t30: block-1 shift is provably identity. delta1=Sub(top1,top1)=0 -> Sb1=Equal(DIFF,0)
# =identity -> outp1=MatMul(I,ch1f)=ch1f. Replace outp1 with ch1f, drop the dead chain.
import sys, json, onnx
import numpy as np, onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
SRC="work/best/task030.onnx"; OUT="/tmp/ng/task030_dropidentity.onnx"
m=onnx.load(SRC); g=m.graph
def prod(name):
    return next(nd for nd in g.node if name in nd.output)
# nodes to drop (the dead identity shift for channel 1)
drop_outs={"delta1","Sb1","Sf1","outp1"}
dead=[nd for nd in g.node if any(o in drop_outs for o in nd.output)]
assert len(dead)==4, [nd.op_type for nd in dead]
# sanity: outp1 really is MatMul(Sf1,ch1f) and delta1 is Sub(top1,top1)
n_outp1=prod("outp1"); assert n_outp1.op_type=="MatMul" and list(n_outp1.input)[1]=="ch1f", n_outp1.input
n_delta1=prod("delta1"); assert n_delta1.op_type=="Sub" and n_delta1.input[0]==n_delta1.input[1]=="top1", n_delta1.input
for nd in dead: g.node.remove(nd)
# rewire outp1 -> ch1f in remaining consumers
for nd in g.node:
    for i,inp in enumerate(nd.input):
        if inp=="outp1": nd.input[i]="ch1f"
# drop value_info for removed tensors
keep=[vi for vi in g.value_info if vi.name not in drop_outs]
del g.value_info[:]; g.value_info.extend(keep)
onnx.checker.check_model(m); onnx.save(m, OUT)

# ---- byte-exact over ALL examples ----
task=json.load(open("neurogolf-2026/task030.json"))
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
groups=[k for k in ("train","test","arc-gen") if k in task]
ok=tot=0
for grp in groups:
    for ex in task[grp]:
        out=sess.run(None,{"input":onehot(ex["input"])})[0]
        pred=(np.asarray(out)>0.0)
        if np.array_equal(pred, expected(ex["output"])): ok+=1
        tot+=1
print(f"byte-exact: {ok}/{tot}")
r=scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print(f"cost={r.get('cost')} pts={round(r.get('points',0),4)} ready={r.get('ready')}")
