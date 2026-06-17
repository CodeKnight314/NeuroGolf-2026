# t28 value-plane rebuild: color in row2 -> top_mask region, row7 -> bottom_mask.
# Collapse 3x[1,9,10,10] bool planes (2700B) into one [1,1,10,10] f16 value plane.
import sys, json, numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto as TP
sys.path.insert(0,"lab"); import scorer
OUT="/tmp/ng/task028_valueplane.onnx"
# grab the exact masks from the banked net
src=onnx.load("work/best/task028.onnx")
C={i.name:numpy_helper.to_array(i) for i in src.graph.initializer}
top_mask=C['top_mask_b'].reshape(1,1,10,10).astype(np.float16)
bot_mask=C['bottom_mask_b'].reshape(1,1,10,10).astype(np.float16)

inits=[]; nodes=[]; vinfos=[]
NP={TP.FLOAT:np.float32,TP.FLOAT16:np.float16,TP.INT64:np.int64,TP.BOOL:np.bool_}
def ini(arr,tp,name):
    t=numpy_helper.from_array(np.asarray(arr).astype(NP[tp]),name)
    inits.append(t); return name
def n(op,ins,outs,shape,tp,**attrs):
    nodes.append(helper.make_node(op,ins,[outs],**attrs))
    if outs!="output": vinfos.append(helper.make_tensor_value_info(outs,tp,shape))
    return outs
# consts
ini(np.array([0,1,2,0],np.int64),TP.INT64,"s2s"); ini(np.array([1,10,3,10],np.int64),TP.INT64,"s2e")
ini(np.array([0,1,7,0],np.int64),TP.INT64,"s7s"); ini(np.array([1,10,8,10],np.int64),TP.INT64,"s7e")
ini(np.array([0,1,2,3],np.int64),TP.INT64,"sax")
ini(np.arange(1,10,dtype=np.float32).reshape(1,9,1,1),TP.FLOAT,"colorvec")
ini(top_mask,TP.FLOAT16,"top_mask"); ini(bot_mask,TP.FLOAT16,"bot_mask")
ini(np.arange(0,10,dtype=np.float16).reshape(1,10,1,1),TP.FLOAT16,"palette")
ini(np.array([0,0,0,0,0,0,20,20],np.int64),TP.INT64,"pads")
# graph
n("Slice",["input","s2s","s2e","sax"],"row2",[1,9,1,10],TP.FLOAT)
n("Slice",["input","s7s","s7e","sax"],"row7",[1,9,1,10],TP.FLOAT)
n("ReduceMax",["row2"],"pres2",[1,9,1,1],TP.FLOAT,axes=[2,3],keepdims=1)
n("ReduceMax",["row7"],"pres7",[1,9,1,1],TP.FLOAT,axes=[2,3],keepdims=1)
n("Mul",["pres2","colorvec"],"w2",[1,9,1,1],TP.FLOAT)
n("Mul",["pres7","colorvec"],"w7",[1,9,1,1],TP.FLOAT)
n("ReduceMax",["w2"],"tv",[1,1,1,1],TP.FLOAT,axes=[1],keepdims=1)
n("ReduceMax",["w7"],"bv",[1,1,1,1],TP.FLOAT,axes=[1],keepdims=1)
n("Cast",["tv"],"tvh",[1,1,1,1],TP.FLOAT16,to=TP.FLOAT16)
n("Cast",["bv"],"bvh",[1,1,1,1],TP.FLOAT16,to=TP.FLOAT16)
n("Mul",["top_mask","tvh"],"vptop",[1,1,10,10],TP.FLOAT16)
n("Mul",["bot_mask","bvh"],"vpbot",[1,1,10,10],TP.FLOAT16)
n("Add",["vptop","vpbot"],"vp",[1,1,10,10],TP.FLOAT16)
n("Equal",["vp","palette"],"inner",[1,10,10,10],TP.BOOL)
n("Pad",["inner","pads"],"output",[1,10,30,30],TP.BOOL,mode="constant")
g=helper.make_graph(nodes,"t28vp",
    [helper.make_tensor_value_info("input",TP.FLOAT,[1,10,30,30])],
    [helper.make_tensor_value_info("output",TP.BOOL,[1,10,30,30])],
    inits,value_info=vinfos)
m=helper.make_model(g,opset_imports=[helper.make_opsetid("",14)],ir_version=7)
onnx.checker.check_model(m); onnx.save(m,OUT)

# verify byte-exact all examples
task=json.load(open("neurogolf-2026/task028.json"))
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
print(f"byte-exact: {ok}/{tot}")
r=scorer.evaluate(onnx.load(OUT),task,run_examples=True)
print(f"cost={r.get('cost')} pts={round(r.get('points',0),4)} ready={r.get('ready')}")
