# task070 CROP-RIGHTSIZE-FRONT. Fixed 17x17 grid; net computes a color-8 bounding-box interior fill at
# full 30x30 (ch8/inside/fill all 30x30) -> 7219 cost is pure full-frame profiler memory. Redo all logic
# at 17x17 (MaxPool kernel 17 preserves cumulative-max-over-axis semantics since occupied cells are all
# within rows/cols 0..16), then Pad fill back to 30x30 for the final Where. Byte-identical -> hidden-safe.
import numpy as np, onnx, json, sys
from onnx import helper as H, TensorProto as TP, numpy_helper as NH, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer

N=17
nodes=[]; inits=[]; vis=[]
def ini(arr,dt,name):
    inits.append(NH.from_array(arr.astype(dt) if arr.dtype!=dt else arr, name)); return name
def vi(name,tp,shape): vis.append(H.make_tensor_value_info(name,tp,shape))
def nd(op,i,o,shape=None,tp=None,**attrs):
    nodes.append(H.make_node(op,i,o if isinstance(o,list) else [o],**attrs))
    if shape is not None and o!="output": vi(o if isinstance(o,str) else o[0],tp,shape)

f32=TP.FLOAT; b=TP.BOOL
# crop input channel-8 to 17x17
ini(np.array([0,8,0,0],np.int64),np.int64,"s8s"); ini(np.array([1,9,N,N],np.int64),np.int64,"s8e")
nd("Slice",["input","s8s","s8e"],"ch8",[1,1,N,N],f32)
ini(np.float32(0.5),np.float32,"half")
ini(np.array([0,0,0],np.float32)[:0],np.float32,"_unused") if False else None
# occupancy reductions
nd("ReduceMax",["ch8"],"row_occ",[1,1,N,1],f32,axes=[3],keepdims=1)
nd("ReduceMax",["ch8"],"col_occ",[1,1,1,N],f32,axes=[2],keepdims=1)
# cumulative max above/below/left/right via MaxPool kernel N
nd("MaxPool",["row_occ"],"row_above",[1,1,N,1],f32,kernel_shape=[N,1],pads=[N-1,0,0,0],strides=[1,1])
nd("MaxPool",["row_occ"],"row_below",[1,1,N,1],f32,kernel_shape=[N,1],pads=[0,0,N-1,0],strides=[1,1])
nd("MaxPool",["col_occ"],"col_left",[1,1,1,N],f32,kernel_shape=[1,N],pads=[0,N-1,0,0],strides=[1,1])
nd("MaxPool",["col_occ"],"col_right",[1,1,1,N],f32,kernel_shape=[1,N],pads=[0,0,0,N-1],strides=[1,1])
nd("Greater",["row_above","half"],"row_ab",[1,1,N,1],b)
nd("Greater",["row_below","half"],"row_bl",[1,1,N,1],b)
nd("Greater",["col_left","half"],"col_le",[1,1,1,N],b)
nd("Greater",["col_right","half"],"col_ri",[1,1,1,N],b)
nd("And",["row_ab","row_bl"],"row_in",[1,1,N,1],b)
nd("And",["col_le","col_ri"],"col_in",[1,1,1,N],b)
nd("And",["row_in","col_in"],"inside",[1,1,N,N],b)
nd("Less",["ch8","half"],"ch8_lt",[1,1,N,N],b)
nd("And",["inside","ch8_lt"],"fill",[1,1,N,N],b)
# pad fill 17x17 -> 30x30 (bool, cval False)
ini(np.array([0,0,0,0, 0,0,30-N,30-N],np.int64),np.int64,"padfill")
ini(np.array(False),np.bool_,"fzero")
nd("Pad",["fill","padfill","fzero"],"fill30",[1,1,30,30],b)
# output = Where(fill30, color3, input)
ini(np.eye(10)[3].reshape(1,10,1,1).astype(np.float32),np.float32,"ch3sel")
nd("Where",["fill30","ch3sel","input"],"output")

g=H.make_graph(nodes,"task070",[H.make_tensor_value_info("input",f32,[1,10,30,30])],
               [H.make_tensor_value_info("output",f32,[1,10,30,30])],inits,value_info=vis)
m=H.make_model(g,opset_imports=[H.make_opsetid("",14)],ir_version=7)
m=shape_inference.infer_shapes(m)
OUT="/tmp/ng/task070_cropfront.onnx"; onnx.save(m,OUT)

tk=json.load(open("neurogolf-2026/task070.json"))
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
ok=tot=0
for sp in("train","test","arc-gen"):
    for ex in tk.get(sp,[]):
        a=np.array(ex["input"]); exp=np.array(ex["output"])
        x=np.zeros((1,10,30,30),np.float32)
        for c in range(10): x[0,c,:a.shape[0],:a.shape[1]]=(a==c)
        y=sess.run(None,{"input":x})[0][0]
        gp=np.zeros(exp.shape,int)
        for c in range(10): gp[y[c,:exp.shape[0],:exp.shape[1]]>0]=c
        tot+=1; ok+=int(np.array_equal(gp,exp))
print(f"byte-exact {ok}/{tot}")
res=scorer.evaluate(m,tk,run_examples=True)
import math
print("cost",res["cost"],"points",round(res["points"],4),"ready",res["ready"],
      "| 7219 ->",res["cost"],"+",round(math.log(7219)-math.log(res["cost"]),4))
