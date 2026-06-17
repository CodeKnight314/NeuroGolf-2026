# t062 from-scratch: edge-mirror via DYNAMIC ANTI-DIAGONAL MATMUL (no Conv).
# Rule (numpy 267/267): 10x10. shape color A (!=0,2) + 2-mark(s) hugging one side.
# output = bg 3 + (A UNION reflect(A) across the 2-line) painted A.
# Reflection axis/side from centroid direction shape->2s. Mirror index x->s-x via a
# (10,10) matrix M[i,j]=(i+j==s), applied by MatMul. axiscol selects col- vs row-mirror.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=62; OLD=7322; OUT="/tmp/ng/task062_reflect.onnx"
g=helper.make_graph([],"t62",[],[]); inits=[]; nodes=[]; vinfos=[]
FT=TP.FLOAT
NPD={TP.FLOAT:np.float32,TP.FLOAT16:np.float16,TP.INT64:np.int64,TP.BOOL:np.bool_,TP.UINT8:np.uint8}
def ini(a,dt,nm): inits.append(numpy_helper.from_array(np.asarray(a,NPD[dt]),nm))
def vi(nm,shp,tp=FT): vinfos.append(helper.make_tensor_value_info(nm,tp,shp))
def n(op,i,o,shp=None,tp=FT,**kw):
    nodes.append(helper.make_node(op,i,[o] if isinstance(o,str) else o,**kw))
    if shp is not None and o!="output": vi(o,shp,tp)

H16=TP.FLOAT16
# ---- consts ---- (Einsum head f32; all planes f16; scalar island f32)
ini(np.arange(1,11),FT,"w10")                       # channel->value c+1 (f32, Einsum)
E=np.zeros((10,30),np.float32); E[np.arange(10),np.arange(10)]=1.0
ini(E,FT,"eye")
ini(np.add.outer(np.arange(10),np.arange(10)),H16,"CS")     # CS[i,j]=i+j (10,10) f16
ColIdx=np.tile(np.arange(10.0),(10,1)); ini(ColIdx,H16,"ColIdx")   # [r,c]=c f16
RowIdx=ColIdx.T.copy(); ini(RowIdx,H16,"RowIdx")                   # [r,c]=r f16
ini(np.float16(1.5),H16,"c15"); ini(np.float16(3.0),H16,"c3h")
ini(np.float16(1.0),H16,"c1h"); ini(np.float32(2.0),FT,"c2"); ini(np.float32(1.0),FT,"c1")
ini(np.array([10,10],np.int64),TP.INT64,"shp1010")
ini(np.array([1,1,10,10],np.int64),TP.INT64,"shp11010")
ini(np.array(255.0,np.float16),H16,"sent")
ini(np.array([0,0,0,0,0,0,20,20],np.int64),TP.INT64,"padHW")   # (1,1,10,10)->(1,1,30,30)
ini(np.arange(10).reshape(1,10,1,1).astype(np.float16),H16,"palh")

# ---- value plane Vh (1,10,10) f32 -> VR (10,10) f16 ----
n("Einsum",["input","w10","eye","eye"],"Vh3",[1,10,10],equation="nchw,c,Hh,Ww->nHW")
n("Cast",["Vh3"],"Vh3h",[1,10,10],H16,to=H16)
n("Reshape",["Vh3h","shp1010"],"VR",[10,10],H16)
# masks (f16 planes)
n("Greater",["VR","c15"],"gb",[10,10],TP.BOOL)
n("Equal",["VR","c3h"],"is2",[10,10],TP.BOOL)
n("Not",["is2"],"nis2",[10,10],TP.BOOL)
n("And",["gb","nis2"],"Ab",[10,10],TP.BOOL)
n("Cast",["Ab"],"Af",[10,10],H16,to=H16)
n("Cast",["is2"],"twf",[10,10],H16,to=H16)
# counts & means -> per-axis ReduceSum to (10,) vecs dotted with arange (cheap), scalars f32 for Div
ini(np.arange(10.0),H16,"ar10"); ini(np.array([0],np.int64),TP.INT64,"ax0"); ini(np.array([1],np.int64),TP.INT64,"ax1")
def rs32(t,o): n("ReduceSum",[t],o+"_h",[],H16,keepdims=0); n("Cast",[o+"_h"],o,[],FT,to=FT)
def axmean(mask,pfx):                       # -> pfx col-num, row-num scalars (f32) + total count
    n("ReduceSum",[mask,"ax0"],pfx+"cs",[10],H16,keepdims=0)   # per-col (sum over rows)
    n("ReduceSum",[mask,"ax1"],pfx+"rs",[10],H16,keepdims=0)   # per-row
    n("Mul",[pfx+"cs","ar10"],pfx+"cv",[10],H16); rs32(pfx+"cv",pfx+"Cnum")
    n("Mul",[pfx+"rs","ar10"],pfx+"rv",[10],H16); rs32(pfx+"rv",pfx+"Rnum")
    rs32(pfx+"cs",pfx+"cnt")
axmean("Af","A"); axmean("twf","T")
n("Div",["ACnum","Acnt"],"mAc",[]); n("Div",["TCnum","Tcnt"],"pCol",[])
n("Div",["ARnum","Acnt"],"mAr",[]); n("Div",["TRnum","Tcnt"],"pRow",[])
n("Sub",["mAc","pCol"],"dc",[]); n("Sub",["mAr","pRow"],"dr",[])
n("Sign",["dc"],"offc",[]); n("Sign",["dr"],"offr",[])
n("Mul",["pCol","c2"],"p2c",[]); n("Add",["p2c","offc"],"sCol",[])
n("Mul",["pRow","c2"],"p2r",[]); n("Add",["p2r","offr"],"sRow",[])
n("Cast",["sCol"],"sColh",[],H16,to=H16); n("Cast",["sRow"],"sRowh",[],H16,to=H16)
# reflection matrices  M[i,j]=(i+j==s)  (f16)
n("Equal",["CS","sColh"],"Mcb",[10,10],TP.BOOL); n("Cast",["Mcb"],"Mcol",[10,10],H16,to=H16)
n("Equal",["CS","sRowh"],"Mrb",[10,10],TP.BOOL); n("Cast",["Mrb"],"Mrow",[10,10],H16,to=H16)
n("MatMul",["Af","Mcol"],"mirC",[10,10],H16)
n("MatMul",["Mrow","Af"],"mirR",[10,10],H16)
# axis select (scalar island f32 -> f16)
n("Abs",["dc"],"adc",[]); n("Abs",["dr"],"adr",[])
n("GreaterOrEqual",["adc","adr"],"axcb",[],TP.BOOL); n("Cast",["axcb"],"axc",[],H16,to=H16)
n("Sub",["c1h","axc"],"naxc",[],H16)
n("Mul",["mirC","axc"],"mc2",[10,10],H16); n("Mul",["mirR","naxc"],"mr2",[10,10],H16)
n("Add",["mc2","mr2"],"mir",[10,10],H16)
n("Max",["Af","mir"],"U",[10,10],H16)
# Acol = max(VR*Af) - 1  (f16)
n("Mul",["VR","Af"],"VA",[10,10],H16); n("ReduceMax",["VA"],"vmax",[],H16,keepdims=0); n("Sub",["vmax","c1h"],"Acol",[],H16)
# Wval = 3 + U*(Acol-3)
n("Sub",["Acol","c3h"],"dcol",[],H16); n("Mul",["U","dcol"],"wa",[10,10],H16); n("Add",["wa","c3h"],"Wval",[10,10],H16)
# -> (1,1,10,10) u8, pad to (1,1,30,30) sentinel 255, Equal u8 palette -> output
ini(np.arange(10).reshape(1,10,1,1).astype(np.uint8),TP.UINT8,"palu")
ini(np.array(255,np.uint8),TP.UINT8,"sentu")
n("Reshape",["Wval","shp11010"],"W4h",[1,1,10,10],H16)
n("Cast",["W4h"],"W4u",[1,1,10,10],TP.UINT8,to=TP.UINT8)
n("Pad",["W4u","padHW","sentu"],"Wpad",[1,1,30,30],TP.UINT8,mode="constant")
n("Equal",["Wpad","palu"],"output")

g=helper.make_graph(nodes,"t62",[helper.make_tensor_value_info("input",FT,[1,10,30,30])],
                    [helper.make_tensor_value_info("output",TP.BOOL,[1,10,30,30])],inits,value_info=vinfos)
m=helper.make_model(g,opset_imports=[helper.make_opsetid("",14)]); m.ir_version=7
onnx.checker.check_model(m); m=shape_inference.infer_shapes(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    s=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
    ok=0; bad=[]
    for i,e in enumerate(exs):
        r=s.run(["output"],{"input":oh(e["input"])})[0]>0.0
        if np.array_equal(r,oh(e["output"])>0.0): ok+=1
        else: bad.append(i)
    print("exact %d/%d first bad %s"%(ok,len(exs),bad[:6]))
    if ok==len(exs):
        rr=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=rr.get("cost")
        print("cost",c,"ready",rr.get("ready"),("| %d -> +%.4f"%(OLD,math.log(OLD)-math.log(c))) if c else "")
except Exception as e:
    import traceback; traceback.print_exc()
    print("RUN FAILED:",str(e)[:300])
