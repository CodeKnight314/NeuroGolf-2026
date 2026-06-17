"""task119: fixed 12x12. color-8 diagonal ball-segment + solid color-2 wall band. Trace a 45-deg
ray from the ball along its diagonal; if it heads toward the wall, reflect once (vert wall flips
col, horiz flips row) and continue to the edge; color empty path cells 3 (0 or 1 bounce).
Verified 266/266 numpy (tmp/dryrun119d.py). MINIMAL closed form:
  path = (on1 | (on2 & hasBounce)) & bg     (V5, all gatings dropped, 266/266)
where on1 = 45-deg diagonal through the 8s (family from lexicographic endpoints a,b),
on2 = reflected diagonal: its constant k2 = (vert? k1+-2*cface : 2*rface-k1) computed ALGEBRAICALLY
from the wall face + k1 (no bounce-cell search), and hasBounce = scalar 'heading toward wall' test.
No travel-parameter plane. Wall bounds via cheap 1-D profiles."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 12; BIG = 20000.0
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
S=[1,1,1,1]; P=[1,1,N,N]; _uid=[0]
def uid(p): _uid[0]+=1; return f"{p}{_uid[0]}"
def sel(flag,a,b,out):           # scalar out = flag*a + (1-flag)*b
    nf=uid("nf"); n("Sub",["one16",flag],nf,S,F16)
    t1=uid("t"); n("Mul",[flag,a],t1,S,F16); t2=uid("t"); n("Mul",[nf,b],t2,S,F16)
    n("Add",[t1,t2],out,S,F16); return out

E=np.eye(30,dtype=np.float32)[:N]; ini(E,F32,"E")
ws8=np.zeros((1,10),np.float32); ws8[0,8]=1; ini(ws8,F32,"ws8")
ws2=np.zeros((1,10),np.float32); ws2[0,2]=1; ini(ws2,F32,"ws2")
rr=(np.arange(N).reshape(1,1,N,1)*np.ones((1,1,1,N))).astype(np.float16)
cc=(np.ones((1,1,N,1))*np.arange(N).reshape(1,1,1,N)).astype(np.float16); ini(cc,F16,"CC")
ini((rr-cc),F16,"DM"); ini((rr+cc),F16,"DP"); ini((16*rr+cc),F16,"key")
ini(np.arange(N).reshape(1,1,1,N).astype(np.float16),F16,"colIdx")
ini(np.arange(N).reshape(1,1,N,1).astype(np.float16),F16,"rowIdx")
for nm,v in [("one16",1),("half",0.5),("zero16",0),("BIG",BIG),("two",2),("c16",16),
             ("inv16",0.0625),("Nm1",N-1),("Nm2",N-2),("p1",1),("m1",-1),("c8",8),("c2",2),("c3",3)]:
    ini(np.float16(v),F16,nm)
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8),U8,"pal")
ini([0,0,0,0,0,0,30-N,30-N],I64,"pad30"); ini([2],I64,"ax2"); ini([3],I64,"ax3")
ini(np.ones((1,1,N,N),np.float16),F16,"onesP")

# crops
n("Einsum",["input","ws8","E","E"],"e8f",P,F32,equation="nKHW,cK,iH,jW->ncij")
n("Einsum",["input","ws2","E","E"],"e2f",P,F32,equation="nKHW,cK,iH,jW->ncij")
n("Cast",["e8f"],"e8",P,F16,to=F16); n("Cast",["e2f"],"e2",P,F16,to=F16)
# endpoints a,b via key=16R+C
n("Mul",["e8","key"],"kek",P,F16); n("Sub",["one16","e8"],"ne8",P,F16); n("Mul",["ne8","BIG"],"ne8B",P,F16)
n("Add",["kek","ne8B"],"kaS",P,F16); n("ReduceMin",["kaS"],"k_a",S,F16,axes=[2,3],keepdims=1)
n("Sub",["kek","ne8B"],"kbS",P,F16); n("ReduceMax",["kbS"],"k_b",S,F16,axes=[2,3],keepdims=1)
n("Mul",["k_a","inv16"],"raq",S,F16); n("Floor",["raq"],"ra",S,F16); n("Mul",["ra","c16"],"ra16",S,F16); n("Sub",["k_a","ra16"],"ca",S,F16)
n("Mul",["k_b","inv16"],"rbq",S,F16); n("Floor",["rbq"],"rb",S,F16); n("Mul",["rb","c16"],"rb16",S,F16); n("Sub",["k_b","rb16"],"cb",S,F16)
n("Sub",["cb","ca"],"cdiff",S,F16); n("Sign",["cdiff"],"dc0",S,F16)
n("Greater",["dc0","zero16"],"isMinB",S,BOOL); n("Cast",["isMinB"],"isMinus",S,F16,to=F16)
# line1 / line2 family value planes
n("Mul",["isMinus","two"],"im2",S,F16); n("Mul",["im2","CC"],"imCC",P,F16)
n("Sub",["DP","imCC"],"A1",P,F16); n("Add",["DM","imCC"],"A2",P,F16)
n("Sub",["ra","ca"],"ramca",S,F16); n("Add",["ra","ca"],"rapca",S,F16); sel("isMinus","ramca","rapca","k1")
n("Equal",["A1","k1"],"on1",P,BOOL)
# tip & direction
n("Neg",["dc0"],"ndc0",S,F16); n("Add",["cb","dc0"],"cbn",S,F16)
n("LessOrEqual",["rb","Nm2"],"u1",S,BOOL); n("GreaterOrEqual",["cbn","zero16"],"u2",S,BOOL); n("LessOrEqual",["cbn","Nm1"],"u3",S,BOOL)
n("And",["u1","u2"],"u12",S,BOOL); n("And",["u12","u3"],"useBb",S,BOOL); n("Cast",["useBb"],"useB",S,F16,to=F16)
sel("useB","rb","ra","rtip"); sel("useB","cb","ca","ctip"); sel("useB","p1","m1","ddr"); sel("useB","dc0","ndc0","ddc")
# wall bounds (1-D) + orientation
n("ReduceSum",["e2","ax2"],"colSum",[1,1,1,N],F16,keepdims=1); n("ReduceSum",["e2","ax3"],"rowSum",[1,1,N,1],F16,keepdims=1)
n("Greater",["colSum","half"],"colHas",[1,1,1,N],BOOL); n("Cast",["colHas"],"colHasF",[1,1,1,N],F16,to=F16)
n("Greater",["rowSum","half"],"rowHas",[1,1,N,1],BOOL); n("Cast",["rowHas"],"rowHasF",[1,1,N,1],F16,to=F16)
n("Mul",["colIdx","colHasF"],"cM",[1,1,1,N],F16); n("Sub",["one16","colHasF"],"ncH",[1,1,1,N],F16); n("Mul",["ncH","BIG"],"ncHB",[1,1,1,N],F16)
n("Add",["cM","ncHB"],"wc0p",[1,1,1,N],F16); n("ReduceMin",["wc0p"],"wc0",S,F16,axes=[2,3],keepdims=1)
n("Sub",["cM","ncHB"],"wc1p",[1,1,1,N],F16); n("ReduceMax",["wc1p"],"wc1",S,F16,axes=[2,3],keepdims=1)
n("Mul",["rowIdx","rowHasF"],"rM",[1,1,N,1],F16); n("Sub",["one16","rowHasF"],"nrH",[1,1,N,1],F16); n("Mul",["nrH","BIG"],"nrHB",[1,1,N,1],F16)
n("Add",["rM","nrHB"],"wr0p",[1,1,N,1],F16); n("ReduceMin",["wr0p"],"wr0",S,F16,axes=[2,3],keepdims=1)
n("Sub",["rM","nrHB"],"wr1p",[1,1,N,1],F16); n("ReduceMax",["wr1p"],"wr1",S,F16,axes=[2,3],keepdims=1)
n("ReduceMax",["colSum"],"maxCol",S,F16,axes=[2,3],keepdims=1); n("ReduceMax",["rowSum"],"maxRow",S,F16,axes=[2,3],keepdims=1)
n("Greater",["maxCol","maxRow"],"vertB",S,BOOL); n("Cast",["vertB"],"vert",S,F16,to=F16)
# hb & k2 (algebraic, scalar)
n("Add",["wc0","wc1"],"wcs",S,F16); n("Mul",["wcs","half"],"wcen",S,F16)
n("Add",["wr0","wr1"],"wrs",S,F16); n("Mul",["wrs","half"],"wren",S,F16)
n("Sub",["wcen","ctip"],"dcen",S,F16); n("Sign",["dcen"],"scol",S,F16); n("Equal",["scol","ddc"],"hbVb",S,BOOL); n("Cast",["hbVb"],"hbV",S,F16,to=F16)
n("Sub",["wren","rtip"],"dren",S,F16); n("Sign",["dren"],"srow",S,F16); n("Equal",["srow","ddr"],"hbHb",S,BOOL); n("Cast",["hbHb"],"hbH",S,F16,to=F16)
n("Greater",["ddc","zero16"],"ddcPb",S,BOOL); n("Cast",["ddcPb"],"ddcP",S,F16,to=F16)
n("Sub",["wc0","one16"],"cfL",S,F16); n("Add",["wc1","one16"],"cfR",S,F16); sel("ddcP","cfL","cfR","cface")
n("Greater",["ddr","zero16"],"ddrPb",S,BOOL); n("Cast",["ddrPb"],"ddrP",S,F16,to=F16)
n("Sub",["wr0","one16"],"rfU",S,F16); n("Add",["wr1","one16"],"rfD",S,F16); sel("ddrP","rfU","rfD","rface")
n("Mul",["cface","two"],"c2f",S,F16); n("Add",["k1","c2f"],"k2vp",S,F16); n("Sub",["k1","c2f"],"k2vm",S,F16); sel("isMinus","k2vp","k2vm","k2v")
n("Mul",["rface","two"],"r2f",S,F16); n("Sub",["r2f","k1"],"k2h",S,F16)
sel("vert","k2v","k2h","k2"); sel("vert","hbV","hbH","hbF"); n("Greater",["hbF","half"],"hbB",S,BOOL)
n("Equal",["A2","k2"],"on2",P,BOOL)
# path = (on1 | (on2 & hb)) & bg
n("And",["on2","hbB"],"on2h",P,BOOL); n("Or",["on1","on2h"],"comb",P,BOOL)
n("Add",["e8","e2"],"occ",P,F16); n("Less",["occ","half"],"bgB",P,BOOL); n("And",["comb","bgB"],"path3",P,BOOL); n("Cast",["path3"],"p3",P,F16,to=F16)
# value -> re-onehot
n("Mul",["e8","c8"],"v8",P,F16); n("Mul",["e2","c2"],"v2",P,F16); n("Mul",["p3","c3"],"v3",P,F16)
n("Sum",["v8","v2","v3","onesP"],"Vp1",P,F16); n("Cast",["Vp1"],"Vu8",P,U8,to=U8)
n("Pad",["Vu8","pad30"],"padded",[1,1,30,30],U8,mode="constant"); n("Equal",["padded","pal"],"output",[1,10,30,30],BOOL)

g=H.make_graph(nodes,"t119",[H.make_tensor_value_info("input",F32,[1,10,30,30])],
               [H.make_tensor_value_info("output",BOOL,[1,10,30,30])],inits,value_info=vinfo)
m=H.make_model(g,opset_imports=[H.make_opsetid("",14)],ir_version=7); onnx.checker.check_model(m)
os.makedirs("/tmp/ng",exist_ok=True); path="/tmp/ng/task119_billiard.onnx"; onnx.save(m,path)
import onnxruntime as ort
d=json.load(open("neurogolf-2026/task119.json")); ex=d["train"]+d["test"]+d.get("arc-gen",[])
sess=ort.InferenceSession(path,providers=["CPUExecutionProvider"])
def oh(g):
    g=np.array(g); a=np.zeros((1,10,30,30),np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0,g[r,c],r,c]=1.0
    return a
ok=0; bad=[]
for i,e in enumerate(ex):
    out=sess.run(None,{"input":oh(e["input"])})[0][0]>0.0
    exp=np.array(e["output"]); eh=np.zeros((10,30,30),bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r,c],r,c]=True
    if np.array_equal(out,eh): ok+=1
    elif len(bad)<5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res=scorer.evaluate(m,d,run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
