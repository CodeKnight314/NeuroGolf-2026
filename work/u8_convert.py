"""General u8-conversion pass for a big-net value/mask chain with float-only locks.
Keeps MatMul/Einsum/ReduceSum/Div/Mod operands+outputs float; converts u8-safe value/mask
planes to u8; auto-inserts boundary Cast nodes at dtype mismatches. Self-verifies 266-exact.

Usage: python3 work/u8_convert.py <tid>
"""
import json, os, sys, subprocess
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8=TensorProto.UINT8; F16=TensorProto.FLOAT16; F32=TensorProto.FLOAT; BOOL=TensorProto.BOOL
tid=int(sys.argv[1])
SRC=f"work/best/task{tid:03d}.onnx"
m=onnx.load(SRC); g=m.graph

# --- u8-safe set from range_probe ---
out=subprocess.run(["python3","work/range_probe.py",str(tid)],capture_output=True,text=True).stdout
safe={}; 
for ln in out.splitlines():
    p=ln.split()
    if len(p)>=6 and p[1] in('f16','f32') and p[4]=='True':
        safe[p[0]]=(float(p[2]),float(p[3]))

FLOAT_ONLY={'MatMul','Einsum','ReduceSum','Div','Mod','Gemm','TopK','Conv','ConvTranspose',
            'CumSum','Max','Min','ArgMax','ArgMin','Abs','Neg','Sum','ReduceMean','ReduceProd',
            'AveragePool','Sqrt','Exp','Log','Pow','Sigmoid','Softmax','Reciprocal','Clip',
            'Floor','Ceil','Round','Sign'}
prod={o:nd for nd in g.node for o in nd.output}
inits={it.name:it for it in g.initializer}
vinfo={v.name:v for v in g.value_info}
def cur_dt(n):
    if n in vinfo: return vinfo[n].type.tensor_type.elem_type
    if n in inits: return inits[n].data_type
    for v in list(g.input)+list(g.output):
        if v.name==n: return v.type.tensor_type.elem_type
    return None

# FLOAT-locked tensors: operands feeding a float-only op, and outputs of float-only ops
keep_float=set()
for nd in g.node:
    if nd.op_type in FLOAT_ONLY:
        for i in nd.input: keep_float.add(i)
        for o in nd.output: keep_float.add(o)

# target u8 set = u8-safe, currently float, not float-locked
U8SET={t for t in safe if t not in keep_float and cur_dt(t) in (F16,F32)}
print(f"u8-safe={len(safe)} float-locked={len(keep_float)} -> U8SET={len(U8SET)}")

# Ops whose VALUE inputs must share the output dtype (u8-capable)
SAME={'Mul','Add','Sub','Concat','Pad','Reshape','Expand','MaxPool','ReduceMax','Where','Slice','Transpose','Tile','Gather','Squeeze','Unsqueeze'}
CMP={'Equal','Greater','GreaterOrEqual','Less','LessOrEqual'}  # inputs share dtype, output BOOL
# input port indices that are NOT value (stay int/keep): Gather idx=1, Pad pads=1 cval=2, Reshape shape=1,
#   Where cond=0, Slice 1..4, Unsqueeze/Squeeze axes=1, Expand shape=1, Tile reps=1, ReduceSum axes=1
NONVAL={'Gather':{1},'Pad':{1},'Reshape':{1},'Where':{0},'Slice':{1,2,3,4},'Unsqueeze':{1},'Squeeze':{1},'Expand':{1},'Tile':{1},'ReduceSum':{1},'Concat':set()}

def want_u8(t): return t in U8SET
def _intlike(n):
    if n not in inits: return False
    a=numpy_helper.to_array(inits[n]);
    import numpy as _np
    return _np.issubdtype(a.dtype,_np.floating) and _np.all(a==_np.round(a)) and a.min()>=0 and a.max()<=255
def eff_dt(n):
    if n in U8SET: return U8
    return cur_dt(n)

cast_cache={}
u8init_cache={}
newnodes=[]
extra_inits=[]
def u8_init(name):
    # return name of a u8 copy of an int-valued float init (created once)
    if name in u8init_cache: return u8init_cache[name]
    a=numpy_helper.to_array(inits[name]).astype(np.float64)
    # SENTINEL REMAP: NaN / <0 / >255 -> 255 (out-of-palette empty marker). Safe: 255 is not
    # a color (palette<=9) so Equal-empty is preserved on ALL inputs, and the 266/266 exact
    # verification rejects any remap that wasn't a true empty-sentinel (e.g. a real index table).
    bad = ~np.isfinite(a) | (a < 0) | (a > 255)
    a = np.where(bad, 255.0, np.round(a))
    nm=name+"_u8"
    extra_inits.append(numpy_helper.from_array(a.astype(np.uint8),nm))
    u8init_cache[name]=nm
    return nm
def get_cast(src,to,tag):
    key=(src,to)
    if key in cast_cache: return cast_cache[key]
    nm=f"ng_c_{src}_{ 'u8' if to==U8 else ('f16' if to==F16 else 'f32') }"
    newnodes.append(helper.make_node("Cast",[src],[nm],to=to))
    cast_cache[key]=nm
    g.value_info.append(helper.make_tensor_value_info(nm,to,_shape(src)))
    return nm
def _shape(n):
    v=vinfo.get(n)
    if v: return [d.dim_value for d in v.type.tensor_type.shape.dim]
    if n in inits: return list(inits[n].dims)
    return None

# recolor inits used as value ports of a u8-output op
recolor=set()

for nd in g.node:
    op=nd.op_type
    o0=nd.output[0]
    # decide output dtype
    if op in CMP:
        out_is_u8=False  # bool out; but inputs may need matching dtype
    else:
        out_is_u8=want_u8(o0)
    # CAST node: just set 'to' if its output is u8
    if op=='Cast':
        if want_u8(o0):
            for a in nd.attribute:
                if a.name=='to': a.i=U8
        newnodes.append(nd); continue
    if op in SAME:
        nonval=NONVAL.get(op,set())
        for k,i in enumerate(nd.input):
            if k in nonval or i=='': continue
            di=eff_dt(i)
            if out_is_u8:
                if i in inits:
                    nd.input[k]=u8_init(i)
                elif di!=U8 and di in (F16,F32):
                    nd.input[k]=get_cast(i,U8,o0)
            else:
                if di==U8:
                    nd.input[k]=get_cast(i,F16,o0)
        newnodes.append(nd); continue
    if op in CMP:
        a,b=nd.input[0],nd.input[1]
        a_u8 = (a in U8SET or (a in inits and _intlike(a))) and a not in keep_float
        b_u8 = (b in U8SET or (b in inits and _intlike(b))) and b not in keep_float
        both_u8 = a_u8 and b_u8
        if both_u8:
            for k,i in enumerate(nd.input):
                if i in inits: nd.input[k]=u8_init(i)
                elif eff_dt(i)!=U8: nd.input[k]=get_cast(i,U8,o0)
        else:
            # float comparison: cast any u8 VALUE input up to f16; float-const inits stay
            tgt=F16
            for k,i in enumerate(nd.input):
                if i in inits: continue
                if eff_dt(i)==U8: nd.input[k]=get_cast(i,tgt,o0)
        newnodes.append(nd); continue
    # other ops: leave, but if output u8-wanted and it's a float passthrough, skip (handled by value_info)
    newnodes.append(nd)


g.ClearField("node"); g.node.extend(newnodes)

# add u8-copy inits
g.initializer.extend(extra_inits)

# retype value_info
for v in g.value_info:
    if v.name in U8SET:
        v.type.tensor_type.elem_type=U8

onnx.checker.check_model(m)
os.makedirs("/tmp/ng",exist_ok=True)
outp=f"/tmp/ng/task{tid:03d}_u8.onnx"; onnx.save(m,outp)
print("saved",outp,"added casts:",len(cast_cache),"u8-copy inits:",len(u8init_cache))

# verify
import onnxruntime as ort
def onehot(grid):
    a=np.asarray(grid);H,W=a.shape;x=np.zeros((1,10,30,30),np.float32)
    for r in range(min(H,30)):
        for c in range(min(W,30)): x[0,a[r,c],r,c]=1.0
    return x
sess=ort.InferenceSession(outp,providers=["CPUExecutionProvider"])
t=json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
exs=t["train"]+t["test"]+t.get("arc-gen",[])
bad=ev=0
for k,ex in enumerate(exs):
    gi=np.asarray(ex["input"]);go=np.asarray(ex["output"])
    if max(gi.shape)>30 or max(go.shape)>30: continue
    ev+=1
    y=sess.run(None,{"input":onehot(gi)})[0]
    if not np.array_equal(y>0,onehot(go)>0):
        bad+=1
        if bad<=3: print("MISMATCH ex",k,gi.shape,"->",go.shape)
print(f"onnxruntime exact: {ev-bad}/{ev} ({len(exs)} total)")
if bad: sys.exit(1)
sys.path.insert(0,"lab"); import scorer
r=scorer.evaluate(m,t,run_examples=True)
print({k:r[k] for k in ("cost","points","ready","params","memory") if k in r})
