"""task290: variable input -> bbox of the single 2-color shape with its TWO COLORS SWAPPED.
RULE (verified 266/266): exactly 2 nonzero colors A,B; output = the nonzero shape's bbox, each cell
recolored (A+B)-V (A<->B), background 0 stays 0. Output square 3x3..6x6 (a REDUCTION).

Construction (value window + swap + out-of-grid mask):
- occ rows/cols via Einsum('nkij,k->ni',input,m19) (m19=[0,1..1] -> count of colored cells per row).
  bbox r0=ArgMax(occ>0), r1=ReduceMax(iota*has), H=r1-r0+1; same cols.
- sum2 = maxColor+minColor: cnt=Einsum('nkij->nk'); present=cnt>0; maxnz=ReduceMax(chiota*present);
  minnz=ReduceMin(chiota + BIG*(1-present) + BIG*onehot0) (exclude absent + ch0).
- value window Vwin = Einsum('nkij,k,pi,qj->npq',input,w10,SR,SC), SR=Equal(iota,r0+a). Single shape =>
  beyond bbox is 0, so unmasked selectors are fine.
- swap: swapped = (Vwin!=0)*(sum2 - Vwin). in-grid mask M[a,b]=(a<H)&(b<W). Vp1=(swapped+1)*M (out-of-grid
  -> 0 -> all-zero; in-bbox bg -> 1 -> ch0). Cast uint8, Pad, Equal vs [1..10]. maxK=7 (obs max 6)."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

K = 6
ini(np.array([0]+[1]*9, np.float32), F32, "m19w")               # (10,) nonzero-channel weights
ini(np.arange(10).astype(np.float32), F32, "w10")               # (10,) value weights
ini(np.arange(10).reshape(1,10).astype(np.float32), F32, "chiota")
ini(np.array([1.]+[0.]*9, np.float32).reshape(1,10), F32, "oneh0")
ini(np.arange(30).reshape(1,30).astype(np.float32), F32, "iota")
ini(np.float32(0.0), F32, "z32"); ini(np.float32(1.0), F32, "one32"); ini(np.float32(99.0), F32, "big")
ini(np.arange(K).reshape(K,1).astype(np.float32), F32, "aoff")
ini(np.float16(0.5), F16, "h16"); ini(np.float16(1.0), F16, "one16")
ini([1,1,K,K], I64, "shKK"); ini([1,K], I64, "sh1K")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-K,30-K], I64, "pad30")

# bbox of the single shape
n("Einsum", ["input","m19w"], "rowocc", [1,30], F32, equation="nkij,k->ni")
n("Einsum", ["input","m19w"], "colocc", [1,30], F32, equation="nkij,k->nj")
def bbox(occ, tag):
    n("Greater",[occ,"z32"],f"{tag}has",[1,30],BOOL); n("Cast",[f"{tag}has"],f"{tag}hf",[1,30],F32,to=F32)
    n("ArgMax",[f"{tag}hf"],f"{tag}0i",[1,1],I64,axis=1,keepdims=1); n("Cast",[f"{tag}0i"],f"{tag}0",[1,1],F32,to=F32)
    n("Mul",["iota",f"{tag}hf"],f"{tag}m",[1,30],F32); n("ReduceMax",[f"{tag}m"],f"{tag}1",[1,1],F32,axes=[1],keepdims=1)
    n("Sub",[f"{tag}1",f"{tag}0"],f"{tag}d",[1,1],F32); n("Add",[f"{tag}d","one32"],f"{tag}len",[1,1],F32)
    return f"{tag}0", f"{tag}len"
r0,Hlen = bbox("rowocc","r"); c0,Wlen = bbox("colocc","c")

# sum2 = maxColor + minColor
n("Einsum", ["input"], "cnt", [1,10], F32, equation="nkij->nk")
n("Greater", ["cnt","z32"], "presb", [1,10], BOOL); n("Cast", ["presb"], "pres", [1,10], F32, to=F32)
n("Mul", ["chiota","pres"], "mc", [1,10], F32); n("ReduceMax", ["mc"], "maxnz", [1,1], F32, axes=[1], keepdims=1)
n("Sub", ["one32","pres"], "npres", [1,10], F32); n("Mul", ["npres","big"], "npb", [1,10], F32)
n("Mul", ["oneh0","big"], "z0b", [1,10], F32)
n("Add", ["chiota","npb"], "mn1", [1,10], F32); n("Add", ["mn1","z0b"], "mn2", [1,10], F32)
n("ReduceMin", ["mn2"], "minnz", [1,1], F32, axes=[1], keepdims=1)
n("Add", ["maxnz","minnz"], "sum2", [1,1], F32)
n("Cast", ["sum2"], "sum2h", [1,1], F16, to=F16)

# value window
n("Add", ["aoff", r0], "r0a", [K,1], F32); n("Equal", ["iota","r0a"], "SRb", [K,30], BOOL); n("Cast", ["SRb"], "SR", [K,30], F32, to=F32)
n("Add", ["aoff", c0], "c0b", [K,1], F32); n("Equal", ["iota","c0b"], "SCb", [K,30], BOOL); n("Cast", ["SCb"], "SC", [K,30], F32, to=F32)
n("Einsum", ["input","w10","SR","SC"], "Vwin", [1,K,K], F32, equation="nkij,k,pi,qj->npq")
n("Cast", ["Vwin"], "Vh", [1,K,K], F16, to=F16)

# swap + in-grid mask
n("Greater", ["Vh","h16"], "nzb", [1,K,K], BOOL); n("Cast", ["nzb"], "nzf", [1,K,K], F16, to=F16)
n("Sub", ["sum2h","Vh"], "diff", [1,K,K], F16)
n("Mul", ["nzf","diff"], "swapped", [1,K,K], F16)
n("Add", ["swapped","one16"], "sp1", [1,K,K], F16)
n("Less", ["aoff", Hlen], "Mrb", [K,1], BOOL); n("Cast", ["Mrb"], "Mr", [K,1], F16, to=F16)
n("Less", ["aoff", Wlen], "Mcb", [K,1], BOOL); n("Cast", ["Mcb"], "Mc1", [K,1], F16, to=F16)
n("Reshape", ["Mc1","sh1K"], "Mc", [1,K], F16)
n("Mul", ["Mr","Mc"], "M", [K,K], F16)
n("Mul", ["sp1","M"], "Vp1", [1,K,K], F16)
n("Reshape", ["Vp1","shKK"], "Vp1r", [1,1,K,K], F16)
n("Cast", ["Vp1r"], "Vu", [1,1,K,K], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t290", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task290_swap.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task290.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1,10,30,30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r,c], r, c] = 1.0
    return a
ok=0; bad=[]
for i,e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10,30,30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r,c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")
