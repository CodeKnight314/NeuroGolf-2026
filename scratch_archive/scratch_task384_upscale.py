"""task384: fixed 9x9 -> the single shape's bbox UPSCALED 2x (each cell -> 2x2 block).
RULE (verified 266/266): out = Kron(bbox_of_nonzero, ones(2,2)). Output variable, max 8x10 (a REDUCTION-ish).

Construction (value space; 2x upscale baked into a fixed initializer matrix U):
- bbox of the single shape: occ=Einsum('nkij,k->ni'); r0=ArgMax(occ>0), H=ReduceMax(iota*has)-r0+1; cols too.
- value window at bbox resolution Vbbox=Einsum('nkij,k,pi,qj->npq',input,w10,SR5,SC5) (1,5,5).
- upscale 2x: Vup = Einsum('Pa,nab,Qb->nPQ', U, Vbbox, U), U[P,a]=1 iff a==P//2 (fixed (10,5) INITIALIZER).
- variable-output mask M[P,Q]=(P<2H)&(Q<2W) (outer product). Vp1=(Vup+1)*M (out-of-grid->0->all-zero,
  in-bbox bg->1->ch0). Cast uint8, Pad (1,1,10,10)->(1,1,30,30), Equal vs [1..10]. Kb=5 (bbox max 4x5)."""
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

KB, KU = 5, 10
ini(np.array([0]+[1]*9, np.float32), F32, "m19w")
ini(np.arange(10).astype(np.float32), F32, "w10")
ini(np.arange(30).reshape(1,30).astype(np.float32), F32, "iota")
ini(np.float32(0.0), F32, "z32"); ini(np.float32(1.0), F32, "one32"); ini(np.float32(2.0), F32, "two32")
ini(np.arange(KB).reshape(KB,1).astype(np.float32), F32, "aoff")
U = np.zeros((KU,KB), np.float32)
for p in range(KU): U[p, p//2] = 1.0
ini(U, F32, "U")
ini(np.arange(KU).reshape(KU,1).astype(np.float32), F32, "poff")
ini(np.float16(0.5), F16, "h16"); ini(np.float16(1.0), F16, "one16")
ini([1,KU], I64, "sh1K"); ini([1,1,KU,KU], I64, "shKK")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.uint8), U8, "palp1")
ini([0,0,0,0, 0,0,30-KU,30-KU], I64, "pad30")

# bbox of single shape
n("Einsum", ["input","m19w"], "rowocc", [1,30], F32, equation="nkij,k->ni")
n("Einsum", ["input","m19w"], "colocc", [1,30], F32, equation="nkij,k->nj")
def bbox(occ, tag):
    n("Greater",[occ,"z32"],f"{tag}has",[1,30],BOOL); n("Cast",[f"{tag}has"],f"{tag}hf",[1,30],F32,to=F32)
    n("ArgMax",[f"{tag}hf"],f"{tag}0i",[1,1],I64,axis=1,keepdims=1); n("Cast",[f"{tag}0i"],f"{tag}0",[1,1],F32,to=F32)
    n("Mul",["iota",f"{tag}hf"],f"{tag}m",[1,30],F32); n("ReduceMax",[f"{tag}m"],f"{tag}1",[1,1],F32,axes=[1],keepdims=1)
    n("Sub",[f"{tag}1",f"{tag}0"],f"{tag}d",[1,1],F32); n("Add",[f"{tag}d","one32"],f"{tag}len",[1,1],F32)
    return f"{tag}0", f"{tag}len"
r0,Hlen = bbox("rowocc","r"); c0,Wlen = bbox("colocc","c")

# value window at bbox resolution, then 2x upscale via U
n("Add", ["aoff", r0], "r0a", [KB,1], F32); n("Equal", ["iota","r0a"], "SRb", [KB,30], BOOL); n("Cast", ["SRb"], "SR", [KB,30], F32, to=F32)
n("Add", ["aoff", c0], "c0b", [KB,1], F32); n("Equal", ["iota","c0b"], "SCb", [KB,30], BOOL); n("Cast", ["SCb"], "SC", [KB,30], F32, to=F32)
n("Einsum", ["input","w10","SR","SC"], "Vbbox", [1,KB,KB], F32, equation="nkij,k,pi,qj->npq")
n("Einsum", ["U","Vbbox","U"], "Vup", [1,KU,KU], F32, equation="Pa,nab,Qb->nPQ")
n("Cast", ["Vup"], "Vh", [1,KU,KU], F16, to=F16)

# variable-output mask M[P,Q]=(P<2H)&(Q<2W)
n("Mul", [Hlen,"two32"], "H2", [1,1], F32); n("Mul", [Wlen,"two32"], "W2", [1,1], F32)
n("Less", ["poff","H2"], "Mrb", [KU,1], BOOL); n("Cast", ["Mrb"], "Mr", [KU,1], F16, to=F16)
n("Less", ["poff","W2"], "Mcb", [KU,1], BOOL); n("Cast", ["Mcb"], "Mc1", [KU,1], F16, to=F16)
n("Reshape", ["Mc1","sh1K"], "Mc", [1,KU], F16)
n("Mul", ["Mr","Mc"], "M", [KU,KU], F16)
n("Add", ["Vh","one16"], "Vp1", [1,KU,KU], F16)
n("Mul", ["Vp1","M"], "Vm", [1,KU,KU], F16)
n("Reshape", ["Vm","shKK"], "Vr", [1,1,KU,KU], F16)
n("Cast", ["Vr"], "Vu", [1,1,KU,KU], U8, to=U8)
n("Pad", ["Vu","pad30"], "padded", [1,1,30,30], U8)
n("Equal", ["padded","palp1"], "output", [1,10,30,30], BOOL)

g = H.make_graph(nodes, "t384", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", BOOL, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task384_upscale.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task384.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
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
