"""u8 one-hot collapse for nets with a NEGATIVE out-of-grid sentinel feeding the value plane.
ORT Cast(float->uint8) SATURATES negatives to 0 (collides with palette color-0), so first flip
every negative scalar sentinel init to +SENT (byte-exact: Equal(SENT,palette)=Equal(-1,palette)
=empty since SENT,-1 both not in palette). Then the value plane is all-nonneg -> clean u8 cast."""
import json, sys, glob
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
SENT=100
def convert(tid):
    p=(glob.glob(f"work/best/task{tid}.onnx")+glob.glob(f"work/best/task{tid:03d}.onnx"))[0]
    m=onnx.load(p); g=m.graph
    for op in m.opset_import:
        if op.domain in ("","ai.onnx") and op.version<14: op.version=14
    prod={o:nd for nd in g.node for o in nd.output}
    vit={vi.name:vi for vi in g.value_info}
    inits={i.name:i for i in g.initializer}
    def shp(n):
        vi=vit.get(n); return [d.dim_value for d in vi.type.tensor_type.shape.dim] if vi else None
    # flip negative small sentinel inits -> SENT (same dtype)
    flipped=[]
    for idx,i in enumerate(g.initializer):
        a=numpy_helper.to_array(i)
        if a.size<=4 and (a<0).any() and (a<0).all():
            newa=np.full(a.shape, SENT, dtype=a.dtype)
            g.initializer[idx].CopyFrom(numpy_helper.from_array(newa, i.name)); flipped.append(i.name)
    pad=next(nd for nd in g.node if nd.op_type=="Pad" and nd.output and nd.output[0]=="output")
    y=pad.input[0]; eq=prod[y]; assert eq.op_type=="Equal"
    a,b=eq.input[0],eq.input[1]
    if shp(a) and len(shp(a))==4 and shp(a)[1]==1: val,pal=a,b
    else: val,pal=b,a
    vs=shp(val)
    palarr=np.round(numpy_helper.to_array(inits[pal]).flatten()).astype(int)
    g.initializer.append(numpy_helper.from_array(np.array(SENT,np.uint8),"u_sent"))
    g.initializer.append(numpy_helper.from_array(palarr.astype(np.uint8).reshape(1,10,1,1),"u_pal"))
    keep=[n for n in g.node if n is not eq and n is not pad]
    new=[helper.make_node("Cast",[val],["valu8"],to=TensorProto.UINT8),
         helper.make_node("Pad",["valu8",pad.input[1],"u_sent"],["valp"],mode="constant"),
         helper.make_node("Equal",["valp","u_pal"],["output"])]
    g.ClearField("node"); g.node.extend(keep+new)
    vis=[vi for vi in g.value_info if vi.name!=y]
    g.ClearField("value_info"); g.value_info.extend(vis)
    g.value_info.append(helper.make_tensor_value_info("valu8",TensorProto.UINT8,vs))
    g.value_info.append(helper.make_tensor_value_info("valp",TensorProto.UINT8,[1,1,30,30]))
    print(f"  flipped negative sentinels: {flipped}")
    return m
def onehot(grid):
    a=np.asarray(grid); H,W=a.shape; x=np.zeros((1,10,30,30),np.float32)
    for r in range(min(H,30)):
        for c in range(min(W,30)): x[0,a[r,c],r,c]=1.0
    return x
def main():
    tid=int(sys.argv[1]); out=f"/tmp/ng/task{tid}_u8collapse.onnx"
    m=convert(tid); onnx.checker.check_model(m); onnx.save(m,out)
    import onnxruntime as ort
    sess=ort.InferenceSession(out,providers=["CPUExecutionProvider"])
    t=json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
    exs=t["train"]+t["test"]+t.get("arc-gen",[]); bad=ev=0
    for ex in exs:
        gi=np.asarray(ex["input"]); go=np.asarray(ex["output"])
        if max(go.shape)>30: continue
        ev+=1
        y=sess.run(None,{"input":onehot(gi)})[0]
        if not np.array_equal(y>0,onehot(go)>0): bad+=1
    print(f"task{tid} byte-exact: {ev-bad}/{ev}")
    if bad: print("  MISMATCH -> skip"); sys.exit(1)
    sys.path.insert(0,"lab"); import scorer
    r=scorer.evaluate(m,t,run_examples=True)
    print(f"  cost={r.get('cost')} points={r.get('points'):.3f} ready={r.get('ready')} -> {out}")
if __name__=="__main__": main()
