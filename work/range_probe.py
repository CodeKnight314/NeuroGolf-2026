"""Per-tensor value-range probe: run work/best/taskNNN.onnx on ALL examples,
expose every named intermediate as a graph output, report (dtype,min,max,integer?).
Used to verify f16->u8 safety (u8-safe iff 0<=min, max<=255, all-integer)."""
import json, sys
import numpy as np
import onnx
from onnx import TensorProto as TP
import onnxruntime as ort

DT = {TP.FLOAT:"f32", TP.FLOAT16:"f16", TP.UINT8:"u8", TP.BOOL:"bool", TP.INT64:"i64", TP.INT32:"i32"}

def onehot(grid):
    g=np.asarray(grid); H,W=g.shape
    x=np.zeros((1,10,30,30),np.float32)
    for r in range(min(H,30)):
        for c in range(min(W,30)):
            x[0,g[r,c],r,c]=1.0
    return x

def probe(tid, only=None):
    p=f"work/best/task{tid:03d}.onnx"
    m=onnx.load(p); g=m.graph
    vi={v.name:v.type.tensor_type.elem_type for v in g.value_info}
    names=[v.name for v in g.value_info]
    if only: names=[n for n in names if n in only]
    # add all as outputs
    existing={o.name for o in g.output}
    for n in names:
        if n not in existing:
            g.output.append(onnx.helper.make_tensor_value_info(n, vi[n], None))
    m2=f"/tmp/ng/probe_{tid}.onnx"; onnx.save(m,m2)
    sess=ort.InferenceSession(m2, providers=["CPUExecutionProvider"])
    outnames=[o.name for o in sess.get_outputs()]
    t=json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
    exs=t["train"]+t["test"]+t.get("arc-gen",[])
    agg={}
    for ex in exs:
        gi=np.asarray(ex["input"])
        if max(gi.shape)>30: continue
        outs=sess.run(None, {"input":onehot(gi)})
        for nm,arr in zip(outnames,outs):
            arr=np.asarray(arr)
            if arr.dtype==bool: continue
            mn=float(arr.min()) if arr.size else 0.0
            mx=float(arr.max()) if arr.size else 0.0
            isint=bool(np.all(arr==np.round(arr)))
            if nm not in agg: agg[nm]=[mn,mx,isint]
            else:
                agg[nm][0]=min(agg[nm][0],mn); agg[nm][1]=max(agg[nm][1],mx)
                agg[nm][2]=agg[nm][2] and isint
    return vi, agg

if __name__=="__main__":
    tid=int(sys.argv[1])
    only=set(sys.argv[2:]) if len(sys.argv)>2 else None
    vi,agg=probe(tid, only)
    print(f"=== task{tid:03d} value ranges (over all examples) ===")
    print(f"{'tensor':<22}{'dtype':>6}{'min':>8}{'max':>8}{'int':>5}{'u8safe':>7}")
    for nm in sorted(agg, key=lambda n:-(agg[n][1])):
        mn,mx,isint=agg[nm]
        dt=DT.get(vi.get(nm),"?")
        u8=(mn>=0 and mx<=255 and isint)
        if dt in ("f16","f32"):
            print(f"{nm:<22}{dt:>6}{mn:>8.2f}{mx:>8.2f}{str(isint):>5}{str(u8):>7}")
