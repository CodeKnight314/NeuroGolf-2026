"""Fresh lever scan: find f32 named intermediates whose PRODUCER does NOT read the free
`input` tensor directly. Those escape the 'input-coupling lock' (a reduction/slice/conv of
the free f32 input must stay f32 because casting input adds an 18K plane). A derived f32
plane (produced from OTHER intermediates) can often go f16 by retyping it + casting its
(small, already-named) operands -> halves its bytes. Skips planes feeding Einsum/Conv/
ReduceSum/MatMul/Min/Max/Mod/Div/CumSum (no f16/u8 kernel or local-fp16 gap). Rank by
demotable bytes per net, descending."""
import onnx, glob, os, json, sys
from onnx import TensorProto as TP
sys.path.insert(0,"lab"); import scorer
IT={TP.FLOAT:4,TP.FLOAT16:2,TP.UINT8:1,TP.BOOL:1,TP.INT8:1,TP.INT32:4,TP.INT64:8}
NO_F16={"Einsum","Conv","ConvTranspose","ReduceSum","MatMul","Min","Max","Mod","Div","CumSum","Sum","GridSample"}
rows=[]
for path in sorted(glob.glob("work/best/task*.onnx")):
    N=int(os.path.basename(path)[4:7])
    try: m=onnx.load(path); g=m.graph
    except Exception: continue
    prod={o:nd for nd in g.node for o in nd.output}
    cons={}
    for nd in g.node:
        for a in nd.input: cons.setdefault(a,[]).append(nd)
    cand=[]
    for v in g.value_info:
        tt=v.type.tensor_type
        if tt.elem_type!=TP.FLOAT: continue
        sh=[d.dim_value for d in tt.shape.dim]; nel=1
        for d in sh: nel*=(d if d>0 else 1)
        b=nel*4
        if b<200: continue
        pnd=prod.get(v.name)
        if pnd is None: continue
        # PRODUCER must not read input directly (escape the input-lock)
        if "input" in pnd.input: continue
        # this plane must not FEED a no-f16 op (would force f32 back / no kernel)
        consumers=cons.get(v.name,[])
        if any(c.op_type in NO_F16 for c in consumers): continue
        # producer also shouldn't be a no-f16 op forced to emit f32 (e.g. Conv) -- it IS f32 from such
        cand.append((b,v.name,sh,pnd.op_type,[c.op_type for c in consumers]))
    if cand:
        cand.sort(reverse=True)
        tot=sum(c[0] for c in cand)//2  # f16 halves
        rows.append((N,tot,cand))
rows.sort(key=lambda r:-r[1])
for N,sav,cand in rows[:25]:
    try:
        cost=scorer.evaluate(onnx.load(f"work/best/task{N:03d}.onnx"),json.load(open(f"neurogolf-2026/task{N:03d}.json")),run_examples=False).get("cost")
    except Exception: cost="?"
    print(f"T{N:3d} cost={cost} est_f16_save~{sav}B : "+
          ", ".join(f"{nm}{sh}<-{op}->{'/'.join(set(cs))}" for b,nm,sh,op,cs in cand[:4]))
print(f"\n{len(rows)} nets have input-unlocked f32 planes")
