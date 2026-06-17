import glob, os, math
import onnx
from onnx import TensorProto as TP

ITEM = {TP.FLOAT:4, TP.FLOAT16:2, TP.UINT8:1, TP.BOOL:1, TP.INT64:8, TP.INT32:4, TP.DOUBLE:8}
# ops that force their operands/outputs to stay float (no u8 kernel, or signed/fractional/overflow risk)
FLOAT_LOCKED = {"MatMul","Einsum","Conv","ConvTranspose","ReduceSum","CumSum","Sqrt",
                "Neg","Abs","Div","Max","Min","Mod","Pow","Exp","Log","Reciprocal",
                "ReduceMean","Softmax","Gemm","Sin","Cos","Erf","Sigmoid","Tanh"}

def costs():
    import json
    return json.load(open("work/costs.json"))

CO = costs()
rows=[]
for p in sorted(glob.glob("work/best/task*.onnx")):
    tid = int(os.path.basename(p)[4:7])
    try:
        m = onnx.load(p)
    except Exception as e:
        continue
    g = m.graph
    vi = {v.name: v.type.tensor_type for v in g.value_info}
    # shapes/dtype per tensor
    def bytes_of(name):
        t = vi.get(name)
        if t is None: return None, None
        dt = t.elem_type
        dims=[]
        ok=True
        for d in t.shape.dim:
            if d.HasField("dim_value"): dims.append(d.dim_value)
            else: ok=False
        if not ok: return dt, None
        n=1
        for d in dims: n*=d
        return dt, n*ITEM.get(dt,4)
    locked=set(["input","output"])
    for nd in g.node:
        if nd.op_type in FLOAT_LOCKED:
            for x in list(nd.input)+list(nd.output): locked.add(x)
        if "input" in nd.input:   # input-coupling: f32 output unavoidable
            for x in nd.output: locked.add(x)
    rec_f16=0; rec_f32=0; f16tot=0; f32tot=0
    for name,t in vi.items():
        dt=t.elem_type
        _,b = bytes_of(name)
        if b is None: continue
        if dt==TP.FLOAT16:
            f16tot+=b
            if name not in locked: rec_f16+=b
        elif dt==TP.FLOAT:
            f32tot+=b
            if name not in locked: rec_f32+=b
    cur = CO.get(str(tid),{}).get("cost") if isinstance(CO.get(str(tid)),dict) else CO.get(str(tid))
    if cur is None: cur = sum(b for n in vi for _,b in [bytes_of(n)] if b)  # fallback
    # savings: f16->u8 halves rec_f16; f32->f16 halves rec_f32 (or f32->u8 quarters, conservative: half)
    save = rec_f16*0.5 + rec_f32*0.5
    newc = cur - save
    dpts = (math.log(cur)-math.log(newc)) if newc>0 and save>0 else 0
    rows.append((dpts, tid, cur, rec_f16, rec_f32, save, newc))

rows.sort(reverse=True)
print(f"{'task':>4} {'cost':>7} {'recF16':>7} {'recF32':>7} {'save':>6} {'newcost':>7} {'+pts':>6}")
for dpts,tid,cur,r16,r32,save,newc in rows[:30]:
    if save < 200: continue
    print(f"{tid:>4} {int(cur):>7} {int(r16):>7} {int(r32):>7} {int(save):>6} {int(newc):>7} {dpts:>6.3f}")
