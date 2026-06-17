"""f32->f16 vein scanner. Unlike scan_dtype.py (u8-oriented), f16 has kernels for
MatMul/Conv/Einsum/Min/Max/ReduceSum/CumSum/etc -- so the ONLY f16 blockers are genuine
fractional/transcendental ops where f16 rounding could diverge from f32, plus input-coupling
(casting an input-reading op f32->f16 ADDS a plane unless the whole downstream is f16).
Ranks work/best nets by recoverable f32 intermediate bytes (halve to f16). Chain-trace +
range_probe the top rows before building (need integer / <=2048 values for f16-exactness)."""
import glob, os, math, json
import onnx
from onnx import TensorProto as TP

ITEM = {TP.FLOAT:4, TP.FLOAT16:2, TP.UINT8:1, TP.BOOL:1, TP.INT64:8, TP.INT32:4, TP.DOUBLE:8}
# ops with NO f16 kernel (ONNX type constraint excludes float16) OR where f16 rounding risks
# divergence. CumSum: opset11/14 T excludes float16 -> its output is f32-locked. (MatMul/Conv/
# Min/ReduceSum/Einsum ARE f16-safe for ints, so NOT here.)
F16_BLOCK = {"Div","Sqrt","Pow","Exp","Log","Reciprocal","Sin","Cos","Erf","Sigmoid",
             "Tanh","Softmax","ReduceMean","Floor","Ceil","Round","CumSum"}

CO = json.load(open("work/costs.json"))
rows=[]
for p in sorted(glob.glob("work/best/task*.onnx")):
    tid = int(os.path.basename(p)[4:7])
    try: m = onnx.load(p)
    except Exception: continue
    g = m.graph
    vi = {v.name: v.type.tensor_type for v in g.value_info}
    def bytes_of(name):
        t = vi.get(name)
        if t is None: return None,None
        dt=t.elem_type; dims=[]; ok=True
        for d in t.shape.dim:
            if d.HasField("dim_value"): dims.append(d.dim_value)
            else: ok=False
        if not ok: return dt,None
        n=1
        for d in dims: n*=d
        return dt, n*ITEM.get(dt,4)
    # f16-blocked: operands/outputs of fractional ops, AND input-coupling.
    # The precise hard f32-lock for contraction ops: Einsum/MatMul/Conv/Gemm require all float
    # operands share a dtype. When one operand is the free-but-f32 graph `input`, the SIBLING
    # operands cannot be cheaply made f16 (the only way to match would cast the 18000B input).
    # Outputs of any input-reading node are also f32 (castable but usually a wash). NOTE: this
    # does NOT propagate through Add/Mul/Min chains -- those are cheaply f16-able via one
    # boundary cast, so they stay "recoverable".
    CONTRACT = {"Einsum","MatMul","Conv","ConvTranspose","Gemm"}
    blocked=set(["input","output"])
    has_block=False
    for nd in g.node:
        if nd.op_type in F16_BLOCK:
            has_block=True
            for x in list(nd.input)+list(nd.output): blocked.add(x)
        if "input" in nd.input:
            for x in nd.output: blocked.add(x)          # input-reading output: f32 boundary
            if nd.op_type in CONTRACT:
                for x in nd.input: blocked.add(x)        # sibling operands locked to f32
    rec_f32=0; f32tot=0; f32cnt=0
    for name,t in vi.items():
        if t.elem_type!=TP.FLOAT: continue
        _,b=bytes_of(name)
        if b is None: continue
        f32tot+=b; f32cnt+=1
        if name not in blocked: rec_f32+=b
    cur = CO.get(str(tid),{}).get("cost") if isinstance(CO.get(str(tid)),dict) else CO.get(str(tid))
    if cur is None: continue
    save = rec_f32*0.5
    newc = cur - save
    dpts = (math.log(cur)-math.log(newc)) if newc>0 and save>0 else 0
    rows.append((dpts,tid,cur,f32tot,rec_f32,save,newc,has_block))

rows.sort(reverse=True)
print(f"{'task':>4} {'cost':>7} {'f32tot':>7} {'recF32':>7} {'save':>6} {'newcost':>7} {'+pts':>6} blk")
for dpts,tid,cur,f32tot,rec,save,newc,hb in rows:
    if save<200: continue
    print(f"{tid:>4} {int(cur):>7} {int(f32tot):>7} {int(rec):>7} {int(save):>6} {int(newc):>7} {dpts:>6.3f}  {'Y' if hb else ''}")
