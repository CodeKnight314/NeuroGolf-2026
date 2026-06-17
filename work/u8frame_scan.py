"""Find the CLEAN T27-pattern u8 output-frame demote across work/best:
   <bool plane> -> Cast(->f16) -> catf(f16) -> Pad -> output
The Cast's source is already bool (minimal dtype), so retargeting that ONE cast f16->u8 costs
nothing extra and halves the Pad-input plane. opset<11 needs a Pad attr->input bump (+ ReduceSum
stays attr if opset stays <13). Reports cost, pad-input bytes, savings (half), and bump-need.
Rejects PHANTOMs (Pad input is a direct Concat/Mul/Sub/Einsum f16 plane, not a Cast-of-bool)."""
import onnx, glob, os, json, sys
from onnx import TensorProto as TP
sys.path.insert(0, "lab"); import scorer
IT = {TP.FLOAT: 4, TP.FLOAT16: 2, TP.UINT8: 1, TP.BOOL: 1, TP.INT32: 4, TP.INT64: 8}
BOOLISH = {TP.BOOL, TP.UINT8}
rows = []
for path in sorted(glob.glob("work/best/task*.onnx")):
    N = int(os.path.basename(path)[4:7])
    try:
        m = onnx.load(path); g = m.graph
    except Exception:
        continue
    opset = max([o.version for o in m.opset_import if o.domain in ("", "ai.onnx")] or [0])
    vi = {v.name: v for v in g.value_info}
    def dt_sh(nm):
        if nm in vi:
            tt = vi[nm].type.tensor_type
            return tt.elem_type, [d.dim_value for d in tt.shape.dim]
        return None, None
    prod = {o: nd for nd in g.node for o in nd.output}
    cons = {}
    for nd in g.node:
        for i in nd.input:
            cons.setdefault(i, []).append(nd)
    # node writing directly to output
    outnd = prod.get("output")
    if outnd is None or outnd.op_type != "Pad":
        continue
    padin = outnd.input[0]
    et, sh = dt_sh(padin)
    if et != TP.FLOAT16 or not sh:
        continue
    src = prod.get(padin)
    if src is None or src.op_type != "Cast":
        continue  # not a Cast-fed frame -> not the clean pattern
    cet, _ = dt_sh(src.input[0])
    clean = cet in BOOLISH
    # the f16 plane must feed ONLY the Pad (else demoting needs the f16 elsewhere -> not free)
    only_pad = all(c is outnd for c in cons.get(padin, []))
    nel = 1
    for d in sh: nel *= d
    save = nel * (IT[TP.FLOAT16] - IT[TP.UINT8])
    if clean and only_pad:
        try:
            cost = scorer.evaluate(onnx.load(path), json.load(open(f"neurogolf-2026/task{N:03d}.json")),
                                   run_examples=False).get("cost")
        except Exception:
            cost = "?"
        rows.append((N, cost, opset, padin, sh, save, opset < 11))
rows.sort(key=lambda r: -r[5])
print(f"{'task':>5} {'cost':>7} {'opset':>5} {'padin':>10} {'shape':>16} {'save_B':>7} bump")
for N, cost, opset, padin, sh, save, bump in rows:
    print(f"{N:5d} {str(cost):>7} {opset:5d} {padin:>10} {str(sh):>16} {save:7d} {'BUMP' if bump else '-'}")
print(f"\n{len(rows)} clean T27-pattern demote candidates "
      f"(potential sum save {sum(r[5] for r in rows)}B)")
