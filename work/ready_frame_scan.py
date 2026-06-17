"""Ready-frame scan: walk work/best/task*.onnx, find output-frame u8-demote candidates.
A candidate = a Pad node whose input[0] is f16 AND whose padded output feeds an Equal that
writes 'output' (or feeds 'output' directly), at opset>=11 (Pad input-form, no bump needed).
These are mechanically u8-demotable by generic_u8frame.py (Cast value->u8, Pad u8, Equal u8).
Reports opset + current cost so bump-needed (opset<11) vs ready (>=11) split is visible.
Ranks ready candidates by cost ASCENDING (low cost = most points per ~800B frame saved)."""
import onnx, glob, os, sys, json
from onnx import TensorProto as TP
sys.path.insert(0, "lab"); import scorer

def cost_of(path, task):
    try:
        r = scorer.evaluate(onnx.load(path), task, run_examples=False)
        return r.get("cost")
    except Exception:
        return None

ready, bump, other = [], [], []
for path in sorted(glob.glob("work/best/task*.onnx")):
    N = int(os.path.basename(path)[4:7])
    try:
        m = onnx.load(path); g = m.graph
    except Exception as e:
        continue
    ops = m.opset_import[0].version
    vi = {v.name: v for v in g.value_info}
    cons = {}
    for nd in g.node:
        for i in nd.input:
            cons.setdefault(i, []).append(nd)
    # find any f16 Pad whose output feeds Equal->output (or is 'output')
    hit = None
    for nd in g.node:
        if nd.op_type != "Pad" or not nd.input:
            continue
        di = nd.input[0]
        if di in vi and vi[di].type.tensor_type.elem_type == TP.FLOAT16:
            po = nd.output[0]
            tail = cons.get(po, [])
            feeds_eq_out = any(c.op_type == "Equal" and any(o == "output" for o in c.output) for c in tail)
            is_output = (po == "output")
            if feeds_eq_out or is_output:
                hit = (nd.name or po, di, po)
                break
    if hit is None:
        continue
    rec = {"N": N, "opset": ops, "pad": hit[0], "vp": hit[1], "po": hit[2]}
    if ops >= 11:
        ready.append(rec)
    else:
        bump.append(rec)

# attach costs only to the (small) candidate set
for rec in ready + bump:
    task = json.load(open(f"neurogolf-2026/task{rec['N']:03d}.json"))
    rec["cost"] = cost_of(f"work/best/task{rec['N']:03d}.onnx", task)

ready.sort(key=lambda r: (r["cost"] is None, r["cost"]))
bump.sort(key=lambda r: (r["cost"] is None, r["cost"]))
print(f"=== READY (opset>=11, f16 Pad->Equal->output, bump-free) : {len(ready)} ===")
for r in ready:
    print(f"  T{r['N']:3d} opset{r['opset']} cost={r['cost']} vp={r['vp']} po={r['po']}")
print(f"=== BUMP-NEEDED (opset<11, same shape but needs opset->14 + node rewrites) : {len(bump)} ===")
for r in bump:
    print(f"  T{r['N']:3d} opset{r['opset']} cost={r['cost']} vp={r['vp']} po={r['po']}")
