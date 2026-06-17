"""Structural (NON-dtype) waste scan over work/best/*.onnx.

The scorer charges EVERY named node output its full static shape*itemsize
(lab/scorer.py: tensor_names = node outputs U value_info keys; only "input"/
"output" are free). So a tensor that is COMPUTED-BUT-UNUSED still costs memory.
Removing it cannot change the graph output => byte-identical => hidden-safe even
on WALL tasks. This finds three such wastes, none of them dtype rewrites:

(A) DEAD subgraphs  -- nodes not backward-reachable from "output". Pure free drop.
(B) IDENTITY nodes  -- output charged, does nothing. Rewire consumers, drop it.
(C) Fusible chains  -- Reshape->Reshape / Transpose->Transpose / Squeeze<->Unsqueeze
    / Cast->Cast where the 1st output feeds ONLY the 2nd: fuse to one op, drop the
    intermediate's charged bytes. (Cast->Cast flagged only; fusion needs dtype care.)

Reports recoverable bytes per net, ranked. Read-only.
"""
import onnx, glob, os
import numpy as np


def elem_bytes(vi):
    if vi is None:
        return None
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return None
    n = 1
    for d in tt.shape.dim:
        if not d.HasField("dim_value") or d.dim_value <= 0:
            return None
        n *= d.dim_value
    try:
        npd = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
    except Exception:
        return None
    return int(n * np.dtype(npd).itemsize)


def scan(path):
    m = onnx.load(path)
    g = m.graph
    vi = {v.name: v for v in g.value_info}
    producer = {}
    for nd in g.node:
        for o in nd.output:
            if o:
                producer[o] = nd
    # consumers per tensor
    consumers = {}
    for nd in g.node:
        for i in nd.input:
            if i:
                consumers.setdefault(i, []).append(nd)

    # (A) backward reachability from graph outputs
    live = {o.name for o in g.output}
    stack = list(live)
    live_node = set()
    while stack:
        t = stack.pop()
        nd = producer.get(t)
        if nd is None or id(nd) in live_node:
            continue
        live_node.add(id(nd))
        for i in nd.input:
            if i and i not in live:
                live.add(i)
                stack.append(i)
    dead = []
    for nd in g.node:
        if id(nd) not in live_node:
            for o in nd.output:
                if o and o != "output":
                    dead.append((o, nd.op_type, elem_bytes(vi.get(o))))

    # (B) Identity nodes (live ones; dead ones already counted)
    idents = []
    for nd in g.node:
        if nd.op_type == "Identity" and id(nd) in live_node:
            o = nd.output[0]
            if o and o != "output":
                idents.append((o, elem_bytes(vi.get(o))))

    # (C) fusible consecutive chains: out feeds exactly ONE consumer of fusible type
    FUSE = {("Reshape", "Reshape"), ("Transpose", "Transpose"),
            ("Squeeze", "Unsqueeze"), ("Unsqueeze", "Squeeze"),
            ("Cast", "Cast"), ("Flatten", "Reshape")}
    fusible = []
    for nd in g.node:
        if id(nd) not in live_node:
            continue
        o = nd.output[0] if nd.output else ""
        if not o or o == "output":
            continue
        cs = consumers.get(o, [])
        if len(cs) == 1 and (nd.op_type, cs[0].op_type) in FUSE:
            fusible.append((o, f"{nd.op_type}->{cs[0].op_type}", elem_bytes(vi.get(o))))
    return dead, idents, fusible


if __name__ == "__main__":
    rows = []
    for p in sorted(glob.glob("work/best/*.onnx")):
        try:
            dead, idents, fusible = scan(p)
        except Exception as e:
            print("ERR", os.path.basename(p), e)
            continue
        rec = (sum(b or 0 for _, _, b in dead)
               + sum(b or 0 for _, b in idents)
               + sum(b or 0 for _, _, b in fusible))
        if dead or idents or fusible:
            rows.append((rec, os.path.basename(p), dead, idents, fusible))
    rows.sort(reverse=True)
    for rec, name, dead, idents, fusible in rows:
        print(f"\n=== {name}  recoverable~{rec}B ===")
        if dead:
            print("  DEAD:", dead)
        if idents:
            print("  IDENTITY:", idents)
        if fusible:
            print("  FUSIBLE:", fusible)
    print(f"\n--- {len(rows)} nets with structural waste ---")
