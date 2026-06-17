"""Find the T296 anti-pattern: fat [1,10,h,w] f32/f16 channel-crops that feed a channel-
collapsing op (ArgMax / ReduceSum over axis1 / Einsum / Conv 1x1). Such a plane pays
10*h*w*itemsize bytes for channels it immediately collapses to one value -> replaceable by a
single Einsum value plane (sum_c c*onehot) at ~h*w*4 bytes. Reports total collapsible bytes
per net (the rough headroom), ranked descending."""
import onnx, glob, os, json, sys
from onnx import TensorProto as TP
sys.path.insert(0, "lab"); import scorer
IT = {TP.FLOAT: 4, TP.FLOAT16: 2, TP.UINT8: 1, TP.BOOL: 1, TP.INT32: 4, TP.INT64: 8}
COLLAPSE = {"ArgMax", "ReduceSum", "Einsum", "Conv", "ReduceMax"}
rows = []
for path in sorted(glob.glob("work/best/task*.onnx")):
    N = int(os.path.basename(path)[4:7])
    try:
        m = onnx.load(path); g = m.graph
    except Exception:
        continue
    vi = {v.name: v for v in g.value_info}
    cons = {}
    for nd in g.node:
        for i in nd.input:
            cons.setdefault(i, []).append(nd)
    fat = []
    for v in g.value_info:
        tt = v.type.tensor_type
        sh = [d.dim_value for d in tt.shape.dim]
        if len(sh) == 4 and sh[0] == 1 and sh[1] == 10 and (sh[2] < 30 or sh[3] < 30) and sh[2] > 0 and sh[3] > 0:
            if tt.elem_type in (TP.FLOAT, TP.FLOAT16):
                feeds = [c.op_type for c in cons.get(v.name, [])]
                if any(f in COLLAPSE for f in feeds):
                    nel = sh[1] * sh[2] * sh[3]
                    fat.append((v.name, sh, IT[tt.elem_type], nel * IT[tt.elem_type], feeds))
    if fat:
        tot = sum(f[3] for f in fat)
        rows.append((N, tot, fat))
rows.sort(key=lambda r: -r[1])
for N, tot, fat in rows:
    task = json.load(open(f"neurogolf-2026/task{N:03d}.json"))
    try:
        cost = scorer.evaluate(onnx.load(f"work/best/task{N:03d}.onnx"), task, run_examples=False).get("cost")
    except Exception:
        cost = "?"
    print(f"T{N:3d} cost={cost} collapsible_chan_bytes={tot} : " +
          ", ".join(f"{nm}{sh}x{it}B->{'/'.join(set(fd))}" for nm, sh, it, b, fd in fat))
