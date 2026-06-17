# Per-tensor memory breakdown for a gated net, using the SAME accounting as lab/scorer.py
# (max of shape-inferred and profiler-observed shape). Keeps ORIGINAL tensor names.
import sys, os, json, math, tempfile
import numpy as np, onnx, onnxruntime
sys.path.insert(0, "lab")

def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x

def breakdown(tid, topn=18):
    path = f"work/best/task{tid:03d}.onnx"
    m = onnx.load(path)
    # make node names match the profiler trace without renaming tensors
    for nd in m.graph.node:
        if nd.output and nd.output[0]:
            nd.name = nd.output[0]
    # a real example input (all-zero dummy errors on some tasks)
    t = json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
    ex = (t.get("train") or t.get("test"))[0]
    x = onehot(ex["input"])
    opt = onnxruntime.SessionOptions()
    opt.log_severity_level = 4
    opt.enable_profiling = True
    opt.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = 1; opt.inter_op_num_threads = 1
    tmp = tempfile.mkdtemp(prefix="memprof_")
    opt.profile_file_prefix = os.path.join(tmp, "prof")
    sess = onnxruntime.InferenceSession(m.SerializeToString(), opt)
    iname = sess.get_inputs()[0].name
    sess.run(None, {iname: x})
    trace_path = sess.end_profiling()

    g = onnx.shape_inference.infer_shapes(m, strict_mode=True).graph
    node_outputs = {nd.name: list(nd.output) for nd in g.node}
    tmap = {it.name: it for it in list(g.input) + list(g.value_info) + list(g.output)}
    mem, dt, shp = {}, {}, {}
    for name, it in tmap.items():
        if name in ("input", "output"): continue
        tt = it.type.tensor_type
        if not tt.HasField("shape"): continue
        dims = [d.dim_value for d in tt.shape.dim]
        if any(d <= 0 for d in dims): continue
        npd = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
        ne = int(np.prod(dims)) if dims else 1
        mem[name] = ne * np.dtype(npd).itemsize
        dt[name] = np.dtype(npd).name; shp[name] = dims
    # refine with profiler-observed shapes (max)
    for ev in json.load(open(trace_path)):
        if ev.get("cat") != "Node" or "args" not in ev: continue
        a = ev["args"]
        if "output_type_shape" not in a: continue
        nn = ev.get("name", "").replace("_kernel_time", "")
        if nn not in node_outputs: continue
        for i, sd in enumerate(a["output_type_shape"]):
            if i >= len(node_outputs[nn]): continue
            on = node_outputs[nn][i]
            if on not in mem: continue
            isz = np.dtype(dt[on]).itemsize
            obs = isz * sum(math.prod(dv) for dv in sd.values())
            if obs > mem[on]:
                mem[on] = obs
                # capture observed shape for display
                for dv in sd.values():
                    if math.prod(dv) * isz == obs: shp[on] = dv
    total = sum(mem.values())
    print(f"\n=== task{tid:03d}  total_mem={total}  (cost in costs.json includes +params)")
    items = sorted(mem.items(), key=lambda kv: -kv[1])
    # group by dtype
    bydt = {}
    for n, b in mem.items(): bydt[dt[n]] = bydt.get(dt[n], 0) + b
    print("  by dtype:", {k: v for k, v in sorted(bydt.items(), key=lambda kv: -kv[1])})
    print(f"  top {topn} tensors:")
    for n, b in items[:topn]:
        print(f"    {b:>7}  {dt[n]:>7} {str(shp[n]):>18}  {n}")
    print(f"  (#named tensors with mem: {len(mem)})")

if __name__ == "__main__":
    for tid in [int(a) for a in sys.argv[1:]]:
        try: breakdown(tid)
        except Exception as e: print(f"task{tid:03d}: ERROR {e}")
