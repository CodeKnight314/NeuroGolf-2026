# Crop-opportunity scanner: find nets computing on spatial planes larger than their grid needs.
# For each big net, profile per-tensor bytes (scorer accounting), find tensors whose last-2 spatial
# dims exceed the actual grid max, and estimate bytes recoverable by cropping spatial -> gridmax.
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

def profile(tid):
    path = f"work/best/task{tid:03d}.onnx"
    if not os.path.exists(path): return None
    m = onnx.load(path)
    for nd in m.graph.node:
        if nd.output and nd.output[0]: nd.name = nd.output[0]
    t = json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
    exs = t.get("train") or t.get("test")
    ex = exs[0]
    x = onehot(ex["input"])
    opt = onnxruntime.SessionOptions()
    opt.log_severity_level = 4; opt.enable_profiling = True
    opt.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = 1; opt.inter_op_num_threads = 1
    tmp = tempfile.mkdtemp(prefix="cs_"); opt.profile_file_prefix = os.path.join(tmp, "p")
    sess = onnxruntime.InferenceSession(m.SerializeToString(), opt)
    sess.run(None, {sess.get_inputs()[0].name: x})
    trace = sess.end_profiling()
    g = onnx.shape_inference.infer_shapes(m, strict_mode=True).graph
    nout = {nd.name: list(nd.output) for nd in g.node}
    tmap = {it.name: it for it in list(g.input)+list(g.value_info)+list(g.output)}
    mem, dt, shp = {}, {}, {}
    for name, it in tmap.items():
        if name in ("input","output"): continue
        tt = it.type.tensor_type
        if not tt.HasField("shape"): continue
        dims=[d.dim_value for d in tt.shape.dim]
        if any(d<=0 for d in dims): continue
        npd=onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
        mem[name]=int(np.prod(dims))*np.dtype(npd).itemsize; dt[name]=np.dtype(npd).itemsize; shp[name]=dims
    for ev in json.load(open(trace)):
        if ev.get("cat")!="Node" or "args" not in ev: continue
        a=ev["args"]
        if "output_type_shape" not in a: continue
        nn=ev.get("name","").replace("_kernel_time","")
        if nn not in nout: continue
        for i,sd in enumerate(a["output_type_shape"]):
            if i>=len(nout[nn]): continue
            on=nout[nn][i]
            if on not in mem: continue
            for dv in sd.values():
                b=dt[on]*math.prod(dv)
                if b>mem[on]: mem[on]=b; shp[on]=dv
    return mem, dt, shp

def gridmax(tid):
    t=json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
    exs=t["train"]+t["test"]+t.get("arc-gen",[])
    g=0; ofix=set()
    for e in exs:
        g=max(g,len(e["input"]),len(e["input"][0]),len(e["output"]),len(e["output"][0]))
        ofix.add((len(e["output"]),len(e["output"][0])))
    return g, (len(ofix)==1)

def main():
    costs=json.load(open("work/costs.json"))
    cand=[]
    for tid,info in costs.items():
        c=info.get("cost") or 0
        if c<8000: continue
        tid=int(tid)
        try:
            gm,ofix=gridmax(tid); res=profile(tid)
            if res is None: continue
            mem,dt,shp=res
            recover=0; nbig=0
            for n,b in mem.items():
                d=shp[n]
                if len(d)>=2:
                    sp=max(d[-1],d[-2])
                    if sp>gm+1:  # spatial plane bigger than the grid needs
                        recover += b*(1-(min(gm,sp)/sp)**2); nbig+=1
            cand.append((tid,c,gm,ofix,int(recover),nbig))
        except Exception as e:
            cand.append((tid,c,-1,False,0,0))
    cand.sort(key=lambda r:-r[4])
    print(f"{'task':>5} {'cost':>7} {'grid':>4} {'ofix':>4} {'recover~':>8} {'nbig':>4}")
    for tid,c,gm,ofix,rec,nb in cand[:30]:
        if rec>500:
            print(f"{tid:>5} {c:>7} {gm:>4} {str(ofix):>5} {rec:>8} {nb:>4}")

if __name__=="__main__": main()
