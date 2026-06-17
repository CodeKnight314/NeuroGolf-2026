# t303 head golf: FOUR full-span Convs (w_fig_r/w_tot_r [1,10,1,30], w_fig_c/w_tot_c
# [1,10,30,1]) = 1200 params, each a channel-weighted axis-sum. Replace with [10]-param
# Einsum selectors, then Reshape back to the original 4D conv-output shape so ALL
# downstream (Less/Greater/And/Or/Where) stays byte-identical. opset 10 -> 12 (Einsum).
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=303; OLD=4571; SRC="work/best/task303.onnx"; OUT="/tmp/ng/task303_einsum.onnx"
m=onnx.load(SRC); g=m.graph
# bump opset to 12 for Einsum (all other ops are version-stable)
for o in m.opset_import:
    if o.domain in ("","ai.onnx"): o.version=12
d={i.name:numpy_helper.to_array(i) for i in g.initializer}

specs=[  # (conv_weight, conv_output, equation, out_shape)
 ("w_fig_r","figocc_r","nchw,c->nh",[1,1,30,1]),
 ("w_tot_r","total_r", "nchw,c->nh",[1,1,30,1]),
 ("w_fig_c","figocc_c","nchw,c->nw",[1,1,1,30]),
 ("w_tot_c","total_c", "nchw,c->nw",[1,1,1,30]),
]
dropw={s[0] for s in specs}; dropn={s[1] for s in specs}
keep=[n for n in g.node if n.output[0] not in dropn]
del g.node[:]; g.node.extend(keep)
keepini=[i for i in g.initializer if i.name not in dropw]
del g.initializer[:]; g.initializer.extend(keepini)
# keep all value_info (conv-output shapes unchanged); just add tmp shapes
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
g.initializer.append(numpy_helper.from_array(np.array([1,1,30,1],np.int64),"sh_r"))
g.initializer.append(numpy_helper.from_array(np.array([1,1,1,30],np.int64),"sh_c"))
newhead=[]
for w,out,eq,oshp in specs:
    sel=d[w][0,:,0,0].astype(np.float32)
    selnm="sel_"+out; tmp="tmp_"+out
    g.initializer.append(numpy_helper.from_array(sel,selnm))
    newhead.append(helper.make_node("Einsum",["input",selnm],[tmp],equation=eq))
    shp="sh_r" if oshp[2]==30 else "sh_c"
    newhead.append(helper.make_node("Reshape",[tmp,shp],[out]))
    vi(tmp,[1,30],TP.FLOAT)
for i,nd in enumerate(newhead): g.node.insert(i,nd)

onnx.checker.check_model(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
try:
    s=ort.InferenceSession(OUT,so,providers=["CPUExecutionProvider"])
    ok=0; bad=[]
    for i,e in enumerate(exs):
        r=s.run(["output"],{"input":oh(e["input"])})[0]>0.0
        if np.array_equal(r,oh(e["output"])>0.0): ok+=1
        else: bad.append(i)
    print("exact %d/%d first bad %s"%(ok,len(exs),bad[:6]))
    if ok==len(exs):
        rr=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=rr.get("cost")
        print("cost",c,"ready",rr.get("ready"),("| %d -> +%.4f"%(OLD,math.log(OLD)-math.log(c))) if c else "")
except Exception as e:
    import traceback; traceback.print_exc(); print("RUN FAILED:",str(e)[:300])
