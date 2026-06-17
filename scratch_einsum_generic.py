# Generic full-span-Conv -> Einsum-selector golf. For each (weight, conv_output, axis):
# replace Conv(input, W[1,10,1,30 or 30,1]) with Einsum('nchw,c->nh|nw', input, W[0,:,0,0])
# + Reshape to the ORIGINAL conv-output name/shape, so ALL downstream stays byte-identical.
# Usage: python3 scratch_einsum_generic.py <T> <OLD> <conv1@w@h> [conv2@w@w] ...
#   each arg: convOutputName@weightInitName@axis   (axis in {h,w})
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=int(sys.argv[1]); OLD=int(sys.argv[2]); specs=[a.split("@") for a in sys.argv[3:]]
SRC="work/best/task%03d.onnx"%T; OUT="/tmp/ng/task%03d_einsumg.onnx"%T
m=onnx.load(SRC); g=m.graph
for o in m.opset_import:
    if o.domain in ("","ai.onnx") and o.version<12: o.version=12
d={i.name:numpy_helper.to_array(i) for i in g.initializer}

dropn={s[0] for s in specs}; dropw={s[1] for s in specs}
keep=[n for n in g.node if n.output[0] not in dropn]
del g.node[:]; g.node.extend(keep)
keepini=[i for i in g.initializer if i.name not in dropw]
del g.initializer[:]; g.initializer.extend(keepini)
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
if not any(i.name=="sh_r4" for i in g.initializer):
    g.initializer.append(numpy_helper.from_array(np.array([1,1,30,1],np.int64),"sh_r4"))
    g.initializer.append(numpy_helper.from_array(np.array([1,1,1,30],np.int64),"sh_c4"))
newhead=[]
for out,w,ax in specs:
    sel=d[w][0,:,0,0].astype(np.float32)
    selnm="selg_"+out; tmp="tmpg_"+out
    g.initializer.append(numpy_helper.from_array(sel,selnm))
    eq="nchw,c->nh" if ax=="h" else "nchw,c->nw"
    shp="sh_r4" if ax=="h" else "sh_c4"
    newhead.append(helper.make_node("Einsum",["input",selnm],[tmp],equation=eq))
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
    print("T%d exact %d/%d first bad %s"%(T,ok,len(exs),bad[:6]))
    if ok==len(exs):
        rr=scorer.evaluate(onnx.load(OUT),task,run_examples=True); c=rr.get("cost")
        print("cost",c,"ready",rr.get("ready"),("| %d -> +%.4f"%(OLD,math.log(OLD)-math.log(c))) if c else "")
except Exception as e:
    import traceback; traceback.print_exc(); print("RUN FAILED:",str(e)[:300])
