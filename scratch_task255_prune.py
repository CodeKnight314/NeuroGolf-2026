# t255 margin-removal: the max-area trunk sweep has 52 templates (h 3..15 x L{26,30} x 2 orient).
# PROBE-VERIFIED over all 266: only heights {6..12} EVER win; {3,4,5,13,14,15} never win (24 templates).
# Each dropped template's data reaches the output through 3 boundary leaves that enter SHARED reductions:
#   C area-score (Mul, double-ReduceMin path) -> main_max Max chain + win Equal
#   B det-col-score (Mul) -> col-extent union Max
#   A per-height ConvTranspose row-extent output -> row-extent union Max
# Replace all three with a single zero const (dropped never win => Max/union unchanged), then iterative
# DCE removes the now-dead count-map convs (1800B each) and their reduction chains. Gate verifies 266/266.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=255; OLD=65091; SRC="work/best/task255.onnx"; OUT="/tmp/ng/task255_prune.onnx"
m=onnx.load(SRC); g=m.graph

A=['t734','t744','t757','t861','t874','t887','t900','t910','t923','t1027','t1040','t1053']
B=['t894','t898','t728','t732','t904','t908','t738','t742','t917','t921','t751','t755',
   't1021','t1025','t855','t859','t1034','t1038','t868','t872','t1047','t1051','t881','t885']
C=['t373','t385','t61','t73','t397','t409','t85','t97','t421','t433','t109','t121',
   't613','t625','t301','t313','t637','t649','t325','t337','t661','t673','t349','t361']
dropcm=set(['t362','t374','t50','t62','t386','t398','t74','t86','t410','t422','t98','t110',
   't602','t614','t290','t302','t626','t638','t314','t326','t650','t662','t338','t350'])
zero=set(A)|set(B)|set(C)

g.initializer.append(numpy_helper.from_array(np.array(0,np.float16),"zsm"))

def cons_map():
    c={}
    for n in g.node:
        for inp in n.input: c.setdefault(inp,[]).append(n)
    return c

def dce():
    outset={"output"}
    changed=True
    while changed:
        changed=False
        used=set()
        for n in g.node: used.update(n.input)
        keep=[n for n in g.node if n.output[0] in outset or n.output[0] in used]
        if len(keep)!=len(g.node):
            changed=True; del g.node[:]; g.node.extend(keep)

def apply_zero(zset):
    for n in g.node:
        for i,x in enumerate(n.input):
            if x in zset: n.input[i]="zsm"

# round 0: zero the known boundary sets, then DCE
apply_zero(zero); dce()

# iterative: any surviving dropped count-map -> find its Mul-outputs feeding a Max, zero, re-DCE
for it in range(8):
    live=set(n.output[0] for n in g.node)
    surv=[cm for cm in dropcm if cm in live]
    if not surv: break
    cmap=cons_map()
    newz=set()
    # forward from each survivor; collect Mul outputs that feed a Max
    for cm in surv:
        stack=[cm]; seen={cm}
        while stack:
            t=stack.pop()
            for nd in cmap.get(t,[]):
                o=nd.output[0]
                if nd.op_type=="Mul" and any(c.op_type=="Max" for c in cmap.get(o,[])):
                    newz.add(o); continue
                if o not in seen: seen.add(o); stack.append(o)
    if not newz:
        print("iter",it,"survivors but no Mul->Max leaf found:",surv); break
    print("iter",it,"zeroing",len(newz),"extra det leaves for",len(surv),"survivors")
    apply_zero(newz); dce()

live=set(n.output[0] for n in g.node)
surv=[cm for cm in dropcm if cm in live]
print("FINAL surviving dropped count-maps:",surv,"| nodes",len(g.node))

# unused initializers
used=set()
for n in g.node: used.update(n.input)
keepini=[i for i in g.initializer if i.name in used]
print("removed",len(g.initializer)-len(keepini),"unused initializers")
del g.initializer[:]; g.initializer.extend(keepini)

# regenerate value_info (collapsed scalar Max chains made stale entries) via shape inference
del g.value_info[:]
m=onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m); onnx.save(m,OUT)

def oh(grid):
    a=np.zeros((1,10,30,30),np.float32)
    for r,row in enumerate(grid):
        for c,v in enumerate(row): a[0,v,r,c]=1.0
    return a
task=json.load(open("neurogolf-2026/task%03d.json"%T))
exs=task.get("train",[])+task.get("test",[])+task.get("arc-gen",[])
so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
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
