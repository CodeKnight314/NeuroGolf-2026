"""task161 PARTIAL f16 — f16 the morphology TAIL (t62/t63/t64/t65/t65_p, 11600B) which is
downstream of SMALL inputs (t58-61). Keep input-coupling t22-27 f32 (casting adds planes off the
free f32 input) and the tiny score/CumSum chain f32 (t36/t38/t44 hit a 10000 sentinel >2048 =
f16-unsafe, but they're 36B each). Values on the tail are 0..100 ints => f16-exact. Boundary:
Cast t58/t59/t60/t61 -> f16; split dual-use consts i0/i_cval100/i66 to f16 copies."""
import json, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

def build():
    m = onnx.load("work/best/task161.onnx")
    g = m.graph
    F16 = {"t62","t63","t64","t65","t65_p"}
    # retype the 5 big tail tensors to f16 in value_info
    for vi in g.value_info:
        if vi.name in F16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    inits = {i.name: i for i in g.initializer}
    # split dual-use float consts to f16 copies
    def f16copy(name):
        a = numpy_helper.to_array(inits[name]).astype(np.float16)
        nm = name + "_h"
        g.initializer.append(numpy_helper.from_array(a, nm)); return nm
    i0h = f16copy("i0")            # used by t63=Add(t62,i0) [f16] AND t43=Min(t42,i0) [f32]
    icvh = f16copy("i_cval100")    # Pad cval for t65_p
    i66h = f16copy("i66")          # palette for output Equal(t65_p, i66)
    # insert boundary casts t58/t59/t60/t61 -> f16
    casts = []
    for t in ["t58","t59","t60","t61"]:
        casts.append(helper.make_node("Cast",[t],[t+"h"],to=TensorProto.FLOAT16))
    # rewire consumers
    for nd in g.node:
        if nd.output[0]=="t62":      # Max(t58,t59)
            nd.input[0]="t58h"; nd.input[1]="t59h"
        elif nd.output[0]=="t63":    # Add(t62,i0)
            nd.input[1]=i0h
        elif nd.output[0]=="t64":    # Mul(t60,t61)
            nd.input[0]="t60h"; nd.input[1]="t61h"
        elif nd.output[0]=="t65_p":  # Pad(t65,i68,i_cval100)
            nd.input[2]=icvh
        elif nd.output[0]=="output": # Equal(t65_p,i66)
            nd.input[1]=i66h
    # place casts right before t62/t64 (append; ORT topo-sorts by data dep, but keep order safe:
    # insert each cast just before its first consumer index)
    nodes = list(g.node)
    # simplest: prepend casts (their inputs t58-61 are produced earlier; we must insert AFTER producers)
    # find max producer index among t58..t61 and insert after
    prod_idx = {}
    for i,nd in enumerate(nodes):
        for o in nd.output: prod_idx[o]=i
    insert_at = max(prod_idx[t] for t in ["t58","t59","t60","t61"]) + 1
    for c in reversed(casts):
        nodes.insert(insert_at, c)
    g.ClearField("node"); g.node.extend(nodes)
    # value_info for the cast outputs
    vit = {vi.name: vi for vi in g.value_info}
    for t,sh in [("t58",[1,1,20,1]),("t59",[1,1,1,25]),("t60",[1,1,20,1]),("t61",[1,1,1,25])]:
        g.value_info.append(helper.make_tensor_value_info(t+"h", TensorProto.FLOAT16, sh))
    return m

def onehot(grid):
    a=np.asarray(grid); H,W=a.shape; x=np.zeros((1,10,30,30),np.float32)
    for r in range(min(H,30)):
        for c in range(min(W,30)): x[0,a[r,c],r,c]=1.0
    return x

def main():
    m=build(); onnx.checker.check_model(m)
    out="/tmp/ng/task161_f16tail.onnx"; onnx.save(m,out)
    import onnxruntime as ort
    sess=ort.InferenceSession(out,providers=["CPUExecutionProvider"])
    t=json.load(open("neurogolf-2026/task161.json"))
    exs=t["train"]+t["test"]+t.get("arc-gen",[]); bad=ev=0
    for ex in exs:
        gi=np.asarray(ex["input"]); go=np.asarray(ex["output"])
        if max(go.shape)>30: continue
        ev+=1
        y=sess.run(None,{"input":onehot(gi)})[0]
        if not np.array_equal(y>0,onehot(go)>0): bad+=1
    print(f"task161 byte-exact: {ev-bad}/{ev}")
    if bad: print("  MISMATCH"); sys.exit(1)
    sys.path.insert(0,"lab"); import scorer
    r=scorer.evaluate(m,t,run_examples=True)
    print(f"  cost={r.get('cost')} points={r.get('points'):.3f} ready={r.get('ready')} (was 21508)")

if __name__=="__main__": main()
