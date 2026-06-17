# t118 tail rebuild: keep the fitted enclosure detector (-> Fh fill mask, f16, exactly {0,1}),
# replace the wasteful 6-plane f32 tail (3 input Gathers C0/C2/C5 + F + fb5 + c5m + Concat, ~21600B)
# with a V1-domain value plane: V=color+1 (out-of-grid=0, so NO occupancy mask), fill color-5 cells
# (value 6) inside F to color 8 (value 9) via +3*F*is6, then Equal(palette[1..10])->output (free).
# Rule (palette {0,2,5}->{0,2,5,8}): cells of color 5 inside the F-enclosed region recolor to 8.
import numpy as np, onnx, json, sys, math
from onnx import TensorProto as TP, helper, numpy_helper, shape_inference
import onnxruntime as ort
sys.path.insert(0,"lab"); import scorer
T=118; OLD=48453; SRC="work/best/task118.onnx"; OUT="/tmp/ng/task118_valtail.onnx"
H16=TP.FLOAT16; FT=TP.FLOAT
m=onnx.load(SRC); g=m.graph

# --- strip the tail: nodes producing F, C5, fb5, c5m, C0, C2, and the Concat (output) ---
drop_outs={"F","C5","fb5","c5m","C0","C2","output"}
keepnodes=[n for n in g.node if n.output[0] not in drop_outs]
del g.node[:]; g.node.extend(keepnodes)
# drop their value_info + now-unused tail inits (i0,i2,i5,Z) ; keep detector inits
keepvi=[v for v in g.value_info if v.name not in drop_outs]
del g.value_info[:]; g.value_info.extend(keepvi)
deadinit={"i0","i2","i5","Z"}
keepini=[i for i in g.initializer if i.name not in deadinit]
del g.initializer[:]; g.initializer.extend(keepini)
# remove old graph output
del g.output[:]
g.output.append(helper.make_tensor_value_info("output",TP.BOOL,[1,10,30,30]))

def ini(a,dt,nm): g.initializer.append(numpy_helper.from_array(np.asarray(a,dt),nm))
def vi(nm,shp,tp): g.value_info.append(helper.make_tensor_value_info(nm,tp,shp))
def n(op,i,o,shp,tp,**kw):
    g.node.append(helper.make_node(op,i,[o],**kw));
    if o!="output": vi(o,shp,tp)

# value plane: Conv(input, [1..10] as [1,10,1,1]) -> in-grid color+1, out-of-grid 0 (f32 input-read)
ini(np.arange(1,11).reshape(1,10,1,1),np.float32,"valW")
ini(np.float16(6.0),np.float16,"c6h"); ini(np.float16(3.0),np.float16,"c3h")
ini(np.arange(1,11).reshape(1,10,1,1).astype(np.float16),np.float16,"palh")
n("Conv",["input","valW"],"Vb",[1,1,30,30],FT)
n("Cast",["Vb"],"VbH",[1,1,30,30],H16,to=H16)
n("Equal",["VbH","c6h"],"is6",[1,1,30,30],TP.BOOL)        # color-5 cells (value 6)
n("Cast",["is6"],"is6f",[1,1,30,30],H16,to=H16)
n("Mul",["Fh","is6f"],"fm",[1,1,30,30],H16)               # fill AND color-5
n("Mul",["fm","c3h"],"d3",[1,1,30,30],H16)                # +3 -> value 6 becomes 9 (color 8)
n("Add",["VbH","d3"],"V",[1,1,30,30],H16)
n("Equal",["V","palh"],"output",None,TP.BOOL)             # free (writes to output)

m=shape_inference.infer_shapes(m); onnx.checker.check_model(m); onnx.save(m,OUT)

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
