"""task366 deepening (WALL, 89360) — lever Q u8-bincount on the 3 big f32 histograms.

The net has three STRUCTURALLY IDENTICAL bincount chains:
    ScatterND(zerosV[321] f32, resXXX i64, ones32u[32] f32, reduction=add) -> scaXXX (f32 [321])
    Gather(scaXXX, ar289i)                                                  -> gatXXX (f32 [289])
    Cast(gatXXX -> f16)                                                     -> casXXX  (feeds an Equal)
ones32u is 32 ones, so each bin sums AT MOST 32 -> counts <= 32 << 255 -> u8-safe. zerosV & ones32u
are shared by ONLY these 3 scatters (verified). The scaXXX/gatXXX have NO static value_info (the
scorer profiles their runtime dtype), so retyping just the two shared inits f32->u8 propagates u8
through scatter->gather automatically; the existing Cast(->f16) absorbs the u8 input byte-identically
(value <= 32 « 2048). Drops 3x[321] + 3x[289] f32 -> u8 (1284+1156 -> 321+289 each).

NOT touched: sca46/sca51 use zeros11 base + ones289 updates (289 ones -> a bin could reach 289 > 255,
u8 OVERFLOW) and are [11]-tiny anyway; con1=Conv(input,wcol) / red5=ReduceMax(input) are f32
input-readers (reader-walled). Predicted 89360 -> 83870 (+~0.064). Function-preserving = hidden-safe
on the WALL.
"""
import onnx, numpy as np, sys, json, os
from onnx import helper as H, numpy_helper as NH, TensorProto as TP

SRC = "work/best/task366.onnx"; OUT = "/tmp/ng/task366_u8bincount.onnx"
m = onnx.load(SRC); g = m.graph
I = {t.name: NH.to_array(t) for t in g.initializer}

# ---- verify the two shared inits ----
assert I["zerosV"].dtype == np.float32 and I["zerosV"].shape == (321,) and np.ptp(I["zerosV"]) == 0 and I["zerosV"][0] == 0
assert I["ones32u"].dtype == np.float32 and I["ones32u"].shape == (32,) and np.all(I["ones32u"] == 1.0)

# ---- verify zerosV & ones32u are used ONLY by the 3 big add-scatters (as base / updates) ----
big = {"sca354", "sca433", "sca509"}
zc = [nd for nd in g.node if "zerosV" in nd.input]
oc = [nd for nd in g.node if "ones32u" in nd.input]
assert {nd.output[0] for nd in zc} == big, ("zerosV consumers", [nd.output[0] for nd in zc])
assert {nd.output[0] for nd in oc} == big, ("ones32u consumers", [nd.output[0] for nd in oc])
for nd in zc:
    assert nd.op_type == "ScatterND" and nd.input[0] == "zerosV" and nd.input[2] == "ones32u"
    assert any(a.name == "reduction" and a.s == b"add" for a in nd.attribute)
# each count's sole consumer is a Cast->f16 (so u8 propagation is byte-safe)
cons = {}
for nd in g.node:
    for i in nd.input: cons.setdefault(i, []).append(nd)
for hist, cnt in [("sca354", "gat355"), ("sca433", "gat434"), ("sca509", "gat510")]:
    assert [c.op_type for c in cons[hist]] == ["Gather"]
    cc = cons[cnt]; assert len(cc) == 1 and cc[0].op_type == "Cast"
    assert [a.i for a in cc[0].attribute if a.name == "to"] == [TP.FLOAT16]
print("structure verified: 2 shared inits feed exactly the 3 add-bincounts; counts<=32; sole consumer=Cast->f16")

# ---- retype zerosV / ones32u f32 -> u8 (propagates u8 through scatter->gather at runtime) ----
g.initializer.remove(next(t for t in g.initializer if t.name == "zerosV"))
g.initializer.remove(next(t for t in g.initializer if t.name == "ones32u"))
g.initializer.append(NH.from_array(np.zeros(321, np.uint8), "zerosV"))
g.initializer.append(NH.from_array(np.ones(32, np.uint8), "ones32u"))

# ---- declare static value_info u8 for the 6 now-u8 tensors (was NOVI -> profiler; pin it u8) ----
for nm, shp in [("sca354", [321]), ("sca433", [321]), ("sca509", [321]),
                ("gat355", [289]), ("gat434", [289]), ("gat510", [289])]:
    g.value_info.append(H.make_tensor_value_info(nm, TP.UINT8, shp))

onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); onnx.save(m, OUT)
print("saved", OUT, "nodes", len(g.node), "inits", len(g.initializer))

# ---- verify byte-identical + cost via scorer.evaluate (task366 grids up to 34 wide -> NO manual onehot) ----
sys.path.insert(0, "lab"); import scorer as SC
task = json.load(open("neurogolf-2026/task366.json"))
res_new = SC.evaluate(m, task, run_examples=True)
res_old = SC.evaluate(onnx.load(SRC), task, run_examples=True)
print("OLD cost", res_old.get("cost"), "ready", res_old.get("ready"))
print("NEW cost", res_new.get("cost"), "points", res_new.get("points"), "ready", res_new.get("ready"))
