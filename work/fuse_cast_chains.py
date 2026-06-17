"""Fuse redundant bool->u8->f16 Cast chains (function-preserving, hidden-safe).

A prior tool left interior `<bool> --Cast(UINT8)--> tX --Cast(FLOAT16)--> ...` chains
(the u8 tensors are named ng_c_* / _v_*). Since bool is always {0,1}, both u8 and f16
represent {0,1} exactly, so Cast(Cast(bool,u8),f16) == Cast(bool,f16) for EVERY input.
Dropping the u8 intermediate is byte-identical => hidden-safe even on WALL tasks.

Matches ONLY src=BOOL, mid=UINT8, end=FLOAT16, where the u8 tensor feeds EXACTLY the
one f16 Cast. This deliberately skips the unsafe lookalikes:
  - float->bool->u8  (bool is a meaningful !=0 threshold; can't collapse to float->u8)
  - f16->u8->i64     (u8 wraps mod 256; a hidden count >255 would diverge)

Usage: python3 work/fuse_cast_chains.py <N>
Writes /tmp/ng/task<N>_fusecast.onnx, self-verifies byte-exact + prints scorer cost.
"""
import onnx, numpy as np, os, sys, json
from onnx import TensorProto as TP

N = int(sys.argv[1])
SRC = f"work/best/task{N:03d}.onnx"
OUT = f"/tmp/ng/task{N:03d}_fusecast.onnx"
os.makedirs("/tmp/ng", exist_ok=True)
m = onnx.load(SRC)
g = m.graph
vi = {v.name: v for v in g.value_info}
prod = {o: nd for nd in g.node for o in nd.output if o}
cons = {}
for nd in g.node:
    for i in nd.input:
        if i:
            cons.setdefault(i, []).append(nd)


def to_of(nd):
    return next((a.i for a in nd.attribute if a.name == "to"), None)


def dt(name):
    if name == "input":
        return TP.FLOAT
    v = vi.get(name)
    return v.type.tensor_type.elem_type if v is not None else None


# find chains: cast1 (src bool -> u8), output u8 feeds EXACTLY cast2 (u8 -> f16)
drop_nodes = []   # u8 cast nodes to delete
drop_vi = []      # u8 value_info names to delete
saved = 0
for c1 in list(g.node):
    if c1.op_type != "Cast":
        continue
    u8name = c1.output[0]
    if to_of(c1) != TP.UINT8:
        continue
    src = c1.input[0]
    if dt(src) != TP.BOOL:
        continue
    c2s = cons.get(u8name, [])
    if len(c2s) != 1 or c2s[0].op_type != "Cast":
        continue
    c2 = c2s[0]
    if to_of(c2) != TP.FLOAT16:
        continue
    # FUSE: point c2 directly at the bool src, drop the u8 cast + its value_info
    for k, inp in enumerate(c2.input):
        if inp == u8name:
            c2.input[k] = src
    drop_nodes.append(c1)
    drop_vi.append(u8name)
    v = vi.get(u8name)
    if v is not None:
        tt = v.type.tensor_type
        nel = 1
        for d in tt.shape.dim:
            nel *= d.dim_value
        saved += nel * np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)).itemsize

for nd in drop_nodes:
    g.node.remove(nd)
keep = [v for v in g.value_info if v.name not in set(drop_vi)]
del g.value_info[:]
g.value_info.extend(keep)

print(f"task{N:03d}: fused {len(drop_nodes)} bool->u8->f16 chains, dropped ~{saved}B u8")
assert drop_nodes, "no safe chains found"
onnx.save(m, OUT)
print("saved", OUT)

# --- verify over ALL examples ---
task = json.load(open(f"neurogolf-2026/task{N:03d}.json"))
import onnxruntime as ort
sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])


def onehot(grid):
    a = np.array(grid, np.int64); H, W = a.shape
    t = np.zeros((1, 10, 30, 30), np.float32)
    for c in range(10):
        t[0, c, :H, :W] = (a == c)
    return t


ok = tot = 0; firstbad = None
for split in ("train", "test", "arc-gen"):
    for ex in task.get(split, []):
        tot += 1
        out = sess.run(None, {"input": onehot(ex["input"])})[0]
        exp = np.array(ex["output"], np.int64); H, W = exp.shape
        eo = np.zeros((1, 10, 30, 30), bool)
        for c in range(10):
            eo[0, c, :H, :W] = (exp == c)
        if np.array_equal(out > 0.0, eo):
            ok += 1
        elif firstbad is None:
            firstbad = f"{split}#{tot}"
print(f"exact {ok}/{tot} firstbad={firstbad}")
sys.path.insert(0, "lab"); import scorer
r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
print("cost", r.get("cost"), "pts", r.get("points"), "ready", r.get("ready"), "err", r.get("error"))
