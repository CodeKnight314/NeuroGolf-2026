"""Dump a banked net's cost structure: op histogram, initializer params,
per-tensor memory contribution (the scorer's memory model), total cost.
Usage: python3 work/dump_net.py <task_int> [path]"""
import sys, json, collections
import numpy as np
import onnx
from onnx import numpy_helper as NH

tid = int(sys.argv[1])
path = sys.argv[2] if len(sys.argv) > 2 else f"work/best/task{tid:03d}.onnx"
m = onnx.load(path)
g = m.graph
ITEM = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 16: 2}
DT = {1: 'f32', 2: 'u8', 3: 'i8', 4: 'i16', 5: 'i16', 6: 'i32', 7: 'i64', 9: 'bool', 10: 'f16', 11: 'f64', 12: 'u32', 16: 'bf16'}

print(f"=== task{tid} :: {path} ===")
print(f"opset {[o.version for o in m.opset_import]}, ir {m.ir_version}, nodes {len(g.node)}")

hist = collections.Counter(nd.op_type for nd in g.node)
print("OP HIST:", dict(sorted(hist.items(), key=lambda x: -x[1])))

# initializers
params = 0
print("\nINITIALIZERS (params = element count):")
inits = sorted(g.initializer, key=lambda t: -int(np.prod(t.dims) or 1))
for t in inits:
    nel = int(np.prod(t.dims)) if t.dims else 1
    params += nel
    if nel >= 50 or len(inits) <= 30:
        print(f"  {t.name:<14} {DT.get(t.data_type,t.data_type):<5} dims={list(t.dims)} -> {nel} params")
print(f"TOTAL PARAMS = {params}")

# memory: every named intermediate (value_info), excl input/output, num_el*itemsize
vinfos = {vi.name: vi for vi in g.value_info}
mem = 0
rows = []
for name, vi in vinfos.items():
    if name in ("input", "output"):
        continue
    tp = vi.type.tensor_type
    dims = [d.dim_value for d in tp.shape.dim]
    nel = 1
    for d in dims:
        nel *= (d if d > 0 else 1)
    b = nel * ITEM.get(tp.elem_type, 4)
    mem += b
    rows.append((b, name, DT.get(tp.elem_type, tp.elem_type), dims))
rows.sort(reverse=True)
print(f"\nMEMORY per named intermediate (top 25 of {len(rows)}):")
for b, name, dt, dims in rows[:25]:
    print(f"  {b:>7}B  {name:<10} {dt:<5} {dims}")
print(f"TOTAL MEMORY (static value_info) = {mem}")
print(f"COST(static) = {params + mem}  (params {params} + mem {mem})")

# node list compact
print("\nNODES:")
for nd in g.node:
    at = []
    for a in nd.attribute:
        if a.type == onnx.AttributeProto.INTS:
            at.append(f"{a.name}={list(a.ints)}")
        elif a.type == onnx.AttributeProto.INT:
            at.append(f"{a.name}={a.i}")
        elif a.type == onnx.AttributeProto.STRING:
            at.append(f"{a.name}={a.s.decode()}")
        elif a.type == onnx.AttributeProto.FLOAT:
            at.append(f"{a.name}={a.f}")
    print(f"  {nd.op_type:<13} {list(nd.input)} -> {list(nd.output)}  {' '.join(at)}")
