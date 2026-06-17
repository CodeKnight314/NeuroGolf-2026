
import numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper

nodes = []
init = []

def N(op, inputs, outputs, **attrs):
    nodes.append(helper.make_node(op, inputs, outputs, **attrs))

def C(name, arr):
    init.append(numpy_helper.from_array(arr, name=name))

# Constants
C("c5s", np.array([0,5,0,0], dtype=np.int64))
C("c5e", np.array([1,6,30,30], dtype=np.int64))
C("c5a", np.array([0,1,2,3], dtype=np.int64))
C("z", np.float32(0.0))
C("h", np.float32(0.5))
C("nh", np.float32(-0.5))
C("e8", np.float32(8.0))
C("f5", np.float32(5.0))
C("w30r", np.arange(30, dtype=np.float32).reshape(1,1,30,1))
C("w30c", np.arange(30, dtype=np.float32).reshape(1,1,1,30))
C("rg", np.arange(30, dtype=np.float32).reshape(1,1,30,1))
C("cg", np.arange(30, dtype=np.float32).reshape(1,1,1,30))
C("z113030", np.zeros((1,1,30,30), dtype=np.float32))

# Extract channel 5
N("Slice", ["in", "c5s", "c5e", "c5a"], ["c5"])

# Row/col occupancy
N("ReduceSum", ["c5"], ["rs"], axes=[3], keepdims=1)
N("ReduceSum", ["c5"], ["cs"], axes=[2], keepdims=1)
N("Greater", ["rs", "z"], ["rh"])
N("Greater", ["cs", "z"], ["ch"])

# Bbox bounds via ArgMax
N("ArgMax", ["rh"], ["rmin_i"], axis=2, keepdims=0)
N("Cast", ["rmin_i"], ["rmin"], to=TensorProto.FLOAT)
N("Cast", ["rh"], ["rhf"], to=TensorProto.FLOAT)
N("Mul", ["rhf", "w30r"], ["wr"])
N("ArgMax", ["wr"], ["rmax_i"], axis=2, keepdims=0)
N("Cast", ["rmax_i"], ["rmax"], to=TensorProto.FLOAT)

N("ArgMax", ["ch"], ["cmin_i"], axis=3, keepdims=0)
N("Cast", ["cmin_i"], ["cmin"], to=TensorProto.FLOAT)
N("Cast", ["ch"], ["chf"], to=TensorProto.FLOAT)
N("Mul", ["chf", "w30c"], ["wcc"])
N("ArgMax", ["wcc"], ["cmax_i"], axis=3, keepdims=0)
N("Cast", ["cmax_i"], ["cmax"], to=TensorProto.FLOAT)

# Differences
N("Sub", ["rg", "rmin"], ["dr"])     # row - rmin
N("Sub", ["rg", "rmax"], ["drm"])    # row - rmax
N("Sub", ["cg", "cmin"], ["dc"])     # col - cmin
N("Sub", ["cg", "cmax"], ["dcm"])    # col - cmax
N("Sub", ["rmax", "rg"], ["mdr"])    # rmax - row
N("Sub", ["cmax", "cg"], ["mdc"])    # cmax - col

# Strict interior: row > rmin AND row < rmax AND col > cmin AND col < cmax
N("Greater", ["dr", "h"], ["gt_rmin"])
N("Greater", ["mdr", "h"], ["lt_rmax"])
N("Greater", ["dc", "h"], ["gt_cmin"])
N("Greater", ["mdc", "h"], ["lt_cmax"])
N("And", ["gt_rmin", "lt_rmax"], ["ir"])
N("And", ["gt_cmin", "lt_cmax"], ["ic"])
N("And", ["ir", "ic"], ["interior"])

# Exclude c5
N("Cast", ["c5"], ["c5b"], to=TensorProto.BOOL)
N("Not", ["c5b"], ["nc5"])
N("And", ["interior", "nc5"], ["int_fill"])

# Perimeter within bbox
N("Abs", ["dr"], ["adr"])
N("Less", ["adr", "h"], ["eq_rmin"])
N("Abs", ["drm"], ["adrm"])
N("Less", ["adrm", "h"], ["eq_rmax"])
N("Abs", ["dc"], ["adc"])
N("Less", ["adc", "h"], ["eq_cmin"])
N("Abs", ["dcm"], ["adcm"])
N("Less", ["adcm", "h"], ["eq_cmax"])

N("Or", ["eq_rmin", "eq_rmax"], ["epr"])
N("Or", ["eq_cmin", "eq_cmax"], ["epc"])
N("Or", ["epr", "epc"], ["onp"])

# In bbox non-strict
N("Greater", ["dr", "nh"], ["ge_rmin"])
N("Greater", ["mdr", "nh"], ["le_rmax"])
N("Greater", ["dc", "nh"], ["ge_cmin"])
N("Greater", ["mdc", "nh"], ["le_cmax"])
N("And", ["ge_rmin", "le_rmax"], ["ibr"])
N("And", ["ge_cmin", "le_cmax"], ["ibc"])
N("And", ["ibr", "ibc"], ["inb"])
N("And", ["onp", "inb"], ["perim"])

# Gap
N("And", ["perim", "nc5"], ["gap"])

# Gap position
N("Cast", ["gap"], ["gf"], to=TensorProto.FLOAT)
N("Mul", ["gf", "rg"], ["grr"])
N("ReduceSum", ["grr"], ["grrs"], axes=[2,3], keepdims=1)
N("Squeeze", ["grrs"], ["gri"], axes=[2,3])
N("Mul", ["gf", "cg"], ["gcc"])
N("ReduceSum", ["gcc"], ["gccs"], axes=[2,3], keepdims=1)
N("Squeeze", ["gccs"], ["gci"], axes=[2,3])

# Gap side detection
N("Sub", ["gri", "rmin"], ["dgr"])
N("Abs", ["dgr"], ["adgr"])
N("Less", ["adgr", "h"], ["on_top"])

N("Sub", ["gri", "rmax"], ["dgb"])
N("Abs", ["dgb"], ["adgb"])
N("Less", ["adgb", "h"], ["on_bot"])

N("Sub", ["gci", "cmin"], ["dgl"])
N("Abs", ["dgl"], ["adgl"])
N("Less", ["adgl", "h"], ["on_lft"])

N("Sub", ["gci", "cmax"], ["dgrt"])
N("Abs", ["dgrt"], ["adgrt"])
N("Less", ["adgrt", "h"], ["on_rgt"])

# col == gap_col, row == gap_row
N("Sub", ["cg", "gci"], ["dcgc"])
N("Abs", ["dcgc"], ["adcgc"])
N("Less", ["adcgc", "h"], ["eq_gc"])

N("Sub", ["rg", "gri"], ["drgc"])
N("Abs", ["drgc"], ["adrgc"])
N("Less", ["adrgc", "h"], ["eq_gr"])

# ray_top: on_top AND row < rmin AND col == gap_col
N("Sub", ["rmin", "rg"], ["rmin_rg"])
N("Greater", ["rmin_rg", "h"], ["rlt_rmin"])
N("And", ["on_top", "rlt_rmin"], ["rt1"])
N("And", ["rt1", "eq_gc"], ["ray_top"])

# ray_bottom: on_bot AND row > rmax AND col == gap_col
N("Greater", ["drm", "h"], ["rgt_rmax"])
N("And", ["on_bot", "rgt_rmax"], ["rb1"])
N("And", ["rb1", "eq_gc"], ["ray_bot"])

# ray_left: on_lft AND col < cmin AND row == gap_row
N("Sub", ["cmin", "cg"], ["cmin_cg"])
N("Greater", ["cmin_cg", "h"], ["clt_cmin"])
N("And", ["on_lft", "clt_cmin"], ["rl1"])
N("And", ["rl1", "eq_gr"], ["ray_left"])

# ray_right: on_rgt AND col > cmax AND row == gap_row
N("Greater", ["dcm", "h"], ["rgt_cmax"])
N("And", ["on_rgt", "rgt_cmax"], ["rr1"])
N("And", ["rr1", "eq_gr"], ["ray_right"])

# Combined ray
N("Or", ["ray_top", "ray_bot"], ["ray_tb"])
N("Or", ["ray_left", "ray_right"], ["ray_lr"])
N("Or", ["ray_tb", "ray_lr"], ["ray"])

# Fill = interior_fill OR gap OR ray
N("Or", ["int_fill", "gap"], ["fi"])
N("Or", ["fi", "ray"], ["fillm"])

# Build output: 10 channels, ch5=c5*5, ch8=fillm*8, rest=0
N("Cast", ["fillm"], ["fmf"], to=TensorProto.FLOAT)
N("Mul", ["fmf", "e8"], ["ch8"])
N("Mul", ["c5", "f5"], ["ch5"])

# Concat all 10 channels
N("Concat", ["z113030","z113030","z113030","z113030","z113030",
             "ch5","z113030","z113030","ch8","z113030"], ["output"], axis=1)

graph = helper.make_graph(nodes, "task336",
    [helper.make_tensor_value_info("in", TensorProto.FLOAT, [1,10,30,30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1,10,30,30])],
    initializer=init)

model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
model.ir_version = 10
onnx.save(model, "task336.onnx")
print(f"Saved. Nodes: {len(nodes)}, Inits: {len(init)}")
total_params = sum(np.prod(arr.shape) for arr in [i for i in init])
print(f"Total params (elements): {total_params}")
