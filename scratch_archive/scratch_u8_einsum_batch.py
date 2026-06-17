"""r144 u8 value-chain batch: task45/60/342/40 (Einsum value-plane family).

All share the shape V=Einsum(input,...) f32 (input-coupling, locked) -> Cast f16 -> select/
arith value chain (colours {0..10}, masks {0,1}) -> +1 -> Pad -> Equal(palette). Range-probe
confirmed every value tensor is a non-neg int in range -> f16->u8 halves the chain. Per task:
  45: pure Gather/Equal/Greater/And/Mul/Add; Sub is 1-mask (underflow-safe).
  60: Gather/Add/Greater/Mul/Add; lr<=17, no Sub. mid5 const {0,5}.
  342: has ArgMax -> occupancy(eightf/erow/ecol) + coordinate(Rf/Cf/R1/C1/iotas) KEEP f16,
       value plane + mask casts -> u8. SPLIT one16 (coord f16 + one16u8 value). eight16->u8 8.
  40: has ReduceSum count chain (nzf32/nz0/c0cnt) KEEP f32; value plane -> u8; nvf=Sub(one16,vf)
      is 1-mask safe; Nf stays f32.
THRESHOLD/zero consts retyped to u8; palette->u8. Pure dtype golf -> hidden-correct.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper as nh

U8 = TensorProto.UINT8
F32 = TensorProto.FLOAT

# per-task: casts whose 'to' -> u8 ; tensors retyped to u8 ; const replacements ; rewires
CFG = {
    45: dict(
        casts={"Vh", "matchf"},
        u8={"Vh", "left", "right", "matchf", "nm", "fillV", "keepV", "outV", "Vp1", "padded"},
        consts={"zero16": (U8, [], [0]), "one16": (U8, [], [1]),
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},
    ),
    60: dict(
        casts={"Vh", "raf"},
        u8={"Vh", "left", "right", "lr", "raf", "fL", "fR", "fLR", "fill", "outV", "Vp1", "padded"},
        consts={"zero16": (U8, [], [0]), "one16": (U8, [], [1]),
                "leftM": "u8", "rightM": "u8", "mid5": "u8",
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},
    ),
    342: dict(
        casts={"Vh", "cLf", "cRf", "rTf", "rBf", "rE0f", "rE1f", "cE0f", "cE1f"},
        u8={"Vh", "VcL", "leftV", "VcR", "rightV", "ulm", "UL", "dlm", "DL", "urm", "UR",
            "drm", "DR", "tA", "tB", "topRow", "bA", "bB", "botRow", "outT", "outB", "outV",
            "Vp1", "padded", "cLf", "cRf", "rTf", "rBf", "rE0f", "rE1f", "cE0f", "cE1f"},
        consts={"eight16": (U8, [], [8]), "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        add=[("one16u8", U8, [], [1])],
        rewire={"Vp1": ("one16", "one16u8")},   # value Add uses u8 copy; one16 stays f16 for R1/C1
    ),
    312: dict(
        casts={"Vh"},
        u8={"Vh", "leftcol", "outV", "Vp1", "padded"},
        consts={"five16": (U8, [], [5]), "one16": (U8, [], [1]),
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},
    ),
    260: dict(
        # 2-zone: coordinate echo zone (dC/d0/dplus/max5/dminus/min5/echo* + diff/neg99/pos99/two16)
        # uses +-99 sentinels & ReduceMin -> KEEP f16; value plane Cval16/mc/Vp1/padded -> u8.
        # bridges m1/m2/m3/mask are bool (Equal/Or). Cval16=Cast(Cval f32->u8) DIRECT (colour 0-9).
        casts={"Cval16"},
        u8={"Cval16", "mc", "Vp1", "padded"},
        consts={"zero16": (U8, [], [0]), "one16": (U8, [], [1]),
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},
    ),
    254: dict(
        # Vh value + {0,1} count-extrema masks (maxcf/mincf from f32 Neg/ReduceSum branch) -> u8.
        casts={"Vh", "m5f", "maxcf", "mincf"},
        u8={"Vh", "m5f", "maxcf", "mincf", "out1", "out2", "out2b", "outV", "Vp1", "padded"},
        consts={"five16": (U8, [], [5]), "two16": (U8, [], [2]), "one16": (U8, [], [1]),
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},   # m5f32=Cast(m5f u8->f32) feeds ReduceSum; EN/ar10/zero32/big32 stay f32
    ),
    10: dict(
        # Vh value + m5 mask + rankh(f32->u8 rank 0-4) -> u8; ReduceSum rank branch stays f32.
        casts={"Vh", "m5f", "rankh"},
        u8={"Vh", "m5f", "rankh", "outV", "Vp1", "padded"},
        consts={"five16": (U8, [], [5]), "one16": (U8, [], [1]),
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},
    ),
    304: dict(
        # value tail out9h(Cast f32->u8 DIRECT, einsum value exact int 0-9) -> +1 -> Pad(1800B) -> Equal
        casts={"out9h"},
        u8={"out9h", "Vp1", "padded"},
        consts={"one16": (U8, [], [1]),
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},
    ),
    362: dict(
        # 2-zone: V=Einsum(input) f32 locked; ArgMax(Ri/Ci)+signed-coord branch (Sc[-18,-1]/dc/dcs
        # +neg1 sentinel) stays f16; bridges to value tail ONLY via crossm (bool Or). VALUE TAIL u8:
        # crossf=Cast(crossm bool->u8), Cval16=Cast(Cval f32->u8 DIRECT, colour 1..9), outV=Mul,
        # Vp1=Add, padded=Pad[1,1,30,30]. one16 is DUAL-USE (Vp1 value-add AND drs/dcs Where(.,neg1)
        # f16) -> SPLIT: keep f16 + one16u8 for Vp1. palp1->u8. padded 1800->900 + 3 small planes.
        casts={"crossf", "Cval16"},
        u8={"crossf", "Cval16", "outV", "Vp1", "padded"},
        consts={"palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        add=[("one16u8", U8, [], [1])],
        rewire={"Vp1": ("one16", "one16u8")},
    ),
    306: dict(
        # period-10 completion, 8 nodes. t4=Conv(input,i0) value [0,9] f32, t6=Conv(input,i1) occ
        # [0,1] f32 -> both Conv-output LOCKED f32 (3600B each; f16 needs an 18000B f16-input plane).
        # The f16 chain is pure MaxPool/Tile/Mul/Add (ALL have u8 kernels): flip t5=Cast(t4->u8) &
        # t7=Cast(t6->u8) (DIRECT f32->u8, Conv-of-onehot = exact ints), u8 t8/t9/t10/t11, i2 pal->u8.
        # range_probe: t5[0,9]/t7[0,1]/t10[0,9]/t11[0,10]. 5x1800 f16 + 200 MaxPool -> halve = -4600B.
        casts={"t5", "t7"},
        u8={"t5", "t7", "t8", "t9", "t10", "t11"},
        consts={"i2": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},
    ),
    234: dict(
        # 134-node bbox/dock detector. f32 profiles t17/t18/t20/t22 are input-coupling
        # (ReduceMax/ReduceSum(input)) -> f32-LOCKED (f16 needs an 18000B input plane). The u8
        # win is the VALUE TAIL: two interval-mask rects (mask1*mask2*color) + out-of-grid
        # sentinels (mask*100) -> Pad(100) -> Equal(pal). Cast boundary = the 8 Cast->f16 nodes:
        # t116/t121/t129/t134/t146/t149 (bool masks {0,1}) and t122/t135 (f32 colors 1..9, DIRECT
        # f32->u8 exact int). range_probe: every tail tensor non-neg int <=200. 5800B(f16)->2900B.
        casts={"t116", "t121", "t122", "t129", "t134", "t135", "t146", "t149"},
        u8={"t116", "t121", "t122", "t123", "t124", "t129", "t134", "t135", "t136",
            "t137", "t138", "t146", "t147", "t149", "t150", "t151", "t152", "t153"},
        consts={"i13": (U8, [1], [100]), "i15": (U8, [], [100]),
                "i16": (U8, [1, 10, 1, 1], list(range(0, 10)))},
        rewire={},
    ),
    40: dict(
        casts={"Vh", "nzf", "vf"},
        u8={"Vh", "col0", "colL", "row0", "rowL", "cl", "cr", "ct", "cb", "vL", "vR",
            "vfield", "hT", "hB", "hfield", "nvf", "fv", "fh", "field", "outV", "Vp1",
            "padded", "nzf", "vf"},
        consts={"zero16": (U8, [], [0]), "one16": (U8, [], [1]),
                "leftH": "u8", "rightH": "u8", "topH": "u8", "botH": "u8",
                "palp1": (U8, [1, 10, 1, 1], list(range(1, 11)))},
        rewire={},   # Nf stays f32; nzf32(to=1) untouched
    ),
}


def build(tid):
    cfg = CFG[tid]
    m = onnx.load(f"work/best/task{tid:03d}.onnx")
    g = m.graph
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in cfg["casts"]:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        if nd.output[0] in cfg.get("rewire", {}):
            old, new = cfg["rewire"][nd.output[0]]
            nd.input[:] = [new if i == old else i for i in nd.input]
    keep = []
    for ini in g.initializer:
        if ini.name in cfg["consts"]:
            spec = cfg["consts"][ini.name]
            if spec == "u8":
                arr = nh.to_array(ini).astype(np.uint8)
                keep.append(helper.make_tensor(ini.name, U8, list(arr.shape), arr.flatten().tolist()))
            else:
                dt, shape, vals = spec
                keep.append(helper.make_tensor(ini.name, dt, shape, vals))
        else:
            keep.append(ini)
    for name, dt, shape, vals in cfg.get("add", []):
        keep.append(helper.make_tensor(name, dt, shape, vals))
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for vi in g.value_info:
        if vi.name in cfg["u8"]:
            vi.type.tensor_type.elem_type = U8
    return m


def onehot(grid):
    g = np.asarray(grid)
    H, W = g.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, g[r, c], r, c] = 1.0
    return x


def run(tid):
    m = build(tid)
    onnx.checker.check_model(m)
    out = f"/tmp/ng/task{tid:03d}_u8.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open(f"neurogolf-2026/task{tid:03d}.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for ex in exs:
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print(f"task{tid:03d}: exact {ev-bad}/{ev}  cost {r.get('cost')}  pts {r.get('points'):.3f}  ready {r.get('ready')}")
    return bad == 0


if __name__ == "__main__":
    tids = [int(x) for x in sys.argv[1:]] or [45, 60, 342, 40]
    ok = all(run(t) for t in tids)
    sys.exit(0 if ok else 1)
