"""task066: L/Z path router (rule = banked model, numpy replica
/tmp/ng/solve066.py 266/266). Green 3-pair rays along its axis to the
nearest wall; bus line just before it; path seg3+segb+seg2 to the red
2-pair; valid iff wall found, bus outside green, wall just past red's
line on the bus, path 8-free; direction by red's strict side with
fallback, else farther bus. Paint 3 on empty path cells.

Golf vs banked (98102): no input cast (18000B), turn test = clamped
double-Gather scalar (not 2D cell planes + ReduceSum), clearness =
vector masked sums on gathered rows/cols (not 4x full-2D path-AND-m8),
single Where-selected segment build per orientation (use_a XOR use_b
proved), pal-Equal assembly. Index logic in int32 scalar-land.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I32 = TP.INT32
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
N = 30


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


SC = ()  # scalar shape


def sc(op, ins, tp=I32, **at):
    return n(op, ins, SC, tp, **at)


arangeW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
onesW = ini(np.ones((1, 10, 1, 1), np.float32))
zeroh = ini(np.float16(0.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
c3h = ini(np.float16(3.0), np.float16)
c8h = ini(np.float16(8.0), np.float16)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
i0 = ini(np.int32(0), np.int32)
i1 = ini(np.int32(1), np.int32)
im1 = ini(np.int32(-1), np.int32)
i29 = ini(np.int32(29), np.int32)
big = ini(np.int32(999), np.int32)
nbig = ini(np.int32(-999), np.int32)
vec1 = ini(np.arange(N, dtype=np.int32).reshape(1, 1, N), np.int32)
row2 = ini(np.arange(N, dtype=np.int32).reshape(1, 1, N, 1), np.int32)
col2 = ini(np.arange(N, dtype=np.int32).reshape(1, 1, 1, N), np.int32)

# --- extraction ---
V = n("Conv", ["input", arangeW], (1, 1, N, N))
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)
Occ = n("Conv", ["input", onesW], (1, 1, N, N))
Occh = n("Cast", [Occ], (1, 1, N, N), F16, to=F16)
m8b = n("Equal", [Vh, c8h], (1, 1, N, N), BOOL)
m8h = n("Cast", [m8b], (1, 1, N, N), F16, to=F16)
m0b = n("Equal", [Vh, zeroh], (1, 1, N, N), BOOL)


def bbox(color_const):
    cb = n("Equal", [Vh, color_const], (1, 1, N, N), BOOL)
    ch = n("Cast", [cb], (1, 1, N, N), F16, to=F16)
    ra = n("ReduceMax", [ch], (1, 1, N), F16, axes=[3], keepdims=0)
    ca = n("ReduceMax", [ch], (1, 1, N), F16, axes=[2], keepdims=0)
    out = []
    for v in (ra, ca):
        vb = n("Greater", [v, halfh], (1, 1, N), BOOL)
        lom = n("Where", [vb, vec1, big], (1, 1, N), I32)
        him = n("Where", [vb, vec1, nbig], (1, 1, N), I32)
        lo = sc("ReduceMin", [lom], axes=[0, 1, 2], keepdims=0)
        hi = sc("ReduceMax", [him], axes=[0, 1, 2], keepdims=0)
        out += [lo, hi]
    return out  # rmin, rmax, cmin, cmax


g_rmin, g_rmax, g_cmin, g_cmax = bbox(c3h)
r_rmin, r_rmax, r_cmin, r_cmax = bbox(ini(np.float16(2.0), np.float16))

ishb = n("Equal", [g_rmin, g_rmax], SC, BOOL)
isvb = n("Not", [ishb], SC, BOOL)


def clamp(x):
    return sc("Min", [sc("Max", [x, i0]), i29])


def gath(data, idx, axis, shape):
    return n("Gather", [data, idx], shape, F16, axis=axis)


def masked_zero(vecf, lo, hi):
    # sum of vecf over [lo,hi] == 0  (vecf: (1,1,N) f16)
    geb = n("GreaterOrEqual", [vec1, lo], (1, 1, N), BOOL)
    leb = n("LessOrEqual", [vec1, hi], (1, 1, N), BOOL)
    rb = n("And", [geb, leb], (1, 1, N), BOOL)
    rf = n("Cast", [rb], (1, 1, N), F16, to=F16)
    pr = n("Mul", [vecf, rf], (1, 1, N), F16)
    s = n("ReduceSum", [pr], SC, F16, keepdims=0, noop_with_empty_axes=0)
    return n("Equal", [s, zeroh], SC, BOOL)


def branch(lo_dir, gline8, gmin, gmax, gfix, rfix, rpmin, rpmax,
           turnrow8):
    """One ray direction. gline8: m8 along green's line (1,1,N) f16.
    gmin/gmax: green extent on travel axis; gfix: green fixed-line idx;
    rfix: red bbox min on fixed axis; rpmin/rpmax: red extent on travel
    axis; turnrow8: m8 along the turn fixed-line (1,1,N) f16.
    Returns dict of scalars."""
    gb = n("Greater", [gline8, halfh], (1, 1, N), BOOL)
    if lo_dir:
        pb = n("Less", [vec1, gmin], (1, 1, N), BOOL)
    else:
        pb = n("Greater", [vec1, gmax], (1, 1, N), BOOL)
    ray = n("And", [gb, pb], (1, 1, N), BOOL)
    if lo_dir:
        msk = n("Where", [ray, vec1, nbig], (1, 1, N), I32)
        wall = sc("ReduceMax", [msk], axes=[0, 1, 2], keepdims=0)
        found = n("Greater", [wall, nbig], SC, BOOL)
        bus = sc("Add", [wall, i1])
        outside = n("Less", [bus, gmin], SC, BOOL)
        dist = sc("Sub", [gmin, bus])
        gedge = gmin
    else:
        msk = n("Where", [ray, vec1, big], (1, 1, N), I32)
        wall = sc("ReduceMin", [msk], axes=[0, 1, 2], keepdims=0)
        found = n("Less", [wall, big], SC, BOOL)
        bus = sc("Add", [wall, im1])
        outside = n("Greater", [bus, gmax], SC, BOOL)
        dist = sc("Sub", [bus, gmax])
        gedge = gmax
    busc = clamp(bus)
    # turn cell: (turn fixed-line, bus) — turnrow8 gathered by caller
    hit = gath(turnrow8, busc, 2, (1, 1))
    hitb = n("Greater", [hit, halfh], (1, 1), BOOL)
    turn_ok = hitb  # in-range of turn line handled by caller
    # c2end
    bl2 = n("Less", [bus, rpmin], SC, BOOL)
    c2end = sc("Where", [bl2, rpmin, rpmax])
    lo3 = sc("Min", [bus, gedge]); hi3 = sc("Max", [bus, gedge])
    blo = sc("Min", [gfix, rfix]); bhi = sc("Max", [gfix, rfix])
    lo2 = sc("Min", [bus, c2end]); hi2 = sc("Max", [bus, c2end])
    # clearness: seg3 on green line, segb on bus line, seg2 on red line
    c_3 = masked_zero(gline8, lo3, hi3)
    return dict(found=found, bus=bus, busc=busc, outside=outside,
                dist=dist, turn_ok=turn_ok, lo3=lo3, hi3=hi3, blo=blo,
                bhi=bhi, lo2=lo2, hi2=hi2, c3=c_3)


def orient(fix_axis):
    """fix_axis=2: green horizontal (fixed=row). Returns selected
    scalars + use_any for this orientation."""
    if fix_axis == 2:
        gfix, gmin, gmax = g_rmin, g_cmin, g_cmax
        rfix, rpmin, rpmax = r_rmin, r_cmin, r_cmax
    else:
        gfix, gmin, gmax = g_cmin, g_rmin, g_rmax
        rfix, rpmin, rpmax = r_cmin, r_rmin, r_rmax
    gline8 = gath(m8h, clamp(gfix), fix_axis, (1, 1, N))
    rline8 = gath(m8h, clamp(rfix), fix_axis, (1, 1, N))
    # turn fixed-line: rfix +/- 1 (toward far side of green)
    below = n("Greater", [rfix, gfix], SC, BOOL)
    step = sc("Where", [below, i1, im1])
    turn = sc("Add", [rfix, step])
    turn_in = n("And", [n("GreaterOrEqual", [turn, i0], SC, BOOL),
                        n("LessOrEqual", [turn, i29], SC, BOOL)],
                SC, BOOL)
    turnrow8 = gath(m8h, clamp(turn), fix_axis, (1, 1, N))
    res = []
    for lo_dir in (True, False):
        d = branch(lo_dir, gline8, gmin, gmax, gfix, rfix, rpmin,
                   rpmax, turnrow8)
        # segb clearness: bus line gathered on the OTHER axis
        busline8 = gath(m8h, d["busc"], 5 - fix_axis, (1, 1, N))
        cb = masked_zero(busline8, d["blo"], d["bhi"])
        c2 = masked_zero(rline8, d["lo2"], d["hi2"])
        clear = n("And", [n("And", [d["c3"], cb], SC, BOOL), c2],
                  SC, BOOL)
        tok = n("And", [d["turn_ok"], turn_in], (1, 1), BOOL)
        v0 = n("And", [d["found"], d["outside"]], SC, BOOL)
        v1 = n("And", [v0, tok], (1, 1), BOOL)
        valid = n("And", [v1, clear], (1, 1), BOOL)
        res.append((d, valid))
    da, va = res[0]
    db, vb = res[1]
    pa = n("Less", [rpmax, gmin], SC, BOOL)
    pb_ = n("Greater", [rpmin, gmax], SC, BOOL)
    nopref = n("Not", [n("Or", [pa, pb_], SC, BOOL)], SC, BOOL)
    afar = n("Greater", [da["dist"], db["dist"]], SC, BOOL)
    nva = n("Not", [va], (1, 1), BOOL)
    nvb = n("Not", [vb], (1, 1), BOOL)
    a_np = n("And", [nopref, n("Or", [afar, nvb], (1, 1), BOOL)],
             (1, 1), BOOL)
    a_fb = n("And", [pb_, nvb], (1, 1), BOOL)
    a_pre = n("Or", [n("Or", [pa, a_np], (1, 1), BOOL), a_fb],
              (1, 1), BOOL)
    a_use = n("And", [va, a_pre], (1, 1), BOOL)
    nafar = n("Not", [afar], SC, BOOL)
    b_np = n("And", [nopref, n("Or", [nafar, nva], (1, 1), BOOL)],
             (1, 1), BOOL)
    b_fb = n("And", [pa, nva], (1, 1), BOOL)
    b_pre = n("Or", [n("Or", [pb_, b_np], (1, 1), BOOL), b_fb],
              (1, 1), BOOL)
    b_use = n("And", [vb, b_pre], (1, 1), BOOL)
    use_any = n("Or", [a_use, b_use], (1, 1), BOOL)

    def selw(ka):
        return n("Where", [a_use, da[ka], db[ka]], (1, 1), I32)

    return dict(gfix=gfix, rfix=rfix, bus=selw("bus"), lo3=selw("lo3"),
                hi3=selw("hi3"), blo=selw("blo"), bhi=selw("bhi"),
                lo2=selw("lo2"), hi2=selw("hi2"), use=use_any)


def segplane(fix_axis, fixidx, lo, hi):
    # line at fixidx along fix_axis, range [lo,hi] on the other axis
    if fix_axis == 2:
        a = n("Equal", [row2, fixidx], (1, 1, N, 1), BOOL)
        g1 = n("GreaterOrEqual", [col2, lo], (1, 1, 1, N), BOOL)
        l1 = n("LessOrEqual", [col2, hi], (1, 1, 1, N), BOOL)
        b = n("And", [g1, l1], (1, 1, 1, N), BOOL)
    else:
        a = n("Equal", [col2, fixidx], (1, 1, 1, N), BOOL)
        g1 = n("GreaterOrEqual", [row2, lo], (1, 1, N, 1), BOOL)
        l1 = n("LessOrEqual", [row2, hi], (1, 1, N, 1), BOOL)
        b = n("And", [g1, l1], (1, 1, N, 1), BOOL)
    return n("And", [a, b], (1, 1, N, N), BOOL)


paths = []
for fix_axis, gate in ((2, ishb), (3, isvb)):
    s = orient(fix_axis)
    seg3 = segplane(fix_axis, s["gfix"], s["lo3"], s["hi3"])
    segb = segplane(5 - fix_axis, s["bus"], s["blo"], s["bhi"])
    seg2 = segplane(fix_axis, s["rfix"], s["lo2"], s["hi2"])
    p0 = n("Or", [n("Or", [seg3, segb], (1, 1, N, N), BOOL), seg2],
           (1, 1, N, N), BOOL)
    p1 = n("And", [p0, s["use"]], (1, 1, N, N), BOOL)
    paths.append(n("And", [p1, gate], (1, 1, N, N), BOOL))

union = n("Or", paths, (1, 1, N, N), BOOL)
paint = n("And", [union, m0b], (1, 1, N, N), BOOL)
pf = n("Cast", [paint], (1, 1, N, N), F16, to=F16)
f3 = n("Mul", [pf, c3h], (1, 1, N, N), F16)
V1 = n("Add", [Vh, Occh], (1, 1, N, N), F16)
V2 = n("Add", [V1, f3], (1, 1, N, N), F16)
n("Equal", [V2, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task066",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task066_router.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task066_router.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task066.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task066_router.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()
