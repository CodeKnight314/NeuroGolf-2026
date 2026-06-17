"""enum_dag.py — output-matching DAG enumeration over the opset-14 op alphabet.

Searches for ANY small ONNX graph that reproduces a solved task's expected
outputs byte-exact, independent of how our current net does it. This is the
track our golf_search can't cover: golf_search REWRITES the existing graph,
this ENUMERATES structurally different ones from scratch. Token-free.

Method: beam search over chains/DAGs of discrete op templates. Each template
has exactly-matching numpy semantics and an opset-14 ONNX emitter (only newer
VERSIONS of allowed op names — the validator bans names, never versions; probe-
verified 2026-06-10). At every node we try two finishers:
  (a) direct: thresholded state already equals the expected one-hot;
  (b) linear color-mix: solve a 1x1-Conv weight W by least squares so that
      (W·state > 0) == expected, exact with a safety margin.
Hits are verified on the FULL example set (train+test+arc-gen) in numpy,
compiled to ONNX, optionally compressed by golf_search, then routed through
work/gate.py adopt (the single arbiter — byte-exact + strictly-cheaper).

Cost model exploited: the tensor feeding graph `output` is memory-free, so a
1-step hit costs only its params (a flip = 4 params -> ~22.9 points).

  python3 work/enum_dag.py <N> [--seconds 120] [--depth 4] [--beam 48]
                               [--no-adopt] [--no-golf]
  python3 work/enum_dag.py --sweep 10 [--seconds 90]   # top-K from scheduler

Hidden-set note: an enumerated net matches every LOCAL example but, like any
adoption, is verified against Kaggle's hidden sets later (verify rounds).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab", "work"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)

import onnx                      # noqa: E402
from onnx import helper, TensorProto  # noqa: E402

FLOAT, BOOL, INT64 = TensorProto.FLOAT, TensorProto.BOOL, TensorProto.INT64
MARGIN = 1e-3        # linear-finisher safety margin against ORT/numpy fp drift
PROBE_ARCGEN = 8     # arc-gen examples in the fast search batch
NEUTRAL = 0.75       # beam score for states whose shape can't be compared yet
INT64_MIN = -(2 ** 63)


# ---------------------------------------------------------------------------
# Task loading: one-hot batches (B,10,30,30), probe subset + full set
# ---------------------------------------------------------------------------
def _onehot(grid):
    a = np.zeros((10, 30, 30), dtype=np.float32)
    for r, row in enumerate(grid):
        for c, color in enumerate(row):
            a[color][r][c] = 1.0
    return a


def load_batches(task):
    ex = (task.get("train") or []) + (task.get("test") or [])
    gen = task.get("arc-gen") or []
    full = ex + gen
    probe = ex + gen[:PROBE_ARCGEN]
    def pack(rows):
        X = np.stack([_onehot(e["input"]) for e in rows])
        Y = np.stack([_onehot(e["output"]) for e in rows])
        return X, Y
    return pack(probe), pack(full)


def grid_dims(task):
    """((hi,wi) or None, (ho,wo) or None, scale or None, downscale or None) —
    only when constant across every example."""
    ins, outs = set(), set()
    for split in ("train", "test", "arc-gen"):
        for e in task.get(split) or []:
            ins.add((len(e["input"]), len(e["input"][0])))
            outs.add((len(e["output"]), len(e["output"][0])))
    i = ins.pop() if len(ins) == 1 else None
    o = outs.pop() if len(outs) == 1 else None
    up = dn = None
    if i and o:
        if o[0] % i[0] == 0 and o[1] % i[1] == 0 and o[0] // i[0] == o[1] // i[1] > 1:
            up = o[0] // i[0]
        if i[0] % o[0] == 0 and i[1] % o[1] == 0 and i[0] // o[0] == i[1] // o[1] > 1:
            dn = i[0] // o[0]
    return i, o, up, dn


def palette(task):
    cols = set()
    for split in ("train", "test"):
        for e in task.get(split) or []:
            for g in (e["input"], e["output"]):
                for row in g:
                    cols.update(row)
    return sorted(cols)


# ---------------------------------------------------------------------------
# ONNX builder (opset 14): every intermediate gets a static-shape value_info
# (the validator requires it), constants become initializers (params only).
# ---------------------------------------------------------------------------
class B:
    def __init__(self):
        self.nodes, self.inits, self.vis, self.k = [], [], [], 0

    def nm(self, hint):
        self.k += 1
        return f"t{self.k}_{hint}"

    def init(self, hint, arr):
        name = self.nm(hint)
        self.inits.append(onnx.numpy_helper.from_array(np.asarray(arr), name))
        return name

    def node(self, op, inputs, out, shape, dtype=FLOAT, **attrs):
        self.nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        if out != "output":
            self.vis.append(helper.make_tensor_value_info(out, dtype, list(shape)))
        return out

    def model(self):
        graph = helper.make_graph(
            self.nodes, "enum_dag",
            [helper.make_tensor_value_info("input", FLOAT, [1, 10, 30, 30])],
            [helper.make_tensor_value_info("output", FLOAT, [1, 10, 30, 30])],
            initializer=self.inits, value_info=self.vis)
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
        m.ir_version = 7
        return m


def _shape1(state):          # numpy batch shape -> onnx batch-1 shape
    return (1,) + state.shape[1:]


# ---------------------------------------------------------------------------
# Op templates. Each: name, applies(shape)->bool, fn(states)->array,
# emit(b, names, states, out)->name. `states` is the chain's state list;
# unary templates read states[src] (src = head by default).
# ---------------------------------------------------------------------------
class T:
    def __init__(self, name, applies, fn, emit, srcs=(-1,)):
        self.name, self.applies, self.fn, self.emit, self.srcs = name, applies, fn, emit, srcs


def _flip(axis):
    def fn(sts, srcs):
        return np.flip(sts[srcs[0]], axis=axis).copy()
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        st = b.init("st", np.array([-1], dtype=np.int64))
        en = b.init("en", np.array([INT64_MIN], dtype=np.int64))
        ax = b.init("ax", np.array([axis], dtype=np.int64))
        sp = b.init("sp", np.array([-1], dtype=np.int64))
        return b.node("Slice", [names[srcs[0]], st, en, ax, sp], out, s)
    return fn, emit


def _transpose_hw():
    def fn(sts, srcs):
        return np.transpose(sts[srcs[0]], (0, 1, 3, 2)).copy()
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        return b.node("Transpose", [names[srcs[0]]], out,
                      (s[0], s[1], s[3], s[2]), perm=[0, 1, 3, 2])
    return fn, emit


def _shift(dr, dc):
    def fn(sts, srcs):
        x = sts[srcs[0]]
        y = np.zeros_like(x)
        H, W = x.shape[2], x.shape[3]
        rs, re = max(0, dr), min(H, H + dr)
        cs, ce = max(0, dc), min(W, W + dc)
        y[:, :, rs:re, cs:ce] = x[:, :, rs - dr:re - dr, cs - dc:ce - dc]
        return y
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        C = s[1]
        kh, kw = 2 * abs(dr) + 1, 2 * abs(dc) + 1
        w = np.zeros((C, 1, kh, kw), dtype=np.float32)
        w[:, 0, kh // 2 - dr, kw // 2 - dc] = 1.0
        wn = b.init("shiftw", w)
        return b.node("Conv", [names[srcs[0]], wn], out, s, group=C,
                      kernel_shape=[kh, kw],
                      pads=[kh // 2, kw // 2, kh // 2, kw // 2])
    return fn, emit


def _crop(h, w):
    def fn(sts, srcs):
        return sts[srcs[0]][:, :, :h, :w].copy()
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        st = b.init("st", np.array([0, 0], dtype=np.int64))
        en = b.init("en", np.array([h, w], dtype=np.int64))
        ax = b.init("ax", np.array([2, 3], dtype=np.int64))
        return b.node("Slice", [names[srcs[0]], st, en, ax], out, (s[0], s[1], h, w))
    return fn, emit


def _pad_to30():
    def fn(sts, srcs):
        x = sts[srcs[0]]
        y = np.zeros(x.shape[:2] + (30, 30), dtype=np.float32)
        y[:, :, :x.shape[2], :x.shape[3]] = x
        return y
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        pads = b.init("pads", np.array([0, 0, 0, 0, 0, 0, 30 - s[2], 30 - s[3]],
                                       dtype=np.int64))
        return b.node("Pad", [names[srcs[0]], pads], out, (s[0], s[1], 30, 30))
    return fn, emit


def _tile(k):
    def fn(sts, srcs):
        return np.tile(sts[srcs[0]], (1, 1, k, k))
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        rp = b.init("rep", np.array([1, 1, k, k], dtype=np.int64))
        return b.node("Tile", [names[srcs[0]], rp], out, (s[0], s[1], s[2] * k, s[3] * k))
    return fn, emit


def _resize(k):
    def fn(sts, srcs):
        return np.repeat(np.repeat(sts[srcs[0]], k, axis=2), k, axis=3)
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        sc = b.init("scales", np.array([1, 1, k, k], dtype=np.float32))
        return b.node("Resize", [names[srcs[0]], "", sc], out,
                      (s[0], s[1], s[2] * k, s[3] * k), mode="nearest",
                      coordinate_transformation_mode="asymmetric",
                      nearest_mode="floor")
    return fn, emit


def _resize_any(k):
    """Occupancy mask (max over channels) upscaled k× — the 'is this cell
    colored at all' branch of the classic ARC fractal construction."""
    def fn(sts, srcs):
        m = sts[srcs[0]].max(axis=1, keepdims=True)
        return np.repeat(np.repeat(m, k, axis=2), k, axis=3)
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        r = b.node("ReduceMax", [names[srcs[0]]], b.nm("occ"),
                   (s[0], 1, s[2], s[3]), axes=[1], keepdims=1)
        sc = b.init("scales", np.array([1, 1, k, k], dtype=np.float32))
        return b.node("Resize", [r, "", sc], out, (s[0], 1, s[2] * k, s[3] * k),
                      mode="nearest", coordinate_transformation_mode="asymmetric",
                      nearest_mode="floor")
    return fn, emit


def _tile_any(k):
    def fn(sts, srcs):
        m = sts[srcs[0]].max(axis=1, keepdims=True)
        return np.tile(m, (1, 1, k, k))
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        r = b.node("ReduceMax", [names[srcs[0]]], b.nm("occ"),
                   (s[0], 1, s[2], s[3]), axes=[1], keepdims=1)
        rp = b.init("rep", np.array([1, 1, k, k], dtype=np.int64))
        return b.node("Tile", [r, rp], out, (s[0], 1, s[2] * k, s[3] * k))
    return fn, emit


def _fractal_onehot(k, invert=False):
    """One-hot-correct ARC fractal: paste the pattern into block (r,c) iff cell
    (r,c) is non-background (or background, if invert); other blocks become
    solid background. In one-hot space background cells are channel0=1, NOT
    all-zero, so the construction is tile(x)·resize(m) + e0·resize(1-m) with
    m = 1 - x[ch0]. Assumes the state covers exactly the input grid (crop first)."""
    def fn(sts, srcs):
        x = sts[srcs[0]]
        m = x[:, :1] if invert else (1.0 - x[:, :1])
        mr = np.repeat(np.repeat(m, k, axis=2), k, axis=3)
        e0 = np.zeros((1, 10, 1, 1), dtype=np.float32); e0[0, 0] = 1.0
        return (np.tile(x, (1, 1, k, k)) * mr + e0 * (1.0 - mr)).astype(np.float32)
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        H, W = s[2], s[3]
        x = names[srcs[0]]
        st = b.init("st", np.array([0], dtype=np.int64))
        en = b.init("en", np.array([1], dtype=np.int64))
        ax = b.init("ax", np.array([1], dtype=np.int64))
        ch0 = b.node("Slice", [x, st, en, ax], b.nm("ch0"), (1, 1, H, W))
        one = b.init("one", np.array(1.0, dtype=np.float32))
        m = ch0 if invert else b.node("Sub", [one, ch0], b.nm("nb"), (1, 1, H, W))
        sc = b.init("scales", np.array([1, 1, k, k], dtype=np.float32))
        mr = b.node("Resize", [m, "", sc], b.nm("mr"), (1, 1, H * k, W * k),
                    mode="nearest", coordinate_transformation_mode="asymmetric",
                    nearest_mode="floor")
        rp = b.init("rep", np.array([1, 1, k, k], dtype=np.int64))
        til = b.node("Tile", [x, rp], b.nm("til"), (1, 10, H * k, W * k))
        f = b.node("Mul", [til, mr], b.nm("fr"), (1, 10, H * k, W * k))
        inv = b.node("Sub", [one, mr], b.nm("inv"), (1, 1, H * k, W * k))
        e0 = np.zeros((1, 10, 1, 1), dtype=np.float32); e0[0, 0] = 1.0
        g = b.node("Mul", [inv, b.init("e0", e0)], b.nm("bg"), (1, 10, H * k, W * k))
        return b.node("Add", [f, g], out, (1, 10, H * k, W * k))
    return fn, emit


def _stride(k):
    def fn(sts, srcs):
        return sts[srcs[0]][:, :, ::k, ::k].copy()
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        st = b.init("st", np.array([0, 0], dtype=np.int64))
        en = b.init("en", np.array([s[2], s[3]], dtype=np.int64))
        ax = b.init("ax", np.array([2, 3], dtype=np.int64))
        sp = b.init("sp", np.array([k, k], dtype=np.int64))
        oh, ow = (s[2] + k - 1) // k, (s[3] + k - 1) // k
        return b.node("Slice", [names[srcs[0]], st, en, ax, sp], out, (s[0], s[1], oh, ow))
    return fn, emit


def _cumsum(axis, reverse):
    def fn(sts, srcs):
        x = sts[srcs[0]]
        if reverse:
            return np.flip(np.cumsum(np.flip(x, axis=axis), axis=axis), axis=axis).copy()
        return np.cumsum(x, axis=axis, dtype=np.float32)
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        ax = b.init("ax", np.array(axis, dtype=np.int64))
        return b.node("CumSum", [names[srcs[0]], ax], out, s, reverse=int(reverse))
    return fn, emit


def _smear(axis):
    def fn(sts, srcs):
        x = sts[srcs[0]]
        return np.broadcast_to(x.max(axis=axis, keepdims=True), x.shape).copy()
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        rs = list(s); rs[axis] = 1
        r = b.node("ReduceMax", [names[srcs[0]]], b.nm("red"), rs,
                   axes=[axis], keepdims=1)
        rep = [1, 1, 1, 1]; rep[axis] = s[axis]
        rp = b.init("rep", np.array(rep, dtype=np.int64))
        return b.node("Tile", [r, rp], out, s)
    return fn, emit


def _anycolor():
    def fn(sts, srcs):
        return sts[srcs[0]].max(axis=1, keepdims=True)
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        return b.node("ReduceMax", [names[srcs[0]]], out, (s[0], 1, s[2], s[3]),
                      axes=[1], keepdims=1)
    return fn, emit


def _expand_c():
    def fn(sts, srcs):
        return np.repeat(sts[srcs[0]], 10, axis=1)
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        rp = b.init("rep", np.array([1, 10, 1, 1], dtype=np.int64))
        return b.node("Tile", [names[srcs[0]], rp], out, (s[0], 10, s[2], s[3]))
    return fn, emit


def _binarize(th):
    def fn(sts, srcs):
        return (sts[srcs[0]] > th).astype(np.float32)
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        t = b.init("th", np.array(th, dtype=np.float32))
        g = b.node("Greater", [names[srcs[0]], t], b.nm("gt"), s, dtype=BOOL)
        return b.node("Cast", [g], out, s, to=FLOAT)
    return fn, emit


def _chan_mask(mask):
    m = np.asarray(mask, dtype=np.float32).reshape(1, 10, 1, 1)
    def fn(sts, srcs):
        return sts[srcs[0]] * m
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        w = b.init("cmask", m)
        return b.node("Mul", [names[srcs[0]], w], out, s)
    return fn, emit


def _neighbor(include_center):
    k = np.ones((1, 1, 3, 3), dtype=np.float32)
    if not include_center:
        k[0, 0, 1, 1] = 0.0
    def fn(sts, srcs):
        x = sts[srcs[0]]
        y = np.zeros_like(x)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not include_center and dr == 0 and dc == 0:
                    continue
                sh = np.zeros_like(x)
                H, W = x.shape[2], x.shape[3]
                rs, re = max(0, dr), min(H, H + dr)
                cs, ce = max(0, dc), min(W, W + dc)
                sh[:, :, rs:re, cs:ce] = x[:, :, rs - dr:re - dr, cs - dc:ce - dc]
                y += sh
        return y
    def emit(b, names, sts, srcs, out):
        s = _shape1(sts[srcs[0]])
        C = s[1]
        w = np.tile(k, (C, 1, 1, 1))
        wn = b.init("nbw", w)
        return b.node("Conv", [names[srcs[0]], wn], out, s, group=C,
                      kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    return fn, emit


_EWISE = {"mul": ("Mul", np.multiply), "max": ("Max", np.maximum),
          "min": ("Min", np.minimum), "add": ("Add", np.add),
          "sub": ("Sub", np.subtract)}


def _combine(opk, j):
    """state[head] ⊕ state[j]; j=0 is the graph input (memory-free reuse)."""
    op, npf = _EWISE[opk]
    def fn(sts, srcs):
        return npf(sts[srcs[0]], sts[srcs[1]]).astype(np.float32)
    def emit(b, names, sts, srcs, out):
        a, c = sts[srcs[0]], sts[srcs[1]]
        s = np.broadcast_shapes(_shape1(a), _shape1(c))
        return b.node(op, [names[srcs[0]], names[srcs[1]]], out, s)
    return fn, emit


def _composite(opk, ta, tb):
    """f(x) ⊕ g(x) as one template (e.g. fractal = tile_k(x) * resize_k(x))."""
    op, npf = _EWISE[opk]
    def fn(sts, srcs):
        a = ta.fn(sts, srcs)
        bb = tb.fn(sts, srcs)
        return npf(a, bb).astype(np.float32)
    def emit(b, names, sts, srcs, out):
        na = ta.emit(b, names, sts, srcs, b.nm("ca"))
        nb = tb.emit(b, names, sts, srcs, b.nm("cb"))
        sa = next(v for v in b.vis if v.name == na).type.tensor_type.shape.dim
        s = tuple(d.dim_value for d in sa)
        return b.node(op, [na, nb], out, s)
    return fn, emit


def _compat(a, b_):
    try:
        np.broadcast_shapes(a, b_)
        return True
    except ValueError:
        return False


def build_alphabet(task):
    (gi, go, up, dn) = grid_dims(task)
    pal = palette(task)
    A = []
    is30 = lambda s: s[2] == 30 and s[3] == 30  # noqa: E731
    sq = lambda s: s[2] == s[3]                 # noqa: E731

    A.append(T("flip_h", lambda s: True, *_flip(2)))
    A.append(T("flip_w", lambda s: True, *_flip(3)))
    A.append(T("transpose", sq, *_transpose_hw()))
    for d in (1, 2):
        for dr, dc in ((d, 0), (-d, 0), (0, d), (0, -d)):
            A.append(T(f"shift{dr},{dc}", lambda s: True, *_shift(dr, dc)))
    if gi and gi != (30, 30):
        A.append(T(f"crop{gi[0]}x{gi[1]}",
                   lambda s, g=gi: s[2] > g[0] and s[3] > g[1], *_crop(*gi)))
    A.append(T("pad30", lambda s: (s[2] < 30 or s[3] < 30), *_pad_to30()))
    ks = {k for k in (up, 2, 3) if k}
    for k in sorted(ks):
        ok = lambda s, k=k: s[2] * k <= 30 and s[3] * k <= 30  # noqa: E731
        ok10 = lambda s, k=k: s[1] == 10 and s[2] * k <= 30 and s[3] * k <= 30  # noqa: E731
        A.append(T(f"tile{k}", ok, *_tile(k)))
        A.append(T(f"resize{k}", ok, *_resize(k)))
        ta = T(f"tile{k}", ok, *_tile(k))
        tb = T(f"resize{k}", ok, *_resize(k))
        tao = T(f"tileany{k}", ok10, *_tile_any(k))
        tbo = T(f"resizeany{k}", ok10, *_resize_any(k))
        for opk in ("mul", "max"):
            A.append(T(f"fractal{k}_{opk}", ok, *_composite(opk, ta, tb)))
        # tile(x) * resize(occupancy(x)): paste the pattern wherever ANY color;
        # the inverse pairing covers solid-block variants of the same family
        A.append(T(f"fractal_occ{k}", ok10, *_composite("mul", ta, tbo)))
        A.append(T(f"fractal_inv{k}", ok10, *_composite("mul", tb, tao)))
        # one-hot-correct fractal (background = channel0, not all-zero)
        A.append(T(f"fractal_oh{k}", ok10, *_fractal_onehot(k)))
        A.append(T(f"fractal_ohx{k}", ok10, *_fractal_onehot(k, invert=True)))
    if dn:
        A.append(T(f"stride{dn}", lambda s, k=dn: s[2] >= k and s[3] >= k, *_stride(dn)))
    for ax in (2, 3):
        for rev in (False, True):
            A.append(T(f"cumsum{'hw'[ax-2]}{'r' if rev else ''}",
                       lambda s: True, *_cumsum(ax, rev)))
    A.append(T("smear_h", lambda s: True, *_smear(2)))
    A.append(T("smear_w", lambda s: True, *_smear(3)))
    th = T("smear_h", lambda s: True, *_smear(2))
    tw = T("smear_w", lambda s: True, *_smear(3))
    for opk in ("mul", "min", "max"):
        A.append(T(f"cross_{opk}", lambda s: True, *_composite(opk, th, tw)))
    A.append(T("anycolor", lambda s: s[1] == 10, *_anycolor()))
    A.append(T("expand_c", lambda s: s[1] == 1, *_expand_c()))
    A.append(T("bin.5", lambda s: True, *_binarize(0.5)))
    A.append(T("bin0", lambda s: True, *_binarize(0.0)))
    for c in pal:
        m = np.zeros(10); m[c] = 1.0
        A.append(T(f"keep{c}", lambda s: s[1] == 10, *_chan_mask(m)))
    if 0 in pal:
        m = np.ones(10); m[0] = 0.0
        A.append(T("dropbg", lambda s: s[1] == 10, *_chan_mask(m)))
    A.append(T("nbr9", lambda s: True, *_neighbor(True)))
    A.append(T("nbr8", lambda s: True, *_neighbor(False)))
    return A


# ---------------------------------------------------------------------------
# Search nodes, finishers, scoring
# ---------------------------------------------------------------------------
class Node:
    __slots__ = ("steps", "states", "mem", "params", "score")

    def __init__(self, steps, states, mem, params, score=NEUTRAL):
        self.steps, self.states = steps, states
        self.mem, self.params, self.score = mem, params, score


def _bytes_of(shape, dtype=np.float32):
    return int(np.prod(shape[1:])) * np.dtype(dtype).itemsize  # batch dim -> 1


def _tmpl_mem(t, out_state):
    """Intermediate bytes a template's emission adds (its MAIN output included;
    refunded later if that tensor becomes graph `output`). Aux tensors of
    composite/2-node templates approximated by their dominant terms."""
    main = _bytes_of(out_state.shape)
    extra = 0
    nm = t.name
    if nm.startswith(("bin",)):
        extra = _bytes_of(out_state.shape, np.bool_)       # Greater bool tensor
    elif nm.startswith("smear"):
        rs = list(out_state.shape); rs[2 if "h" in nm else 3] = 1
        extra = _bytes_of(tuple(rs))
    elif nm.startswith(("fractal", "cross")):
        extra = 2 * main                                    # f(x) and g(x)
    return main + extra


def direct_hit(state, E):
    if state.shape != E.shape:
        return False
    return bool(np.array_equal((state > 0), E > 0.5))


def solve_linear(state, E):
    """W (C,10) with margin so (state·W > 0) == E exactly; None if impossible.

    Cells whose feature column is all-zero produce W·0 = 0 EXACTLY (every term
    is zero — no fp noise possible), and 0 > 0 is deterministically False, so
    zero-feature off-cells are correct without needing the safety margin."""
    if state.shape[2:] != E.shape[2:] or state.shape[0] != E.shape[0]:
        return None, 1.0
    C = state.shape[1]
    A = state.transpose(0, 2, 3, 1).reshape(-1, C).astype(np.float64)
    Tg = (E.transpose(0, 2, 3, 1).reshape(-1, 10) * 2.0 - 1.0)
    zero_rows = (np.abs(A).sum(axis=1) == 0)[:, None]
    try:
        W, *_ = np.linalg.lstsq(A, Tg, rcond=None)
    except np.linalg.LinAlgError:
        return None, 1.0

    def exact(Wx):
        Y = A @ Wx
        on = Tg > 0
        ok = np.where(on, Y > MARGIN, (Y < -MARGIN) | zero_rows)
        return ok, 1.0 - ok.mean()

    ok, mism = exact(W)
    if mism == 0.0:
        W4 = np.round(W, 4)
        if exact(W4)[1] == 0.0:
            return W4.astype(np.float32), 0.0
        return W.astype(np.float32), 0.0
    return None, float(mism)


def node_score(state, E, ebox):
    """(mismatch, kind). For sub-30x30 states, compare against the top-left
    crop of E (valid because pad30 puts content at the top-left and E is zero
    outside its bounding box `ebox`) — floored above 0 since a pad is missing."""
    if state.shape == E.shape:
        d = 1.0 - float(((state > 0) == (E > 0.5)).mean())
        if d == 0.0:
            return 0.0, "direct"
        _, lm = solve_linear(state, E)
        return min(d, lm), None
    if (state.ndim == 4 and state.shape[0] == E.shape[0] and state.shape[1] == 10
            and ebox[0] <= state.shape[2] <= 30 and ebox[1] <= state.shape[3] <= 30):
        Ec = E[:, :, :state.shape[2], :state.shape[3]]
        d = 1.0 - float(((state > 0) == (Ec > 0.5)).mean())
        _, lm = solve_linear(state, Ec)
        return max(min(d, lm), 1e-4), None
    return NEUTRAL, None


def replay(steps, X):
    """Re-run a chain of (template, srcs) on a fresh batch X."""
    states = [X]
    for t, srcs in steps:
        states.append(t.fn(states, srcs))
    return states


def _first_bad(state, E, W=None):
    """Index of the first example a candidate gets wrong (CEGIS counterexample)."""
    if W is None:
        bad = ((state > 0) != (E > 0.5)).reshape(E.shape[0], -1).any(axis=1)
    else:
        C = state.shape[1]
        A = state.transpose(0, 2, 3, 1).reshape(-1, C)
        pred = (A @ W).reshape(E.shape[0], -1, 10) > 0
        tgt = (E > 0.5).transpose(0, 2, 3, 1).reshape(E.shape[0], -1, 10)
        bad = (pred != tgt).reshape(E.shape[0], -1).any(axis=1)
    idx = np.where(bad)[0]
    return int(idx[0]) if idx.size else None


# ---------------------------------------------------------------------------
# Compile a hit to ONNX
# ---------------------------------------------------------------------------
def compile_hit(steps, states1, W=None):
    """states1: chain states with batch dim 1 (for shapes). W: optional linear
    finisher (C,10). The final tensor is named `output` (memory-free)."""
    b = B()
    names = ["input"]
    last = len(steps) - 1
    for i, (t, srcs) in enumerate(steps):
        is_final = (i == last) and W is None
        out = "output" if is_final else b.nm(t.name.replace(",", "_"))
        names.append(t.emit(b, names, states1, srcs, out))
    if W is not None:
        C = W.shape[0]
        wn = b.init("mixw", W.T.reshape(10, C, 1, 1).astype(np.float32))
        b.node("Conv", [names[-1], wn], "output", (1, 10, 30, 30),
               kernel_shape=[1, 1])
    return b.model()


def est_cost(model):
    params = sum(int(np.prod(i.dims)) for i in model.graph.initializer)
    mem = 0
    for vi in model.graph.value_info:
        tt = vi.type.tensor_type
        n = int(np.prod([d.dim_value for d in tt.shape.dim]))
        mem += n * np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)).itemsize
    return params + mem


# ---------------------------------------------------------------------------
# Main search
# ---------------------------------------------------------------------------
def search(task, seconds=120, depth=4, beam=48, verbose=True):
    (Xp, Ep), (Xf, Ef) = load_batches(task)
    alpha = build_alphabet(task)
    t0 = time.time()
    seen = set()
    probed = set()   # full-set indices already folded into the probe (CEGIS)
    # E's nonzero bounding box, for scoring sub-30x30 states against E's crop
    nz_r = np.where(Ep.any(axis=(0, 1, 3)))[0]
    nz_c = np.where(Ep.any(axis=(0, 1, 2)))[0]
    ebox = (int(nz_r.max()) + 1 if nz_r.size else 0,
            int(nz_c.max()) + 1 if nz_c.size else 0)
    root = Node([], [Xp], 0, 0)
    frontier = [root]
    best = None   # (est_cost, steps, W, model)

    def consider(node, W):
        """Full-set check of a probe-perfect candidate. Returns None on a real
        hit (recorded in `best`); else the index of a counterexample so the
        caller can refine the probe (CEGIS) — probe-equivalent-but-wrong
        constructions stop looking perfect from then on."""
        nonlocal best
        sts_f = replay(node.steps, Xf)
        if W is None:
            if not direct_hit(sts_f[-1], Ef):
                return _first_bad(sts_f[-1], Ef)
        else:
            Wf, m = solve_linear(sts_f[-1], Ef)     # re-solve on the FULL set
            if Wf is None or m > 0.0:
                return _first_bad(sts_f[-1], Ef, W)
            W = Wf
        states1 = [s[:1] for s in sts_f]
        try:
            model = compile_hit(node.steps, states1, W)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"  emit failed [{'+'.join(t.name for t, _ in node.steps)}]: {e}",
                      flush=True)
            return None
        c = est_cost(model)
        if best is None or c < best[0]:
            best = (c, node.steps, W, model)
            if verbose:
                chain = "+".join(t.name for t, _ in node.steps) or "identity"
                fin = "+mix" if W is not None else ""
                print(f"  HIT cost~{c}: {chain}{fin}", flush=True)
        return None

    # Try the RAW INPUT first: a pure recolor solves as W·input — one Conv from
    # `input` straight to `output`, so ~100 params and ZERO memory (both free).
    Wp0, m0 = solve_linear(Xp, Ep)
    if Wp0 is not None and m0 == 0.0:
        bad0 = consider(root, Wp0)
        while bad0 is not None and bad0 not in probed and len(probed) < 12:
            probed.add(bad0)
            Xp = np.concatenate([Xp, Xf[bad0:bad0 + 1]])
            Ep = np.concatenate([Ep, Ef[bad0:bad0 + 1]])
            root.states = [Xp]
            Wp0, m0 = solve_linear(Xp, Ep)
            bad0 = consider(root, Wp0) if (Wp0 is not None and m0 == 0.0) else None

    for d in range(depth):
        cands = []
        for node in frontier:
            if time.time() - t0 > seconds:
                break
            head = len(node.states) - 1
            shape = node.states[head].shape
            expansions = [(t, (head,)) for t in alpha if t.applies(shape)]
            for j in range(head):       # binary combines with any prior state
                pj = node.states[j].shape
                if _compat(shape, pj):
                    for opk in _EWISE:
                        expansions.append((T(f"{opk}@{j}", lambda s: True,
                                             *_combine(opk, j)), (head, j)))
            for t, srcs in expansions:
                try:
                    ns = t.fn(node.states, srcs)
                except Exception:  # noqa: BLE001
                    continue
                h = hashlib.md5(np.round(ns, 3).tobytes()
                                + str(ns.shape).encode()).digest()
                if h in seen:
                    continue
                seen.add(h)
                # candidates carry NO state arrays (thousands × MBs otherwise);
                # survivors get their states rebuilt by replay after selection
                nn = Node(node.steps + [(t, srcs)], None,
                          node.mem + _tmpl_mem(t, ns), node.params)
                sc, kind = node_score(ns, Ep, ebox)
                nn.score = sc
                bad = None
                if kind == "direct":
                    bad = consider(nn, None)     # replays the chain on the full set
                elif sc == 0.0:
                    Wp, m = solve_linear(ns, Ep)
                    if Wp is not None and m == 0.0:
                        bad = consider(nn, Wp)
                if bad is not None and bad not in probed and len(probed) < 12:
                    # CEGIS: fold the counterexample into the probe so this
                    # false-perfect family scores honestly from now on
                    probed.add(bad)
                    Xp = np.concatenate([Xp, Xf[bad:bad + 1]])
                    Ep = np.concatenate([Ep, Ef[bad:bad + 1]])
                    nz_r = np.where(Ep.any(axis=(0, 1, 3)))[0]
                    nz_c = np.where(Ep.any(axis=(0, 1, 2)))[0]
                    ebox = (int(nz_r.max()) + 1 if nz_r.size else 0,
                            int(nz_c.max()) + 1 if nz_c.size else 0)
                    for fr in frontier:
                        fr.states = replay(fr.steps, Xp)
                    if verbose:
                        print(f"  probe += example {bad} (counterexample)", flush=True)
                cands.append(nn)
            if time.time() - t0 > seconds:
                break
        if not cands or time.time() - t0 > seconds:
            break
        cands.sort(key=lambda n: (n.score, n.mem))
        frontier = cands[:beam]
        for nd in frontier:
            nd.states = replay(nd.steps, Xp)
        if verbose:
            bs = frontier[0].score if frontier else 1.0
            print(f"  depth {d + 1}: {len(cands)} states, best mismatch "
                  f"{bs:.4f}, {time.time() - t0:.0f}s", flush=True)
        if best is not None and best[0] <= 64:
            break    # near-floor: params-only single-digit chain, stop early
    return best


# ---------------------------------------------------------------------------
# Per-task driver: search -> golf -> gate -> scheduler
# ---------------------------------------------------------------------------
def run_task(n, seconds=120, depth=4, beam=48, adopt=True, golf=True, verbose=True):
    import gate
    if n in gate.LOCAL_UNEVALUABLE:
        return {"task": n, "found": False, "error": "locally unevaluable"}
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    cur = (gate._load_costs().get(n) or {}).get("cost")
    if verbose:
        print(f"task{n:03d}: enumerating (current cost {cur})", flush=True)
    hit = search(task, seconds=seconds, depth=depth, beam=beam, verbose=verbose)
    out = {"task": n, "found": hit is not None, "current": cur}
    if hit is None:
        if adopt:
            _record(n, dry=True)
        return out
    c, steps, W, model = hit
    out["chain"] = "+".join(t.name for t, _ in steps) + ("+mix" if W is not None else "")
    out["est_cost"] = c
    if golf:
        try:
            from golf_search import golf_search
            gs = golf_search(model, task, time_budget_s=20)
            if gs.get("improved") and gs.get("ready") and gs.get("cost") is not None \
                    and gs["cost"] < c:
                model, c = gs["model"], gs["cost"]
                out["est_cost"] = c
        except Exception:  # noqa: BLE001
            pass
    if not adopt:
        p = ROOT / "work" / "candidates" / f"task{n:03d}.enumdag.onnx"
        onnx.save(model, str(p))
        out["saved"] = str(p)
        return out
    p = ROOT / "work" / "candidates" / f"task{n:03d}.enumdag.onnx"
    onnx.save(model, str(p))
    v = gate.adopt(n, str(p), tag="enumdag")
    p.unlink(missing_ok=True)
    out["adopted"] = bool(v.get("adopted"))
    out["gain"] = v.get("gain")
    out["gate_error"] = v.get("error")
    if not v.get("adopted"):
        _record(n, dry=True)     # adoptions self-record via the gate hook
    return out


def _record(n, dry):
    try:
        import scheduler
        scheduler.record(n, dry=dry, tag="enumdag")
    except Exception:  # noqa: BLE001
        pass


# Families where a short geometric/linear construction plausibly exists; the
# enumerator's hit-rate on semantic families (rearrange_or_fill etc.) is ~0,
# so sweep mode works the friendly ones first regardless of raw slack order.
ENUM_FAMILIES = ("downsample_or_crop", "scale_or_tile", "recolor",
                 "clear_colors", "expand", "in_place_transform")


def sweep_targets(k, any_family=False):
    import scheduler
    rows = scheduler.rank()
    if any_family:
        return [r["task"] for r in rows][:k]
    fams = scheduler._families()
    good = [r["task"] for r in rows if fams.get(r["task"]) in ENUM_FAMILIES]
    rest = [r["task"] for r in rows if fams.get(r["task"]) not in ENUM_FAMILIES]
    return (good + rest)[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", type=int, nargs="?")
    ap.add_argument("--sweep", type=int, default=0,
                    help="run the top-K tasks from the scheduler queue instead")
    ap.add_argument("--seconds", type=int, default=120, help="search budget per task")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--beam", type=int, default=48)
    ap.add_argument("--no-adopt", action="store_true",
                    help="save the candidate to work/candidates/ but do not gate it")
    ap.add_argument("--no-golf", action="store_true",
                    help="skip the golf_search compression pass on hits")
    ap.add_argument("--any-family", action="store_true",
                    help="sweep in raw slack order instead of enum-friendly families first")
    a = ap.parse_args()
    if not a.sweep and a.task is None:
        ap.error("give a task number or --sweep K")
    targets = [a.task]
    if a.sweep:
        targets = sweep_targets(a.sweep, any_family=a.any_family)
        print(f"enum sweep over {targets}", flush=True)
    results = []
    for n in targets:
        try:
            r = run_task(n, seconds=a.seconds, depth=a.depth, beam=a.beam,
                         adopt=not a.no_adopt, golf=not a.no_golf)
        except Exception as e:  # noqa: BLE001
            r = {"task": n, "found": False, "error": str(e)}
        print(json.dumps(r), flush=True)
        results.append(r)
    hits = sum(1 for r in results if r.get("adopted"))
    if len(results) > 1:
        print(f"\nenum sweep done: {hits}/{len(results)} adopted", flush=True)


if __name__ == "__main__":
    main()
