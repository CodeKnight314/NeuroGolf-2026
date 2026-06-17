"""Deterministic Tier-1 solvers for NeuroGolf 2026.

Each solver inspects a task and, if it recognizes the transformation, returns a
graph spec (the same JSON the GUI/compiler consume). The driver (solve_all.py)
compiles each spec, fast-filters on train+test, then verifies on the full
arc-gen set and keeps the lowest-cost solution per task.

Solvers never assert correctness themselves -- the scorer is the single source
of truth. They just propose candidates cheaply.
"""

from __future__ import annotations

import numpy as np

CHANNELS, H, W = 10, 30, 30


# ---------------------------------------------------------------------------
def examples(task):
    return task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])


def fit_examples(task):
    """Examples used to FIT a solver (train+test). arc-gen is held out for verify."""
    return task.get("train", []) + task.get("test", [])


def dims(g):
    return (len(g), len(g[0]) if g else 0)


def same_size(task):
    for ex in examples(task):
        if dims(ex["input"]) != dims(ex["output"]):
            return False
    return True


def encode(grid):
    a = np.zeros((CHANNELS, H, W), dtype=np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            a[v, r, c] = 1.0
    return a


def _input_node():
    return {"id": "in", "kind": "input"}


def _output_node(src):
    return {"id": "out", "kind": "output", "inputs": [src]}


def _const(nid, dtype, dimlist, values):
    return {"id": nid, "kind": "constant",
            "tensor": {"dtype": dtype, "dims": list(dimlist), "values": list(values)}}


# ---------------------------------------------------------------------------
# Solver: identity  (cost 0 -> 25 pts)
# ---------------------------------------------------------------------------
def solve_identity(task):
    for ex in examples(task):
        if ex["input"] != ex["output"]:
            return None
    return {"nodes": [_input_node(), _output_node("in")], "positions": {}}


# ---------------------------------------------------------------------------
# Solver: transpose  (rows<->cols; top-left anchored, square or not)
# A canvas Transpose maps (r,c)->(c,r); the top-left grid transposes correctly
# and empty cells stay empty. cost 0 -> 25 pts.
# ---------------------------------------------------------------------------
def solve_transpose(task):
    for ex in examples(task):
        gi, go = ex["input"], ex["output"]
        hi, wi = dims(gi)
        if dims(go) != (wi, hi):
            return None
        for r in range(hi):
            for c in range(wi):
                if go[c][r] != gi[r][c]:
                    return None
    return {"nodes": [
        _input_node(),
        {"id": "t", "kind": "op", "op": "Transpose", "inputs": ["in"], "attrs": {"perm": [0, 1, 3, 2]}},
        _output_node("t"),
    ], "positions": {}}


# ---------------------------------------------------------------------------
# Solver: global color map  (same-size, consistent per-cell color->color)
# 1x1 Conv. cost 100 -> 20.4 pts.
# ---------------------------------------------------------------------------
def solve_color_map(task):
    if not same_size(task):
        return None
    mapping = {}
    for ex in examples(task):
        for r, row in enumerate(ex["input"]):
            for c, s in enumerate(row):
                d = ex["output"][r][c]
                if s in mapping and mapping[s] != d:
                    return None
                mapping[s] = d
    Wm = np.zeros((CHANNELS, CHANNELS, 1, 1), dtype=np.float32)
    for s, d in mapping.items():
        Wm[d, s, 0, 0] = 1.0
    return {"nodes": [
        _input_node(),
        _const("wt", "FLOAT", [CHANNELS, CHANNELS, 1, 1], Wm.reshape(-1).tolist()),
        {"id": "c", "kind": "op", "op": "Conv", "inputs": ["in", "wt"],
         "attrs": {"kernel_shape": [1, 1], "pads": [0, 0, 0, 0], "group": 1}},
        _output_node("c"),
    ], "positions": {}}


# ---------------------------------------------------------------------------
# Solver: auto-fit Conv  (same-size local rule)
# For each output channel, fit a linear-threshold over the kxk input-one-hot
# neighborhood by least squares to +/-1 targets (incl. all empty cells, which
# pushes the bias negative so empty stays empty). Verified exactly downstream.
# k=1 -> cost 110; k=3 -> cost 910.
# ---------------------------------------------------------------------------
def _neighborhood_features(Xin, k):
    """Return (H*W, CHANNELS*k*k) with column order (in_ch, di, dj) matching Conv."""
    pad = k // 2
    Xp = np.pad(Xin, ((0, 0), (pad, pad), (pad, pad)))
    feat = np.zeros((CHANNELS, k, k, H, W), dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            feat[:, di, dj, :, :] = Xp[:, di:di + H, dj:dj + W]
    return feat.reshape(CHANNELS * k * k, H * W).T


def solve_auto_conv(task, k):
    if not same_size(task):
        return None
    F_parts, T_parts = [], []
    for ex in fit_examples(task):
        Xin, Yout = encode(ex["input"]), encode(ex["output"])
        F_parts.append(_neighborhood_features(Xin, k))
        T_parts.append(Yout.reshape(CHANNELS, H * W).T)
    if not F_parts:
        return None
    F = np.vstack(F_parts)
    T = 2.0 * np.vstack(T_parts) - 1.0  # +/-1 targets
    A = np.hstack([F, np.ones((len(F), 1), dtype=np.float32)])
    sol, *_ = np.linalg.lstsq(A, T, rcond=None)  # (CHANNELS*k*k + 1, CHANNELS)
    Wmat = sol[:-1].T.reshape(CHANNELS, CHANNELS, k, k).astype(np.float32)
    b = sol[-1].astype(np.float32)
    pads = [k // 2] * 4
    return {"nodes": [
        _input_node(),
        _const("wt", "FLOAT", [CHANNELS, CHANNELS, k, k], Wmat.reshape(-1).tolist()),
        _const("bt", "FLOAT", [CHANNELS], b.tolist()),
        {"id": "c", "kind": "op", "op": "Conv", "inputs": ["in", "wt", "bt"],
         "attrs": {"kernel_shape": [k, k], "pads": pads, "group": 1}},
        _output_node("c"),
    ], "positions": {}}


# ---------------------------------------------------------------------------
# Size-changing family solvers
# ---------------------------------------------------------------------------
def const_insize(task):
    sizes = {dims(ex["input"]) for ex in examples(task)}
    return sizes.pop() if len(sizes) == 1 else None


def _slice_spec(starts, ends, axes, steps=None):
    nodes = [_input_node(),
             _const("ss", "INT64", [len(starts)], starts),
             _const("se", "INT64", [len(ends)], ends),
             _const("sa", "INT64", [len(axes)], axes)]
    inp = ["in", "ss", "se", "sa"]
    stp = steps or [1] * len(starts)
    if steps is not None:
        nodes.append(_const("st", "INT64", [len(steps)], steps))
        inp.append("st")
    nodes.append({"id": "s", "kind": "op", "op": "Slice", "inputs": inp})
    # The grader requires a (1,10,30,30) output -- pad the slice back up to 30x30
    # (spatial axes 2,3), placing the cropped content at the top-left.
    def _len(s, e, st):
        return max(0, (min(e, 30) - s + st - 1) // st) if st > 0 else 0
    sz = {a: _len(s, e, st) for a, s, e, st in zip(axes, starts, ends, stp)}
    oh, ow = sz.get(2, 30), sz.get(3, 30)
    if oh == 30 and ow == 30:
        nodes.append(_output_node("s"))
    else:
        nodes.append({"id": "p", "kind": "op", "op": "Pad", "inputs": ["s"],
                      "attrs": {"pads": [0, 0, 0, 0, 0, 0, 30 - oh, 30 - ow],
                                "value": 0.0, "mode": "constant"}})
        nodes.append(_output_node("p"))
    return {"nodes": nodes, "positions": {}}


def solve_crop(task):
    """output == input[r0:r1, c0:c1] for a fixed window (anchored to a corner or
    extending to the grid end). Slice. cost ~ a few index params, memory 0."""
    exs = examples(task)
    gi0, go0 = exs[0]["input"], exs[0]["output"]
    ih0, iw0 = dims(gi0); oh0, ow0 = dims(go0)
    if oh0 == 0 or ow0 == 0 or oh0 > ih0 or ow0 > iw0:
        return None
    for r0 in range(ih0 - oh0 + 1):
        for c0 in range(iw0 - ow0 + 1):
            ok = True
            to_end = True
            for ex in exs:
                gi, go = ex["input"], ex["output"]
                ih, iw = dims(gi); oh, ow = dims(go)
                if r0 + oh > ih or c0 + ow > iw:
                    ok = False; break
                if any(gi[r0 + i][c0 + j] != go[i][j]
                       for i in range(oh) for j in range(ow)):
                    ok = False; break
                if not (r0 + oh == ih and c0 + ow == iw):
                    to_end = False
            if not ok:
                continue
            osizes = {dims(ex["output"]) for ex in exs}
            if to_end:
                return _slice_spec([r0, c0], [30, 30], [2, 3])
            if len(osizes) == 1:
                oh, ow = osizes.pop()
                return _slice_spec([r0, c0], [r0 + oh, c0 + ow], [2, 3])
    return None


def solve_downsample(task):
    """output[i][j] == input[k*i][k*j] (stride-k subsample). Slice with steps."""
    exs = examples(task)
    ih0, iw0 = dims(exs[0]["input"]); oh0, ow0 = dims(exs[0]["output"])
    if oh0 == 0 or ow0 == 0 or ih0 % oh0 or iw0 % ow0:
        return None
    k = ih0 // oh0
    if k < 2 or k != iw0 // ow0:
        return None
    for ex in exs:
        gi, go = ex["input"], ex["output"]; ih, iw = dims(gi); oh, ow = dims(go)
        if ih != k * oh or iw != k * ow:
            return None
        if any(gi[k * i][k * j] != go[i][j] for i in range(oh) for j in range(ow)):
            return None
    return _slice_spec([0, 0], [30, 30], [2, 3], steps=[k, k])


def _slice_to_grid(sh, sw):
    return [_input_node(),
            _const("gs", "INT64", [2], [0, 0]),
            _const("ge", "INT64", [2], [sh, sw]),
            _const("ga", "INT64", [2], [2, 3]),
            {"id": "x", "kind": "op", "op": "Slice", "inputs": ["in", "gs", "ge", "ga"]}]


def solve_tile(task):
    """output is the input grid tiled m x n. (constant input size)"""
    S = const_insize(task)
    if S is None:
        return None
    sh, sw = S
    exs = examples(task)
    oh0, ow0 = dims(exs[0]["output"])
    if sh == 0 or sw == 0 or oh0 % sh or ow0 % sw:
        return None
    m, q = oh0 // sh, ow0 // sw
    if m * q <= 1 or m * sh > 30 or q * sw > 30:
        return None
    for ex in exs:
        go = ex["output"]; oh, ow = dims(go)
        if (oh, ow) != (m * sh, q * sw):
            return None
        gi = ex["input"]
        if any(go[r][c] != gi[r % sh][c % sw] for r in range(oh) for c in range(ow)):
            return None
    nodes = _slice_to_grid(sh, sw)
    nodes += [_const("reps", "INT64", [4], [1, 1, m, q]),
              {"id": "t", "kind": "op", "op": "Tile", "inputs": ["x", "reps"]},
              {"id": "p", "kind": "op", "op": "Pad", "inputs": ["t"],
               "attrs": {"pads": [0, 0, 0, 0, 0, 0, 30 - m * sh, 30 - q * sw],
                         "value": 0.0, "mode": "constant"}},
              _output_node("p")]
    return {"nodes": nodes, "positions": {}}


def solve_upscale(task):
    """each input cell -> a KxK block (nearest upscale). (constant input size)"""
    S = const_insize(task)
    if S is None:
        return None
    sh, sw = S
    exs = examples(task)
    oh0, ow0 = dims(exs[0]["output"])
    if sh == 0 or sw == 0 or oh0 % sh or ow0 % sw:
        return None
    K = oh0 // sh
    if K < 2 or K != ow0 // sw or K * sh > 30 or K * sw > 30:
        return None
    for ex in exs:
        go = ex["output"]; oh, ow = dims(go); gi = ex["input"]
        if (oh, ow) != (K * sh, K * sw):
            return None
        if any(go[r][c] != gi[r // K][c // K] for r in range(oh) for c in range(ow)):
            return None
    nodes = _slice_to_grid(sh, sw)
    nodes += [_const("sc", "FLOAT", [4], [1, 1, K, K]),
              {"id": "u", "kind": "op", "op": "Resize", "inputs": ["x", "sc"],
               "attrs": {"mode": "nearest"}},
              {"id": "p", "kind": "op", "op": "Pad", "inputs": ["u"],
               "attrs": {"pads": [0, 0, 0, 0, 0, 0, 30 - K * sh, 30 - K * sw],
                         "value": 0.0, "mode": "constant"}},
              _output_node("p")]
    return {"nodes": nodes, "positions": {}}


def solve_fractal(task):
    """Fractal/Kronecker: out[n*r+i][n*c+j] = in[i][j] if in[r][c]!=0 else 0,
    for n x n input -> n^2 x n^2 output. (constant square input)"""
    S = const_insize(task)
    if S is None or S[0] != S[1]:
        return None
    n = S[0]
    if n < 2 or n * n > 30:
        return None
    exs = examples(task)
    if any(dims(ex["output"]) != (n * n, n * n) for ex in exs):
        return None
    for ex in exs:
        gi, go = ex["input"], ex["output"]
        for r in range(n):
            for c in range(n):
                on = gi[r][c] != 0
                for i in range(n):
                    for j in range(n):
                        if go[n * r + i][n * c + j] != (gi[i][j] if on else 0):
                            return None
    e = 30 - n * n
    return {"nodes": [
        _input_node(),
        _const("ss", "INT64", [2], [0, 0]), _const("se", "INT64", [2], [n, n]),
        _const("sa", "INT64", [2], [2, 3]),
        {"id": "x", "kind": "op", "op": "Slice", "inputs": ["in", "ss", "se", "sa"]},
        _const("wp", "FLOAT", [1, CHANNELS, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        {"id": "m", "kind": "op", "op": "Conv", "inputs": ["x", "wp"],
         "attrs": {"kernel_shape": [1, 1], "pads": [0, 0, 0, 0], "group": 1}},
        _const("sc", "FLOAT", [4], [1, 1, n, n]),
        {"id": "um", "kind": "op", "op": "Resize", "inputs": ["m", "sc"], "attrs": {"mode": "nearest"}},
        _const("reps", "INT64", [4], [1, 1, n, n]),
        {"id": "tx", "kind": "op", "op": "Tile", "inputs": ["x", "reps"]},
        {"id": "core", "kind": "op", "op": "Mul", "inputs": ["um", "tx"]},
        _const("c0s", "INT64", [1], [0]), _const("c0e", "INT64", [1], [1]),
        _const("c0a", "INT64", [1], [1]),
        {"id": "x0", "kind": "op", "op": "Slice", "inputs": ["x", "c0s", "c0e", "c0a"]},
        {"id": "ux0", "kind": "op", "op": "Resize", "inputs": ["x0", "sc"], "attrs": {"mode": "nearest"}},
        {"id": "uxc", "kind": "op", "op": "Pad", "inputs": ["ux0"],
         "attrs": {"pads": [0, 0, 0, 0, 0, CHANNELS - 1, 0, 0], "value": 0.0, "mode": "constant"}},
        {"id": "o9", "kind": "op", "op": "Add", "inputs": ["core", "uxc"]},
        {"id": "oo", "kind": "op", "op": "Pad", "inputs": ["o9"],
         "attrs": {"pads": [0, 0, 0, 0, 0, 0, e, e], "value": 0.0, "mode": "constant"}},
        _output_node("oo"),
    ], "positions": {}}


# ---------------------------------------------------------------------------
# Registry: (name, fn). Ordered cheap->expensive; the driver keeps min cost.
# ---------------------------------------------------------------------------
SOLVERS = [
    ("identity", solve_identity),
    ("transpose", solve_transpose),
    ("crop", solve_crop),
    ("downsample", solve_downsample),
    ("color_map", solve_color_map),
    ("conv1", lambda t: solve_auto_conv(t, 1)),
    ("conv3", lambda t: solve_auto_conv(t, 3)),
    ("tile", solve_tile),
    ("upscale", solve_upscale),
    ("fractal", solve_fractal),
]
