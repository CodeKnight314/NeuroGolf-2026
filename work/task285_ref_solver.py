import json, sys
import numpy as np
from scipy import ndimage

t = json.load(open("neurogolf-2026/task285.json"))

def solve(g):
    g = np.array(g)
    H, W = g.shape
    out = g.copy()
    # per-color 8-conn comps
    comps = []   # (color, cells set)
    for col in range(1, 10):
        m = (g == col)
        if not m.any(): continue
        lab, nl = ndimage.label(m, np.ones((3,3),int))
        for i in range(1, nl+1):
            cells = set(zip(*np.where(lab == i)))
            comps.append((col, cells))
    shapes = []   # materialized: (color, cells)
    seeds = []    # (color, cell)
    for col, cells in comps:
        if len(cells) >= 2: shapes.append((col, cells))
        else: seeds.append((col, next(iter(cells))))
    # materialized cell -> its comp cells
    owner = {}
    for col, cells in shapes:
        for c in cells: owner[c] = (col, frozenset(cells))
    pend = list(seeds)
    for _ in range(12):
        if not pend: break
        nxt = []
        for col, s in pend:
            done = False
            for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                p = (s[0]+dr, s[1]+dc)
                if p in owner and owner[p][0] != col:
                    pcol, pcells = owner[p]
                    # reflect pcells across edge between p and s
                    newcells = set()
                    for (r, c) in pcells:
                        if dr:  r2, c2 = p[0] + s[0] - r, c
                        else:   r2, c2 = r, p[1] + s[1] - c
                        newcells.add((r2, c2))
                    for (r, c) in newcells:
                        if 0 <= r < H and 0 <= c < W:
                            out[r, c] = col
                    for c in newcells: owner.setdefault(c, (col, frozenset(newcells)))
                    done = True
                    break
            if not done: nxt.append((col, s))
        if len(nxt) == len(pend): break
        pend = nxt
    return out

bad = tot = 0
fails = []
for sp in ("train","test","arc-gen"):
    for kk, ex in enumerate(t.get(sp, [])):
        tot += 1
        got = solve(ex["input"])
        want = np.array(ex["output"])
        if not (got == want).all():
            bad += 1; fails.append((sp,kk))
print(f"exact {tot-bad}/{tot}")
print("fails:", fails[:20])
