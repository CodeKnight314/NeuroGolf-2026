"""Scan all 400 tasks for the Trick#1 recolor signature (channel-permutation).

FIXED_RECOLOR: a single global color map c->f(c) reproduces output from input on
  EVERY example. If injective -> one Gather(input, const_perm, axis=1), output free.
PER_EX_RECOLOR: each example is individually a pure per-cell color map, but the map
  varies across examples (data-dependent recolor, e.g. size-rank like task203).
Cross-reference current cost so we hunt the expensive ones first.
"""
import json, glob, os
import numpy as np

WALL = {18,23,34,44,46,54,66,71,74,76,77,80,86,90,96,101,118,133,145,157,158,170,
        205,208,209,216,219,233,243,255,264,265,271,275,277,280,285,286,319,349,
        361,363,366,367,383,392,396}
UNEVAL = {74,96,115,117,146,286,287,325}

costs = json.load(open("work/costs.json"))
def cost_of(tid):
    e = costs.get(str(tid))
    return e["cost"] if e else None

def grid(g):
    return np.array(g, dtype=np.int64)

fixed, perex = [], []
for f in sorted(glob.glob("neurogolf-2026/task*.json")):
    tid = int(os.path.basename(f)[4:7])
    t = json.load(open(f))
    exs = t.get("train", []) + t.get("test", []) + t.get("arc-gen", [])
    if not exs:
        continue
    # --- fixed global map test ---
    gmap = {}
    same_shape = True
    fixed_ok = True
    for ex in exs:
        a = grid(ex["input"]); b = grid(ex["output"])
        if a.shape != b.shape:
            same_shape = False; break
        af = a.flatten(); bf = b.flatten()
        for ic, oc in zip(af.tolist(), bf.tolist()):
            if ic in gmap:
                if gmap[ic] != oc:
                    fixed_ok = False; break
            else:
                gmap[ic] = oc
        if not fixed_ok:
            break
    if not same_shape:
        continue
    if fixed_ok:
        vals = list(gmap.values())
        injective = len(set(vals)) == len(vals)
        identity = all(k == v for k, v in gmap.items())
        fixed.append((tid, cost_of(tid), injective, identity, dict(sorted(gmap.items()))))
        continue
    # --- per-example map test (map may differ per example) ---
    pe_ok = True
    bij_each = True
    for ex in exs:
        a = grid(ex["input"]); b = grid(ex["output"])
        if a.shape != b.shape:
            pe_ok = False; break
        m = {}
        for ic, oc in zip(a.flatten().tolist(), b.flatten().tolist()):
            if ic in m and m[ic] != oc:
                pe_ok = False; break
            m[ic] = oc
        if not pe_ok:
            break
        if len(set(m.values())) != len(m):
            bij_each = False
    if pe_ok:
        perex.append((tid, cost_of(tid), bij_each))

def flags(tid):
    s = []
    if tid in WALL: s.append("WALL")
    if tid in UNEVAL: s.append("UNEVAL")
    return ",".join(s) or "-"

print("=== FIXED_RECOLOR (one global color map; injective -> single const Gather) ===")
for tid, c, inj, idy, gm in sorted(fixed, key=lambda r: -(r[1] or 0)):
    print(f"task{tid:03d}  cost={c}  injective={inj}  identity={idy}  {flags(tid)}  map={gm}")

print("\n=== PER_EX_RECOLOR (each example a pure recolor; map varies -> data-dependent) ===")
for tid, c, bij in sorted(perex, key=lambda r: -(r[1] or 0)):
    print(f"task{tid:03d}  cost={c}  bijective_each={bij}  {flags(tid)}")
