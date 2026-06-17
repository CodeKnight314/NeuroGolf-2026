
import numpy as np
def windows(z):
    H, W = z.shape
    w = np.zeros((H, W), bool)
    for r in range(H):
        a, b = max(0, r-1), min(H-1, r+1)
        w[r] = z[a:b+1].all(0)
    return w
def runs_of(v):
    out = []; W = len(v); c = 0
    while c < W:
        if not v[c]: c += 1; continue
        c2 = c
        while c2+1 < W and v[c2+1]: c2 += 1
        out.append((c, c2)); c = c2+1
    return out
def merged_edges(insts, N):
    cents = sorted(set(c for c, _, _ in insts))
    out = []; i = 0
    while i < len(cents):
        j = i
        while j+1 < len(cents) and cents[j+1] == cents[j]+1: j += 1
        out.append((max(0, cents[i]-1), min(N-1, cents[j]+1)))
        i = j+1
    return out
def components(insts, cap=2):
    insts = sorted(insts); n = len(insts)
    cols = {}
    for c, a, b in insts: cols.setdefault(c, []).append((a, b))
    parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(n):
        c, a, b = insts[i]
        for j in range(n):
            c2, a2, b2 = insts[j]
            d = c2 - c
            if d < 1 or d > 3: continue
            if abs(a2-a) > cap or abs(b2-b) > cap: continue
            # intermediate cols must each hold an instance overlapping [a,b]
            ok = all(any(not (y < a or x > b) for x, y in cols.get(cm, []))
                     for cm in range(c+1, c2))
            if not ok: continue
            pi, pj = find(i), find(j)
            if pi != pj: parent[pi] = pj
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(insts[i])
    return list(comps.values())

def solve(gi, L=13, E3=6, E2=8, T=10, trimlim=4, conscap=1, debug=False):
    H, W = gi.shape
    z = (gi == 0)
    wH = windows(z); wV = windows(z.T)
    instH = [(r, a, b) for r in range(1, H-1) for a, b in runs_of(wH[r]) if b-a+1 >= L]
    instV = [(c, a, b) for c in range(1, W-1) for a, b in runs_of(wV[c]) if b-a+1 >= L]
    covV = np.zeros((H, W), bool)
    for c, a, b in instV: covV[a:b+1, max(0,c-1):c+2] = True
    covH = np.zeros((H, W), bool)
    for r, a, b in instH: covH[max(0,r-1):r+2, a:b+1] = True
    def relaxed(w, cov, strict, NR, NC):
        bych = {}
        for c, a, b in strict: bych.setdefault(c, []).append((a, b))
        inst = []
        for r in range(NR):
            isedge = r in (0, NR-1)
            for a, b in runs_of(w[r]):
                ln = b-a+1
                if ln >= L and not isedge: continue
                touches = (a == 0) or (b == NC-1)
                if not (isedge or touches): continue
                shadow = any(not (y < a or x > b)
                             for cc in (r-1, r+1) for x, y in bych.get(cc, []))
                if shadow: continue
                ev = sum(1 for c in range(a, b+1) if not cov[r, c])
                if ev >= (E2 if isedge else E3):
                    inst.append((r, a, b))
        return inst
    instH2 = relaxed(wH, covV, instH, H, W)
    instV2 = relaxed(wV, np.ascontiguousarray(covH.T), instV, W, H)
    def consense(insts):
        bych = {}
        for c, a, b in insts: bych.setdefault(c, []).append((a, b))
        out = []
        for c, a, b in insts:
            na, nb = a, b
            nbrs = [iv for cc in (c-1, c+1) for iv in bych.get(cc, [])
                    if not (iv[1] < a or iv[0] > b)]
            if nbrs:
                x = max(a, min(x for x, _ in nbrs)); y = min(b, max(y for _, y in nbrs))
                if x - a <= conscap: na = x
                if b - y <= conscap: nb = y
            out.append((c, na, nb))
        return out
    allH = consense(instH + instH2)
    allV = consense(instV + instV2)
    compH = components(allH); compV = components(allV)
    def rectmask(comp, isH):
        m = np.zeros((H, W), bool)
        for c, a, b in comp:
            if isH: m[max(0,c-1):c+2, a:b+1] = True
            else: m[a:b+1, max(0,c-1):c+2] = True
        return m
    comps = [(cp, rectmask(cp, True), True) for cp in compH] + \
            [(cp, rectmask(cp, False), False) for cp in compV]
    n = len(comps)
    accepted = [False]*n
    for i in range(n):
        other = np.zeros((H, W), bool)
        for j in range(n):
            if j != i: other |= comps[j][1]
        if (comps[i][1] & ~other).sum() >= T: accepted[i] = True
    changed = True
    while changed:
        changed = False
        acc = np.zeros((H, W), bool)
        for j in range(n):
            if accepted[j]: acc |= comps[j][1]
        for i in range(n):
            if accepted[i]: continue
            if (comps[i][1] & ~acc).sum() >= T:
                accepted[i] = True; changed = True
    if debug:
        for (cp, m, isH), a in zip(comps, accepted):
            cents = sorted(c for c,_,_ in cp)
            print(("H" if isH else "V"), f"centers {cents[0]}..{cents[-1]}",
                  "runs", sorted(set((x,y) for _,x,y in cp)), "accepted:", a)
    allH = [inst for (cp, m, isH), a in zip(comps, accepted) if a and isH for inst in cp]
    allV = [inst for (cp, m, isH), a in zip(comps, accepted) if a and not isH for inst in cp]
    def comp_edges(comps_list, accepted_flags, want_isH, N):
        out = []
        for (cp, m, isH), a in zip(comps_list, accepted_flags):
            if not a or isH != want_isH: continue
            cents = [c for c, _, _ in cp]
            out.append((max(0, min(cents)-1), min(N-1, max(cents)+1)))
        return sorted(set(out))
    vedges = comp_edges(comps, accepted, False, W)
    hedges = comp_edges(comps, accepted, True, H)
    bar = np.zeros((H, W), bool)
    def paint(insts, edges, mask, NR, NC):
        for r, a, b in insts:
            t1, t2 = a, b
            for (x, y) in edges:
                if 0 < t2 - y <= trimlim and x >= t1 and t2 < NC-1: t2 = y
                if 0 < x - t1 <= trimlim and y <= t2 and t1 > 0: t1 = x
            ct = t1+1 if t1 > 0 else 0
            cb = t2-1 if t2 < NC-1 else NC-1
            if ct <= cb:
                mask[r, ct:cb+1] = True
                if r == 1: mask[0, ct:cb+1] = True
                if r == NR-2: mask[NR-1, ct:cb+1] = True
    paint(allH, vedges, bar, H, W)
    barT = np.zeros((W, H), bool)
    paint(allV, hedges, barT, W, H)
    bar |= barT.T
    return np.where(bar, 3, gi)
