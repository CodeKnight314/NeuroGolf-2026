import json, sys
import numpy as np
from scipy import ndimage
from collections import defaultdict

t = json.load(open("neurogolf-2026/task233.json"))
RANK = {0:0, 2:1, 4:2, 6:3, 1:4, 3:5, 5:6, 7:7}

def orientations(p):
    outs=[]
    for k in range(4):
        q=np.rot90(p,k); outs.append(q); outs.append(q[:,::-1])
    return outs

def solve(g):
    g = np.array(g)
    m2=(g==2)
    lab,nl = ndimage.label(m2,np.ones((3,3),int))
    best=None
    for i in range(1,nl+1):
        rr,cc=np.where(lab==i)
        r0,r1,c0,c1=rr.min(),rr.max(),cc.min(),cc.max()
        a=(r1-r0+1)*(c1-c0+1)
        if best is None or a>best[0]: best=(a,(r0,r1,c0,c1))
    r0,r1,c0,c1=best[1]
    rect=g[r0:r1+1,c0:c1+1]; H,W=rect.shape
    holes=(rect==0)
    mask=np.ones_like(g,bool); mask[r0:r1+1,c0:c1+1]=False
    labp,npp=ndimage.label((g!=0)&mask,np.ones((3,3),int))
    patches=[]
    for i in range(1,npp+1):
        rr,cc=np.where(labp==i)
        patches.append(g[rr.min():rr.max()+1,cc.min():cc.max()+1])
    groups = defaultdict(list)
    for pi,p in enumerate(patches):
        seen=set()
        for oi,o in enumerate(orientations(p)):
            k=o.tobytes()
            if k in seen: continue
            seen.add(k)
            om=(o==2)
            if om.all(): continue
            for rr in range(H-2):
                for cc2 in range(W-2):
                    w=holes[rr:rr+3,cc2:cc2+3]
                    if not (w==om).all(): continue
                    win=np.zeros((H,W),bool); win[rr:rr+3,cc2:cc2+3]=True
                    wh=np.zeros((H,W),bool); wh[rr:rr+3,cc2:cc2+3]=w
                    neigh=ndimage.binary_dilation(wh,np.ones((3,3),bool))
                    if (neigh & holes & ~win).any(): continue
                    cells=frozenset(zip(*np.where(wh)))
                    groups[cells].append((RANK[oi],rr,cc2,np.where(om,2,o)))
    # one representative per footprint (orientation tie-break)
    cands = []
    for cells, cl in groups.items():
        cl.sort(key=lambda x:(x[0],x[1],x[2]))
        cands.append((cells, cl[0]))
    allholes = set(zip(*np.where(holes)))
    # exact cover by unit propagation
    chosen = []
    active = list(range(len(cands)))
    covered = set()
    changed = True
    while changed:
        changed = False
        cellmap = defaultdict(list)
        for i in active:
            for cell in cands[i][0]:
                cellmap[cell].append(i)
        for cell in allholes - covered:
            opts = cellmap.get(cell, [])
            if len(opts) == 1:
                i = opts[0]
                chosen.append(i)
                covered |= cands[i][0]
                active = [j for j in active if j == i or not (cands[j][0] & cands[i][0])]
                active.remove(i)
                changed = True
                break
    # any remaining active candidates whose footprints are disjoint & uncovered: take them
    for i in active:
        if not (cands[i][0] & covered):
            chosen.append(i); covered |= cands[i][0]
    out = rect.copy(); out[holes]=2
    for i in chosen:
        rk,rr,cc2,sub = cands[i][1]
        out[rr:rr+3,cc2:cc2+3]=sub
    return out

bad=tot=0; fails=[]
for sp in ("train","test","arc-gen"):
    for kk, ex in enumerate(t.get(sp, [])):
        tot += 1
        got = solve(ex["input"])
        want = np.array(ex["output"])
        if got.shape != want.shape or not (got==want).all():
            bad += 1; fails.append((sp,kk))
print(f"exact {tot-bad}/{tot}")
print("fails:", fails)
