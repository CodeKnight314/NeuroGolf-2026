# Handoff — task119

solved: False

## Synthesis
TASK 119 — Bouncing diagonal with one bounce

RULE (verified all 266/266 via check_rule):
1. Find red (2) block boundaries → free rectangle (complement of red stripe)
2. Find 8 positions; first/last by (row,col) sort → direction (dr,dc) = sign(last-first)
3. Trace from last 8 in (dr,dc); if next cell out of free rect, reverse to first 8 in (-dr,-dc)
4. Compute wall point at free rect boundary (min of row-steps, col-steps)
5. Two line equations: segment1: dc*r - dr*c = const1 (through 8s), segment2: dc*r + dr*c = const2 (through wall)
6. Path = cells on either line AND in free rect AND empty (ch0>0). Place color 3 there.

Verified working Python:
```python
def transform(grid):
    g = np.array(grid); H,W = g.shape
    red_mask = (g==2); fr0,fr1,fc0,fc1 = 0,H-1,0,W-1
    if red_mask.any():
        rr=np.where(red_mask.any(axis=1))[0]; rc=np.where(red_mask.any(axis=0))[0]
        r0,r1,c0,c1 = int(rr[0]),int(rr[-1]),int(rc[0]),int(rc[-1])
        if r0==0 and r1==H-1:
            if c0==0: fc0=c1+1
            else: fc1=c0-1
        elif c0==0 and c1==W-1:
            if r0==0: fr0=r1+1
            else: fr1=r0-1
    eights=[(int(r),int(c)) for r,c in zip(*np.where(g==8))]
    if len(eights)<2: return [row[:] for row in grid]
    eights.sort(); r0e,c0e=eights[0]; r1e,c1e=eights[-1]
    dr=1 if r1e>r0e else(-1 if r1e<r0e else 0)
    dc=1 if c1e>c0e else(-1 if c1e<c0e else 0)
    if dr==0 or dc==0: return [row[:] for row in grid]
    if fr0<=r1e+dr<=fr1 and fc0<=c1e+dc<=fc1: sr,sc,tdr,tdc=r1e,c1e,dr,dc
    else: sr,sc,tdr,tdc=r0e,c0e,-dr,-dc
    steps=[]
    if tdr==1: steps.append(fr1-sr)
    else: steps.append(sr-fr0)
    if tdc==1: steps.append(fc1-sc)
    else: steps.append(sc-fc0)
    k1=min(steps); rw,cw=sr+k1*tdr,sc+k1*tdc
    const1=tdc*sr-tdr*sc; const2=tdc*rw+tdr*cw
    rows,cols=np.meshgrid(np.arange(H),np.arange(W),indexing='ij')
    on1=(tdc*rows-tdr*cols==const1); on2=(tdc*rows+tdr*cols==const2)
    in_free=(rows>=fr0)&(rows<=fr1)&(cols>=fc0)&(cols<=fc1)
    path=(on1|on2)&in_free&(g==0); result=g.copy(); result[path]=3
    return result.tolist()
```

COST CHALLENGE: Current solution costs 15195. The bottleneck is that output assembly requires either a (1,10,30,30) intermediate (~18000 bytes fp16) via Mul+Add, or ~10 channel Slices for Concat (~18000 bytes). The path computation itself needs data-dependent scalars (dr,dc,const1,const2,free-rect bounds) computed from ArgMax/Gather/Where on the 8-mask and red-mask, each producing (1,1,30,30) intermediates. Total intermediates easily exceed budget.

APPROACHES TRIED:
- Conv-based direction detection: works for 2-8 cases but ties on V-shapes (3 8's)
- Coordinate-grid line equation approach: correct but requires many data-dependent scalars
- Ray-tracing (shift+OR doubling): too many intermediates per direction
- Concat channel assembly: avoids (1,10,30,30) intermediate but needs many Slices

KEY INSIGHT for next model: The "on_line AND in_free AND empty" approach works WITHOUT explicit range constraints — the red block / grid boundary naturally excludes wrong-side cells. The trick is that segment1 line through 8s and segment2 reflected line through wall point, combined with `ch0>0` (empty), correctly selects exactly the bouncing path cells. The free rect boundary check IS needed but can be simplified: `in_free` ≈ `(ch2==0) AND (within grid)` since red is always a full-height or full-width stripe.

NEXT STEPS:
1. Build graph using onnx.helper directly in run_python (not spec JSON) for speed
2. Use fp16 intermediates where possible
3. Try making a Conv on ch8 produce a combined direction+const1 indicator
4. Explore whether the current solution's Conv+Where+Neg+Sub+Mul+Add structure can be replicated more cheaply
5. Consider golf_search on any working spec to auto-optimize

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)