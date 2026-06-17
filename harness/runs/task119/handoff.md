# Handoff — task119

solved: False

## Synthesis
## Task 119 — Bouncing Diagonal Trace

### Rule (verified 266/266 via check_rule — EXACT)
1. Find red (2) block → determine free rect (complement of red stripe on grid edge)
2. Find two teal (8) cells → sort → direction (dr,dc) = sign(last-first)
3. Choose start: if (last_8 + direction) stays in free rect, start from last_8 going (dr,dc); else start from first_8 going (-dr,-dc)
4. Compute wall point: trace from start in travel direction, min of steps-to-boundary-row and steps-to-boundary-col
5. Two line equations: `tdc*r - tdr*c = const1` (through 8s), `tdc*r + tdr*c = const2` (through wall point)
6. Path = cells on either line AND empty (ch0>0.5). Place color 3 there.

**Simplified rule (no explicit free-rect needed in final check):** `path = (on_line1 OR on_line2) AND (ch0==0)` — the red cells naturally block wrong-side extensions. Also verified 266/266.

### ONNX Graph Construction Attempts
- Built a 121-node spec using onnx.helper-style spec JSON
- Graph structure: Slice channels → ArgMax projections for 8-positions and red-bounds → scalar direction/free-rect computation → wall point → line constants → coordinate-grid line checks → Where output
- **Two bugs prevented compilation:**
  1. Duplicate node IDs (`in` appears as both input and a node; `res` used as both op and output)
  2. Node ordering: when I fixed duplicates by popping/re-adding, dependency order broke (nodes referencing undefined predecessors)

### Cost Challenge
- Current solution: 15195 cost
- My graph has ~7 full-grid (1,1,30,30) intermediates = ~25KB memory minimum in fp32
- Need fp16 intermediates or fewer intermediates to beat 15195
- Key expensive nodes: ch0/ch2/ch8 slices (3×3600B), line value broadcasts (2×3600B), line checks (2×3600B), path mask (2×3600B)

### Concrete Next Steps
1. **Fix the spec JSON**: Remove duplicate IDs, ensure correct topological order. The `in` node should only appear as `kind: "input"`. The output node should be the LAST node with `kind: "output"` referencing the preceding op's result.
2. **Submit the fixed spec** to compile_score to verify correctness
3. **Use golf_search** on the working spec to auto-optimize (fp16, CSE, fold)
4. If golf_search doesn't beat 15195, consider: (a) computing line values as broadcast from 1D scalars tdc*ROW and tdr*COL (already done), (b) fusing the final Or+And+Where into fewer intermediates, (c) avoiding the in_grid projection by hardcoding grid bounds assumption (all examples are 12x12 square grids)

### Verified Transform (Python)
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

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Node '_nc_lt_fc0' references unknown node 'next_c'.