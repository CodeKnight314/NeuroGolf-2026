# Handoff — task268

solved: False

## Synthesis

## Rule (VERIFIED 266/266 via check_rule)

The task fills yellow (4) into cells related to a colored shape boundary:

**Interior detection:** Empty cells that have the shape color on BOTH sides in at least one axis (horizontally or vertically) are "interior" cells.

**Perpendicular ray casting:** From interior boundary cells (interior cells adjacent to non-interior non-shape cells), rays extend outward perpendicular to the boundary face, stopping at shape cells or grid edge. This is naturally computed as iterative dilation from interior cells through non-shape cells in ALL directions — shape cells block propagation, so only the correct "open" direction gets filled.

**Diagonal rays:** The topmost and bottommost boundary interior cells (for vertical boundaries) or leftmost/rightmost (for horizontal) each emit ONE 45° diagonal ray. The diagonal direction depends on the boundary orientation:
- Left-facing vertical boundary: topmost emits UP-LEFT (r-c=const), bottommost emits DOWN-LEFT (r+c=const)
- Right-facing: topmost UP-RIGHT (r+c=const), bottommost DOWN-RIGHT (r-c=const)  
- Down-facing horizontal: leftmost DOWN-LEFT (r+c=const), rightmost DOWN-RIGHT (r-c=const)
- Up-facing horizontal: leftmost UP-LEFT (r-c=const), rightmost UP-RIGHT (r+c=const)

## Verified Python transform

```python
def transform(grid):
    g = np.array(grid); h, w = g.shape
    sc = min(set(g.flatten())-{0})
    shape = (g == sc)
    # Interior: shape on both sides horizontally OR vertically
    interior = np.zeros((h,w),dtype=bool)
    for r in range(h):
        for c in range(w):
            if shape[r,c]: continue
            if (np.any(shape[r,:c]) and np.any(shape[r,c+1:])) or \
               (np.any(shape[:r,c]) and np.any(shape[r+1:,c])):
                interior[r,c] = True
    # Boundary = interior cells adjacent to non-interior non-shape
    boundary = []
    for r in range(h):
        for c in range(w):
            if not interior[r,c]: continue
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr,nc=r+dr,c+dc
                if 0<=nr<h and 0<=nc<w and not shape[nr,nc] and not interior[nr,nc]:
                    boundary.append((r,c,dr,dc)); break
    fill = interior.copy()
    from collections import defaultdict
    dir_groups = defaultdict(list)
    for r,c,dr,dc in boundary: dir_groups[(dr,dc)].append((r,c))
    # Perpendicular rays from ALL boundary cells
    for (dr,dc), cells in dir_groups.items():
        for r,c in cells:
            nr,nc=r+dr,c+dc
            while 0<=nr<h and 0<=nc<w and not shape[nr,nc]:
                fill[nr,nc]=True; nr+=dr; nc+=dc
        # Diagonal rays from EXTREME boundary cells only
        if dr==0:  # horizontal perp → vertical boundary line
            rows=[r for r,c in cells]; mn,mx=min(rows),max(rows)
            for r,c in [(r,c) for r,c in cells if r==mn]:
                for ddr,ddc in [(-1,dc),(1,dc)]:  # up-diag, down-diag
                    nr,nc=r+ddr,c+ddc
                    while 0<=nr<h and 0<=nc<w and not shape[nr,nc]:
                        fill[nr,nc]=True; nr+=ddr; nc+=ddc
            for r,c in [(r,c) for r,c in cells if r==mx]:
                for ddr,ddc in [(-1,dc),(1,dc)]:
                    nr,nc=r+ddr,c+ddc
                    while 0<=nr<h and 0<=nc<w and not shape[nr,nc]:
                        fill[nr,nc]=True; nr+=ddr; nc+=ddc
        else:  # vertical perp → horizontal boundary line
            cols=[c for r,c in cells]; mn,mx=min(cols),max(cols)
            for r,c in [(r,c) for r,c in cells if c==mn]:
                for ddr,ddc in [(dr,-1),(dr,1)]:
                    nr,nc=r+ddr,c+ddc
                    while 0<=nr<h and 0<=nc<w and not shape[nr,nc]:
                        fill[nr,nc]=True; nr+=ddr; nc+=ddc
            for r,c in [(r,c) for r,c in cells if c==mx]:
                for ddr,ddc in [(dr,-1),(dr,1)]:
                    nr,nc=r+ddr,c+ddc
                    while 0<=nr<h and 0<=nc<w and not shape[nr,nc]:
                        fill[nr,nc]=True; nr+=ddr; nc+=ddc
    out = g.copy(); out[fill & ~shape] = 4
    return out.tolist()
```

## ONNX translation approach

The perpendicular rays can be computed as **iterative dilation** from interior cells through non-shape cells, using the doubling trick (shifts of 1,2,4,8,16). Shape cells naturally block propagation, so dilating in ALL 4 directions from interior cells produces the correct perpendicular fills without needing to identify boundary direction.

For obstacle-aware dilation, use **CumSum** (opset 11+) to compute cumulative shape counts, then at each doubling step check that no shape exists between source and target: `no_block = (S_cum[c+s] - S_cum[c] == 0)`.

Interior can be computed via ArgMax trick: `leftmost = ArgMax(S, axis=col)`, `rightmost = ArgMax(S * col_idx, axis=col)`, then `Interior_H = (col > leftmost) AND (col < rightmost) AND NOT S`.

The diagonals require extracting scalar positions of extreme boundary cells using ArgMax + Gather, then computing diagonal masks as `Equal(row±col, scalar_D)` AND range conditions AND NOT shape.

## What was tried
- check_rule: Python transform verified 266/266 ✓
- Attempted ONNX graph construction but ran out of turns before completing
- No compile_score call was made

## Next steps
1. Build ONNX model with onnx.helper using opset 14 (CumSum available)
2. Implement: shape mask → CumSum for interior → doubling-trick dilation → diagonal extraction → combine → output
3. Test with compile_score; iterate on errors
4. Current solution costs 18865; target is below that


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)