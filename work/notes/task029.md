# task029 — extract rectangle interior (cost 61542 -> 16746, +1.30) [claude-derive]
# (was PARKED r69 as "cheap exact frame-detection unsolved" — SOLVED here, hit the predicted ~+1.3)

Rule (verified 266/266): the input contains exactly one rectangle drawn in a "marker" color —
a HOLLOW box whose color appears ONLY on the frame (never inside the box, never elsewhere).
Output = the box INTERIOR content (input[r0+1:r1, c0+1:c1]) verbatim (all original colors incl
noise), placed at the origin; everything outside the interior is all-zero. Variable output up to 23x23.

## Marker detection — THE OLD BLOCKER, now solved (266/266, UNIQUE; multi-candidate count = 0)
Marker = the nonzero color c whose:
- fullest row count == number of occupied columns  (a row spans the full bbox width = top/bottom edge), AND
- fullest col count == number of occupied rows      (a col spans the full bbox height = left/right edge), AND
- bbox >= 3x3.
Because the marker is a SOLID frame, #occupied-rows == bbox-height H and #occupied-cols == W, so H,W
come free from ReduceSum of occupancy — NO bbox-min planes needed; the whole detector is ReduceSum/
ReduceMax of per-color row/col counts. CHEAPER PROXIES THAT FAIL (do not retry): longest h/v run
258/266; max single-row count 176/266 (r69 said 90 fails); >=2-same-neighbour count 246/266;
count==perimeter 254/266 (13 accidental noise matches). Only the full-EDGE test is exact.

## Construction (16746): occupancy detect (f16) + shift-matrix crop of one-hot straight to output
- rc=Einsum('nkrw->nkr',input) rowcount, cc colcount (f32 einsum -> Cast f16; detection all f16, values
  are small integers exact in f16).
- ro=Min(rc,1) occupancy; Hocc=ReduceSum(ro)=H; maxrow=ReduceMax(rc); r1=ReduceMax(iota*ro). cols sym.
- valid = (maxrow==Wocc)&(maxcol==Hocc)&(Wocc>2.5)&(Hocc>2.5)&colmask0  -> one-hot over colors (f16 Mul).
- bbox scalars via Einsum('nk,nk->n', valid, r1/c1/Hocc/Wocc); offr=r1-H+2, Hi=H-2 (cast to f32).
- shift matrix SR[a,r]=Equal(r, offr+a + 99*(a>=Hi)) (1,30,30): out-of-range output rows a>=Hi get index
  >29 -> Equal false -> that row all-zero. SC analogous. (f32: the extract einsum runs on f32 input.)
- output = Einsum('nkrw,nar,nbw->nkab', input, SR, SC): extracts the ONE-HOT input interior to origin
  and WRITES DIRECTLY TO output (free). Out-of-range a/b -> 0 across all channels = correct out-of-grid.

cost 16746 (params 110, mem 16636). Floor ≈ the two f32 selectors SR,SC (3600 + 900 bool each = 9000)
plus 6 detection planes (~3000 in f16). The f32 selectors are forced (extract einsum runs on f32 input).

## Why one-hot direct-extract beats the value-plane tail the r69 note proposed
The r69 idea (value+1 plane -> crop -> Pad -> Equal re-onehot) measured 18108 here. Extracting the
one-hot input with SR,SC STRAIGHT TO "output" (free) avoids the value plane, the SV plane, and the
re-onehot Equal -> 16636. The result tensor being the graph output makes the whole (1,10,30,30) free;
only the selectors cost.

## Reusable primitives (-> findings.md)
- FRAME / HOLLOW-BOX DETECT: marker = nonzero color with maxrowcount==#occ-cols AND maxcolcount==#occ-rows.
  Solid-frame => #occ-rows==H, so no min/bbox planes; everything from ReduceSum/ReduceMax of occupancy.
- ONE-HOT INTERIOR EXTRACT TO OUTPUT: out=Einsum('nkrw,nar,nbw->nkab',input,SR,SC) with shift matrices
  SR/SC writes the extracted one-hot region straight to "output" (free) — cheapest variable-output crop
  for a contiguous window. Out-of-range output index folded into the offset (+99*(a>=size)).

## Hidden-set assumptions
Always exactly one hollow rectangle in a marker color appearing ONLY on its frame; output is its interior
at origin. Marker bbox always >=3x3 (interior >=1x1). Held 266/266 over train+test+arc-gen.

## r211 WIN — SR/SC index-construction TAIL f16 demote (16746 -> 16138, +0.037, claude-derive)
Sibling of t091 (same Einsum('nkrw,nar,nbw->nkab',input,SR,SC) extract). The detection chain was
ALREADY f16 (rc/cc/ro/co/iro/ico); only the SR/SC index-construction tail (or0/offr/Hi/SRge/SRpush/
SRoa/SRt/SRt3 + SC twin, ~1248B) was still f32 — incl 4 Casts (r1m/c1m/Hm/Wm) that needlessly UP-cast
already-f16 Einsum('nk,nk->n') outputs to f32. Demoting the tail f16 wins ~+0.037, BUT:

### FOOTGUN + FIX — f16-Einsum-in-tail triggers the InsertedPrecisionFreeCast clash.
Naively flipping r1m/c1m/Hm/Wm Cast to=f16 (so the f16 Einsum('nk,nk->n') output flows straight into
an f16 tail) makes ORT FAIL AT LOAD: "Type (tensor(float)) of output arg InsertedPrecisionFreeCast_
safe_name_44 ... does not match expected (tensor(float16))" — ORT's cast transformer can't place its
precision-free cast cleanly when an f16 Einsum feeds an f16 arithmetic tail. t091 didn't hit this (no
Einsum in its tail). FIX (validated, +0.037 ready=True): KEEP r1m/c1m/Hm/Wm as f32 (preserve the
original f16-Einsum->f32-Cast boundary ORT already handles), then add CLEAN f32->f16 casts
r1m16=Cast(r1m,f16)/... and rewire the tail (or0=Sub(r1m16,Hm16) etc.) onto those. The 4 extra
[1] casts cost ~8B (negligible). BYTE-EXACT (same rounding-invariant sentinel argument as t091),
not WALL => hidden-safe. Builder scratch_task029_tailf16.py.

## r216 WIN — OneHot-fold the selector bool (16138 -> 14428, +0.112, claude-derive)
Same lever as t091 (shared one-hot-extract construction). The selection matrices for the terminal
Einsum('nkrw,nar,nbw->nkab',input,SR,SC) were built `SRt[1,30] -Reshape-> SRt3[1,30,1]
-Equal(iotar[1,1,30])-> SR_b[1,30,30] bool(900) -Cast-> SR f32(3600)` (sym SC). The f32 SR/SC are
Einsum-locked (f32 input) but the bool mask + reshape are scaffolding == OneHot. Replace with
`SRt_i=Cast(SRt,int32); SR=OneHot(SRt_i,depth=30,values=f32[0,1],axis=-1)` -> f32 directly. Drops
SR_b/SC_b (1800B) + SRt3/SCt3 + dead iotar/sh1301 inits; adds SRt_i/SCt_i int32 + depth/vals consts.
BYTE-IDENTICAL (SRt integer-valued f16 exact->int32; out-of-range +99 sentinel -> OneHot zeros that
row == Equal all-false). NOT WALL => hidden-safe. opset 14 unchanged. Builder scratch_task029_onehot.py.
See findings.md r216 ONEHOT-FOLD entry; ORT OneHot(11) needs indices+depth same int dtype (int32).
