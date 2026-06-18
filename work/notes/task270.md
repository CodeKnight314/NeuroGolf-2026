# task270 — cross-arms toward partners (claude-derive, 25501 -> 10875, +0.85)

First-ever golf (was MISSING from canon = original fleet net, never touched). FIXED 15x15.

## RULE (numpy 266/266)
Input has exactly two singleton "center" cells: one color **1**, one color **2**. Plus scattered cells
of color **7** (partner of the 1-center) and **3** (partner of the 2-center), and nothing else matters.
For each center at (r,c): for each of the 4 directions (up/down/left/right), if a partner-color cell
exists **anywhere along that row/col half-line**, draw a single arm cell adjacent to the center in that
direction, in the partner color. The center keeps its own color. Everything else is cleared.
Color pairing is FIXED: center 1 <-> arm 7, center 2 <-> arm 3 (verified over all 266; both centers are
always singletons). Floating partners not in the center's row/col are ignored.

## CONSTRUCTION (scratch_task270_cross.py, 2-channel batched)
Both centers handled at once in the channel dim (ch0=1/7, ch1=2/3):
- `C,P (1,2,15,15)` = center/partner masks via channel-select+crop einsum `nkij,ck,pi,qj->ncpq`
  (wc selects {1,2}, wp selects {7,3}; E=eye(30)[:15]). f32 crop then Cast f16 (the f32 crops are the
  single biggest cost, 3600B = entry fee).
- `centerRow=ReduceMax(C,axis3)`, `centerCol=ReduceMax(C,axis2)` — single-cell -> its row/col mask.
- `colProfile/rowProfile` = partners along the center's col/row, via **masked-projection einsum**
  `ncij,ncyj->nciy` (NO full (1,2,15,15) product plane — the mask is contracted inside the einsum).
- **Directional gate** (has U/D/L/R): strict-lower triangular `Tl` gives the prefix-count of partners
  before the center along the line (`ai,nciy->ncay`); the SAME Tl gives the suffix (after) via index swap
  `ia,nciy->ncay`. Read the count at the center index (`Mul` by centerRow/Col + ReduceSum), `Greater 0`.
- **Arm placement**: shift the center row/col mask by 1 with a single shift matrix `Zu` (Zu[a,b]=b==a+1);
  down/right reuse Zu transposed via index swap (`ba,ncby->ncay`). Gate each by its has-flag.
- **Value plane folded into 3 einsums** (no per-cell value planes): outer-product of the gated arm
  row/col vectors times the partner-color weight AND channel-contracted in ONE op
  `ncim,ncmj,zc->nzij` (pvW=[7,3]); same for the center `ncij,zc->nzij` (cvW=[1,2]). The size-1 dims
  serve as the shared contraction index m. `Sum(Vcenter,VarmV,VarmH,ones15)` = V+1 in one variadic op.
- Tail: Cast uint8, Pad to 30x30 (900B), Equal vs uint8 palette 1..10 -> output.

## COST 10875 = 1190p + 9685m. Memory split: f32 crops Cf/Pf 3600, f16 C/P 1800, value einsums
~1350, padded 900, the rest tiny 1-D profile/gate temps. The f32 crop entry fee dominates; everything
else is 1-D. NO further obvious headroom without killing the f32 crop (would need a free f16 input crop).

## HIDDEN-SET ASSUMPTIONS: exactly one color-1 and one color-2 singleton; partner colors exactly 7/3;
grid fixed 15x15 fully in-grid (no IG mask needed). Holds across all 266 local; principled (geometry,
no fit) so should transfer.

## tick58 (2026-06-17, claude-derive) 10651 -> 9331, +0.132 — REDUCE-BEFORE-CAST
The note said "NO further headroom without killing the f32 crop" — WRONG. The f32 crops Cf/Pf (1800
each, the real floor) stay, but the f16 casts C,P (900 each = 1800B) were pure waste: each was only
consumed to make SMALL reductions/projections.
  - centerRow/centerCol: Cast(ReduceMax(Cf f32, ax3/ax2)) instead of ReduceMax(C f16) — reduce on
    the f32 crop, cast the (1,2,15,1)/(1,2,1,15) result. Masks 0/1 -> exact in f16.
  - Vcenter rebuilt from centerRow (x) centerCol via the size-1-contraction einsum
    'ncim,ncmj,zc->nzij' (single-cell mask = row-mask (x) col-mask), so C is never needed.
  - colProfile/rowProfile: Einsum(Pf f32, CfCm/CfRm f32) then Cast the (1,2,15,1) result. Counts
    <=15 -> exact in both dtypes. So P is never needed either.
Drop C+P (-1800), add 4 small f32 reduce/proj temps (+480). Net -1320. 266/266 byte-identical.
REUSABLE (findings tick58): whenever a forced-f32 crop/plane is Cast to f16 only to feed REDUCEs or
mask-contracting einsums, push the reduce/projection up onto the f32 tensor and cast the small
result — the full f16 plane vanishes. Safe iff values are integers exactly representable in both
dtypes (0/1 masks, small counts). Generalizes the einsum-crop family to the f16-cast boundary.

## DRY (claude-derive, post-tick58) — value-einsum merge parked
9331 cost. Re-confirmed Cf/Pf f32 [1,2,15,15] (1800 ea, input-coupled Einsum 'nkij,ck,pi,qj->ncpq')
are the irreducible floor. Vcenter/VarmV/VarmH f16 (450 ea, Einsum 'ncim,ncmj,zc->nzij') are
Einsum-float-locked → can't u8; Vp1=Sum(3 arms,ones15)→Vu8=Cast already minimal.
PARKED LEVER (est −470..−870B, risky): merge the 3 arm einsums + the +1 into ONE stacked-arm einsum
'ncaim,ncamj,zca->nzij' where RowStack=Concat([centerRow,vertRow,centerRow,ones],a-axis),
ColStack=Concat([centerCol,centerCol,horizCol,ones]), Wstack[z,c,a] folds cvW/pvW/(+1 via the ones
arm, set Σ_c W[z,c,3]=1). Removes Vcenter/VarmV/VarmH/Vp1 (1800B) but adds 8 Unsqueeze + 2 Concat +
RowStack/ColStack (~480B) + Vmerged(450) — the scaffolding eats most of the gain, hence parked.
Worth it only if the stacks can be built without per-arm Unsqueeze overhead. 266/266 must hold.
