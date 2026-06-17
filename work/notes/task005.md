# task005 — directional ray stamps (cost 36250, was 95934, +0.97) [claude-derive]

Rule (verified 266/266): one complete 3x3 template shape (color T = max-count
among colors whose bbox fits 3x3 — plain max-count FAILS when one fragment
color appears in 2+ directions); fragments sit in 3x3 boxes at center+4d for
up to 8 directions d. Output = template + full template-pattern stamps in
each fragment's color at centers +4kd (k>=1), continuing while the 3x3 box
still intersects the 21x21 grid (CENTERS GO TO -1 AND 21 — clipped stamps).

Net (opset 14, ~70 nodes; scratch_task005_raystamps.py):
- bbox battery: Greater(profiles)+cast, 4 ArgMax (select_last for max), spans
  int64; T = ArgMax(count * [span<=2] * nzmask).
- P kernel = dynamic 3-AXIS Slice of input [T, tr0, tc0] -> (1,1,3,3), free
  read of the pattern; used directly as ConvTranspose weight (unflipped).
- fragment colors: Pad(IV value plane, 4) then 8 tiny (1,1,3,3) slices +
  ReduceMax — padding makes off-grid boxes read exact zeros (clamped Slice
  starts would read the template and produce phantom stamps).
- ray driver D on a 31x31 domain with iotas from -1 (stamp centers at -1
  exist!): axis rays = uz*hv + vv*vz broadcast outer products of mod-4-gated
  sign vectors; diagonal rays = Where(Equal(ciota, u+tc / tc-u), dvals,
  axis-terms) — f16 Where IS in ORT CPU (bool Where is NOT). Bounds [<=21]
  folded into the 1-D pieces as const bool masks.
- stamps = ConvTranspose(D, Pk, pads=[2,2,1,1]) (31-domain -> 30 canvas);
  Vfull = Max(IV + sentinel-100 const plane, V); Equal(palette) bool out.

## DONE — coordinate-rightsize 31 -> 23 (36250 -> 30613, +0.169, r178) [claude-derive, 2026-06-15]
Built exactly as scoped below. 266/266 byte-exact. The clean fix turned out simple once geometry
was understood: (1) truncate i13/i14/i15/i16 to first 23 entries (coords -1..21); (2) ConvTranspose
pads [2,2,1,1]->[2,2,0,0] (pad_end 1->0 KEEPS canvas coord 22, the bleed from coord-21 stamp), CT
output 23x23; (3) append Pad [0,0,0,0,0,0,7,7] cval 0 -> 30x30 for the Max. CRITICAL build footgun:
do NOT `del value_info[:]`+re-infer — t61 (the CT kernel) is a DYNAMIC Slice of input so its shape
is uninferrable; instead PATCH value_info in place (rewrite every spatial dim 31->23, since 31 lives
only in the coord domain; canvas=30, value-pad=38) and add t183_pre [1,1,23,23] f16. Both estimates
(footguns #1/#2) were handled by the pad_end=0 + restoring-Pad; no misalignment. Original analysis
(why cheap levers floored, the geometry) preserved below for the record.

## ORIGINAL audit — coordinate-rightsize 31 -> 23 (≈ +0.14), 2026-06-15
Re-audited at the top of the queue (cost 36250, fixed 21x21, NON-WALL, recover~18244 per crop_scan).
Cheap levers are FLOORED: dtype (t53 value plane + t22/t23 projections are raw-input-reader f32 —
can't f16 without an 18000B input cast), and FRONT-CROP BACKFIRES (Slice(input)->[1,10,21,21] f32 =
17640B new, only relieves ~5600B because the dominant 31x31 planes are a FIXED coord system, not
input-derived; net +12000, same large-grid backfire as t182).

The ONE real lever: the ray-driver domain D and the five outer-product stamp planes (t166/167/168/
175/182 f16 [1,1,31,31] 1922 ea = 9610 + t173/174/180 bool 961 ea) live on the 31-coordinate domain
(coords -1..29 via i13/i14 ramps, i15/i16 validity masks). But this net only uses centers -1..21
("Bounds [<=21]" above) ⇒ coords 22..29 (8 of 31 entries) are DEAD. Truncate i13/i14/i15/i16 along
the 31-axis to **N=23 (coords -1..21)**; `del g.value_info[:]`+infer_shapes auto-shrinks every 31x31
plane to 23x23 (1922->1058 f16, 961->529 bool ⇒ ~ -5600). cost 36250 -> ~31600.

Two footguns (why DEFERRED, not built this tick — multi-iteration debug for a marginal +0.14):
1. **ConvTranspose bleed/size.** stamps = ConvTranspose(D[23x23], Pk 3x3, pads [2,2,1,1]) -> 22x22
   (was 31->30). Output is now 22 not 30; must append a Pad 22->30 (coords 22..29 = background 0).
   Verify the original t183 is 0 beyond the truncated region BEFORE relying on zero-pad (3x3 kernel
   bleeds ±1 — task034 g+b rule; N=23 already includes coord 21 so the bleed from 21 lands at 22,
   which the pad supplies as 0 only if the stamp at 21 doesn't paint row 22 in-canvas — CHECK).
2. **Pad-offset alignment.** The [2,2,1,1] ConvTranspose pads shift the coord origin; the restoring
   Pad must place the 22x22 result at the SAME canvas origin so Max(t55, t183) stays aligned. Get
   the begin/end offsets exactly or it silently misaligns vs the 30x30 value plane.
Hidden-safe: fixed 21x21 ⇒ local gate == hidden; a wrong N just fails the local byte-exact gate.
Pick up in a dedicated tick. See [[neurogolf-state-2026-06-10]] (task034 kernel/crop-rightsize).
