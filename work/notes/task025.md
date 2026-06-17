# task025 — fly-to-line v3 (cost 29544, was 44102, +0.40) [claude-derive]

Rule (266/266): grids have 1-3 full lines (vertical OR horizontal per
grid, one line per color); scattered cells fly perpendicular to their
color's line and land adjacent on their own side; colors without a
line are REMOVED; lines stay. No collisions / multi-per-side / mixed
orientations anywhere in the data (checked).

Build (scratch_task025_flyline.py, opset 14, ~50 nodes vs 117):
- Whole output = ONE free Equal(chiota f16, VN (30,30) f16). Removal is
  free because VN never copies the input. Out-of-grid cells get NaN via
  Where(rowocc x colocc And-grid) so no channel matches (one-hot
  all-zero beyond grid).
- line detect: Equal(colsum (10,30) einsum "bvrc->vc", H + 100*e0)
  — the +100 on ch0 kills empty-column false lines; Equal+Cast beats
  Sub+Relu by 900B/axis. Unified Lv (10,) = einsum(ffv,iota) +
  einsum(ffh,iota) works for row or col lines; hasv likewise;
  orientation isV = ReduceMax(ffv).
- side masks GL (2,10,30): [c>=L+1] and [c<=L-1] as ONE stacked
  GreaterOrEqual via iotaPM = stack(iota, -iota) (2,1,30) vs
  rhs = stack(L+1, 1-L) — negate both sides to flip the inequality.
- side existence: Greater(einsum("bvrc,tvc->tvr", input, GL), .5)
  (multiplicity insurance); horizontal twin reuses the SAME GL/E2/lineE
  tensors (built from unified Lv), gated by hv*isV / hv*isH weights.
- VN = Sum(einsum("tvr,tvd,v->rd", Sv, E2, hvV),
           einsum("tvc,tvs,v->sc", Sh, E2, hvH),
           lineV (30,), lineH (30,1))   # variadic Sum, broadcasts
- residual fat: SCv/SCh f32 side einsums 4.8K, VN block 7.2K, GL 2.4K.

## r212 WIN — detection-chain (t30/t32) f16 demote (29544 -> 28426, +0.0386) [claude-derive]
3rd einsum-extract-wall sibling (after t091/t029). The WALLED f32 is the input-reader einsums
(t16/t17 bvrc->r/c, t25/t26 bvrc->vc/vr, t57/t58=Einsum(input,t52)) + the selector t52=Cast(bool,f32)
that feeds t57/t58 + threshold consts i6/i8 + the whole t35.. arith tail. The ONE big demotable f32
holdout was the line-detect pair **t30/t32 = Cast(Equal(t25,t27/t26,t28) bool, to=f32) [10,30] 1200B
EACH** — 0.0/1.0 occupancy, downstream of the f32 readers but only its bool->f32 Cast needs flipping.
Demote t30/t32 -> f16 (+ i0/i1 the 'vc,c->v' Einsum weights). Saved ~1118B.

### FOOTGUN (r212 clash) — and the bridge fix.
Demoting t30/t32 makes their consumers t33/t34/t36/t37 = Einsum('vc,c->v') f16, and those feed f16
Adds (t35/t38) -> the InsertedPrecisionFreeCast LOAD failure (manifests ONLY in the scorer's
profiled+sanitized session, NOT a vanilla onnxruntime load — so check via scorer.evaluate, not a bare
session). NOTE the t068-071 Einsums were ALREADY f16->Sum and never clashed; only newly-demoted
f16-Einsum->f16-arith boundaries trip it. FIX (t029 v2 pattern): keep the win on t30/t32 but BRIDGE
every f16 island output back to f32 with a clean Cast (t33/t34/t36/t37 Einsum outs + t39=ReduceMax(t30)
out -> t33b/t34b/t36b/t37b/t39b f32), rewire the f32 tail (t35/t38 Add, t40 Reshape) onto the *b names.
5 bridge casts ~164B. Tried the FULL-chain demote (whole index+value chain f16) first — same clash,
and the extra small tensors were worth <+0.01, so the minimal t30/t32-only demote captures ~all of it.
BYTE-EXACT 266/266 (verified vs old net directly); t025 not WALL. Builder scratch_task025_detf16.py.
