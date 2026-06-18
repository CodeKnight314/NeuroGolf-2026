# task031 — V1 value-plane stamp w/ row/col shift (SOLVED, 266/266)

cost 5974 -> 5218 (claude-derive, 2026-06-16, scratch_task031_u8frame.py), +0.135.
Function-preserving u8 output-frame demote; NO rule change, byte-exact 266/266 (gate-verified).

## Structure (why the value path is Einsum-LOCKED)
12-frame. Vp1 = Einsum(input, wp1, E, E) f32 value plane (reads free input -> f32-LOCKED).
shape = Greater(Vp1, one5) -> bool; ReduceMax row/col -> ArgMax row/col mins (rmin/cmin) +
extents (Hp/Wp). Srow/Scol = Equal(diff, rmin/-cmin) -> shift matrices [12,12]. Value stamp:
Vp1h = Cast(Vp1->f16); trow = Einsum(Srow, Vp1h); shifted = Einsum(trow, Scol) (the row/col
shift); outp1 = Mul(shifted, ingridf) (gate to grid); padded = Pad(outp1) to 30;
output = Equal(padded, palp1=[1..10]).

## u8-demote (output frame only): 5974 -> 5218
Einsum has NO u8 ORT kernel, so the value chain is locked: Vp1h/Srow/Scol (Einsum INPUTS) and
trow/shifted (Einsum OUTPUTS) must be f16. outp1 = Mul(shifted f16, .) is f16-locked too.
THE PORTABLE WIN: outp1 in {0..10} (range-probed) -> insert Cast(outp1 f16 -> u8) [+144B],
Pad(u8) so padded 1800B -> 900B, Equal(padded u8, palp1 swapped to u8 [1..10]) -> output.
Net -900+144 = -756B. (Same lever as task089/task370.)

## Residual / not-done
The score machine (shapef 288B + srow/scol/srm/scm + Sub/Add extent chain) is u8-able in
principle (all small non-neg ints, range-probed 0..11) but cascades through Mul-with-iota
consts and the ArgMax/ReduceMax chain -> ~+0.04 for real cascade risk; SKIPPED. Vp1/trow/
shifted are Einsum-locked f16. FLOORED-ish for clean dtype at 5218.

## Hidden-set assumptions
None beyond the banked net's — pure output-frame dtype demote, byte-identical (outp1 is the
final color plane in {0..10}, re-one-hot via Equal unchanged). Hidden-safe.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 5218→4711 (+0.102 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Castx7, Reshapex4, Subx4, Concatx3, Convx2, Greaterx2, ArgMaxx2, Mulx2, ReduceMaxx2, Addx2
- working mem by dtype: f32:2968B, u8:560B, i32:240B, i64:208B, bool:60B
- dominant tensor: crop [1, 10, 7, 8] f32 (2240B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

## tick63 (claude-derive, 2026-06-17): drop redundant u8 cast before free Pad->output, 4379->3819 +0.137 (output is FREE at any dtype; prior u8 output-frame demote was net +560B)

## tick-f16ramp — 3819 → 3575 (gate +0.066, claude-derive). 266/266.
`scratch_task031_f16ramp.py`. crop [1,10,7,8] f32 = 2240B (Slice of f32 input) is the irreducible
floor — slicing a 1-ch value plane needs a 3600B full-frame Einsum first (worse). Demoted the bbox-
FINDING chain to f16: row_ramp/col_ramp (iota 0..29, exact in f16) and row_f/col_f/row_ix/col_ix
(120→60B each, 4 planes = -240B). Index maxes are <30 → exact in f16. CAUTION: this net ships TIGHT
value_info the scorer needs for the data-dependent Slice crop shape — do NOT `del g.value_info`
(strict re-inference would over-approximate the Slice → unmeasurable). PATCH demoted tensors'
value_info elem_type in place (row_f/col_f/row_ix/col_ix/r1_f/c1_f → f16). At floor now (crop dominates).
