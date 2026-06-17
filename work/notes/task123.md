# task123 — per-channel column lookup with P5/P4 color-set select

## u8 value-chain golf — 4103 → 3483 (gate +0.2858, claude-derive, r155 queue). 265/265.
`scratch_task123_u8.py`. Net: choose color-set P5 vs P4 by a row/col-sum **Max** flag, Gather the
chosen one-hot column, expand to output via a level_map Gather (output is a Gather = FREE).

LOCKS (stay f16/f32): input_col0=Slice(input) f32 1200B (Slice output, unavoidable); the SELECTOR
chain s40/s04=ReduceSum + flag_P5=**Max** (no u8 kernel) → bool is_P5 — off the value path.
RECOVERS u8 (all one-hot {0,1}): **input_col0_u8=Cast(input_col0→u8)** [NEW — gather in u8 once] →
colors_p5/colors_p4=Gather(input_col0_u8) [were f32, and DROP the two __h16 casts]; colors_ext=
Where(is_P5,colors_p5,colors_p4); colors_ext_padded=Concat(.,zero_row_u8); colors_flat=Squeeze;
output=Gather(colors_flat,level_map) FREE. zero_row→u8 (all-zero); **output decl→u8** (output is free,
scorer thresholds >0). The lever: re-Gather a Slice'd f32 column in u8 + drop the post-Gather f16
casts. Hidden-safe dtype-only rewrite.

## r174 WIN — CROP-RIGHTSIZE (dead-data elim): 3083 -> 1836 (+0.518, claude-derive). 265/265 exact.
input_col0 = Slice(input) sliced ALL 30 rows ([1,10,30,1] f32 1200B) but only axis-3 (col 0) was
cropped (axes_col0=[3]). Its sole consumers Gather(idx_p5=[0,1,2,3,4,...]) / Gather(idx_p4=[0,1,2,3,..])
have FIXED index constants with max 4 -> rows 5..29 are dead on EVERY input. Added axis-2 crop to
rows 0..4: starts_col0=[0,0] ends_col0=[5,1] axes_col0=[2,3] -> input_col0 [1,10,5,1] 200B,
input_col0_u8 50B. Saved 1250B mem. BYTE-IDENTICAL on all inputs (constant gather idx never reach
>=5) => hidden-set-safe, not an overfit. Build: scratch_task123_cropraw.py.
NOTE: a value-domain collapse is NET-NEGATIVE here -- the final per-channel Gather(level_map[30,30])
writes DIRECTLY to output (free, 0 mem); value domain would force a [1,30,30] plane + Equal stage.
The per-channel one-hot output Gather is already optimal.
