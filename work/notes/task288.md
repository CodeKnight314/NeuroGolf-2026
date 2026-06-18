# task288 — apex splash rays v3 (cost 9553 -> 3609, +0.97; was 31807)

Rule unchanged: NxN (3-9); diagonal rays of the MINORITY nonzero color go
up-left from the top-leftmost nonzero cell and up-right from the
top-rightmost, grid-clipped. Verified 267/267.

v3 over the 9553 build: 9x9 crops everywhere; broadcast
Equal(ciota, iota -/+ D) diagonals replace the (1,1,30,30) diffP/sumP const
planes (-1800 params); apex-row nonzero mask from the ch0 9x9 slice (no
ch0-ones Conv kernel, no MatMul row-select); ray mask bool end-to-end +
bool-Pad to 30x30 + free Where(ray, minority-onehot, input).
GOTCHA (cost a debug cycle): ArgMax for "first nonzero row" needs
Min(profile, 1) — on raw counts it returns the LARGEST row, not the first.
Params 56, memory 3553.

## r159 (claude-derive) f32->f16 value-chain golf 3609 -> 3244 (+0.107), 267/267 exact, gated+adopted
Two interleaved chains. COLOR path (t14 count -> +1000*absent -> +palette -> ReduceMin -> Equal -> t23
(1,10,1,1) value) is f32-LOCKED: the final Where(t59,t23,input)->output has `input` as its other
branch (f32, contract-fixed, FREE-but-uncastable) so t23 must match -> t14/t16/t17/t18/t19/t20/t21/t23
stay f32. SPATIAL/mask/coord path recovers to f16: insert t24_h=Cast(t24->f16) (t24=ReduceMax(input)
input-coupling 120B stays f32; rewire t25<-t24_h) + t26_h=Cast(t26->f16) (t26=Slice(input) 324B stays
f32; rewire ONLY t38<-t26_h, NOT t31). t38/t39/t42 (324B each) + coord t35/t46..t51 + t43/t25 -> f16.
Count-diff branch t29/t31/t32/t33 stays f32 (t28 input-coupling + all-36B -> cast net-loses; t31 reads
ORIGINAL f32 t26). Consts i8/i9->f16; SPLIT i2 (f32 for t17 color + t33 Min; i2_h f16 for t38). Flip
casts t35/t37/t41/t46/t47 to=1->10. All vals int |v|<=1069<=2048 f16-exact; ArgMax(t33/t43) inputs
EXACT {0,1}/small-int -> tie-break identical. Replica (dtype/split-only, byte-exact) -> hidden safe.
LESSON: the output-Where(cond,X,input) idiom f32-LOCKS the X color-value branch (must match input).

## r-tick u8-MASK CHAIN — 3244 → 2893 (+0.1145) [claude-derive] `scratch_task288_u8mask.py`
The mask chain t26_h → t38=(1-mask) → t39 → t42 → t43=ReduceMax → ArgMax is all 0/1 (four 162B
[1,1,9,9] f16 planes) and feeds ReduceMax then ArgMax (both u8-OK, tick93), NEVER ReduceSum. Demoted
it to u8: recast Casts {t26_h,t37,t41}→u8; t38=Sub(one_u8,t26_h)∈{0,1} (no underflow); t39/t42/t43
inherit u8; ArgMax(u8)→i64 unchanged. Coordinate arithmetic (t46..t51 signed) stays f16; t23 fill
value stays f32 (Where-coupled to f32 input, per the LESSON above). 267/267 exact.
