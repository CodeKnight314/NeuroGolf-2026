# task353 — step toward the 4 (cost 2066, was 5411, +0.96) [claude-derive]

Rule: exactly one 3-cell and one 4-cell. The 4 stays; the 3 takes one
chebyshev step toward the 4: new = (r3+sign(r4-r3), c3+sign(c4-c3)).
Verified 271/271 numpy; min cheb distance in data is 2, so the landing cell
is always background (no 4-overwrite case exists).

Net (opset 14; scratch_task353_step.py):
- Row/col profiles for ch3+ch4 in one Conv each: W (2,10,1,30) row-sum and
  (2,10,30,1) col-sum kernels (1200 params, outputs only (1,2,30,1)+(1,2,1,30)
  = 480B — cheaper than ReduceSum profiles at 2400B).
- ArgMax (axis=2 / axis=3) -> (1,2,1,1) int64 coordinates; Slice ch0/ch1.
- All arithmetic int64: Sign(Sub) step, Add. No float casts anywhere.
- idx (4,4) int64 via Concat([z3 const (4,2), colR, colC]); upd [1,0,0,1].
- output = ScatterND(input, idx, upd) — FREE final op: ch0@old=1, ch0@new=0,
  ch3@old=0, ch3@new=1.

Cost: params 1218, memory 848. ScatterND-as-free-finish for sparse pixel
edits is the headline trick.
