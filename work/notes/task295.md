# task295 — growing staircase (cost 1643, was 2832, +0.54; v3 was 8247) [claude-derive]

Rule: 1xW input, left run of k cells color val; output (W/2)xW, row r =
k+r leading val cells. 268/268. maxW 18 in data; net is fully general to 30.

v3 net: the OUTPUT IS a broadcast Greater — zero 2-D intermediates.
  output(ch,r,c) = A[ch,r] > B[ch,c],  A (1,10,30,1), B (1,10,1,30) f16
  val: A = k+r,          B = c     -> lit iff c < k+r
  ch0: A = -(k+r)+0.5,   B = -c    -> lit iff k+r <= c (< W)
  oth: A = 0,            B = 0     -> strict Greater kills them for free
  sentinels are NaN: rows >= W/2 -> A=NaN, cols >= W -> B=NaN
  (NaN survives the *0 of inert channels; Greater(NaN,x) = false always).
A = w1*Where(r>=W/2, NaN, k+r) + [0.5,0...]; B = Where(c>=W, NaN, w1*c);
w1 = onehot(val) - onehot(0). Scalars k, k*val (-> val by Div), W from
three 1-element Einsums over the free input ("bchw,c->b" / "bchw->b").

Gotchas: declare einsum scalar outputs (1,) keeping the b axis — "->"
(rank-0) makes ORT/scorer shape-merge fail (ready=False). bool tensors
cost 1 BYTE/elt: a (1,10,15,30) bool Greater + Pad is 4500B — making the
comparison itself the named output at full 30x30 is what removes it.

## v4 (r37): 2832 -> 1643
Two folds kill 2 of the 4 600B channel tensors:
- row vector = k+r-0.5 serves BOTH channels through the w1 sign flip:
  val 'c < k+r-0.5' === 'c < k+r'; ch0 '-(k+r-0.5) > -c' === 'c >= k+r'.
  The e0 +0.5 Add (600B) disappears. x.5 exact in f16 below 1024.
- col NaN-Where BEFORE the channel Mul (NaN*0=NaN survives inert ch):
  Where at (1,1,1,30) 60B instead of (1,10,1,30) 600B.
A = w1*rowN, B = w1*colN, out = Greater(A,B). 131 params / 1512 mem.

## r124 (claude-derive): DRY — FLOORED at 1643, do-not-retry without a new primitive.
Worked the cost hard; no sub-1200B path exists for this construction family:
- The output IS the free Greater(A,B); the only named feeders are the two rank-1
  f16 tensors A (1,10,30,1)=600B + B (1,10,1,30)=600B = 1200B. They MUST be 10-channel
  because the lit output channel `val` is DATA-DEPENDENT (1..9) — can't use a 2-channel A.
- VALUE-PLANE alt (Equal(V,palette)) is WORSE: V (1,1,30,30) needs at least one more named
  30x30 comparison tensor (lit=Less(cidx,k+r)) => >=2 named 30x30 = >=1800B (uint8 V=900B
  doesn't save: still need the 900B lit plane + assembly ops). The Greater approach's whole
  win is having EXACTLY ONE 30x30 op (the free output) and rank-1 feeders.
- uint8 feeders impossible: ch0 uses negatives (-c) + off-grid uses NaN sentinels (f16-only).
- The scheduler "floor 250" is INFLATED by non-analogous trivial Gather peers (116/210/164
  @30 = pure row/col reindex). Real analogs: 231@2002 (period-double) + 249@664 (col-replicate);
  295@1643 already sits BELOW 231 and near its true floor. REOPEN only with a genuinely new
  sub-1200B output-assembly primitive (none in findings as of r124).

## u8 audit (r147): DRY — NaN-locked scanner false-positive
scan_dtype flags +0.57 but range_probe: t20/t22/t23/t24 are ALL NaN (the Greater(NaN,x)=false
out-of-grid sentinel from the v3 build). u8 has no NaN -> float-locked. Already a tight 1643
broadcast-Greater net (output IS the Greater, zero 2-D intermediates). FLOORED — do not re-audit.
