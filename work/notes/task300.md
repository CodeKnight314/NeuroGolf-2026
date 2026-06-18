# task300 — extract bbox of the largest shape (cost 14751 -> 4384, +1.21) [claude-derive]

Rule (verified 267/267): variable input (5-9 x 9-15), several solid-ish color shapes on 0 bg.
Count colored cells per color (1..9); the MOST FREQUENT color is the target. Output = the input's
content inside that color's bounding box (background 0s and any colors inside the bbox are kept;
in practice the bbox holds only target+0). Output size varies 2x3..4x3 (a REDUCTION).

## Construction (one-hot space; output = padded one-hot, NO value plane / value-Pad)
- cnt = Einsum('nkij->nk') per-channel count; zero ch0 (Mul m19); c* = ArgMax over channels.
- sel(10,) = onehot(c*) via Equal(chiota, c*). rowocc = Einsum('nkij,k->ni', input, sel),
  colocc 'nkij,k->nj' — contracts channel AND one spatial axis in one op, NO 30x30 plane ([[task039]]).
- bbox: r0 = ArgMax(rowocc>0) [first set = min row], r1 = ReduceMax(iota*(occ>0)) [last set = max],
  H = r1-r0+1; same for cols (c0, W).
- selection matrices with the out-of-range mask FOLDED INTO THE OFFSET: r0a2 = r0 + a + 99*(a>=H),
  SR[a,i] = Equal(i, r0a2). Rows a>=H map to index >=99 -> no match -> all-zero row (1 f32 (K,30)
  plane per axis instead of SR + separate mask-multiply). SC likewise.
- extract = Einsum('nkij,ai,bj->nkab', input, SR, SC) -> (1,10,K,K) one-hot, already zeroed beyond
  the true H/W. Cast u8, Pad -> output (free). K=6x5 (observed bbox max 4x3 over 267; mask handles any <=K).

cost 4384 (params 73, memory 4311) — the two f32 (K,30) selector planes (~1500B) + extract f32
(1,10,6,5)=1200B dominate. Selectors MUST stay f32 (Einsum needs input's dtype; casting input to f16
would cost 18000B).

## Hidden-set assumptions
Largest-by-count shape is compact (bbox <=4x3 in all 267; K=6x5 gives margin). If a hidden largest
shape exceeds 6 tall / 5 wide it reverts (no score loss) -> bump K. Ties resolve to lowest color via
ArgMax (matches the rule's first-max). bbox holds no 3rd color in any example.

## Reusable: VARIABLE-OUTPUT EXTRACT via selector masking. To extract a data-located, data-SIZED
sub-region as one-hot: compute (r0,c0) corner + (H,W) extent, build SR[a,i]=Equal(i, r0+a+BIG*(a>=H))
so rows past the true height vanish, Einsum-extract all channels, Pad. Handles variable output size
with a FIXED maxK graph (cells past H/W become all-zero = out-of-grid match). The corner-find +
bbox-extent kit composes with [[task039]]/[[task057]] crops and [[task130]] one-hot reduction.
Pairs "pick a target" (ArgMax over a per-color statistic) with "extract its region".

## r216 WIN — OneHot-fold selector bool (see findings r216 ONEHOT-FOLD, claude-derive)
Equal(iota[1,30], idx[a,1])->[a,30] bool ->Cast f32-> Einsum operand. idx = offset(>=0 const) +
ArgMax/ReduceMin/push(>=0) is PROVABLY >=0 (no OneHot neg-index wrap; empirical idx_min>=0 over all
examples). Replaced with Squeeze(idx,[1])->Cast(int32)->OneHot(depth=30,axis=-1). Byte-identical, NOT
WALL. Generalized builder /tmp/onehot_foldN.py (auto-detects all such chains in a net).

<!-- claude-derive 2026-06-16 -->
## fp16 demote (demote_v2.py): +0.0601 pts
Pinned-f32 island + boundary casts; byte-exact under scorer DISABLE_ALL.

## tick63 (claude-derive, 2026-06-17): drop-cast-before-free-output, 3904->3604 +0.080 (ext8 u8 cast dropped, Pad extract f32 -> output)
