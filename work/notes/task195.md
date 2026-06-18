# task195 — block-pattern self-fractal (cost 13242 -> 4476, +1.09) [claude-derive]

Rule (verified 265/265): variable input -> 9x9. The color-5 cells form a 9x9 core = a 3x3 array of
3x3 blocks; let P[a,b]=1 iff block(a,b) is occupied. Output = Kron(P,P) rendered in color 5 (the
self-fractal of the block-occupancy pattern). bbox always 9x9; color always 5.

## Construction (combines bbox-find + block-pool + Kron, all from the one-hot input)
- (r0,c0) = core top-left: rowsum=Einsum('nkij,k->ni', input, w19) then r0=ArgMax(rowsum>0) — the
  FIRST 1 is the min colored row (1 op; cheaper than the masked-ReduceMin chain in [[task039]]).
- band selectors BR[a,i] = (r0+3a <= i <= r0+3a+2) via GreaterOrEqual & LessOrEqual on iota with
  lo=aoff3+r0 (aoff3=[0,3,6]); BC likewise. pcount = Einsum('nkij,k,ai,bj->nab', input, w19, BR, BC)
  -> (1,3,3) colored-cell count per block (NO 9x9 core materialized). P = (pcount>0).
- K = Einsum('ncab,ncij->ncaibj', P, P) reshape (1,1,9,9) = Kron(P,P) ([[task304]]). value-plane
  V=5*K, +1, Pad to 30, Equal(palette). Value-plane (1 plane + 1800 Pad) beats a 10-channel one-hot
  (1,10,9,9) here because the output is a single color.

cost 4476 (params 75, memory 4401) — band selectors + the 1800B value-Pad dominate. ArgMax for the
corner (vs the 6-plane masked-ReduceMin) saved ~950B (5420 -> 4476). ArgMax over a 0/1 occupancy
vector = the first-set index = a cheap "first/min position" primitive (returns first occurrence).

## Hidden-set assumptions
9x9 core (3x3 of 3x3 blocks); single color 5; output = Kron of block-occupancy (held 265/265).
arc-gen covers pattern and core position; input padding varies.

## Reusable: BAND BLOCK-POOL with a data offset. To pool KxK blocks starting at a found (r0,c0):
BR[a,i]=GE(i,r0+S*a) & LE(i,r0+S*a+S-1) (S=block stride) -> Einsum('nkij,k,ai,bj->nab') gives the
per-block colored count with NO core plane. Compose with [[task304]] Kron for "fractal-of-the-
block-pattern" tasks; with count==max for [[task130]] block-mode on a found grid.

## r145 (claude-derive) u8 value-tail golf 4474 -> 3493 (+0.247), 265/265 exact, gated+adopted
Einsum-cored (K6=Einsum(P,P) f16, K=Reshape(K6) f16-LOCKED). Value tail V9=Mul(K,five16){0,5}->
Vp1{1,6}->padded(1800B)->Equal(palp1). INSERTED Ku8=Cast(K->u8) + rewired V9=Mul(Ku8,five16u8) to
u8 the tail without touching the Einsum chain; V9/Vp1/padded->u8, five16/one16/palp1->u8. Lever:
when the value plane is gated by an Einsum/Conv-locked {0,1} mask, insert ONE Cast(mask->u8) at the
Mul boundary rather than trying to retype the locked chain.

<!-- padswap-note -->
## padswap (3493->3403) [claude-derive 2026-06-17]
Tail was Pad(vp[1,1,N,N])->vp30; Equal(vp30,pal)->output. Reordered to Equal(vp,pal)->[1,10,N,N] bool; Pad->output(free), dropping the 30x30 padded value plane. See work/notes/findings.md 'padswap'.

## tick81 ALGEBRAIC-FOLD (full Mul+Add) — claude-derive 3322→3158 (+0.0506), 265/265 exact, gated+adopted
Tail was: Reshape→Ku8 (u8, binary {0,1} — VERIFIED range 0..1 over all 265 ex); Mul(Ku8,five16=5)→V9
(0/5); Add(V9,one16=1)→Vp1 (1/6); Equal(Vp1,palp1=[1..10])→eqNN; Pad. So Vp1=Ku8*5+1, Equal vs [1..10]
lights color0 when Ku8=0, color5 when Ku8=1. FULL FOLD: since Ku8 binary, fold BOTH *5 and +1 into a
custom palette — Equal(Ku8, custpal) with custpal=[0,255,255,255,255,1,255,255,255,255] (value that
lights each color channel; 255 sentinel unreachable). Dropped Mul, Add, five16, one16, AND V9+Vp1 (162B).
LESSON: when the value feeding Equal-palette is BINARY (or small finite set), you can fold an entire
linear remap chain (Mul *k then Add +b then Equal vs [..]) into ONE custom Equal palette — no need to
keep the *k or +b ops or their intermediates. Verify the feed's range first.
