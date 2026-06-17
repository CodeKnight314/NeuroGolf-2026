# task398 — anti-diagonal drag (cost 7135, was 9185, +0.25) [claude-derive]

Rule: input 1x5 row, m = nonzero count, N = 5m (<=25). Output NxN with
out[r][c] = in[r+c-(N-1)] when 0 <= r+c-(N-1) < 5, else bg. 268/268.

v2 (replaces the Conv-band design): the output is constant along
anti-diagonals — a 1-D function of s = r+c with a dynamic shift.
- val5 (5,) f16 via row slice + chiota MatMul.
- W (49,) = Pad(val5, [N-1, 45-N]) with DYNAMIC pads (Concat of casted
  scalars; opset-14 Pad takes pads as an input). W[s] = val[s-(N-1)].
- whole picture = ONE Gather(W, idxsum) where idxsum = r+c is a constant
  (1,1,25,25) i32 initializer (625 params, zero memory).
- N = 25 - 5*count(ch0 in row); +100 sentinels; Pad(value=100) f16 to
  30x30; free Equal output, pal = [0..9].

## v3 (r38): 7135 -> 5937 (+0.18)
Single Gather at FULL 30-canvas: W (59,) = dynamic Pad(val30h,
[N-1, 30-N]); idx = r+c (1,1,30,30) i32 init (900 params). Kills the
two +100 Adds (2500B) and the final 30x30 Pad (1800B); OOG = one
And(rlt,clt) 900B + NaN Where 1800B. val via einsum "bchw,c,h->w"
(zeros beyond col 5 land harmlessly in the bg band of W); cnt0 via
"bchw,c->b" einsum — no Slice/MatMul/Reshape chain.

## DRY (claude-derive, r174) — confirmed 3-plane value-domain floor (~2700B mem)
Profiled the 4048 net (1025p + 3023m). Memory = 3 x 900B [1,1,30,30] planes:
  t23 = Gather(W, idx=r+c) picture; t27 = And(r<N, c<N) grid mask; t28 = Where(t27, t23, 100).
All already u8/bool (1B/elem -- no dtype lever). idx const i6 (900 params, 0 mem) is the
cheap way (computing r+c live would be 3600B i32). Tried to drop a plane:
  - merge And+Where: any arithmetic sentinel (t23 + 100*rge + 100*cge, or Max(rge,cge) then Add)
    still needs ONE 2D broadcast (900B) + ONE application (900B) = same 1800B. N is DYNAMIC
    (N=5m, input-dependent) so the grid boundary CANNOT be baked into the constant idx/W.
  - work at 25x25 (N<=25 always): planes shrink to 625B but the unavoidable 30x30 output plane
    (Equal->output free needs a 30x30 input) re-adds a 900B Pad => net worse (2775 vs 2700).
  - one-hot the picture then And the grid: forces [1,10,30,30]=9000B. Far worse; value-domain wins.
VERDICT: 2700B (3x 30x30 value planes) is the floor for the dynamic-N drag; 10 passes / 5 lanes
agree. Only a fundamentally different algorithm would beat it. Parking.
