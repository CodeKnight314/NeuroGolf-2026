# task175 — diagonal band pattern fill (cost 16454, was 73149, +1.49) [claude-derive]

Rule (verified 266/266): 21x21 pattern with 0-holes; the WHOLE grid is a
closed form — with m=min(r,c), d=|r-c|, j=floor(d/(m+2)): cell = S on the
diagonal else ((S-2+j) mod M)+1, S = diag color (some diag cells may be
holed; max over diag works), M = max color. Don't detect holes — just
re-render the function.

Net (opset 14, 17 nodes, 3638 params / 12816 mem; scratch_task175_bands.py):
- j is a PURE function of (r,c) -> constant int64 (30,30) index table (900
  params, zero bytes). Key idea: dynamic-palette closed forms = computed
  small LUT (15 entries, built with ~6 ops on (1,1,1,15)) + one Gather with
  a constant index plane.
- S = ReduceMax(IV * eye const); M = ReduceMax(IV); mod via Div/Floor (f16
  exact: |t|<=20, M<=8, distance to integers >= 1/M >> f16 eps).
- Where(eye bool const, S, gathered) + sentinel-100 const Add + Equal
  palette bool out free.

## v2 ADOPTED (cost 6751, was 16454, +0.89) — scratch_task175_bands2.py
21-canvas + three sweep tricks:
- IV via dummy-operand einsum (Conv(vals10) at 30 was 5.4K).
- diagonal extracted as a VECTOR: einsum "bchw,ih,iw,c->i" — E21 twice
  with the SAME output subscript reads the diagonal directly (no eye
  mask plane, no (N,N) Mul). S = ReduceMax of the (21,) vector.
- diag override folded into the LUT: const jIdx diag entries = 15,
  tbl16 = Concat(band table, S) — drops the eye-bool Where entirely.
- NaN-Pad to (30,30) + Equal output (replaces +100 sentinel plane).

## u8 value-tail + NaN->sentinel (r147): 6751 -> 5395 (+0.224, claude-derive)
Closed-form Div/Floor chain (t18/t19/t20-frac/t21/t22, negative+fractional) + t10/t11 Einsum stay
f16-locked. VALUE TAIL u8: t23=Sub(t19,t22)[0,8] -> INSERT t23u=Cast->u8 (produced from negatives);
t24=Add(t23u,1)[1,9]; t25=Concat(t24,t14u); t26=Gather[1,9]; t27=Pad[30,30]. t27's NaN pad sentinel
-> u8 100 (Equal(100,pal)=false byte-identical; t26 never 0). t14=Cast(t13->f16) DUAL-USE (locked
t18 Sub) -> SPLIT: keep t14 f16 + add t14u=Cast(t13->u8) for Concat. i7->u8(1)/i8->u8(100)/i3->u8 pal.
t27 1800->900 + t26 882->441. 266/266 byte-exact. builder scratch_task175_u8.py.
