# task165 — apex-pattern noise fill (SOLVED r49 session: 66654 -> 15533, +1.46)

RULE (semantics = banked 26-node model): 20x20, one multi-colored
arch shape (apex = 9-one 3x7 pattern matched on the fg mask at
threshold 8.5, row-1 slice alignment) + scattered noise color.
Shape color = apex cell's color; noise color = (sum of present color
values) - shape color (ch0 weight 0). Fill region = W_shift (3x7)
projection of the apex smeared 17 rows down (MaxPool 18x1), gated by
fg-column triggers; repaint fill cells with the noise color.

ONNX (15533 = 693p + 14.8Km, scratch_task165_apexfill.py): 20x20
einsum frame; scalar shape/noise values (ReduceMax(Vh*apex16),
arange-dot of presence); fill chain replicated with pads+post-Slice
(banked's row slices only dropped out-of-grid rows; apex rows 18-19
provably never reach in-grid fill); V2 = Where(fill_b, noise, Vh);
pal+1. The banked static (1,1,30,30) "b_mask" was just the 20x20
in-grid region — vanishes in a 20-frame.

## u8 value-chain golf — 15533 → 13430 (+0.1455, claude-derive, r153). 265/265.
`scratch_task165_u8.py`. Variable-grid (Conv/Einsum-cored). LOCKS f16/f32: t19=Einsum (value
source), t24/t36=Conv (+MaxPool chain), t29=ReduceSum 0..388 (>255), t33=ReduceSum (no u8 kernel,
t31/t32 feed it). RECOVERED u8 (value path, nonneg ints ≤10): t20=Cast(t19→u8) value plane;
**t26u=Cast(t25→u8)** split (t26 stays f16 = Conv t36 input); t27=Mul(t20u,t26u); t28=ReduceMax(t27u);
t34=Cast(t33→u8); t35=Sub(t34u,t28u) (range 1..9 NONNEG ⇒ u8 Sub safe); t44=Where; t45=Add(.,i6u);
t46=Pad 1800→900 (pad 0 = sentinel ∉[1..10]); output=Equal(t46u,i9_u8=[1..10]). Consts i3/i6/i9→u8;
i4/i5/i7/i8 stay f16. Hidden-safe dtype-only rewrite. t35 nonneg is the key u8-Sub enabler.
