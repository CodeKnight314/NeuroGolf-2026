# task396 — largest frame crop (SOLVED r52 session: 58099 -> 38718, +0.41)

RULE (ref /tmp/ng/solve396.py 266/266): two colors; frame = strict
MAJORITY nonzero color (266/266), forming 2-3 hollow rect rings;
noise = minority, scattered dots. OUTPUT = bbox crop of the LARGEST
ring (strictly dominates all others in BOTH width and height, mined),
border := noise color, interior keeps noise dots, rest 0. Dynamic
output size (228 distinct shapes).

ONNX (38718 = ~1150p + 37.6Km, scratch_task396_bigframe.py):
- frame color from channel counts (majority, ch0 masked); F = mask.
- TL CORNERS VIA ONE CONV: kernel [(0,0),(0,1),(0,2),(1,0),(2,0)]
  == 5 on F — requires run>=3 right AND down, which kills noise-pair
  fake corners (an L-shaped noise pair burned a 265/266 round when
  detection used 1-shift value-equality only; banked's extra 2-shift
  Equals were exactly this filter).
- candidates: TopK(3) on corner-flat x descending; per candidate W/H
  via ArgMax first-not-frame scan on sentinel-extended gathered
  row/col (banked's trick); area select with first-match priority
  chain; Where-select bbox scalars.
- noise = present-sum - frame (281-trick).
- DYNAMIC CROP: sentinel double-Gather from bottom/right zero-padded
  Vh at rows R0+iota (Min-clamped to the pad row); output masks =
  (edge-of-HxW OR noise-cells) AND in-crop; V = noise*mask + in-crop;
  pal-Equal. Answer placed at top-left of the 30x30 frame.
Hidden assumptions: frame strictly majority; big rect strictly
dominant both dims; <=3 rings; ring dims >=3.

## r168 WIN — u8 VALUE-PLANE TAIL (38718 -> 35119, +0.0976, claude-derive). 266/266 exact.
`scratch_task396_u8tail.py`. Output = Equal(value_plane t246, palette i6[1..10]); t246 in [0,10] is
`(color_scalar x mask1) + mask2`: t241/t242 = Cast(bool->{0,1}); t244 = integer SCALAR [1,9] =
Reshape(Sub(ReduceSum_count, ReduceSum_count)) (structural int); t245 = Mul(t241,t244) [0,9];
t246 = Add(t245,t242) [0,10]. opset 14 already (NO migration). Flip t241/t242 Casts to=UINT8;
insert t244u=Cast(t244->u8) + rewire t245's Mul; retype t245/t246 -> u8; palette i6 -> u8 (single-use).
4 planes 1800->900B, save ~3600B. Structural small-int color logic on ANY input => hidden-safe.

WHY ONLY THE TAIL: scan_dtype ranked 396 at recF16~21576 (+0.329) but the rest is NOT recoverable:
t42/t43/t44 feed TopK (no u8 kernel); t37/t39 are Conv; t46/t214/t21 multi-consumer w/ unverified
range. Converting them = boundary-cast-heavy + range-risk on a WALL task. Took only the verified-safe
value-plane tail (~+0.10). DON'T chase the full scanner number here.
