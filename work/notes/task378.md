# task378 — wall-corner escape rays v2 (cost 18383 -> 6700, +1.01)

Rule: two colors; wall = larger-area bbox; diagonal rays of the inner color
leave the wall bbox's 4 corners outward, clipped at grid edge (never hit
content). Grids 6-12.

v2 rebuild of the previous agent's 18383 version. Kept its two best ideas:
free Where(ray, inner-onehot, input) output (no value plane / Pad / palette
Equal at all) and the per-channel area-argmax wall pick. Cuts:
- per-channel bbox profiles via ReduceMax(input) directly — the old version
  used ReduceSum then Min(.,1) clip planes (profiles MUST be 0/1 for
  first/last ArgMax; ReduceMax gives that for free). -4.8KB.
- ray planes at 12x12 (Equal(ciota, computed-col) AND 1-D row flags), then
  **bool Pad** (probe-verified, pads False) up to 30x30. -6KB vs 30x30 planes.
- grid H/W bounds folded into the 1-D row/col flags (Less(i,H), Less(cm,W))
  — no 30x30 'in-grid' And plane; H/W = ReduceSum of all-channel ReduceMax
  occupancy profiles (0/1, no Greater needed).
- dropped the (1,1,30,30) diffP/sumP initializer planes (1800 params) for
  broadcast Equal against (1,1,12,1) computed cols.

Params 48 (was ~1900), memory 6652.

## Pass 6 (claude-derive, r82-session, DRY — net is tight, do not re-dump)
Dumped & broke down the 6652 memory: t13(1,10,30,1)f32=1200 + t14(1,10,1,30)f32=1200
(per-channel bbox profiles) + t83(1,1,30,30)bool=900 (output ray mask) + ~12×(1,1,12,12)
bool ray planes @144 + t45/t44 @120. ALL THREE big tensors are structurally irreducible:
- profiles: ReduceMax of f32 input over one axis is locked at 1200B; cropping to 12 or
  casting to f16 needs an intermediate that costs MORE than it saves (the f32 reduction
  output must exist first; a (1,10,12,*) crop or (1,10,30,30)f16 cast is fatter).
- output mask: 30×30 bool = 900B is the price of the free output Where; building it smaller
  then Pad-ing breaks the one-hot background (Pad fills 0, not channel0=1).
- ray planes already at 12×12 (not 30×30) and Or-folded — minimal.
Costed a clean 4-diagonal reformulation (rays = Equal(iotaR±iotaC, corner_const) & half-plane):
~3060B ray construction vs the current ~2868B — the existing 22-And encoding is TIGHTER
(reuses intermediates). Building rays at 30×30 to skip the Pad is far worse (fat 30×30 planes).
golf_one also dry here. VERDICT: 6700 is at this rule's natural floor. Don't re-grind unless a
fundamentally different decomposition appears.
