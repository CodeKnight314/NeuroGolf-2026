# task188 — de-tile 2x repetition (cost 10664 -> 4542, +0.85) [claude-derive]

Rule (verified 266/266): input is one tile repeated EXACTLY twice — either side-by-side
(horizontal) OR stacked (vertical). Output = a single tile. Grids <= 8x8, output <= 4x4. The
OUTPUT SHAPE is data-dependent: (H, W/2) if horizontal, (H/2, W) if vertical. 4 examples are tiled
BOTH ways (symmetric tile) and resolve to horizontal — so the rule is "prefer horizontal".

## Construction (value space; detect direction by half-comparison via SHIFT MATRICES)
- V/IG value & in-grid planes (1,N,N), N=8; detect W,H from IG ([[task329]] grid-extent trick).
- `w=floor(W/2), s=W-w`. Shift V left by s with a shift matrix `Scol=Equal(diff, s)` (diff[a,b]=b-a,
  a constant (N,N)); `Vcs=Einsum('nij,nkj->nik', V, Scol)` gives Vcs[i,k]=V[i,k+s].
  `h_tiled = ( sum |V-Vcs| over cols<w, in-grid  == 0 )`.
- Same for rows: `hh=floor(H/2), t=H-hh`, `Srow=Equal(diff,t)`, `Vrs=Einsum('nki,nij->nkj')` =
  V[k+t,j], `v_tiled = (sum|V-Vrs| over rows<hh == 0)`.
- region = `ht ? (cols<w) : (rows<hh)` intersect in-grid  (prefer horizontal: `ht*regH+(1-ht)*regV`,
  regH=(1,1,N) col-mask, regV=(N,1) row-mask, broadcast-add then *IG).
- `Vp1=(V+1)*region` (outside region/grid -> 0 -> all-zero), Cast uint8, Pad N->30, Equal vs [1..10].

cost 4542 (params 369, memory 4173): N=8 so planes are only 64 cells (128B f16 / 64B bool); the 900B
uint8 pad + ~20 small planes dominate. The shift-matrix detector is cheap at this size.

## Reusable: DATA-DRIVEN DIRECTION/PERIOD DETECTION via shift-matrix half-compare. To test "is the
grid 2 copies along axis X", shift the value plane by floor(extent/2) using the constant antisym
diff matrix (Equal(diff, shift) -> Einsum), then ReduceSum|V-Vshift| over the first half; ==0 means
tiled. Generalizes the [[shift-matrix translate]] primitive to a COMPARISON (autocorrelation at a
computed lag). The VARIABLE-OUTPUT-SHAPE is handled by a region mask that is itself selected by the
detected direction (no need to actually resize — just zero everything outside the chosen tile).

## Hidden-set assumptions
Exactly 2 copies (never 3), one tile, direction horizontal or vertical (held 266/266). Floor-based
shift handles odd off-axis extent (an odd-width v-tile won't false-positive as h-tiled). A 3x
repetition or a diagonal tile would break it (unseen).

<!-- padswap-note -->
## padswap (3706->3446) [claude-derive 2026-06-17]
Tail was Pad(vp[1,1,N,N])->vp30; Equal(vp30,pal)->output. Reordered to Equal(vp,pal)->[1,10,N,N] bool; Pad->output(free), dropping the 30x30 padded value plane. See work/notes/findings.md 'padswap'.

## tick86 DROP-UNIT-CHANNEL (claude-derive) — 3382 -> 3314, +0.0203. 266/266.
Net runs ALL logic in 3D (1,8,8); reshaped to (1,1,8,8) only to feed the tail Equal->bool-pad. Cast(Vp1
f16 -> Vp1_ch u8) -> Reshape -> Vu pure middleman. Cast Vp1 straight to 3D Vu (u8), drop Reshape,
Equal(Vu (1,8,8), palp1 (1,10,1,1)) -> eqNN (1,10,8,8), Pad unchanged. Eliminated Vp1_ch (1,8,8) u8 =64B.
