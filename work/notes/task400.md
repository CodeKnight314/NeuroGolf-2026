# task400 — symmetric stamp restore (cost 4880, was 8166, +0.51) [claude-derive]

Rule: 24x24 H+V mirror-symmetric grid; a SOLID 5x5 block of color 1 stamped
over it; output (5x5) = the content that belongs there, from the H-mirror
(cols 19-c0, flipped) or V-mirror when the stamp straddles center cols
(c0 in 8..11). 266/266.

KEY INSIGHT prior passes missed: the anomaly is a solid 1-block. The
mirror-DIFF bbox (And(Hd,Vd)) UNDER-detects when stamp cells coincide with
symmetric values (only 175/266; window position is then ambiguous on
content grounds). Detection instead = Conv(input, ch1-selecting ones
(1,10,5,5), valid) on the FREE input read -> (1,1,26,26); 25 is the unique
global max so two profile ArgMaxes locate it — no Equal plane, no slices.
Rest = task242 patch machinery (scalar Wheres -> one 3-axis Slice -> chiota
Conv -> const rev5 Gathers + Where -> Equal at 5x5 + free bool-Pad).

## tick82 — FLOOR ANALYSIS (dry). cost 4880 dominated by t12=Conv(input, 5x5 template) -> (1,1,26,26)
f32 = 2704B correlation map, used ONLY to ReduceMax->ArgMax the best-match location. Reader-coupled
(Conv reads f32 input), and correlation can't be decomposed below the full 26x26 map. t33=Slice crop
(1,10,5,5) f32 1000B also reader-floored. No demote (Conv float-locked). Genuinely ~4.9K.

## Pass (claude-derive) DRY — f32-reader floored
Profiled @4880: t12 (1,1,26,26) f32 2704B = valid-Conv detection response on the f32 input, and t33
(1,10,5,5) f32 1000B = the 10-channel input Slice (crop). Both are f32 purely because they read the
free f32 `input` (f32-reader floor) — can't go f16 without casting the whole (1,10,30,30) input to
f16 first (=18000B, far worse). Collapse-before-slice also loses: full-frame value plane via
Conv(input,i9)=3600B > the 1000B slice. The 1.76 slack is vs a peer floor (839) from tasks that
don't need a 2D detection conv. Detection conv is the construction core (dossier: preserve). PARKED.
