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
