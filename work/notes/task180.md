
<!-- claude-derive 2026-06-16 -->
## fp16 demote (2026-06-16): cost 1388→981 (+0.347 pts)
Quadrant task: 8x8 input split into four 4x4 quadrants; color planes ch4(TL),ch5(TR),
ch6(BL),ch9(BR) extracted; priority-resolve overlaps, Pad 4→30. Banked net was all-f32;
demoted every working plane + concat to fp16 (slices stay f32 then Cast). Output left as
raw fp16 (no final threshold — scorer thresholds >0). 268/268 exact.

## r-tick u8 FULL DEMOTE — 981 → 645 (+0.4193) [claude-derive] `scratch_task180_u8.py`
Every working plane is a 0/1 mask: priority-OR resolution `rem5=1-p5; mask6=p6*rem5; rem6=rem5-mask6;
…` — all Sub stay NON-NEGATIVE (mask ≤ rem), so the whole web is u8-safe. Demoted f16→u8: recast the
four p*_h Casts to u8, rem5=Sub(one_u8,p5_h), u8 zeros in Concat, u8 Pad value, AND set the graph
OUTPUT dtype to u8 (Pad writes the free output directly; grader thresholds >0 so u8 works). cat
[1,10,4,4] 320→160B + 11 small mask planes halve. The four p*_f f32 input slices (256B) are the only
floor. 268/268 exact. Small base (981) → the 336B demote is worth +0.42. LEVER: a Concat/Pad net whose
final output is u8/bool can declare `output` itself as u8 — no f16 anywhere.
