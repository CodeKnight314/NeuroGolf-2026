
<!-- claude-derive 2026-06-16 -->
## fp16 demote (2026-06-16): cost 1388→981 (+0.347 pts)
Quadrant task: 8x8 input split into four 4x4 quadrants; color planes ch4(TL),ch5(TR),
ch6(BL),ch9(BR) extracted; priority-resolve overlaps, Pad 4→30. Banked net was all-f32;
demoted every working plane + concat to fp16 (slices stay f32 then Cast). Output left as
raw fp16 (no final threshold — scorer thresholds >0). 268/268 exact.
