# task200 — comb lines from one cell (cost 2540, was 3255, +0.25) [claude-derive]

Rule: single cell color C at (9,c0), grid always 10x10; output = vertical
C-lines at e = c-c0 even (e>=0); 5-markers at row0 where e%4==1 and row9
where e%4==3 (e>=0). 84/84.

The previous dry pass priced this at ~3.9K on a 30-canvas with a rank-5
MatMul; at K=10 nearly everything is 1-D: e/parity/mod-4/base-color are all
(1,1,1,10) vectors; only the two 5-marker And-planes and two Wheres are 2-D.
c0 read = Slice of row 9 chs 1-9 (360B) -> ReduceMax -> ArgMax; C via
counts+chiota. Equal palette at 10x10 + free bool-Pad, no sentinels.
LESSON: re-price old dry passes after canvas-crop tricks land — the same
design at the right canvas size was 35% cheaper.
