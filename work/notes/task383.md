# task383 — derived net, cost 20631 (15.07 pts), tag `derive` (was 127223 blend-biohack44)

## Rule (verified 266/266 numpy before building)
Input: a 2-thick rectangular frame of color B with solid interior of color A on background 0.
"Anomaly" cells of color A sit in the frame ring (ring distance exactly 1 in ALL 266 examples;
never on the outer ring, never in a corner zone). Each anomaly shoots a FULL-GRID line
perpendicular to its frame edge (top/bottom band -> vertical line at its column; left/right
band -> horizontal line at its row). Along a line: cells inside the rect bbox -> B, cells
outside -> A (this also erases the anomaly). Non-line cells unchanged.
Data facts: always exactly 2 nonzero colors; all 4 bbox corners are B; bg present in every input;
crossing lines are consistent (both write B inside rect, outside parts can't overlap).

## Construction (55 nodes, opset 14, ir_version 10)
Value-grid approach, fp16 interior, one bool (1,10,30,30) at the end:
- g32 = Conv(input, arange(1..11) 1x1) → **value+1 grid**: in-grid = color+1, out-of-grid = 0.
  This single trick removes the whole in-grid masking stage (out-of-grid 0 matches no compare).
- gr/gc = ReduceMax rows/cols of g32; rect bands rrB/ccB = Greater(gr,1) (bg rows max=1);
  in-grid bands riB/ciB = GreaterOrEqual(gr,1). No separate ReduceMax over input needed.
- bbox edges: ArgMax(rr) = r0 (first max), ReduceMax(ROWS*rr) = r1; rows4 = {r0,r0+1,r1-1,r1}
  via int64 Add/Sub/Concat (ONEI=[1] initializer triples as reshape shape, int 1, ReduceSum axes).
- colors: b+1 = double-Gather corner of g32 (robust vs outer-ring anomalies);
  a+1 = ReduceSum(presence·(c+1)) − (b+1) − 1.
- line detection: Gather the 4 band rows (cols) from gh=Cast(g32,fp16), Equal(·, a+1),
  Cast→u8, ReduceMax, Cast→bool → vbB (1,1,1,30) / hbB (1,1,30,1). No Sub/Abs/mask needed:
  band rows only contain b+1 / a+1 / 0 and bg(in row, outside rect cols) is 1 ≠ a+1... (bg cells
  in gathered band rows have value 1; colors ≥ 2 since a,b ≥ 1; safe).
- compose with broadcast Wheres (NO full-grid line mask, no Or): line value vectors
  vv = Where(rrB, b+1, a+1) masked out-of-grid by Where(riB, ·, 0) → (1,1,30,1);
  hv likewise (1,1,1,30); inner = Where(hbB, hv, gh); u0 = Where(vbB, vv, inner).
- output = Cast(Equal(u0, arange(1..11) fp16 (1,10,1,1))) — Equal bool 9000B, Cast free.

## Cost breakdown (20631 = ~20500 mem + ~130 params)
E2 bool 9000 + g32 3600 + gh 1800 + inner 1800 + u0 1800 = 18000 core; rest is (1,1,30,1)-scale.
Floor for this shape ≈ 20k unless someone finds a way to kill the Equal bool or the Conv fp32 out.

## Dead ends / gotchas
- OneHot final node (output free): ORT CPU implements ONLY int64 indices (u8, int32, fp32 all
  NOT_IMPLEMENTED). fp16→reshape→int64-cast tail = 9000B, exactly ties Equal+Cast; kept Equal
  (no exotic op for the grader; original net family already used Equal/Where).
- First +1-encoding bug: Clip(gr,0,1) then marks ALL in-grid rows as rect (bg=1 now) — must
  compare against 1, not 0.
- Where chains beat arithmetic masking: every (1-L)*x+L*y costs 2-3 full tensors; Where(cond,x,y)
  with broadcast cond/x/y costs 1.
- Hidden-set robustness choices (WALL task): bands use 4 edge rows {r0,r0+1,r1-1,r1} though data
  only ever uses ring 1; b from the exact bbox corner cell (not column max). Costs ~400B total.
