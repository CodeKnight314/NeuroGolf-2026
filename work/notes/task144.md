# task144 — top/bot background-match recolor (SOLVED, 267/267)

cost 430 -> 302 (claude-derive, 2026-06-16, scratch_task144_u8.py, r218), +0.353.
FULL u8 demote of a pure 0/1 set-algebra net (byte-exact 267/267, gate-verified). Biggest
per-byte win of the tick: at cost 430 a 128B cut is +0.35 (ln magnifies low cost).

## Net (8 nodes, pure 0/1)
top_bg/bot_bg = Slice(input) [f32 0/1]; Cast->f16; ch3 = Mul(top_bg, bot_bg) [AND, 0/1];
ch0 = Sub(one, ch3) [NOT, 0/1 — underflow-safe since ch3 in {0,1}]; inner_out =
Concat(ch0, zero, zero, ch3); output = Pad(inner_out). No Conv/Einsum/ReduceSum -> demotes
END TO END.

## The demote: wholesale f16 -> u8 + opset 12 -> 14 bump
opset<=13 Mul/Sub reject u8 (added @14). Bump is CLEAN here: Slice is input-form, Pad is
input-form (>=11), NO ReduceSum (the op whose axes moved attr->input @13). So just:
del opset; append opsetid("",14). Then flip every f16 init -> u8, every Cast(to=FLOAT16) ->
Cast(to=UINT8), retype all f16 value_info + the graph OUTPUT decl -> u8. Sub(one, ch3) is
underflow-safe (ch3 in {0,1} -> 1-{0,1} = {1,0}).

## Hidden-set assumptions
None beyond the banked net's — wholesale dtype demote, byte-identical on EVERY input (all
planes are 0/1, u8 holds them exactly). Hidden-safe.

## Verdict
FLOORED at 302 (input-reader Slices f32 + the u8 chain). The frame [1,4,4,4]->[1,10,30,30]
Pad output is FREE (writes 'output').
