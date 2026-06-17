# Handoff — task284

solved: False

## Synthesis
## Task 284 - Handoff

### Rule (VERIFIED: 266/266 all_match)
Two colored dots appear in the input grid, always aligned on the same row OR same column. For each dot, draw a shape:
- **Same-row case**: Each dot gets a horizontal line from the dot toward the midpoint, a vertical bar (spanning 5 rows: dot_row±2) at 1 cell before midpoint, and two tip cells (dot_row±2, midpoint column). Left dot uses left half, right dot uses right half.
- **Same-col case**: Each dot gets a vertical line from the dot toward the midpoint, a horizontal bar (spanning 5 cols: col±2) at 1 row before midpoint, and two tip cells (midpoint row, col±2). Top dot uses top half, bottom dot uses bottom half.

Key formula: `half_d = floor(|distance| / 2)`. Bar is placed at `start + half_d - 1` from each dot. Tips at `start + half_d` (distance 2 from bar). Shapes don't overlap at the midpoint.

### What I tried
1. **Spec JSON approach** — tried building spec nodes incrementally across multiple `run_python` calls. Failed because namespace resets between calls, causing NameErrors. Every time I got ~90+ nodes built, the next call would lose all definitions.

2. **ONNX helper approach** — successfully built the complete 146-node graph with all shape masks and colors, but hit a **topological sort error**: I referenced `sc_top_ab` before defining it (Python evaluates the `N("sc_top",...,["sc_top_ab",...])` call before the later `N("sc_top_ab",...)` definition). The node ordering matters for ONNX.

### Closest partial
The 146-node ONNX graph built via `onnx.helper` was nearly complete but had forward references. All dot-finding, position computation, bar/tip computation, coordinate diffs, equality checks, dot color extraction, and shape masks were defined — only the final Add nodes had ordering issues.

### Concrete next steps (SHOULD SOLVE)
1. **Fix topological sort**: Reorder node additions so every node's inputs are defined BEFORE the node. Specifically, move the `N("sc_top_ab",...)`, `N("sc_bot_ab",...)`, `N("sr_lft_ab",...)`, `N("sr_rt_ab",...)` definitions BEFORE the nodes that reference them (sc_top, sc_bot, sr_lft, sr_rt). Same for `sp3`, `bt_c`, `tt_c`, `bl_c`, `tl_c`, `tr_c` — all inline-defined intermediate names must appear before use.

2. **Convert to spec JSON**: Once the ONNX model passes local tests, convert `gn`/`gi` lists to the spec JSON format and call `compile_score`. Each initializer becomes a `{"id":name,"kind":"constant","tensor":{...}}` node, each op becomes `{"id":name,"kind":"op","op":...,"inputs":[...]}`.

3. **Optimize**: Current approach uses ~146 nodes with many (1,10,30,30) intermediates. Could reduce by:
   - Using separable output (per-row × per-column) to avoid some full-grid intermediates
   - Combining mask computations
   - The rule itself is simple enough that a Conv-based approach might work (though the geometric nature makes this hard)

The rule is exact and verified. The ONLY remaining work is fixing the topological sort in the graph construction (move intermediate definitions before their consumers) and testing/submitting.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)