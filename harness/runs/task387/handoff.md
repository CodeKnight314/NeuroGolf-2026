# Handoff — task387

solved: False

## Synthesis

## Task 387 — Handoff

### Rule (VERIFIED CORRECT: 266/266 examples match)
For each pair of same-colored dots that share a row or column:
1. **3×3 blocks**: At each dot position, draw a 3×3 block where the center is the dot's own color and the 8 surrounding cells are the partner's color (the other dot sharing the same row or column).
2. **5-connectors**: Between the two blocks, along the shared row/column, place color 5 at alternating positions (every other cell) starting from each block edge, meeting at the midpoint. Crucially, horizontal 5s only appear in dot rows, vertical 5s only appear in dot columns.

### What was verified
`check_rule` passed 266/266 (all train + test + arc-gen). The transform is solid.

### What I tried to build (all failed at compile_score)
Built a spec with ~50 nodes using Slice, ReduceMax, Mul, Sub, MaxPool (3×3 dilation for blocks), ArgMax (find dot positions), Greater, And, Or, Min, Mod (for parity check in 5-connectors). 

**Fatal errors:**
1. `Mod` op is NOT in opset-10 (the playbook claims it is, but the ALLOWED_OPS list and op_help both confirm it's unavailable). This blocks the parity check needed for alternating 5-positions.
2. Multiple type mismatches (int64 vs float mixing in Sub/Mul nodes).
3. Slice axis input format errors.
4. Reserved node id 'output'.

### Closest partial
The 3×3 block construction (everything up to `base = X + blocks`) was close to working. The 5-connector logic is where it breaks.

### Concrete next steps
1. **Fix the Mod/parity problem**: Replace `Mod(d, 2.0)` with a **parity lookup table** approach:
   - Create constant `parity = [1,0,1,0,1,0,...]` (30 elements, 1=even)
   - `d1_int = Cast(Clip(d1_h, 0, 29), to=INT64)`
   - `even_d1 = Gather(parity, d1_int, axis=0)` → gives 1 if d1 is even
   - Same for d2. Then `left_chain = even_d1 AND (d1 >= 2) AND (col ≤ midpoint)`, `right_chain = even_d2 AND (d2 >= 2) AND (col ≥ midpoint)`.
   - Note: midpoint check can be: `2*col ≤ c1+c2` for left, `2*col ≥ c1+c2` for right (avoids float division).

2. **Fix type issues**: Keep everything FLOAT. Use `Cast` to INT64 only for Gather indices. Ensure Sub/Mul operands are same type.

3. **Fix node id**: Never use "output" as a node id. Use "out" as the output-kind node.

4. **The 5-mask also needs to be restricted to dot rows/dot cols**:
   - `dot_row = ReduceMax(dot_mask, axes=[3], keepdims=1)` — 1 in rows with dots
   - `dot_col = ReduceMax(dot_mask, axes=[2], keepdims=1)` — 1 in cols with dots
   - `h5_final = h5 AND dot_row`
   - `v5_final = v5 AND dot_col`

5. **Output assembly**: `output = base + (h5_final | v5_final) * ch5_selector` where ch5_selector is (1,10,1,1) with 1 at channel 5.

### Cost estimate
The current solution at 63558 uses ArgMax+Tile+Equal+Where+Add. A MaxPool-based block approach + parity lookup should be cheaper since it avoids per-dot operations and uses broadcasting.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=None cost=None err=tool compile_score raised: [Errno 2] No such file or directory: '/root/run/spec387.json'
- 2. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 3. compile_score: ready=False cost=None err=Node 'mod_h' uses unknown op 'Mod'.
- 4. submit: ready=False cost=None err=Node 'mod_h' uses unknown op 'Mod'.