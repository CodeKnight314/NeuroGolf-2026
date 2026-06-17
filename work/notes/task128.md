# task128 — r141 ONE-HOT OUTPUT COLLAPSE (r162, claude-derive)

Dtype-only/structural tail golf. The net ended:
  Equal(value[1,1,h,w], palette[1,10,1,1]) -> Y[1,10,h,w] bool -> Pad(Y) -> output.
Collapsed to: Pad(value -> [1,1,30,30], sentinel S∉palette) -> Equal(palette) -> output (FREE).
Eliminates the fat [1,10,h,w] one-hot Y, adds a 900B [1,1,30,30] padded value plane.
266/266 byte-exact; hidden-safe (only the pad band changes, -> empty, same as old bool-Pad 0;
box size unchanged so coverage == original). Tool: work/collapse_onehot.py. The rest of the net
(rule/morphology) is UNTOUCHED.
