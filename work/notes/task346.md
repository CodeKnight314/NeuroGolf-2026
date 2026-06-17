# task346 — F16 DEMOTE w/ COUPLER-F32 fix 4880 -> 3728 (+0.27) [claude-derive r184 2026-06-15]
267/267 byte-exact. `generic_demote.py 346`. opset 14. The instructive COUPLER case (see findings
"F16 DTYPE-DEMOTE VEIN"). Structure: t8=Einsum(input,...) value-plane (input-read, kept f32) ->
Conv/Mul diff chain (demoted f16) -> a SECOND Einsum(t8, mask) -> Equal(palette) -> Pad -> output.
KEY: the 2nd Einsum must stay f32 -- f16 Einsum has NO CPU kernel under the scorer's ORT_DISABLE_ALL
load (PrecisionFreeCast type-clash; passes a plain ORT_ENABLE_ALL scratch run but the GATE rejects).
So keep both Einsums + their operands f32 (feed the f32 read directly, don't flip the mask's Cast),
demote only the Conv/Mul value chain. Non-WALL -> local byte-exact = hidden-safe.
