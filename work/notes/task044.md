# task044 — value-plane rebuild (opset 11->12) [WALL, local-only fair]

Rule: 10×10 crop, all channels; ArgMax-driven (bbox-crop family).
Old: `Slice(input)->crop (1,10,10,10) f32` 4000B floor, fed to ArgMax (u8-safe consumer).
Rebuild: Einsum value-plane + occ-correction (c0=0) + Equal(Vsum,[1..10]) -> u8 onehot, fed to
the existing 477-node ArgMax/ReduceMax/ReduceMin chain unchanged (all u8-safe).
Opset 11->12 (Einsum); all Reduce ops use axes-as-attribute and Pad already input-form, so the
bump is semantics-preserving (verified 266/266).  22003 -> 21118  (+0.041).
