# task277 — value-plane rebuild (10690 -> 10013, +0.066) [claude-derive, was team-merge; WALL]
Slice(input)->(1,9,10,10) f32 one-hot (3600B input-coupling floor) replaced by valueplane.py:
Einsum value-plane crop+collapse -> (1,1,10,10) f32 + Equal(V,[0:9]) re-onehot as u8. Byte-exact
266/266. WALL but local-only-fair. Tool: `python3 valueplane.py 277`.
