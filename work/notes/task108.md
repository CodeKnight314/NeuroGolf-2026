# task108 — Pad-hoist (cost 1795 -> 1497, +0.182) [claude-derive, was team-merge]

Un-hand-golfed team-merge net. Construction unchanged; pure node-reorder golf.

## The win (cast-above-Pad)
Net built a 5×5 f32 inner plane `inner5`, padded it to 9×9 with a dynamic fill value
`park_code` (`Pad -> compact9` f32, 81×4=324B), then `Cast(compact9 -> u8)`.
Pad GROWS the plane (25->81 elems), so hoisting the Cast ABOVE the Pad is a big win:
- `Cast(inner5 f32->u8)` = inner5_u8 (25B)  +  `Cast(park_code f32->u8)` = park_u8 (scalar)
- `Pad(inner5_u8, pads, park_u8) -> compact9_u8` directly (81B u8, was the cast output name)
- the 324B f32 `compact9` plane is eliminated entirely.
Net -298B. Byte-exact 266/266 (constant_value cast preserves the fill exactly).

Key vs the generic casthoist.py: Pad's constant_value input (input[2]) must ALSO be cast
to the target dtype — here `park_code` is a computed tensor, so a second Cast node feeds it.
