# task242 — symmetric hole patch (cost 1882, was 8006, +1.45) [claude-derive]

Rule: 16x16 H+V mirror-symmetric grid, one 3x3 hole of 0s; output = the
missing 3x3 patch. Source = H-mirror (rows same, cols 13-c0, flipped
horizontally) unless the hole straddles the center columns (c0 in {6,7});
then V-mirror (rows 13-r0, flipped vertically). 266/266.

Tiny net (1,834B mem, 48 params): the hole is the ONLY in-grid ch0, so its
bbox = ArgMax of ch0-slice profiles; source start via two scalar Wheres;
ONE 3-axis Slice (1,10,3,3); chiota Conv; both flips as const [2,1,0]
Gathers + Where(Hok); Equal at 3x3 + free bool-Pad.

NOTE for task400 (same family, harder): there the output is the WHOLE grid
restored; this trick (locate hole by ch0 profiles, read the mirror patch via
ONE dynamic Slice, paint with free Where(hole30, patch...)) may crack it —
Where needs the patch at the hole POSITION: dynamic-pads Pad of the 3x3 to
30x30 then Where(z30, padded, input) as free output.
