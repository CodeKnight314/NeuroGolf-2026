# task058 — spiral from N (cost 9515, was 16078, +0.52) [claude-derive]

Rule: input all-zero NxN (N in [5,20]) -> spiral of 3s, pure function of N.
22/22 (only 16 arc-gen; hidden sizes unknown — closed form covers ALL N,
no LUT-by-size).

Closed form (verified): m = min(r, c, N-1-r, N-1-c);
wall = (m even) XOR (special & ~exception); special = (c==m)&(r==m+1);
exception = (N%4==2)&(m==(N-2)/2). N = Sqrt(ReduceSum(input)).

Cheap encoding at K=20 (old dry pass estimated ~17K at 30x30):
- NEVER materialize the m plane: parity(m) = Where(rm<=cm, parity(rm),
  parity(cm)) with rm/cm = 1-D min(i, N-1-i) vectors; one bool cmp + one
  f16 Where + Less.
- c==m decomposes to And of LessOrEqual(c, rm-pair) and c<=(N-1)/2;
  r==m+1 given c==m is the constant diagonal Equal(r, c+1).
- exception via 1-D Equals against h' = Where(N%4==2, (N-2)/2, -5)
  (scalar gate folded into compare value); De Morgan on the 1-D vectors
  (Not before broadcast Or) saves a (1,1,K,K) bool.
- no in-grid bounds: 100 sentinels self-erase out-of-grid garbage;
  Pad(value=100) f16 -> free Equal output, pal junk 20x elsewhere.

## v2 (r38): 9515 -> 4915 (+0.66)
- special&~exception collapsed to 1-D along the r=c+1 diagonal:
  sv(c) = [c<=rm(c+1)] & [c<=(N-1)/2] & [c<=N-2] & [c!=hprime];
  spec = Equal(iota_r (20,1), Where(sv, c+1, -99)) — ONE 400B plane
  replaces the LE/And/diag-Equal/And stack. rm(c+1) via const-Gather
  shift idx [1..19,0] (wrap harmless: forces i=19 false).
- finish = Where(wall30, onehot3-const, "input") FREE f32 output: the
  all-zero input's ch0 IS the in-grid mask, so no value plane, no
  Pad-100, no Equal palette. wall30 = bool Pad (900B) of
  And(Xor(par, spec), ing).
- GOTCHA: ORT CPU has NO bool-branch Where — parity select runs f16
  (pevf = 1-fr) then Greater. Also rank-0 scalars break shape-merge:
  ReduceSum over axes [1,2,3] keeps the b axis -> (1,).
- Verified 22/22 + synthetic all-zero N x N for EVERY N in 5..20
  against the closed form (hidden sizes covered).
