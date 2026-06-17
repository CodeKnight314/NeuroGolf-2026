# task162 — paint first zero-window per region (cost 7136, was 29718, +1.43) [claude-derive]

Rule: 20x20 binary noise {0,C}; each maximal zero-region that admits a 3x3
all-zero window gets ONE 3x3 block of 1s at the cluster's row-major-FIRST
window (1-3 regions per grid). 266/266.

The local rule "painted iff window AND no all-zero window at the 4
row-major-preceding neighbor positions" equals cluster lex-min on ALL data
(verified separately against true ndimage clustering).

All-arithmetic pipeline, 10 nodes, 44 params, no Equal/bool intermediates:
- u = Relu(Conv(ch0-crop, ones3x3, bias=-8)) — exact 0/1 window indicator
  (integer conv, Relu(x-8) clips to {0,1}).
- pre = Conv(u, [[1,1,1],[1,0,0]], pads [1,1,0,1]); d = u - pre is 1 only
  at painted anchors.
- block dilation = MaxPool(d, 3x3, pads [2,2,2,2]) (18->20, the offset
  max covers anchor..anchor+2); Greater(0.5); bool-Pad; free
  Where(mask, 1-onehot, input).
