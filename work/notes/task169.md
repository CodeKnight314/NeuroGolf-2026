# task169 — recolor blobs by size (cost 9840, was 18816, +0.65) [claude-derive]

Rule: 10x10; each 4-connected 5-blob recolored to 5 - cellcount (4->1,
3->2, 2->3; sizes 2-4, <=6 blobs). 266/266.

True per-blob counts via flood-max segmentation + BINCOUNT:
- ids = (10r+c+1)*m5; 3 max-flood steps; 4-CONN spread =
  Mul(Max(MaxPool(3,1), MaxPool(1,3)), mask) — two directional MaxPools
  compose the cross neighborhood, no shifts, no Conv (8-conn MaxPool3x3
  would merge diagonal neighbors).
- bincount = opset-16 ScatterND(reduction='add') into a (101,) vector
  indexed by flattened ids; count plane = Gather back with the same index
  vector. (Opset 16 grader-accepted — GridSample-16 verified earlier.)
- V = (5-count)*m5; Equal at 10x10 + free bool-Pad. 236 params.

## r206 WIN — u8 BINCOUNT + reorder + gather-with-scatter-idx + tail-collapse: 8040 -> 4738 (+0.5288) [claude-derive]
`scratch_task169_u8bincount.py`. Kept the u8 flood-max segmentation (t11..t25) UNTOUCHED; rebuilt the
bincount+recolor+onehot tail with four orthogonal byte-identical levers (266/266):
 (1) REORDER Cast/Reshape — Reshape t25(u8)->[100,1] THEN Cast->i64, dropping the banked t26 (400B f32)
     + t27 (800B i64 [1,1,10,10]) intermediates.
 (2) GATHER WITH THE SCATTER INDEX — Gather(t31, t28[100,1]) directly (output [100,1]) instead of
     building a separate flat [100] i64 gather index (t32). Drops t32 (-800B).
 (3) u8 BINCOUNT — counts <= grid area = 100 (10x10) so the ScatterND-add base i4[101], updates t30,
     result t31, gathered t33, count t34 ALL go u8 (was f32). Drops the redundant t35 Cast. -~1200B.
 (4) TAIL COLLAPSE (lever I) — Pad the u8 VALUE t37 (cval=99 sentinel) to [1,1,30,30] u8 THEN
     Equal(palette)->output (free), dropping the [1,10,10,10] bool t38 (1000B -> 900B u8 + free Equal).
Byte-identical: the banked net ALREADY did u8 Sub(5,count) (t35->t36), so count<=5 is a pre-existing
hidden-verified assumption; inside-grid 0-cells -> ch0 (background), padded-99 -> all-false (= old
default-0 bool pad). cost = params 236 + mem ~4502.

KEY REUSABLE FINDING: **u8 ScatterND(reduction='add') HAS an ORT kernel** (ORT 1.23) — verified 266/266
under real eval. ScatterND was NOT in the u8-OK op list; it IS for the add-reduction variant. So any
bincount/histogram net whose accumulated counts fit u8 (<= grid area <= 900 for 30x30, <=255 the real
limit) can run the entire ScatterND->Gather->count chain in u8, not f32. (Gather on u8 data is fine;
indices stay i64.) See findings r206.

## Floor now
t11 [1,1,10,10] f32 400B = the color-5 input-slice (reader-walled f32). t28 i64 [100,1] 800B = ScatterND
indices (i64 mandatory). pv [1,1,30,30] u8 900B = the re-onehot value canvas (Pad target, free-ish). The
flood chain is 17x100B u8 (optimal). Peer floor 2490 needs the cheaper Conv-bucket algorithm (task369
trick: neighbor-sum Convs + Sub/Relu threshold buckets, NO scatter/gather) — an ALGO rebuild, deferred.
