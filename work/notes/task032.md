# task32 — gravity/fall transform (cost 3405 -> 2299, +0.393 r171 claude-derive). 266/266.
Rule (reconstructed): 6x6 fixed grid; per column, non-bg cells "fall"/reindex by a CumSum of
nonzero-counts (ScatterElements gravity). encoded value plane (color+1) -> Sign/ReduceSum/Sqrt
grid size -> CumSum + ScatterElements -> Equal(conv_w) re-onehot -> Pad.

## r171 EINSUM-VALUE-PLANE swap (claude-derive). HEAD ONLY; downstream byte-identical.
`/tmp/einsum_head.py 32 6 0`. Banked head: Slice(input)[1,10,6,6] f32 (1440B) -> Conv1x1(conv_w
=[1..10]) -> encoded value plane. Swapped to Einsum('nchw,c,Hh,Ww->nHW', input, [1..10],
eye[6,30], eye[6,30]) -> Reshape -> encoded. Top-left 6x6 crop => eye SHARED both axes (180p).
conv_w=[1..10] kept (final Equal uses it). FOOTGUN: the slice's `axes_hw` init is SHARED by a
downstream ReduceSum -> drop ONLY slice inits with no remaining consumer.

## r201 F16-DEMOTE of the downstream value/gravity planes (lever K) — 2299 -> 1693, +0.306 [claude-derive]. 266/266.
`scratch_task032_f16.py` (surgical retype of work/best/task032.onnx). 78% of the 2040B memory
was eleven 144B f32 [1,1,6,6] planes that carry only SMALL INTEGERS: value plane color+1 in
{0..10}, occupancy/nonzero in {0,1}, cumsum/counts/row-indices <=6 -> all f16-EXACT (ints
<=2048). Demoted every DOWNSTREAM f32 plane (encoded, in_grid, nonzero_mask, cum_nz_above,
cum_masked, target_r_*, output_encoded, K_col, HmK, n_sq, H_minus_1, H_f) + the f32 inits they
touch (conv_w, zero_data, row_idx_f, one_f) to f16: 144B->72B each.
KEPT: `ng_enc` f32 (Einsum reads the f32 `input` -> input-reader, forced f32) — inserted ONE
Cast(ng_enc->f16) before the Reshape. `target_r_int` i32 (ScatterElements index, can't float).
bool planes cond_nz_b/decoded_b unchanged. The bool re-onehot tail (decoded_b [1,10,6,6]=360B
-> Pad) is already optimal (6x6x10 bool << a 30x30-padded value plane = 1800B; do NOT pad-first).
SQRT RISK CLEARED: H_f = Sqrt(n_sq) runs in f16; n_sq = N^2 in {1,4,9,16,25,36} and f16 sqrt of
each perfect square is the EXACT integer (verified numpy + 266/266 ORT) so the downstream
int-cast of the gravity row index is exact. Variable square-N (N<=6) — f16 demote preserves the
function byte-identically on ALL N, so hidden-safe despite var-grid.
FOOTGUN (cost a reload): a Cast node WRITING a demoted tensor needs its `to` ATTR flipped to
FLOAT16 too (Cast output dtype is the attr, not the input) — retyping only value_info gives
"Type (float16) of output arg (nonzero_mask) does not match expected (float)". The i32 index
Cast (target_r_int) is left alone.

## DROP-RESHAPE / 3D-RESTRUCTURE (claude-derive) — 1693 -> 1617, +0.0459. 266/266.
`scratch_task032_drop3d.py`. The head was Einsum->ng_enc (1,6,6) f32 -> Cast -> ng_enc_h (1,6,6) f16
-> Reshape -> encoded (1,1,6,6) f16. ng_enc_h was a pure 72B middleman. DROPPED the Reshape: Cast
ng_enc straight to a 3D `encoded` (1,6,6) f16 and ran ALL downstream gravity logic in 3D — every
(1,1,6,6) plane -> (1,6,6) (same memory), axes [2,3]->[1,2], ReduceSum axes [2]->[1], CumSum axis
2->1, ScatterElements axis 2->1. Eliminated ng_enc_h (72B) + ng_shape4d init (4 params).
FOOTGUN: rank-4 const operands (one_f (1,1,1,1)) re-inflate a 3D op back to rank 4 via broadcast —
had to demote one_f -> (1,1,1). conv_w (1,10,1,1) KEPT rank-4 on purpose: final Equal broadcasts
(1,6,6) -> (1,10,6,6). H is DYNAMIC here (grids 4x4/5x5/6x6 cropped to 6x6) so Sign/ReduceSum/Sqrt
cannot be const-folded.
