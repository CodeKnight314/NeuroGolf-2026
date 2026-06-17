"""task105 (flood-fill family): trailing-zero Concat trim.
out_crop_b = Concat([out0_b, ones_b, two_mask_b, zero_b*7]) [1,10,14,13] -> Pad to 30.
zero_b = And(ones_b, ch0_b) = ch1 AND ch0 of a one-hot input = STRUCTURALLY always false
(no cell is two colors at once). So channels 3..9 are provably zero; trim the Concat to
3 channels and let the final Pad re-add the 7 zero channels (c_after 0->7). Prune zero_b.
Banked cost 7055; intermediate 1820B->546B + prune 182B -> target ~5599 (+0.23).
"""
import json
import sys
import numpy as np
import onnx
from onnx import numpy_helper as nh

m = onnx.load("work/best/task105.onnx")
g = m.graph

# 1) trim the Concat to its first 3 inputs
for nd in g.node:
    if nd.output[0] == "out_crop_b":
        assert nd.op_type == "Concat"
        keep = list(nd.input[:3])  # out0_b, ones_b, two_mask_b
        del nd.input[:]
        nd.input.extend(keep)
        break

# 2) shrink out_crop_b value_info channel dim 10 -> 3
for vi in g.value_info:
    if vi.name == "out_crop_b":
        vi.type.tensor_type.shape.dim[1].dim_value = 3
        break

# 3) Pad re-adds 7 zero channels after: pad_to_30 c_after 0 -> 7
for i in g.initializer:
    if i.name == "pad_to_30":
        arr = nh.to_array(i).copy()
        arr[5] = 7  # c_after
        i.CopyFrom(nh.from_array(arr, "pad_to_30"))
        break

# 4) prune the now-orphaned zero_b node + value_info
keep_nodes = [nd for nd in g.node if nd.output[0] != "zero_b"]
del g.node[:]
g.node.extend(keep_nodes)
keep_vi = [vi for vi in g.value_info if vi.name != "zero_b"]
del g.value_info[:]
g.value_info.extend(keep_vi)

onnx.checker.check_model(m)
onnx.save(m, "/tmp/ng/task105_chantrim.onnx")


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task105_chantrim.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task105.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not ((out.astype(np.float32) > 0.0).astype(np.float32)
                    == onehot(ex["output"])).all():
                bad += 1
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task105_chantrim.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
