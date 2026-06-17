"""One-hot output collapse scanner (r141). Finds nets ending:
  Equal(value[1,1,h,w], palette[1,10,1,1]) -> Y[1,10,h,w]  then  Pad(Y)->output
The fat [1,10,h,w] Y collapses to: Pad(value -> [1,1,30,30], sentinel) -> Equal(palette) -> output(free).
Saving = bytes(Y) - 900 (the padded 1-ch u8 plane). Ranks by estimated points gain."""
import glob
import json
import math
import os

import onnx
from onnx import numpy_helper

ITEM = {1: 4, 10: 2, 9: 1, 2: 1, 7: 8, 6: 4}


def scan():
    costs = json.load(open("work/costs.json"))
    rows = []
    for p in sorted(glob.glob("work/best/task*.onnx")):
        tid = int(os.path.basename(p)[4:-5])
        try:
            g = onnx.load(p).graph
        except Exception:
            continue
        prod = {}
        for nd in g.node:
            for o in nd.output:
                prod[o] = nd
        vit = {vi.name: vi for vi in g.value_info}

        def shape(n):
            vi = vit.get(n)
            return [d.dim_value for d in vi.type.tensor_type.shape.dim] if vi else None

        def dtype(n):
            vi = vit.get(n)
            return vi.type.tensor_type.elem_type if vi else None
        # find Pad whose output is "output"
        pads = [nd for nd in g.node if nd.op_type == "Pad" and nd.output and nd.output[0] == "output"]
        for pad in pads:
            y = pad.input[0]
            eq = prod.get(y)
            if not eq or eq.op_type != "Equal":
                continue
            ys = shape(y)
            if not ys or len(ys) != 4 or ys[1] != 10:
                continue
            val = eq.input[0]
            vs = shape(val)
            if not vs or len(vs) != 4 or vs[1] != 1:
                # palette might be input[0]; try input[1]
                val = eq.input[1]
                vs = shape(val)
                if not vs or len(vs) != 4 or vs[1] != 1:
                    continue
            ybytes = 10 * ys[2] * ys[3] * ITEM.get(dtype(y), 1)
            # new padded plane is ALWAYS u8 (value re-one-hot vs integer palette -> u8-castable;
            # collapse_u8.py inserts Cast(value->u8) + flips any negative sentinel). 900B.
            # added planes: valu8 [1,1,h,w] u8 (h*w) + valp [1,1,30,30] u8 (900).
            # value plane is RETAINED (single-Cast model) -> save = 10hw*item - h*w - 900 = 9hw-900 for bool.
            newb = ys[2] * ys[3] + 900
            save = ybytes - newb
            if save <= 0 or str(tid) not in costs:
                continue
            cost = costs[str(tid)].get("cost")
            if not cost or save >= cost:
                continue
            gain = math.log(cost) - math.log(cost - save)
            rows.append((gain, tid, cost, save, ys, dtype(y), dtype(val)))
    rows.sort(reverse=True)
    dtn = {1: "f32", 10: "f16", 9: "bool", 2: "u8"}
    print(f"{'tid':>4} {'cost':>7} {'save':>6} {'Yshape':>16} {'Ydt':>5} {'Vdt':>4} {'gain~':>6}")
    for gain, tid, cost, save, ys, ydt, vdt in rows:
        print(f"{tid:>4} {cost:>7} {save:>6} {str(ys):>16} {dtn.get(ydt,ydt):>5} {dtn.get(vdt,vdt):>4} {gain:>+6.3f}")
    print(f"\n{len(rows)} one-hot-collapse candidates")


if __name__ == "__main__":
    scan()
