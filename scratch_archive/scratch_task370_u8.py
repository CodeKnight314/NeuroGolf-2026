"""task370 u8-demote: the value-plane chain (t26 value, t196 painted value, t197 Pad output)
and the two 0/1 mask casts (t41,t43 -> ReduceMax/ArgMax) are all non-negative small ints
(value plane = color+1 in {1..10}, out-of-grid 0; masks 0/1). Demote them f16->u8 (halves
each plane). Score planes (t72..t85) stay f16 (signed: use i9=-1). Shared consts i8(=1),
i7(=0) are reused by the signed score arithmetic, so we mint u8 copies ONLY for the
value-plane Equal/Greater, leaving the f16 originals for the score path. i5 palette (only
used by the final Equal->output) is swapped to u8 and the f16 original deleted.

Saves: t26 -400, t196 -400, t197 -900, t41 -400, t43 -400 = ~2500B -> ~+0.096.
The gate is byte-exact, so if any u8 kernel (ArgMax/ReduceMax/Pad/Where/Greater/Equal) is
missing locally this just fails verification and we fall back. DEMOTE_MASKS toggles t41/t43
(the only medium-risk part: u8 ArgMax)."""
import onnx, numpy as np, sys, os, json
from onnx import TensorProto as TP, numpy_helper as nh, helper

SRC = "work/best/task370.onnx"

def build(out_path, demote_masks=True):
    m = onnx.load(SRC)
    g = m.graph
    nodes = {nd.output[0]: nd for nd in g.node}
    vi = {v.name: v for v in g.value_info}

    def set_cast(out_name, to):
        nd = nodes[out_name]
        assert nd.op_type == "Cast", (out_name, nd.op_type)
        for a in nd.attribute:
            if a.name == "to":
                a.i = to
    def set_vi(name, et):
        vi[name].type.tensor_type.elem_type = et
    def repoint(node_out, old, new):
        nd = nodes[node_out]
        nd.input[:] = [new if x == old else x for x in nd.input]

    # --- new u8 constants ---
    g.initializer.append(nh.from_array(np.array(1, np.uint8), "i8u8"))   # motif value (color0 -> stored 1)
    g.initializer.append(nh.from_array(np.array(0, np.uint8), "i7u8"))   # zero (in-grid test)
    pal = np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1)          # palette = color+1
    g.initializer.append(nh.from_array(pal, "i5u8"))

    # --- value plane t26: Cast f32->u8 ---
    set_cast("t26", TP.UINT8); set_vi("t26", TP.UINT8)
    repoint("t40", "i8", "i8u8")    # t40 = Equal(t26, i8)  -> u8
    repoint("t194", "i7", "i7u8")   # t194 = Greater(t26, i7) -> u8

    # --- t39 accent value -> u8 copy (feeds t42 Equal and t196 Where) ---
    # insert Cast(t39 f16 -> t39u8 u8) right after t39's producer
    prod_idx = next(i for i, nd in enumerate(g.node) if nd.output and nd.output[0] == "t39")
    cast39 = helper.make_node("Cast", ["t39"], ["t39u8"], to=TP.UINT8)
    g.node.insert(prod_idx + 1, cast39)
    g.value_info.append(helper.make_tensor_value_info("t39u8", TP.UINT8, []))
    vi["t39u8"] = g.value_info[-1]
    repoint("t42", "t39", "t39u8")    # t42 = Equal(t26_u8, t39u8)
    repoint("t196", "t39", "t39u8")   # t196 = Where(t195, t39u8, t26_u8)

    # --- t196 painted value -> u8 (inputs now u8) ; t197 Pad -> u8 ---
    set_vi("t196", TP.UINT8)
    set_vi("t197", TP.UINT8)

    # --- final Equal(t197, i5) -> output : swap i5 -> i5u8, delete i5 ---
    eq_out = next(nd for nd in g.node if nd.op_type == "Equal" and "t197" in nd.input)
    eq_out.input[:] = ["i5u8" if x == "i5" else x for x in eq_out.input]
    rm = [t for t in g.initializer if t.name == "i5"]
    for t in rm:
        g.initializer.remove(t)

    # --- mask casts t41,t43 (0/1) f16->u8  (feed ReduceMax/ArgMax) ---
    # demoting these cascades u8 through the whole 0/1-valued ReduceMax/Reshape/Gather chain
    # (ArgMax breaks the chain: its output is always int64). Retype every plane in between.
    if demote_masks:
        set_cast("t41", TP.UINT8); set_vi("t41", TP.UINT8)
        set_cast("t43", TP.UINT8); set_vi("t43", TP.UINT8)
        for nm in ("t44", "t45", "t47", "t48", "t52", "t53", "t55", "t56", "t60", "t64"):
            set_vi(nm, TP.UINT8)

    onnx.save(m, out_path)
    return out_path

def verify(path, task):
    import onnxruntime as ort
    try:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as e:
        return None, f"SESSION FAIL: {e}"
    def onehot(grid):
        a = np.array(grid, np.int64); H, W = a.shape
        t = np.zeros((1, 10, 30, 30), np.float32)
        for c in range(10): t[0, c, :H, :W] = (a == c)
        return t
    ok = tot = 0; firstbad = None
    for split in ("train", "test", "arc-gen"):
        for ex in task.get(split, []):
            tot += 1
            try:
                out = sess.run(None, {"input": onehot(ex["input"])})[0]
            except Exception as e:
                return None, f"RUN FAIL @{split}#{tot}: {e}"
            exp = np.array(ex["output"], np.int64); H, W = exp.shape
            eo = np.zeros((1, 10, 30, 30), bool)
            for c in range(10): eo[0, c, :H, :W] = (exp == c)
            if np.array_equal(out > 0.0, eo): ok += 1
            elif firstbad is None: firstbad = f"{split}#{tot}"
    return (ok, tot, firstbad), None

if __name__ == "__main__":
    os.makedirs("/tmp/ng", exist_ok=True)
    task = json.load(open("neurogolf-2026/task370.json"))
    sys.path.insert(0, "lab"); import scorer

    for dm in (True, False):
        OUT = f"/tmp/ng/task370_u8{'_full' if dm else '_valonly'}.onnx"
        build(OUT, demote_masks=dm)
        res, err = verify(OUT, task)
        tag = "FULL(+masks)" if dm else "VALUE-ONLY"
        if err:
            print(f"[{tag}] {err}")
            continue
        ok, tot, fb = res
        r = scorer.evaluate(onnx.load(OUT), task, run_examples=True)
        print(f"[{tag}] exact {ok}/{tot} firstbad={fb} | cost={r.get('cost')} pts={r.get('points')} ready={r.get('ready')} err={r.get('error')}")
