"""Build a compact per-solution manifest for the cookbook summarization workflow.

For every canonical solution (submission/taskNNN.onnx) emit one JSON line capturing
what's cheap to extract deterministically: op sequence, node/initializer counts,
cost/points, transform family, build-script docstring, and example shapes. The
Sonnet workflow turns each line into a 'rule + unique trick' cookbook entry.
"""
import os, sys, json, csv, glob, collections, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "lab", "harness"):
    sys.path.insert(0, str(ROOT / p))
import onnx  # noqa: E402
try:
    import memory_index as MI  # docstring + classification helpers
except Exception:  # noqa: BLE001
    MI = None

OUT = ROOT / "work" / "cookbook"
OUT.mkdir(parents=True, exist_ok=True)

# scoreboard: cost/points
sb = {}
try:
    for r in csv.DictReader(open(ROOT / "scoreboard.csv")):
        sb[int(r["task"])] = r
except Exception:  # noqa: BLE001
    pass

# classification: transform_guess / size_relation / palette
cls = {}
try:
    for r in csv.DictReader(open(ROOT / "task_classification.csv")):
        tid = r.get("task_id", "")
        if tid.startswith("task"):
            cls[int(tid[4:])] = r
except Exception:  # noqa: BLE001
    pass


def example_shapes(n):
    """Up to 2 train pairs. Full grids when small (<=16 on the long side, the rule
    is usually readable); otherwise dims + first two rows to bound manifest size."""
    try:
        task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    except Exception:  # noqa: BLE001
        return None
    tr = task.get("train") or []
    if not tr:
        return None

    def dims(g):
        return [len(g), len(g[0])] if g and isinstance(g[0], list) else None

    def render(g):
        d = dims(g)
        if not d:
            return {"dims": None}
        if max(d) <= 16:
            return {"dims": d, "grid": g}
        return {"dims": d, "rows0_1": [g[0], g[1] if len(g) > 1 else g[0]]}

    pairs = []
    for ex in tr[:2]:
        pairs.append({"in": render(ex.get("input")), "out": render(ex.get("output"))})
    return pairs


def onnx_summary(path):
    m = onnx.load(str(path))
    g = m.graph
    ops = [nd.op_type for nd in g.node]
    n_init = len(g.initializer)
    init_elems = 0
    for init in g.initializer:
        e = 1
        for d in init.dims:
            e *= d
        init_elems += e
    return {"ops": ops, "n_nodes": len(g.node), "op_counts": dict(collections.Counter(ops)),
            "n_init": n_init, "init_elems": init_elems}


def build_doc(n):
    if MI is None:
        return ""
    try:
        bs = MI._find_build_script(n)
        if bs:
            return (MI._docstring_of(bs) or "")[:400]
    except Exception:  # noqa: BLE001
        pass
    return ""


rows = []
for fp in sorted(glob.glob(str(ROOT / "submission" / "task*.onnx"))):
    n = int(pathlib.Path(fp).stem.replace("task", ""))
    try:
        osum = onnx_summary(fp)
    except Exception as e:  # noqa: BLE001
        osum = {"ops": [], "error": str(e)[:80]}
    c = cls.get(n, {})
    s = sb.get(n, {})
    rows.append({
        "task": n,
        "cost": (float(s["cost"]) if s.get("cost") else None),
        "points": (float(s["points"]) if s.get("points") else None),
        "family": (c.get("transform_guess") or "").strip() or None,
        "size_relation": (c.get("size_relation") or "").strip() or None,
        "palette": (c.get("palette_behavior") or "").strip() or None,
        **osum,
        "examples": example_shapes(n),
    })

with open(OUT / "manifest.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

# Shard for parallel agents: ~14 tasks/shard.
SHARD = 14
shards = [rows[i:i + SHARD] for i in range(0, len(rows), SHARD)]
for i, sh in enumerate(shards):
    with open(OUT / f"shard_{i:02d}.jsonl", "w") as f:
        for r in sh:
            f.write(json.dumps(r) + "\n")

print(f"manifest: {len(rows)} solutions -> {len(shards)} shards of ~{SHARD}")
print(f"families: {len({r['family'] for r in rows if r['family']})} distinct")
miss_ex = sum(1 for r in rows if not r['examples'])
print(f"missing examples: {miss_ex}/{len(rows)}")
print("sample row:", json.dumps({k: v for k, v in rows[0].items() if k != 'ops'})[:300])
