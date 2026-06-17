"""Turn the Sonnet workflow result into the on-disk cookbook the harness reads."""
import json, csv, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUTFILE = sys.argv[1]  # the workflow .output json

d = json.load(open(OUTFILE))
entries = d["result"]["entries"]

# cost/points for context lines
sb = {}
try:
    for r in csv.DictReader(open(ROOT / "scoreboard.csv")):
        sb[int(r["task"])] = r
except Exception:  # noqa: BLE001
    pass

by_task = {}
for e in entries:
    t = e.get("task")
    if isinstance(t, int):
        by_task[t] = e

# 1) machine index the dossier pulls from: task -> compact entry
index = {}
for t, e in sorted(by_task.items()):
    index[str(t)] = {
        "family": e.get("family") or "other",
        "rule": (e.get("rule") or "").strip(),
        "trick": (e.get("trick") or "").strip(),
        "key_ops": e.get("key_ops") or [],
        "cost": (float(sb[t]["cost"]) if sb.get(t, {}).get("cost") else None),
    }
json.dump(index, open(ROOT / "harness" / "cookbook_index.json", "w"), indent=0)

# 2) human-readable cookbook grouped by family, cheapest-first within family
fams = {}
for t, e in by_task.items():
    fams.setdefault(e.get("family") or "other", []).append(t)

lines = ["# Solution Cookbook",
         "",
         f"Auto-generated rule + cheap-construction trick for {len(by_task)} canonical "
         "solutions. Grouped by transform family; within a family, cheapest solutions "
         "first (study those constructions to golf siblings).", ""]
for fam in sorted(fams, key=lambda f: -len(fams[f])):
    ts = sorted(fams[fam], key=lambda t: (index[str(t)]["cost"] is None, index[str(t)]["cost"] or 0))
    lines.append(f"## {fam}  ({len(ts)} tasks)")
    for t in ts:
        e = index[str(t)]
        c = f"{int(e['cost'])}" if e["cost"] is not None else "?"
        ops = ",".join(e["key_ops"][:5])
        lines.append(f"- **task{t:03d}** (cost {c}) — {e['rule']}  \n"
                     f"  _trick:_ {e['trick']}  `[{ops}]`")
    lines.append("")
(ROOT / "harness" / "solution_cookbook.md").write_text("\n".join(lines))

print(f"wrote harness/cookbook_index.json ({len(index)} tasks) and "
      f"harness/solution_cookbook.md ({len(fams)} families)")
# quick quality scan: empty rules/tricks
empty = [t for t, e in index.items() if not e["rule"] or not e["trick"]]
print(f"entries with empty rule/trick: {len(empty)} {empty[:10]}")
