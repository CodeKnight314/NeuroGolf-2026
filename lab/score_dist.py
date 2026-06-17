"""Score distribution buckets — shared by build_final.py and lab/app.py."""

from __future__ import annotations

import csv
import pathlib
from collections import defaultdict

COST_TIERS = (
    (0, 0, "0"),
    (1, 99, "1–99"),
    (100, 909, "100–909"),
    (910, 8999, "910–9k"),
    (9000, 35999, "9k–36k"),
    (36000, None, "36k+"),
)


def point_bucket_key(points):
    return int(float(points))


def point_bucket_label(lo):
    return "25" if lo >= 25 else f"{lo}–{lo + 1}"


def cost_bucket_label(cost):
    c = int(cost)
    for lo, hi, label in COST_TIERS:
        if hi is None:
            if c >= lo:
                return label
        elif lo <= c <= hi:
            return label
    return COST_TIERS[-1][2]


def load_scoreboard(path):
    """Return list of row dicts from scoreboard.csv, or []."""
    p = pathlib.Path(path)
    if not p.is_file():
        return []
    rows = []
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            try:
                row["task"] = int(row["task"])
            except (KeyError, ValueError):
                continue
            rows.append(row)
    return rows


def load_classification(path):
    """task_num -> dict of classification columns (minus task_id)."""
    p = pathlib.Path(path)
    if not p.is_file():
        return {}
    out = {}
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            tid = row.get("task_id", "")
            if not tid.startswith("task"):
                continue
            try:
                n = int(tid.replace("task", ""))
            except ValueError:
                continue
            meta = {k: v for k, v in row.items() if k != "task_id"}
            out[n] = meta
    return out


def records_from_scoreboard(rows):
    """Normalize scoreboard CSV rows to build_final-style record dicts."""
    records = []
    for row in rows:
        ready = row.get("ready") == "True"
        cost = row.get("cost")
        points = row.get("points")
        records.append({
            "task": row["task"],
            "src": row.get("src"),
            "ready": ready,
            "cost": int(cost) if cost not in (None, "") else None,
            "points": float(points) if points not in (None, "") else None,
            "agi": (
                int(row.get("agi_pass") or 0),
                int(row.get("agi_tot") or 0) - int(row.get("agi_pass") or 0),
            ),
            "gen": (
                int(row.get("gen_pass") or 0),
                int(row.get("gen_tot") or 0) - int(row.get("gen_pass") or 0),
            ),
        })
    return records


def build_dashboard_payload(records, *, classification=None, all_task_ids=None):
    """JSON-serializable dashboard summary + bucket drill-down data."""
    classification = classification or {}
    passing = [r for r in records if r.get("ready") and r.get("points") is not None]
    failing = [r for r in records if not r.get("ready")]

    pt_buckets = defaultdict(list)
    for r in passing:
        key = point_bucket_key(r["points"])
        pt_buckets[key].append(_task_entry(r, classification))

    cost_buckets = defaultdict(list)
    for r in passing:
        c = r.get("cost")
        if c is not None:
            cost_buckets[cost_bucket_label(c)].append(_task_entry(r, classification))

    pt_order = sorted(pt_buckets, reverse=True)
    cost_order = [lbl for _, _, lbl in COST_TIERS if lbl in cost_buckets]

    total_pts = sum(r["points"] for r in passing)
    npass = len(passing)

    solved_ids = {r["task"] for r in passing}
    unsolved = []
    if all_task_ids:
        sb_by_task = {r["task"]: r for r in records}
        for n in sorted(all_task_ids):
            if n in solved_ids:
                continue
            row = sb_by_task.get(n)
            unsolved.append({
                "task": n,
                "in_scoreboard": row is not None,
                "ready": bool(row and row.get("ready")),
                "src": row.get("src") if row else None,
                "classification": classification.get(n),
            })

    return {
        "summary": {
            "checked": len(records),
            "passed": npass,
            "failed": len(failing),
            "unsolved": len(unsolved),
            "total_points": round(total_pts, 2),
            "avg_points": round(total_pts / npass, 3) if npass else 0.0,
            "target_gap": round(total_pts - 6300, 1),
        },
        "points_buckets": [
            {
                "key": k,
                "label": point_bucket_label(k),
                "count": len(pt_buckets[k]),
                "tasks": pt_buckets[k],
                "groups": _group_by_transform(pt_buckets[k]),
            }
            for k in pt_order
        ],
        "cost_buckets": [
            {
                "key": k,
                "label": k,
                "count": len(cost_buckets[k]),
                "tasks": cost_buckets[k],
                "groups": _group_by_transform(cost_buckets[k]),
            }
            for k in cost_order
        ],
        "failed": [
            {
                "task": r["task"],
                "src": r.get("src"),
                "error": r.get("error"),
                "classification": classification.get(r["task"]),
            }
            for r in sorted(failing, key=lambda x: x["task"])
        ],
        "unsolved": unsolved,
    }


def _task_entry(r, classification):
    n = r["task"]
    cls = classification.get(n) or {}
    return {
        "task": n,
        "points": r.get("points"),
        "cost": r.get("cost"),
        "src": r.get("src"),
        "transform_guess": cls.get("transform_guess"),
        "size_relation": cls.get("size_relation"),
        "palette_behavior": cls.get("palette_behavior"),
    }


def _group_by_transform(tasks):
    """Group task entries by transform_guess for bucket drill-down."""
    groups = defaultdict(list)
    for t in tasks:
        g = t.get("transform_guess") or "unknown"
        groups[g].append(t["task"])
    return [
        {"label": k, "count": len(v), "tasks": sorted(v)}
        for k, v in sorted(groups.items(), key=lambda x: (-len(x[1]), x[0]))
    ]