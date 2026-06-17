"""scheduler.py — slack-prioritized re-queue scheduler for the golf fleet.

Replaces "highest absolute cost first" with "highest EXPECTED FRACTIONAL SLACK
per pass". Scoring is points = 25 - ln(cost), so a 50% cut is worth the same
+0.69 everywhere — what matters is how far a task sits above its estimated
cost floor (cheapest similar/family constructions), discounted by how many
times we've already golfed it dry. Tasks are never "done": every pass (win or
dry) is recorded in a ledger and the task re-enters the pool at a new priority.

Ledger: work/passes.json   {task: {passes, dry, last_ts, last_gain, last_cost,
                                   tags, claimed_by, claimed_ts}}
  passes    total golf attempts (any lane)
  dry       CONSECUTIVE no-gain passes (resets on any adoption)
  last_cost live cost at the end of the last recorded pass — if the current
            cost differs, someone improved it since, so cooldown is lifted

CLI (what fleet agents call — pick your own target, don't wait to be assigned):
  python3 work/scheduler.py next [--k 3] [--claim --who TAG] [--json]
  python3 work/scheduler.py record <N> --old <cost> --new <cost> --tag TAG
  python3 work/scheduler.py record <N> --dry --tag TAG     # attempt, no adoption
  python3 work/scheduler.py claim <N> --who TAG | release <N>
  python3 work/scheduler.py show [N] | bootstrap
  python3 work/scheduler.py dossier <N>   # all known intel on one task:
        cost+rule, current trick, similar tasks' constructions, family recipes,
        attempt history (passes/adoptions/notes + last agent handoff)

Priority = (slack + 0.05) * 0.5^dry * (1 + 1/(1+passes)) * cooldown
  slack    = min(3.0, max(0, ln(cur_cost / floor)))  — points still on the table
  floor    = 25th-pct cost of similar solved tasks (memory_index), else of the
             transform_guess family, else a flat default by cost tier
  cooldown = 0.15 if last pass < 6h ago AND cost unchanged since (nothing new
             for the next agent to see), else 1.0
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
HARNESS = ROOT / "harness"
for _p in (str(HARNESS), str(WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LEDGER = WORK / "passes.json"
LOCK = WORK / ".sched.lock"
COSTS = WORK / "costs.json"
GATE_LOG = WORK / "gate_log.csv"
WALLS = HARNESS / "walls.json"
CLASSIFICATION = ROOT / "task_classification.csv"
RUNS_DIR = HARNESS / "runs"

# Keep in sync with work/gate.py — gate refuses candidates for these (local
# onnxruntime fp16 op gap), so scheduling them wastes a pass.
LOCAL_UNEVALUABLE = {74, 96, 115, 117, 146, 286, 287, 325}

DRY_GAIN = 0.05        # points; an adopted win below this still counts as dry
DECAY = 0.5            # priority multiplier per consecutive dry pass
PASS_TARGET = 1.0      # boost term: 1 + PASS_TARGET/(1+passes)
COOLDOWN_S = 6 * 3600  # suppress re-queue this long after a pass...
COOLDOWN_MULT = 0.15   # ...unless the cost moved since (then no suppression)
CLAIM_TTL = 2 * 3600   # stale claims expire
FLOOR_MIN = 250        # no observed solution below ~this cost
SLACK_CAP = 3.0        # one weird cheap neighbor shouldn't dominate the queue
BASE = 0.05            # estimator-noise floor so decayed tasks never hit 0


def _now():
    return time.time()


# ---------------------------------------------------------------------------
# Ledger (fcntl-locked read-modify-write, same pattern as gate.py)
# ---------------------------------------------------------------------------
def _empty(n):
    return {"passes": 0, "dry": 0, "last_ts": 0.0, "last_gain": None,
            "last_cost": None, "tags": [], "claimed_by": None, "claimed_ts": 0.0}


def _load_ledger():
    try:
        return {int(k): v for k, v in json.load(open(LEDGER)).items()}
    except Exception:  # noqa: BLE001
        return {}


def _save_ledger(led):
    tmp = LEDGER.with_suffix(".json.tmp")
    json.dump({str(k): v for k, v in sorted(led.items())}, open(tmp, "w"), indent=0)
    os.replace(tmp, LEDGER)


class _locked:
    def __enter__(self):
        self.f = open(LOCK, "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


# ---------------------------------------------------------------------------
# Inputs: live cost frontier, walls, classification families
# ---------------------------------------------------------------------------
def live_costs():
    """task -> cost from work/costs.json (the gate frontier — the single arbiter),
    falling back to scoreboard.csv if the gate has never run."""
    out = {}
    try:
        for k, v in json.load(open(COSTS)).items():
            if v.get("cost") is not None:
                out[int(k)] = float(v["cost"])
    except Exception:  # noqa: BLE001
        pass
    if not out:
        try:
            for r in csv.DictReader(open(ROOT / "scoreboard.csv")):
                if r.get("ready") == "True" and r.get("cost"):
                    out[int(r["task"])] = float(r["cost"])
        except Exception:  # noqa: BLE001
            pass
    return out


def _load_walls():
    try:
        d = json.load(open(WALLS))
        return set(d["walls"] if isinstance(d, dict) else d)
    except Exception:  # noqa: BLE001
        return set()


_FAMILY = None  # task -> transform_guess


def _families():
    global _FAMILY
    if _FAMILY is None:
        _FAMILY = {}
        try:
            for row in csv.DictReader(open(CLASSIFICATION)):
                m = "".join(c for c in (row.get("task_id") or "") if c.isdigit())
                if m:
                    _FAMILY[int(m)] = (row.get("transform_guess") or "").strip() or None
        except Exception:  # noqa: BLE001
            pass
    return _FAMILY


# ---------------------------------------------------------------------------
# Slack estimation
# ---------------------------------------------------------------------------
def _pct25(vals):
    vals = sorted(vals)
    return vals[max(0, int(len(vals) * 0.25))]


def floor_estimate(n, cur, costs):
    """(floor, source). Floor = what tasks like this one actually cost us."""
    # 1) nearest solved neighbors (structural + lexical similarity)
    try:
        import memory_index
        nb = memory_index.similar(n, k=8)
    except Exception:  # noqa: BLE001
        nb = []
    peer = [costs.get(x["task"], x.get("cost"))
            for x in nb if (x.get("sim") or 0) >= 0.30]
    peer = [float(c) for c in peer if c]
    if len(peer) >= 3:
        return max(FLOOR_MIN, _pct25(peer)), "peers"
    # 2) transform-family floor
    fam = _families().get(n)
    if fam:
        fc = [c for t, c in costs.items() if t != n and _families().get(t) == fam]
        if len(fc) >= 4:
            return max(FLOOR_MIN, _pct25(fc)), f"family:{fam}"
    # 3) flat default by cost tier (no usable peers — assume modest slack)
    return None, "default"


def slack_of(n, cur, costs):
    """(slack_points, floor, source) — expected ln-points still on the table."""
    floor, src = floor_estimate(n, cur, costs)
    if floor is None:
        s = 0.25 if cur >= 20000 else (0.10 if cur >= 2000 else 0.03)
        return s, None, src
    return min(SLACK_CAP, max(0.0, math.log(cur / floor))), floor, src


# ---------------------------------------------------------------------------
# Priority + ranking
# ---------------------------------------------------------------------------
def _claim_active(e, now=None):
    now = now or _now()
    return bool(e.get("claimed_by")) and (now - (e.get("claimed_ts") or 0)) < CLAIM_TTL


def priority_of(n, e, cur, costs, now=None):
    now = now or _now()
    slack, floor, src = slack_of(n, cur, costs)
    decay = DECAY ** min(int(e.get("dry") or 0), 8)
    boost = 1.0 + PASS_TARGET / (1.0 + (e.get("passes") or 0))
    cool = 1.0
    if (now - (e.get("last_ts") or 0)) < COOLDOWN_S:
        moved = e.get("last_cost") is not None and abs(cur - e["last_cost"]) > 0.5
        if not moved:
            cool = COOLDOWN_MULT
    return {"task": n, "priority": round((slack + BASE) * decay * boost * cool, 4),
            "slack": round(slack, 3), "floor": (int(floor) if floor else None),
            "floor_src": src, "cost": int(cur), "passes": e.get("passes") or 0,
            "dry": e.get("dry") or 0, "cooldown": cool < 1.0,
            "claimed_by": e.get("claimed_by") if _claim_active(e, now) else None}


def rank(tasks=None, min_cost=0, include_walls=False, skip_claimed=True, k=None,
         family=None):
    """Ranked work queue (list of dicts, priority desc). `tasks` restricts the pool.
    `family` (str or set/list of transform_guess names) restricts to those families."""
    costs = live_costs()
    led = _load_ledger()
    walls = set() if include_walls else _load_walls()
    now = _now()
    pool = tasks if tasks is not None else sorted(costs)
    if family:
        fams = {family} if isinstance(family, str) else set(family)
        fmap = _families()
        pool = [n for n in pool if fmap.get(n) in fams]
    out = []
    for n in pool:
        cur = costs.get(n)
        # cur <= 0 => already at the absolute optimum (points pinned at 25)
        if cur is None or cur <= 0 or n in LOCAL_UNEVALUABLE or n in walls or cur < min_cost:
            continue
        r = priority_of(n, led.get(n) or _empty(n), cur, costs, now)
        if skip_claimed and r["claimed_by"]:
            continue
        out.append(r)
    out.sort(key=lambda r: -r["priority"])
    return out[:k] if k else out


# ---------------------------------------------------------------------------
# Mutations: record / note_adoption / claim / release / bootstrap
# ---------------------------------------------------------------------------
def record(n, old=None, new=None, tag=None, dry=None, clear_claim=True):
    """Log one completed golf pass. gain = ln(old/new) when both costs known;
    dry unless the gain clears DRY_GAIN. Clears the caller's claim."""
    gain = None
    if old and new and old > 0 and new > 0:
        gain = math.log(old / new)
    if dry is None:
        dry = not (gain is not None and gain >= DRY_GAIN)
    with _locked():
        led = _load_ledger()
        e = led.setdefault(n, _empty(n))
        e["passes"] = (e.get("passes") or 0) + 1
        e["dry"] = (e.get("dry") or 0) + 1 if dry else 0
        e["last_ts"] = _now()
        e["last_gain"] = round(gain, 4) if gain is not None else None
        e["last_cost"] = new or old or e.get("last_cost")
        if tag and tag not in (e.get("tags") or []):
            e.setdefault("tags", []).append(tag)
        if clear_claim:
            e["claimed_by"], e["claimed_ts"] = None, 0.0
        _save_ledger(led)
    return {"task": n, "passes": e["passes"], "dry": e["dry"], "gain": e["last_gain"]}


def note_adoption(n, old=None, new=None, tag=None):
    """Hook for gate.adopt: an adoption anywhere resets the dry streak and
    refreshes last_cost, WITHOUT touching claims (the adopter may not be the
    claim holder — e.g. the bridge gating a harness artifact)."""
    try:
        record(n, old=old, new=new, tag=tag, clear_claim=False)
    except Exception:  # noqa: BLE001
        pass


def claim(n, who, steal=False):
    """Best-effort exclusive claim so concurrent agents don't grind the same task."""
    with _locked():
        led = _load_ledger()
        e = led.setdefault(n, _empty(n))
        if _claim_active(e) and e["claimed_by"] != who and not steal:
            return {"ok": False, "task": n, "by": e["claimed_by"]}
        e["claimed_by"], e["claimed_ts"] = who, _now()
        _save_ledger(led)
    return {"ok": True, "task": n, "by": who}


def release(n):
    with _locked():
        led = _load_ledger()
        if n in led:
            led[n]["claimed_by"], led[n]["claimed_ts"] = None, 0.0
            _save_ledger(led)
    return {"ok": True, "task": n}


def bootstrap():
    """Seed the ledger from history: gate_log.csv adoptions + harness/runs dirs.
    Adoption counts undercount true passes (dry passes weren't logged anywhere)
    — that's fine, it's a floor. Existing entries keep their live fields."""
    n_adopt, n_runs = {}, set()
    try:
        for r in csv.DictReader(open(GATE_LOG)):
            t = int(r["task"])
            n_adopt[t] = n_adopt.get(t, 0) + 1
    except Exception:  # noqa: BLE001
        pass
    if RUNS_DIR.is_dir():
        for d in RUNS_DIR.iterdir():
            num = "".join(c for c in d.name if c.isdigit())
            if num:
                n_runs.add(int(num))
    with _locked():
        led = _load_ledger()
        for t in set(n_adopt) | n_runs:
            e = led.setdefault(t, _empty(t))
            hist = n_adopt.get(t, 0) + (1 if t in n_runs else 0)
            e["passes"] = max(e.get("passes") or 0, hist)
        _save_ledger(led)
    return {"tasks_seeded": len(set(n_adopt) | n_runs)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_table(rows):
    hdr = f"{'task':>5} {'pri':>7} {'slack':>6} {'cost':>8} {'floor':>8} {'src':<14} {'pass':>4} {'dry':>3} {'flags'}"
    print(hdr)
    for r in rows:
        flags = ("COOL " if r["cooldown"] else "") + (f"claimed:{r['claimed_by']}" if r["claimed_by"] else "")
        print(f"{r['task']:>5} {r['priority']:>7.3f} {r['slack']:>6.2f} {r['cost']:>8} "
              f"{(r['floor'] or '-'):>8} {r['floor_src']:<14} {r['passes']:>4} {r['dry']:>3} {flags}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("next", help="top-k tasks by expected fractional slack")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--min-cost", type=int, default=0)
    p.add_argument("--include-walls", action="store_true")
    p.add_argument("--claim", action="store_true", help="atomically claim the picks")
    p.add_argument("--who", default=None, help="your agent tag (required with --claim)")
    p.add_argument("--family", default=None,
                   help="restrict to transform_guess family/families (comma-separated); "
                        "alias 'focus' = downsample_or_crop,fill_with_new_color,rearrange_or_fill")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("record", help="log a completed pass")
    p.add_argument("task", type=int)
    p.add_argument("--old", type=float, default=None)
    p.add_argument("--new", type=float, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--dry", action="store_true", help="attempt made, nothing adopted")

    p = sub.add_parser("claim")
    p.add_argument("task", type=int)
    p.add_argument("--who", required=True)
    p.add_argument("--steal", action="store_true")

    p = sub.add_parser("release")
    p.add_argument("task", type=int)

    p = sub.add_parser("show", help="full ranked queue, or one task's breakdown")
    p.add_argument("task", type=int, nargs="?")
    p.add_argument("--k", type=int, default=40)
    p.add_argument("--include-walls", action="store_true")

    p = sub.add_parser("dossier", help="full per-task intel: cost, rule, current "
                       "trick, similar tasks, family recipes, attempt history")
    p.add_argument("task", type=int)

    sub.add_parser("bootstrap", help="seed pass counts from gate_log.csv + harness/runs")

    a = ap.parse_args()
    if a.cmd == "next":
        k = a.k if a.k is not None else (1 if a.claim else 10)
        fam = None
        if a.family:
            if a.family == "focus":
                fam = {"downsample_or_crop", "fill_with_new_color",
                       "rearrange_or_fill"}
            else:
                fam = {s.strip() for s in a.family.split(",") if s.strip()}
        rows = rank(min_cost=a.min_cost, include_walls=a.include_walls, k=k, family=fam)
        if a.claim:
            if not a.who:
                ap.error("--claim requires --who <yourtag>")
            rows = [r for r in rows if claim(r["task"], a.who).get("ok")]
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            _print_table(rows)
            if a.claim and rows:
                print(f"\nclaimed for '{a.who}'. After your attempt run:\n"
                      f"  python3 work/scheduler.py record {rows[0]['task']} "
                      f"--old <cost> --new <cost> --tag {a.who}   (or --dry)")
    elif a.cmd == "record":
        dry = True if a.dry else None
        print(json.dumps(record(a.task, old=a.old, new=a.new, tag=a.tag, dry=dry)))
    elif a.cmd == "claim":
        print(json.dumps(claim(a.task, a.who, steal=a.steal)))
    elif a.cmd == "release":
        print(json.dumps(release(a.task)))
    elif a.cmd == "show":
        if a.task is not None:
            costs = live_costs()
            cur = costs.get(a.task)
            if cur is None:
                print(json.dumps({"task": a.task, "error": "no live cost (unsolved?)"}))
                return
            e = _load_ledger().get(a.task) or _empty(a.task)
            r = priority_of(a.task, e, cur, costs)
            r["ledger"] = e
            print(json.dumps(r, indent=1))
        else:
            _print_table(rank(include_walls=a.include_walls, skip_claimed=False, k=a.k))
    elif a.cmd == "dossier":
        costs = live_costs()
        cur = costs.get(a.task)
        if cur is not None:
            r = priority_of(a.task, _load_ledger().get(a.task) or _empty(a.task),
                            cur, costs)
            claimed = f" | claimed:{r['claimed_by']}" if r["claimed_by"] else ""
            print(f"task{a.task:03d}: priority {r['priority']} | slack {r['slack']} | "
                  f"cost {r['cost']} vs floor {r['floor'] or '?'} ({r['floor_src']}) | "
                  f"passes {r['passes']} dry {r['dry']}{claimed}\n")
        import memory_index
        print(memory_index.format_dossier(a.task) or "(no dossier data)")
    elif a.cmd == "bootstrap":
        print(json.dumps(bootstrap()))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
