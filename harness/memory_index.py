"""memory_index.py — lightweight semantic-reuse layer over our own solve history.

Lets harness agents look up the nearest SOLVED tasks to the one they're attacking,
so they reuse a known construction instead of re-deriving from scratch. No heavy ML
deps: similarity is a blend of structured task features (from task_classification.csv)
and lexical TF-IDF/cosine over the human-readable RULE text (scratch docstrings /
spec / handoff). Fast, deterministic, offline. Robust to missing files (never raises).

Public interface (the harness glue imports exactly these):
    similar(task_num, k=5)  -> list[dict]
    dossier(task_num)       -> dict   (incl. "attempts": what's been tried + failed)
    attempts(task_num)      -> dict   (ledger passes, adoptions, notes, last handoff)
    format_dossier(task_num) -> str   (the plain-text block injected into agents;
                                       also printed by `work/scheduler.py dossier N`)
    is_wall(task_num)       -> bool
"""

from __future__ import annotations

import ast
import csv
import glob
import json
import math
import os
import re
from collections import Counter

# ----------------------------------------------------------------------------
# Paths (all absolute; this module lives in harness/, repo root is its parent).
# ----------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

_CLASSIFICATION_CSV = os.path.join(_ROOT, "task_classification.csv")
_SCOREBOARD_CSV = os.path.join(_ROOT, "scoreboard.csv")
_SOLVED_SPECS_DIR = os.path.join(_ROOT, "solved_specs")
_RUNS_DIR = os.path.join(_HERE, "runs")
_WALLS_JSON = os.path.join(_HERE, "walls.json")
_COOKBOOK_JSON = os.path.join(_HERE, "cookbook_index.json")

# Attempt-history sources (the "what failed" half of the dossier).
_PASSES_JSON = os.path.join(_ROOT, "work", "passes.json")
_GATE_LOG_CSV = os.path.join(_ROOT, "work", "gate_log.csv")
_NOTES_DIR = os.path.join(_ROOT, "work", "notes")
_HANDOFF_DIR = os.path.join(_ROOT, "work", "handoffs")
# Separator between archived handoff sections in work/handoffs/taskNNN.md
# (harness/run.py appends with this before wiping a run dir; last section = latest).
HANDOFF_SEP = "\n\n<!-- ===== archived pass ===== -->\n\n"

# Directories searched for hand-built scratch_*.py build scripts.
_SCRATCH_DIRS = [
    _ROOT,
]

# ----------------------------------------------------------------------------
# Module-level lazily-built cache.
# ----------------------------------------------------------------------------
_INDEX = None  # populated by _build_index()


def _safe_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def _safe_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _task_num_from_id(task_id):
    """'task001' or '1' or 'task94.json' -> 94 (int) or None."""
    if task_id is None:
        return None
    m = re.search(r"(\d+)", str(task_id))
    return int(m.group(1)) if m else None


# ----------------------------------------------------------------------------
# Loaders (each defensive: returns empty structure if file is missing/garbled).
# ----------------------------------------------------------------------------
def _load_classification():
    """task_num -> dict of structured features."""
    out = {}
    if not os.path.isfile(_CLASSIFICATION_CSV):
        return out
    try:
        with open(_CLASSIFICATION_CSV, newline="") as f:
            for row in csv.DictReader(f):
                tn = _task_num_from_id(row.get("task_id"))
                if tn is None:
                    continue
                out[tn] = row
    except Exception:
        return {}
    return out


def _load_scoreboard():
    """task_num -> {'src', 'ready', 'cost', 'points'} (only valid rows)."""
    out = {}
    if not os.path.isfile(_SCOREBOARD_CSV):
        return out
    try:
        with open(_SCOREBOARD_CSV, newline="") as f:
            for row in csv.DictReader(f):
                tn = _task_num_from_id(row.get("task"))
                if tn is None:
                    continue
                out[tn] = {
                    "src": (row.get("src") or "").strip() or None,
                    "ready": (str(row.get("ready", "")).strip().lower() == "true"),
                    "cost": _safe_int(row.get("cost")),
                    "points": _safe_float(row.get("points")),
                }
    except Exception:
        return {}
    return out


def _find_build_script(task_num):
    """Absolute path to a scratch_*.py for this task, preferring repo root."""
    pats = [
        "scratch_task{:03d}.py",
        "scratch_task{:03d}_build.py",
        "scratch_task{}.py",
        "scratch_task{}_build.py",
        "scratch_task{:03d}_*.py",
        "scratch_task{}_*.py",
    ]
    for d in _SCRATCH_DIRS:
        if not os.path.isdir(d):
            continue
        for pat in pats:
            try:
                hits = sorted(glob.glob(os.path.join(d, pat.format(task_num))))
            except Exception:
                hits = []
            for h in hits:
                # Prefer non-"faithful" variants (the _build/_faithful split keeps
                # the buildable one without the suffix); but any hit is fine.
                if h.endswith("_faithful.py"):
                    continue
                if os.path.isfile(h):
                    return h
        # fall back to faithful if that's all there is
        for pat in pats:
            try:
                hits = sorted(glob.glob(os.path.join(d, pat.format(task_num))))
            except Exception:
                hits = []
            for h in hits:
                if os.path.isfile(h):
                    return h
    return None


def _docstring_of(path):
    """Module docstring of a .py file, or ''."""
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", errors="replace") as f:
            src = f.read()
        doc = ast.get_docstring(ast.parse(src))
        return (doc or "").strip()
    except Exception:
        return ""


def _spec_op_text(task_num):
    """Concatenated op_type names from a solved spec — a cheap structural 'rule'."""
    p = os.path.join(_SOLVED_SPECS_DIR, "task{:03d}.json".format(task_num))
    if not os.path.isfile(p):
        return ""
    try:
        with open(p) as f:
            spec = json.load(f)
        nodes = spec.get("nodes") if isinstance(spec, dict) else None
        if not isinstance(nodes, list):
            return ""
        ops = []
        for n in nodes:
            if isinstance(n, dict):
                op = n.get("op_type") or n.get("op") or n.get("type")
                if op:
                    ops.append(str(op))
        return " ".join(ops)
    except Exception:
        return ""


def _handoff_rule(task_num):
    """A rule-ish snippet from harness/runs/taskNNN/handoff.md, or ''."""
    p = os.path.join(_RUNS_DIR, "task{:03d}".format(task_num), "handoff.md")
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, "r", errors="replace") as f:
            txt = f.read()
    except Exception:
        return ""
    # Pull the Synthesis section if present, else a 'Rule:' line, else nothing
    # meaningful (auto handoffs for unsolved runs are just error blurbs).
    m = re.search(r"^##\s*Synthesis\s*\n(.+?)(?:\n##|\Z)", txt, re.S | re.M)
    body = m.group(1).strip() if m else ""
    if "model unavailable" in body or "auto handoff" in body:
        body = ""
    if not body:
        m2 = re.search(r"(?im)^\s*rule\s*[:\-]\s*(.+)$", txt)
        body = m2.group(1).strip() if m2 else ""
    return body


def _rule_for(task_num):
    """Best human-readable rule for a task: scratch docstring > spec ops > handoff."""
    bs = _find_build_script(task_num)
    doc = _docstring_of(bs)
    if doc:
        return doc, bs
    spec_ops = _spec_op_text(task_num)
    if spec_ops:
        return "graph ops: " + spec_ops, bs
    ho = _handoff_rule(task_num)
    if ho:
        return ho, bs
    return "", bs


def _clip(text, n=300):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


# ----------------------------------------------------------------------------
# Lexical (TF-IDF) feature extraction over rule text.
# ----------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "at", "as", "is",
    "are", "be", "by", "for", "with", "each", "this", "that", "from", "into",
    "it", "its", "we", "our", "us", "task", "rule", "verified", "build",
    "opset", "onnx", "graph", "construction", "hand", "10", "1x10x30x30",
}


def _tokenize(text):
    toks = _TOKEN_RE.findall((text or "").lower())
    return [t for t in toks if t not in _STOP and len(t) > 1]


# ----------------------------------------------------------------------------
# Structured feature extraction (categorical + numeric) for cosine.
# ----------------------------------------------------------------------------
def _struct_features(row):
    """Map a classification row to a {feature: weight} sparse dict."""
    if not row:
        return {}
    feats = {}

    def cat(col, w=1.0):
        v = (row.get(col) or "").strip()
        if v:
            feats["{}={}".format(col, v)] = w

    # Categorical structural signals — weighted by how discriminative they are.
    cat("size_relation", 1.6)
    cat("palette_behavior", 1.1)
    cat("transform_guess", 1.6)
    cat("input_size_bucket", 0.8)
    cat("output_size_bucket", 0.8)
    cat("input_size_constant", 0.4)
    cat("output_size_constant", 0.4)
    cat("same_shape_change_bucket", 0.5)
    cat("output_h_symmetric_all", 0.5)
    cat("output_v_symmetric_all", 0.5)

    # Numeric color-count signals, bucketed so they behave categorically.
    icc = _safe_int(row.get("input_color_count_typical"))
    occ = _safe_int(row.get("output_color_count_typical"))
    if icc is not None:
        feats["icc={}".format(min(icc, 6))] = 0.5
    if occ is not None:
        feats["occ={}".format(min(occ, 6))] = 0.5
    return feats


def _cosine(a, b):
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(w * b.get(k, 0.0) for k, w in a.items())
    if dot == 0.0:
        return 0.0
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ----------------------------------------------------------------------------
# Index build (lazy, cached at module level).
# ----------------------------------------------------------------------------
def _build_index():
    classification = _load_classification()
    scoreboard = _load_scoreboard()

    # A task counts as SOLVED if the scoreboard marks it ready, OR (defensively)
    # a solved spec / scratch script exists for it.
    solved = set(tn for tn, r in scoreboard.items() if r.get("ready"))
    if os.path.isdir(_SOLVED_SPECS_DIR):
        for fn in os.listdir(_SOLVED_SPECS_DIR):
            tn = _task_num_from_id(fn)
            if tn is not None:
                solved.add(tn)

    # Per-task structured features (for every task we know about).
    struct = {tn: _struct_features(row) for tn, row in classification.items()}

    # Per-task rule text + build-script path (rule lookup is mildly expensive →
    # compute it once here for all SOLVED tasks; non-solved get lazily handled).
    rules = {}
    builds = {}
    for tn in sorted(set(solved) | set(classification.keys())):
        rule, bs = _rule_for(tn)
        rules[tn] = rule
        builds[tn] = bs

    # TF-IDF over rule text of SOLVED tasks (those are the corpus we recommend).
    corpus = {tn: _tokenize(rules.get(tn, "")) for tn in solved}
    df = Counter()
    for toks in corpus.values():
        for t in set(toks):
            df[t] += 1
    n_docs = max(1, len(corpus))
    tfidf = {}
    for tn, toks in corpus.items():
        if not toks:
            tfidf[tn] = {}
            continue
        tf = Counter(toks)
        vec = {}
        for t, c in tf.items():
            idf = math.log((1 + n_docs) / (1 + df[t])) + 1.0
            vec[t] = (c / len(toks)) * idf
        tfidf[tn] = vec

    global _INDEX
    _INDEX = {
        "classification": classification,
        "scoreboard": scoreboard,
        "solved": solved,
        "struct": struct,
        "rules": rules,
        "builds": builds,
        "tfidf": tfidf,
    }
    return _INDEX


def _idx():
    global _INDEX
    if _INDEX is None:
        try:
            _build_index()
        except Exception:
            # Last-resort empty index so callers still get sane empties.
            _INDEX = {
                "classification": {}, "scoreboard": {}, "solved": set(),
                "struct": {}, "rules": {}, "builds": {}, "tfidf": {},
            }
    return _INDEX


def _lexical_vec(idx, task_num):
    """TF-IDF vector for an arbitrary task (uses precomputed if solved)."""
    if task_num in idx["tfidf"]:
        return idx["tfidf"][task_num]
    # Build a one-off vector against the existing df weighting (best-effort).
    rule = idx["rules"].get(task_num)
    if rule is None:
        rule, _ = _rule_for(task_num)
    toks = _tokenize(rule)
    if not toks:
        return {}
    tf = Counter(toks)
    n_docs = max(1, len(idx["tfidf"]))
    # Re-derive df from the solved corpus.
    df = Counter()
    for v in idx["tfidf"].values():
        for t in v:
            df[t] += 1
    vec = {}
    for t, c in tf.items():
        idf = math.log((1 + n_docs) / (1 + df.get(t, 0))) + 1.0
        vec[t] = (c / len(toks)) * idf
    return vec


# ----------------------------------------------------------------------------
# Public API.
# ----------------------------------------------------------------------------
# Weight of structural cosine vs lexical cosine in the blended similarity.
_W_STRUCT = 0.65
_W_LEX = 0.35


def similar(task_num, k=5):
    """k nearest SOLVED tasks to `task_num` by structural + lexical similarity.

    Returns a list of dicts: {task, cost, points, rule, build_script, sim}.
    """
    try:
        task_num = int(task_num)
    except (TypeError, ValueError):
        return []
    idx = _idx()
    solved = idx["solved"]
    if not solved:
        return []

    q_struct = idx["struct"].get(task_num) or _struct_features(
        idx["classification"].get(task_num)
    )
    q_lex = _lexical_vec(idx, task_num)

    scored = []
    for tn in solved:
        if tn == task_num:
            continue
        s_struct = _cosine(q_struct, idx["struct"].get(tn, {}))
        s_lex = _cosine(q_lex, idx["tfidf"].get(tn, {}))
        # If we have no lexical signal at all (e.g. query task unsolved/no rule),
        # fall back to pure structural similarity rather than halving the score.
        if not q_lex:
            sim = s_struct
        else:
            sim = _W_STRUCT * s_struct + _W_LEX * s_lex
        if sim <= 0.0:
            continue
        scored.append((sim, tn, s_struct))

    # Sort by sim desc, tie-break by structural sim then by lower task number.
    scored.sort(key=lambda x: (-x[0], -x[2], x[1]))

    out = []
    for sim, tn, _ss in scored[: max(0, int(k))]:
        sb = idx["scoreboard"].get(tn, {})
        out.append({
            "task": tn,
            "cost": sb.get("cost"),
            "points": sb.get("points"),
            "rule": _clip(idx["rules"].get(tn, ""), 300),
            "build_script": idx["builds"].get(tn),
            "sim": round(float(sim), 4),
        })
    return out


def dossier(task_num):
    """Full reuse dossier for `task_num`."""
    try:
        task_num = int(task_num)
    except (TypeError, ValueError):
        task_num = task_num
    idx = _idx()
    sb = idx["scoreboard"].get(task_num, {}) if isinstance(task_num, int) else {}
    row = idx["classification"].get(task_num, {}) if isinstance(task_num, int) else {}

    rule = ""
    if isinstance(task_num, int):
        rule = idx["rules"].get(task_num)
        if not rule:
            rule, _ = _rule_for(task_num)

    return {
        "task": task_num,
        "current_cost": sb.get("cost"),
        "current_src": sb.get("src"),
        "rule": _clip(rule or "", 300),
        "neighbors": similar(task_num, 5) if isinstance(task_num, int) else [],
        "classification": {
            "size_relation": (row.get("size_relation") or "").strip() or None,
            "palette_behavior": (row.get("palette_behavior") or "").strip() or None,
            "transform_guess": (row.get("transform_guess") or "").strip() or None,
        },
        "attempts": attempts(task_num) if isinstance(task_num, int) else None,
    }


# ----------------------------------------------------------------------------
# Attempt history — what's been tried on this task and how it went.
# ----------------------------------------------------------------------------
def _clip_block(text, n=1500):
    """Truncate but KEEP line structure (notes/handoffs are markdown)."""
    text = (text or "").strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _last_handoff(task_num):
    """Latest LLM handoff for this task: the live harness run dir if present,
    else the newest archived section in work/handoffs/taskNNN.md."""
    live = os.path.join(_RUNS_DIR, f"task{task_num:03d}", "handoff.md")
    arch = os.path.join(_HANDOFF_DIR, f"task{task_num:03d}.md")
    try:
        cands = [(os.path.getmtime(p), p) for p in (live, arch) if os.path.isfile(p)]
        if not cands:
            return None
        pick = max(cands)[1]
        text = open(pick).read()
    except Exception:
        return None
    if pick == arch:
        text = text.split(HANDOFF_SEP)[-1]
    return text.strip() or None


def attempts(task_num):
    """Everything known about prior passes on `task_num`: scheduler-ledger pass
    counts, gate-log adoptions, shared work/notes, the last agent handoff.
    Never raises; absent sources just come back empty/None."""
    out = {"passes": 0, "dry": 0, "tags": [], "last_gain": None,
           "adoptions": [], "notes": None, "last_handoff": None}
    try:
        task_num = int(task_num)
    except (TypeError, ValueError):
        return out
    try:
        e = json.load(open(_PASSES_JSON)).get(str(task_num))
        if e:
            out["passes"] = int(e.get("passes") or 0)
            out["dry"] = int(e.get("dry") or 0)
            out["tags"] = list(e.get("tags") or [])
            out["last_gain"] = e.get("last_gain")
    except Exception:
        pass
    try:
        with open(_GATE_LOG_CSV, newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if _safe_int(r.get("task")) == task_num]
        out["adoptions"] = [
            {"tag": (r.get("tag") or "").strip() or None,
             "old": _safe_int(r.get("old_cost")),
             "new": _safe_int(r.get("new_cost")),
             "gain": _safe_float(r.get("gain"))}
            for r in rows[-6:]
        ]
    except Exception:
        pass
    notes = os.path.join(_NOTES_DIR, f"task{task_num:03d}.md")
    if os.path.isfile(notes):
        try:
            out["notes"] = open(notes).read().strip() or None
        except Exception:
            pass
    out["last_handoff"] = _last_handoff(task_num)
    return out


# ----------------------------------------------------------------------------
# Dossier rendering (the plain-text block injected at agent task start).
# ----------------------------------------------------------------------------
_COOKBOOK = None        # task(str) -> {family, rule, trick, key_ops, cost}
_COOKBOOK_FAM = None    # family -> [(cost, task), ...] cheapest-first


def _load_cookbook():
    """Lazy-load the auto-generated solution cookbook (rule + cheap-construction
    trick per solved task). Built by work/cookbook/emit_cookbook.py. Empty if absent."""
    global _COOKBOOK, _COOKBOOK_FAM
    if _COOKBOOK is None:
        try:
            _COOKBOOK = json.load(open(_COOKBOOK_JSON))
        except Exception:
            _COOKBOOK = {}
        fam = {}
        for ts, e in _COOKBOOK.items():
            f = (e.get("family") or "other")
            fam.setdefault(f, []).append((e.get("cost") if e.get("cost") is not None
                                          else float("inf"), int(ts)))
        for f in fam:
            fam[f].sort()
        _COOKBOOK_FAM = fam
    return _COOKBOOK, _COOKBOOK_FAM


def format_dossier(task_num=None, d=None):
    """Render a dossier as plain text: what the task IS (rule, trick, neighbors,
    family recipes) plus what's been TRIED (passes, adoptions, notes, handoff).
    Pass a task number, or a prebuilt dossier() dict via `d`."""
    if d is None:
        d = dossier(task_num)
    if not d:
        return None
    cb, cb_fam = _load_cookbook()
    lines = [f"DOSSIER: current cost {d.get('current_cost')} (src {d.get('current_src')}); "
             f"class={d.get('classification')}."]
    if d.get("rule"):
        lines.append(f"This task's known rule: {d['rule']}")
    # This task's own cheap-construction trick (reinforce — keep the structure, shrink it).
    me = cb.get(str(d.get("task")))
    if me and me.get("trick"):
        ops = ",".join((me.get("key_ops") or [])[:5])
        lines.append(f"CURRENT-SOLUTION TRICK: {me['trick']} [{ops}] — preserve this "
                     "construction; your job is to make it cheaper, not to re-derive it.")
    nb = d.get("neighbors") or []
    if nb:
        lines.append("SIMILAR SOLVED TASKS (borrow their cheap construction):")
        for x in nb[:5]:
            e = cb.get(str(x["task"])) or {}
            trick = e.get("trick") or ""
            ops = ",".join((e.get("key_ops") or [])[:4])
            bs = f"  [build: {x['build_script']}]" if x.get("build_script") else ""
            lines.append(f"  task{x['task']:03d} cost {x.get('cost')}: "
                         f"{(x.get('rule') or e.get('rule') or '')[:120]}")
            if trick:
                lines.append(f"      trick: {trick} [{ops}]{bs}")
    # Family digest: the cheapest known constructions in this task's transform family
    # (the canonical cheap recipes to imitate).
    fam = (d.get("classification") or {}).get("transform_guess")
    self_t = d.get("task")
    if fam and cb_fam.get(fam):
        picks = [(c, t) for c, t in cb_fam[fam] if t != self_t][:3]
        if picks:
            lines.append(f"CHEAPEST '{fam}' CONSTRUCTIONS (imitate these patterns):")
            for c, t in picks:
                e = cb.get(str(t), {})
                ops = ",".join((e.get("key_ops") or [])[:4])
                cstr = int(c) if c != float("inf") else "?"
                lines.append(f"  task{t:03d} (cost {cstr}): {e.get('trick', '')[:140]} [{ops}]")
    # What's been tried — so pass N+1 changes angle instead of re-deriving pass N.
    at = d.get("attempts") or {}
    if at.get("passes"):
        lanes = ", ".join(at.get("tags") or []) or "untagged"
        lines.append(f"ATTEMPT HISTORY: {at['passes']} prior passes, {at['dry']} consecutive "
                     f"dry (lanes tried: {lanes}). A dry lane's approach is exhausted — "
                     "change angle, don't repeat it.")
        for x in (at.get("adoptions") or [])[-3:]:
            lines.append(f"  adopted: {x.get('tag')} {x.get('old')}->{x.get('new')} "
                         f"(gain {x.get('gain')})")
    if at.get("notes"):
        lines.append("SHARED NOTES on this task (work/notes/):")
        lines.append(_clip_block(at["notes"], 1800))
    if at.get("last_handoff"):
        lines.append("LAST AGENT HANDOFF (what the previous pass tried and learned):")
        lines.append(_clip_block(at["last_handoff"], 1800))
    return "\n".join(lines)


def is_wall(task_num):
    """True iff `task_num` is a known-infeasible / confirmed-wall task.

    Reads harness/walls.json. Accepts either a bare JSON list of task ints, or a
    dict carrying the list under a "walls" (or "tasks") key — the owner-maintained
    file uses the dict form. Returns False if the file is absent/garbled.
    """
    if not os.path.isfile(_WALLS_JSON):
        return False
    try:
        with open(_WALLS_JSON) as f:
            data = json.load(f)
    except Exception:
        return False
    if isinstance(data, dict):
        walls = data.get("walls")
        if walls is None:
            walls = data.get("tasks")
    else:
        walls = data
    if not isinstance(walls, list):
        return False
    try:
        tn = int(task_num)
    except (TypeError, ValueError):
        return False
    nums = set()
    for w in walls:
        v = w if isinstance(w, int) else _task_num_from_id(w)
        if v is not None:
            nums.add(v)
    return tn in nums


if __name__ == "__main__":
    import pprint
    print("== similar(289) ==")
    pprint.pprint(similar(289))
    print("== dossier(94) ==")
    pprint.pprint(dossier(94))
    print("== is_wall(18) ==", is_wall(18))
