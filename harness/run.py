"""Driver: run the agentic harness over tasks with a cheap->strong escalation
chain, per-task USD budget, parallelism, and resume.

  export OPENROUTER_API_KEY=...
  python3 harness/run.py --tasks 1-400 \
      --models deepseek/deepseek-v4-pro,anthropic/claude-opus-4.8 \
      --budget 5 --concurrency 6

Writes harness/runs/taskNNN/{trace.jsonl, handoff.md, best_spec.json}; on a solve,
the spec lands in solved_specs/ (or solved_onnx/ for trained nets). Then run
`python3 build_final.py` to assemble submission.zip.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
sys.path.append(str(ROOT))   # so optimize/golf_search/build_final (repo root) import

import agent  # noqa: E402
import llm    # noqa: E402
import monitor  # noqa: E402  (status.json reader + live-stream formatters)
import tools as T  # noqa: E402


# Stage tracker: golf_one's golf_search phase writes NO status.json (only
# agent.run_agent does), so the dashboard would show "0 active" while the
# token-free search engine grinds. Workers stamp their current stage here so
# the dashboard can surface it. Thread-safe (tasks are threads in one process).
_PHASE_LOCK = threading.Lock()
_PHASE = {}   # task_num -> (stage_str, start_time)


def _set_phase(n, stage):
    with _PHASE_LOCK:
        if stage is None:
            _PHASE.pop(n, None)
        else:
            _PHASE[n] = (stage, time.time())


def _phases():
    with _PHASE_LOCK:
        return dict(_PHASE)


# ---------------------------------------------------------------------------
# Live in-place dashboard. Reuses monitor.collect() (reads each task's
# status.json — the agent.run_agent live channel: turn, tps, tokens, activity)
# and merges in _PHASE (stages with no status.json, e.g. golf_search), then
# redraws a fixed block in place instead of scrolling per-event.
# Falls back to plain per-completion prints when stdout isn't a TTY.
# ---------------------------------------------------------------------------
class _Dashboard:
    def __init__(self, total, label):
        self.total, self.label = total, label
        self.done, self.extra = 0, ""
        self.taskset = set()
        self.events = []          # recent completed-task lines (TTY only)
        self.t0 = time.time()
        self._prev = 0
        try:
            self.tty = sys.stdout.isatty()
        except Exception:  # noqa: BLE001
            self.tty = False

    def log_event(self, line):
        if self.tty:
            self.events.append(line)
            self.events = self.events[-8:]
        else:
            print("  " + line, flush=True)

    def _lines(self):
        try:
            rows, _ = monitor.collect()
        except Exception:  # noqa: BLE001 — never let a status read crash the run
            rows = []
        running = {r["task"]: r for r in rows
                   if r["task"] in self.taskset and r["state"] == "running"}
        phases = {n: p for n, (p, _) in _phases().items() if n in self.taskset}
        phase_t = {n: t for n, (_, t) in _phases().items()}
        # active = anything an agent is streaming OR any stage-stamped worker
        active = sorted(set(running) | set(phases))
        now = time.time()
        el = now - self.t0
        w = 24
        frac = (self.done / self.total) if self.total else 1.0
        fill = int(w * frac)
        bar = "#" * fill + "-" * (w - fill)
        out = [f"{self.label}: [{bar}] {self.done}/{self.total}  {self.extra}  "
               f"{int(el)//60}m{int(el)%60:02d}s  ({len(active)} active)"]
        out.append(f"  {'task':>4} {'turn':>6} {'tok':>7} {'tok/s':>6} "
                   f"{'activity':<11} {'frac':>4}")
        for n in active:
            r = running.get(n)
            if r is not None:                     # streaming agent → rich row
                turn = (f"{r['turn']}/{r['max_turns']}" if r["max_turns"]
                        else str(r["turn"]))
                out.append(f"  {n:>4} {turn:>6} "
                           f"{monitor._tokfmt(monitor._live_tokens(r)):>7} "
                           f"{monitor._tps(r):>6} {monitor._activity(r)[:11]:<11} "
                           f"{monitor._frac_str(r['best_frac']):>4}")
            else:                                  # pre-agent stage (golf_search)
                age = int(now - phase_t.get(n, now))
                out.append(f"  {n:>4} {'-':>6} {'-':>7} {'-':>6} "
                           f"{phases[n][:11]:<11} {f'{age}s':>4}")
        if not active:
            out.append("  (waiting for agents...)")
        if self.events:
            out.append("  recent:")
            out += [f"    {e}" for e in self.events]
        return out

    def render(self):
        if not self.tty:
            return
        width = max(20, shutil.get_terminal_size((100, 40)).columns - 1)
        lines = [ln[:width] for ln in self._lines()]
        buf = []
        if self._prev:
            buf.append(f"\x1b[{self._prev}A")     # cursor up to block top
        for ln in lines:
            buf.append("\x1b[2K" + ln + "\n")      # clear line, write
        buf.append("\x1b[0J")                       # clear any stale lines below
        sys.stdout.write("".join(buf))
        sys.stdout.flush()
        self._prev = len(lines)


def _drive(futs, dash, handle, poll=0.5):
    """Run a {future: task} map to completion, refreshing the dashboard ~2/s.

    handle(result) accumulates totals and returns the one-line event string.
    """
    dash.taskset = set(futs.values())
    pending = set(futs)
    dash.render()
    while pending:
        done, pending = wait(pending, timeout=poll, return_when=FIRST_COMPLETED)
        for fut in done:
            r = fut.result()
            _set_phase(r.get("task"), None)   # stage done — drop from active
            dash.log_event(handle(r))
            dash.done += 1
        dash.render()


def parse_tasks(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def already_solved(n):
    return ((T.SOLVED_DIR / f"task{n:03d}.json").exists() or
            (T.ONNX_DIR / f"task{n:03d}.onnx").exists())


ESCALATION_LOG = HERE / "escalation_queue.json"


def _load_json(p, default):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return default


def _update_escalation_queue(results):
    """Maintain a durable queue of tasks that still need escalation/refinement.

    Solved tasks are dropped (they've graduated); unsolved ones are upserted with
    best_frac, the models tried, handoff path, and a cumulative attempt count, so
    a later escalation pass has the exact work list — sorted by best_frac so the
    closest-to-solved tasks (the best escalation candidates) come first. The queue
    persists across runs and is the physical record of what couldn't be solved
    in a single pass."""
    import time
    now = time.time()
    data = _load_json(ESCALATION_LOG, {})
    q = data.get("tasks", {}) if isinstance(data, dict) else {}
    for r in results:
        key = str(r.get("task"))
        if r.get("solved"):
            q.pop(key, None)            # graduated — drop from the queue
            continue
        e = q.get(key, {"task": r.get("task"), "models_tried": [], "attempts": 0,
                        "first_seen": now, "cost_usd_total": 0.0})
        m = r.get("model")
        if m and m not in e["models_tried"]:
            e["models_tried"].append(m)
        e["last_model"] = m
        e["best_frac"] = max(e.get("best_frac", -1.0), r.get("best_frac", -1.0) or -1.0)
        e["turns"] = r.get("turns")
        e["handoff"] = r.get("handoff")
        e["error"] = r.get("error")
        e["attempts"] = e.get("attempts", 0) + 1
        e["cost_usd_total"] = round(e.get("cost_usd_total", 0.0) + (r.get("cost_usd", 0.0) or 0.0), 4)
        e["updated"] = now
        q[key] = e
    q = dict(sorted(q.items(), key=lambda kv: -(kv[1].get("best_frac") or -1.0)))
    json.dump({"updated": now, "count": len(q), "tasks": q},
              open(ESCALATION_LOG, "w"), indent=2)
    return q


def _wipe_run_dir(run_dir):
    """Start each task run with clean logs (no stale turns from prior attempts)."""
    import shutil
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in ("trace.jsonl", "status.json", "handoff.md", "best_spec.json",
              "best_partial_spec.json", "trained.onnx"):
        p = run_dir / f
        if p.exists():
            p.unlink()
    g = run_dir / "grids"
    if g.exists():
        shutil.rmtree(g)


# ---------------------------------------------------------------------------
# --optimize / golf mode: re-attack ALREADY-SOLVED tasks to shrink them.
# Pipeline per task: (1) non-LLM golf_search (token-free) -> accept if cheaper;
# (2) else LLM optimize-mode agent with a reuse dossier. Both gated on cost < current.
# ---------------------------------------------------------------------------
def _scoreboard_costs():
    import csv
    out = {}
    p = ROOT / "scoreboard.csv"
    if not p.exists():
        return out
    for r in csv.DictReader(open(p)):
        if r.get("ready") == "True":
            try:
                out[int(r["task"])] = (int(r["cost"]), r.get("src", ""))
            except Exception:  # noqa: BLE001
                pass
    return out


def _load_walls():
    p = HERE / "walls.json"
    try:
        d = json.load(open(p))
        return set(d["walls"] if isinstance(d, dict) else d)
    except Exception:  # noqa: BLE001
        return set()


def _load_current(n):
    """(model, current_spec_or_None) for the shipped solution.

    Precedence: submission/ (the live Kaggle-VERIFIED baseline maintained by
    work/run_verify_round.py) > spec > solved_onnx. Golfing must start from the
    real frontier or the agent wastes turns re-deriving already-verified wins."""
    import onnx
    sub = ROOT / "submission" / f"task{n:03d}.onnx"
    if sub.exists():
        return onnx.load(str(sub)), None
    sp = T.SOLVED_DIR / f"task{n:03d}.json"
    op = T.ONNX_DIR / f"task{n:03d}.onnx"
    if sp.exists():
        import compiler  # lab is on sys.path via tools import
        spec = json.load(open(sp))
        return compiler.compile_graph(spec), spec
    if op.exists():
        return onnx.load(str(op)), None
    return None, None


def _persist_golf_onnx(n, model):
    """Ship a golf_search result: write solved_onnx + delete a pricier competing spec."""
    T.ONNX_DIR.mkdir(exist_ok=True)
    (T.ONNX_DIR / f"task{n:03d}.onnx").write_bytes(model.SerializeToString())
    sp = T.SOLVED_DIR / f"task{n:03d}.json"
    if sp.exists():
        sp.unlink()


def _archive_handoff(n, run_dir):
    """Persist the previous pass's handoff.md before _wipe_run_dir destroys it.
    Appends to work/handoffs/taskNNN.md (trimmed to the newest ~30KB); the next
    pass gets the last section back via memory_index.attempts/format_dossier."""
    src = run_dir / "handoff.md"
    if not src.exists():
        return
    try:
        import memory_index
        text = src.read_text().strip()
        if not text:
            return
        dst = pathlib.Path(memory_index._HANDOFF_DIR) / f"task{n:03d}.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        prev = dst.read_text() if dst.exists() else ""
        if text in prev:           # already archived (e.g. crashed pass re-run)
            return
        blob = (prev + memory_index.HANDOFF_SEP + text) if prev else text
        if len(blob) > 30000:      # drop oldest sections, cut at a boundary
            blob = blob[-30000:]
            cut = blob.find(memory_index.HANDOFF_SEP)
            if cut > 0:
                blob = blob[cut + len(memory_index.HANDOFF_SEP):]
        dst.write_text(blob)
    except Exception as e:  # noqa: BLE001
        print(f"  task{n:03d}: handoff archive failed: {e}", flush=True)


def golf_one(n, models, budget, max_turns, golf_seconds, provider, costs,
             search_only=False, sched=None):
    import build_final
    import golf_search
    if sched is not None:
        # claim lazily (when a worker actually starts) so a long sweep doesn't
        # lock out fleet agents from tasks it won't reach for hours
        c = sched.claim(n, who="harness")
        if not c.get("ok"):
            return {"task": n, "golfed": False, "skipped": True,
                    "error": f"claimed by {c.get('by')}", "cost_usd": 0.0}
    _set_phase(n, "load")
    task = json.load(open(T.TASK_DIR / f"task{n:03d}.json"))
    run_dir = T.RUNS_DIR / f"task{n:03d}"
    _archive_handoff(n, run_dir)
    _wipe_run_dir(run_dir)
    try:
        model, current_spec = _load_current(n)
    except Exception as e:  # noqa: BLE001
        return {"task": n, "golfed": False, "error": f"load: {e}"}
    if model is None:
        return {"task": n, "golfed": False, "error": "no current solution"}
    model = build_final.prune_unused(model)
    cur_cost = costs.get(n, (None, None))[0]
    if cur_cost is None:                       # no scoreboard row -> score it now
        import scorer
        cur_cost = scorer.evaluate(model, task, run_examples=True).get("cost")

    # (1) token-free rewrite search first
    _set_phase(n, "*search")
    try:
        gs = golf_search.golf_search(model, task, time_budget_s=golf_seconds)
        if (gs.get("improved") and gs.get("ready") and cur_cost
                and gs.get("cost") is not None and gs["cost"] < cur_cost):
            _persist_golf_onnx(n, gs["model"])
            return {"task": n, "golfed": True, "by": "search", "old": cur_cost,
                    "new": gs["cost"], "applied": gs.get("applied"), "cost_usd": 0.0}
    except Exception as e:  # noqa: BLE001
        print(f"  task{n:03d}: golf_search error: {e}", flush=True)

    if search_only:
        return {"task": n, "golfed": False, "by": "search-only", "old": cur_cost, "cost_usd": 0.0}

    # (2) LLM optimize-mode fallback (only if the engine couldn't improve)
    _set_phase(n, "llm")     # agent.run_agent takes over status.json once streaming
    prior = None
    try:
        import memory_index
        dossier_str = memory_index.format_dossier(n)
        # full text of the last pass's handoff (the dossier only carries an
        # excerpt) — re-passes should build on it, not re-derive it
        prior = memory_index.attempts(n).get("last_handoff")
    except Exception:  # noqa: BLE001
        dossier_str = None
    last = None
    for model_name in models:
        ctx = T.RunContext(task_num=n, task=task, run_dir=run_dir)
        ctx.optimize = True
        ctx.target_cost = cur_cost
        ctx.dossier = dossier_str
        ctx.current_spec = current_spec
        try:
            client = llm.make_client(model_name, provider=provider)
        except Exception as e:  # noqa: BLE001
            return {"task": n, "golfed": False, "error": str(e)}
        last = agent.run_agent(client, ctx, budget_usd=budget, max_turns=max_turns,
                               prior_handoff=prior)
        if last.get("solved"):
            return {"task": n, "golfed": True, "by": "llm", "old": cur_cost,
                    "new": (ctx.best_score or {}).get("cost"),
                    "cost_usd": last.get("cost_usd", 0.0)}
        hp = run_dir / "handoff.md"
        if hp.exists():           # escalation models build on this run's handoff
            prior = hp.read_text() or prior
    return {"task": n, "golfed": False, "old": cur_cost,
            "cost_usd": (last or {}).get("cost_usd", 0.0)}


def solve_one(n, models, budget, max_turns, vision=False, vision_samples=6, provider=None):
    task = json.load(open(T.TASK_DIR / f"task{n:03d}.json"))
    run_dir = T.RUNS_DIR / f"task{n:03d}"
    _archive_handoff(n, run_dir)
    _wipe_run_dir(run_dir)
    try:
        import memory_index   # prior attempts' synthesis — don't re-derive dead ends
        prior = memory_index.attempts(n).get("last_handoff")
    except Exception:  # noqa: BLE001
        prior = None
    last = None
    for model in models:
        ctx = T.RunContext(task_num=n, task=task, run_dir=run_dir, vision=vision,
                           vision_samples=vision_samples)
        try:
            client = llm.make_client(model, provider=provider)
        except Exception as e:  # noqa: BLE001
            return {"task": n, "solved": False, "error": str(e)}
        last = agent.run_agent(client, ctx, budget_usd=budget,
                               max_turns=max_turns, prior_handoff=prior)
        if last["solved"]:
            return last
        hp = run_dir / "handoff.md"
        prior = hp.read_text() if hp.exists() else None
    return last or {"task": n, "solved": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1-400")
    ap.add_argument("--models", default="deepseek/deepseek-v4-pro")
    ap.add_argument("--minimax", action="store_true",
                    help="use MiniMax M3 (direct api.minimax.io, key=MINIMAX_KEY) as the "
                         "primary solver; any --models become escalation tiers")
    ap.add_argument("--escalate", action="store_true",
                    help="on failure, retry a task with the next model in the chain "
                         "(passing a handoff). OFF by default: do one pass per task with "
                         "the primary model only — first solve breadth, refine later.")
    ap.add_argument("--budget", type=float, default=5.0, help="USD per model per task")
    ap.add_argument("--concurrency", type=int, default=3,
                    help="parallel tasks; keep low (2-4) to avoid OOM from "
                         "concurrent onnxruntime/torch/subprocesses")
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--vision", action="store_true",
                    help="attach rendered grid images to the agent's first message "
                         "(model must be vision-capable; saves PNGs to runs/taskNNN/grids/)")
    ap.add_argument("--vision-samples", type=int, default=6,
                    help="examples to render up front when --vision (clamped 5-8)")
    ap.add_argument("--provider", default=None,
                    help="pin a specific OpenRouter inference provider (no fallback), e.g. "
                         "'DeepSeek' for the cheapest first-party DeepSeek route. Permits "
                         "data-collecting providers. Ignored for --minimax (own endpoint).")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--optimize", action="store_true",
                    help="GOLF MODE: ignore unsolved tasks; instead re-attack ALREADY-SOLVED "
                         "tasks (ranked by cost, walls skipped) to make them CHEAPER. Runs the "
                         "token-free golf_search engine first, then the LLM only if it can't improve.")
    ap.add_argument("--golf-seconds", type=int, default=45,
                    help="time budget for the non-LLM golf_search engine per task (optimize mode)")
    ap.add_argument("--optimize-min-cost", type=int, default=0,
                    help="only golf solved tasks whose current cost >= this. Default 0: points "
                         "are 25-ln(cost), so FRACTIONAL cuts matter and cheap-but-slack-rich "
                         "tasks are valid targets — the slack ranking prioritizes for you")
    ap.add_argument("--rank-legacy", action="store_true",
                    help="optimize mode: rank candidates by absolute cost (old behavior) "
                         "instead of the work/scheduler.py expected-fractional-slack queue")
    ap.add_argument("--plan", action="store_true",
                    help="optimize mode: print the ranked queue (priority/slack/passes/dry) "
                         "and exit without golfing anything")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the number of tasks worked this run (0 = no cap)")
    ap.add_argument("--search-only", action="store_true",
                    help="optimize mode: run ONLY the token-free golf_search engine, never the "
                         "LLM fallback — a $0 golf sweep over all expensive solved tasks")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.minimax:
        # MiniMax M3 becomes the primary solver; the OpenRouter --models chain
        # (if any) follows as escalation tiers.
        models = ["minimax:MiniMax-M3"] + models
    if not args.escalate:
        # Single pass: one model per task. Just sweep all unsolved tasks once and
        # solve what we can; escalation/refinement of the rest comes later.
        models = models[:1]

    # ----- GOLF / --optimize mode: shrink already-solved tasks -----
    if args.optimize:
        costs = _scoreboard_costs()
        if not costs:
            print("optimize: no scoreboard.csv — run build_final.py first.", flush=True)
            return
        walls = _load_walls()
        req = parse_tasks(args.tasks)
        full_range = (args.tasks == "1-400")
        cand = [t for t, (c, _s) in costs.items()
                if t not in walls and c >= args.optimize_min_cost
                and (full_range or t in set(req))]
        # Rank by expected fractional slack per pass (work/scheduler.py): points are
        # 25-ln(cost), so distance above the peer-cost floor — not absolute cost —
        # is what predicts the next win. Falls back to the legacy cost sort.
        sched, ranked = None, None
        if not args.rank_legacy:
            try:
                sys.path.insert(0, str(ROOT / "work"))
                import scheduler as _sched_mod
                sched = _sched_mod
                ranked = sched.rank(tasks=cand)
                cand = [r["task"] for r in ranked]
            except Exception as e:  # noqa: BLE001
                print(f"optimize: scheduler unavailable ({e}) -> legacy cost sort", flush=True)
                sched = None
        if sched is None:
            cand.sort(key=lambda t: -costs[t][0])  # most headroom (highest cost) first
        if args.limit:
            cand = cand[:args.limit]
        if args.plan:
            if ranked:
                sched._print_table(ranked[:args.limit or 40])
            else:
                for t in cand[:args.limit or 40]:
                    print(f"task{t:03d}  cost {costs[t][0]}")
            return
        T.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        if not cand:
            print("optimize: no solved tasks match the filter.", flush=True)
            return
        print(f"harness OPTIMIZE: {len(cand)} solved tasks to golf (cost >= "
              f"{args.optimize_min_cost}, {len(walls)} walls skipped) | golf_search "
              f"{args.golf_seconds}s first, then LLM chain={models} @ ${args.budget} "
              f"| concurrency={args.concurrency}", flush=True)
        results, improved, spent = [], 0, 0.0
        dash = _Dashboard(len(cand), "optimize")

        def _on_golf(r):
            nonlocal improved, spent
            results.append(r)
            spent += r.get("cost_usd", 0.0) or 0.0
            if sched is not None and not r.get("skipped"):
                # log the pass so the task re-enters the queue at a new priority
                # (search wins also get a gate-hook record when the bridge adopts
                # them — the mild pass-count inflation is harmless)
                try:
                    sched.record(r["task"], old=r.get("old"),
                                 new=(r.get("new") if r.get("golfed") else None),
                                 tag="harness-" + str(r.get("by") or "llm"),
                                 dry=(None if r.get("golfed") else True))
                except Exception:  # noqa: BLE001
                    pass
            if r.get("golfed"):
                improved += 1
                line = (f"task{r['task']:03d}: GOLFED {r['old']}->{r['new']} "
                        f"by {r.get('by')}  (${r.get('cost_usd', 0):.3f})")
            else:
                line = (f"task{r['task']:03d}: no gain {r.get('error', '')}  "
                        f"(${r.get('cost_usd', 0):.3f})")
            dash.extra = f"golfed={improved} ${spent:.2f}"
            return line

        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(golf_one, t, models, args.budget, args.max_turns,
                              args.golf_seconds, args.provider, costs, args.search_only,
                              sched): t
                    for t in cand}
            _drive(futs, dash, _on_golf)
        print(f"\n==================== OPTIMIZE SUMMARY ====================")
        print(f"  tasks golfed : {improved}/{len(cand)}")
        print(f"  USD spent    : ${spent:.2f}  (golf_search wins are $0)")
        print(f"  -> run `python3 build_final.py` to reassemble submission.zip")
        json.dump(results, open(HERE / "last_optimize.json", "w"), indent=2)
        return

    requested = parse_tasks(args.tasks)
    tasks = requested
    if not args.no_resume:
        walls = _load_walls()              # confirmed non-constructible — don't re-burn tokens
        tasks = [n for n in requested if not already_solved(n) and n not in walls]
    T.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if not tasks:
        skipped = [n for n in requested if already_solved(n)]
        print(f"Nothing to run: all {len(requested)} requested task(s) are already "
              f"solved {skipped}. Use --no-resume to re-run them.", flush=True)
        return
    mode = "escalate" if args.escalate else "single-pass"
    print(f"harness: {len(tasks)} tasks | {mode} | chain={models} | ${args.budget}/model "
          f"| concurrency={args.concurrency}{' | VISION' if args.vision else ''}"
          f"{' | provider=' + args.provider if args.provider else ''}", flush=True)

    results, spent, solved = [], 0.0, 0
    dash = _Dashboard(len(tasks), "solve")

    def _on_solve(r):
        nonlocal solved, spent
        results.append(r)
        spent += r.get("cost_usd", 0.0) or 0.0
        if r.get("solved"):
            solved += 1
        tag = f"SOLVED pts={r.get('points')}" if r.get("solved") else \
              (f"unsolved frac={r.get('best_frac')}" if "best_frac" in r
               else f"ERR {r.get('error')}")
        dash.extra = f"solved={solved} ${spent:.2f}"
        return f"task{r['task']:03d}: {tag}  (${r.get('cost_usd', 0):.3f})"

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(solve_one, n, models, args.budget, args.max_turns,
                          args.vision, args.vision_samples, args.provider): n for n in tasks}
        _drive(futs, dash, _on_solve)

    queue = _update_escalation_queue(results)

    print("\n==================== HARNESS SUMMARY ====================")
    print(f"  attempted : {len(tasks)}")
    print(f"  solved    : {solved}")
    print(f"  USD spent : ${spent:.2f}")
    print(f"  needs escalation : {len(queue)}  -> {ESCALATION_LOG}")
    for k, e in list(queue.items())[:10]:   # closest-to-solved first
        print(f"      task{int(k):03d}  frac={(e.get('best_frac') or -1.0):.3f}  "
              f"tries={e.get('attempts')}  last={e.get('last_model')}")
    print("  -> run `python3 build_final.py` to assemble submission.zip")
    json.dump(results, open(HERE / "last_run.json", "w"), indent=2)


if __name__ == "__main__":
    main()
