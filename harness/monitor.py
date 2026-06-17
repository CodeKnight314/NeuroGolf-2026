"""Live TUI for the harness. Decoupled from run.py — it just polls the
per-task status.json files that agent.run_agent writes each turn, plus the
solved_specs/ and solved_onnx/ output dirs. Safe to start/stop any time, even
while a batch is mid-flight.

  python3 harness/monitor.py            # curses dashboard, refreshes ~1/s
  python3 harness/monitor.py --optimize # only active --optimize workers (opt:*, running)
  python3 harness/monitor.py --plain    # one-shot text table (good for piping)
  python3 harness/monitor.py --interval 2

Columns: task, model, state, turn/max, $spend/$budget, best_frac, pts, last tool,
and age = seconds since that task last updated (a stalled/dead worker shows a
growing age).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time

_TASK_STEM = re.compile(r"^task(\d+)$")  # ignore scratch names like task370_nofor


def _task_num(stem: str):
    m = _TASK_STEM.match(stem)
    return int(m.group(1)) if m else None

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS_DIR = HERE / "runs"
SOLVED_SPEC = ROOT / "solved_specs"
SOLVED_ONNX = ROOT / "solved_onnx"

# Set from CLI before collect(); keeps curses/plain paths in sync.
_FILTER = {"optimize": False, "optimize_all": False}


def _read_json(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001  (mid-write race, missing, malformed)
        return None


def collect():
    """Return (rows, totals). One row per task dir under runs/."""
    rows = []
    now = time.time()
    solved_on_disk = set()
    for p in list(SOLVED_SPEC.glob("task*.json")) + list(SOLVED_ONNX.glob("task*.onnx")):
        n = _task_num(p.stem)
        if n is not None:
            solved_on_disk.add(n)
    seen = set()
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.glob("task*")):
            if not d.is_dir():
                continue
            n = _task_num(d.name)
            if n is None:
                continue
            seen.add(n)
            st = _read_json(d / "status.json") or {}
            state = st.get("state", "?")
            # Already on disk in optimize/solve mode; don't mask a live worker.
            if n in solved_on_disk and state not in ("solved", "running"):
                state = "solved"  # output landed even if status lagged
            rows.append({
                "task": n,
                "model": (st.get("model") or "?").split("/")[-1],
                "state": state,
                "turn": st.get("turn", 0), "max_turns": st.get("max_turns", 0),
                "spend": st.get("spend", 0.0), "budget": st.get("budget", 0.0),
                "best_frac": st.get("best_frac", -1.0),
                "points": st.get("points"),
                "last_tool": st.get("last_tool") or "",
                "stream": st.get("stream"),
                "gen_tokens": st.get("gen_tokens", 0) or 0,
                "age": (now - st["updated"]) if st.get("updated") else None,
            })
    # solved tasks with no run dir (e.g. deterministic solvers)
    for n in sorted(solved_on_disk - seen):
        rows.append({"task": n, "model": "det", "state": "solved", "turn": 0,
                     "max_turns": 0, "spend": 0.0, "budget": 0.0,
                     "best_frac": 1.0, "points": None, "last_tool": "",
                     "age": None})

    if _FILTER.get("optimize") or _FILTER.get("optimize_all"):
        rows = [r for r in rows if str(r.get("model", "")).startswith("opt:")]
        if _FILTER.get("optimize") and not _FILTER.get("optimize_all"):
            rows = [r for r in rows if r["state"] == "running"]

    order = {"running": 0, "error": 1, "unsolved": 2, "solved": 3, "?": 4}
    rows.sort(key=lambda r: (order.get(r["state"], 9), r["task"]))
    totals = {
        "running": sum(r["state"] == "running" for r in rows),
        "solved": sum(r["state"] == "solved" for r in rows),
        "unsolved": sum(r["state"] in ("unsolved", "error") for r in rows),
        "spend": sum(r["spend"] for r in rows),
        "points": sum(r["points"] or 0.0 for r in rows if r["state"] == "solved"),
        "n": len(rows),
    }
    return rows, totals


def _frac_str(f):
    return "—" if f is None or f < 0 else f"{f:.2f}"


def _tokfmt(n):
    n = n or 0
    return f"{n/1000:.1f}k" if n >= 1000 else str(int(n))


def _activity(r):
    """Live streaming phase (ASCII, alignment-safe) if mid-stream, else last tool."""
    s = r.get("stream")
    if s and r["state"] == "running":
        return {"thinking": "~think", "content": ">write", "tool": "*tool"}.get(
            s.get("phase"), "~stream")
    return r["last_tool"]


def _live_tokens(r):
    """Cumulative output tokens (done turns) + the in-flight turn's live estimate."""
    base = r.get("gen_tokens", 0) or 0
    s = r.get("stream")
    if s and r["state"] == "running":
        base += s.get("tokens", 0) or 0
    return base


def _tps(r):
    s = r.get("stream")
    if s and r["state"] == "running":
        return f"{s.get('tps', 0):.0f}/s"
    return ""


def _fmt_row(r):
    pts = f"{r['points']:.2f}" if r["points"] is not None else "—"
    age = "" if r["age"] is None else (f"{r['age']:.0f}s" if r["age"] < 999 else "999+")
    turn = f"{r['turn']}/{r['max_turns']}" if r["max_turns"] else str(r["turn"])
    return (f"{r['task']:>4} {r['model'][:14]:<14} {r['state']:<8} {turn:>6} "
            f"{('$%.3f/$%g' % (r['spend'], r['budget'])) if r['budget'] else ('$%.3f' % r['spend']):>12} "
            f"{_frac_str(r['best_frac']):>4} {pts:>5} "
            f"{_tokfmt(_live_tokens(r)):>7} {_tps(r):>6} {_activity(r)[:11]:<11} {age:>5}")


HEADER = (f"{'task':>4} {'model':<14} {'state':<8} {'turn':>6} {'spend':>12} "
          f"{'frac':>4} {'pts':>5} {'tokens':>7} {'tok/s':>6} {'activity':<11} {'age':>5}")


def render_plain():
    rows, t = collect()
    print(HEADER)
    print("-" * len(HEADER))
    for r in rows:
        print(_fmt_row(r))
    print("-" * len(HEADER))
    print(f"running {t['running']} | solved {t['solved']} | done(unsolved) {t['unsolved']} "
          f"| spend ${t['spend']:.2f} | points {t['points']:.1f} | tracked {t['n']}")


def _arg_preview(tc, limit=72):
    """One-line preview of a tool call's arguments."""
    fn = tc.get("function", {})
    raw = fn.get("arguments") or ""
    try:
        a = json.loads(raw)
    except Exception:  # noqa: BLE001
        a = {}
    if "code" in a:                       # run_python
        code = " ".join(str(a["code"]).split())
        return code[:limit]
    if "spec" in a or "nodes" in a:       # compile_score / submit (inline spec)
        spec = a.get("spec", a)
        nodes = spec.get("nodes") if isinstance(spec, dict) else None
        return f"<spec: {len(nodes)} nodes>" if nodes else "<spec>"
    if "spec_path" in a:
        return f"spec_path={a['spec_path']}"
    s = json.dumps(a)
    return s[:limit]


def read_trace(task_num):
    """Parse a task's trace.jsonl into ordered raw line-dicts (newest run only is fine;
    the file is appended, so all turns of the current run are present)."""
    p = RUNS_DIR / f"task{task_num:03d}" / "trace.jsonl"
    if not p.exists():
        return None
    out = []
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def _arg_full(tc):
    """Full arguments of a tool call (the whole run_python code / spec JSON)."""
    fn = tc.get("function", {})
    raw = fn.get("arguments") or ""
    try:
        a = json.loads(raw)
    except Exception:  # noqa: BLE001
        return raw
    if "code" in a:
        return str(a["code"])
    return json.dumps(a, indent=1)


def _fmt_result(raw):
    """Human-friendly rendering of a stored tool result (JSON string or dict).
    For run_python this surfaces stdout/stderr as multi-line blocks rather than
    one escaped JSON blob; for compile_score it shows ready/cost/points/etc."""
    if raw is None:
        return "(output not captured in this trace — re-run to capture)"
    obj = raw
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
        except Exception:  # noqa: BLE001
            return raw
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            if isinstance(v, str) and ("\n" in v or len(v) > 60):
                out.append(f"{k}:")
                out.append(v.rstrip("\n"))
            else:
                out.append(f"{k}: {v}")
        return "\n".join(out) if out else "{}"
    return json.dumps(obj, indent=1)


def build_detail_lines(task_num, width, expanded=None):
    """Return [(text, kind, exp_id)] for the scrollable detail view of one task.
    Tool-call lines are expandable: exp_id is an int (stable, sequential over the
    trace) on the header and its expanded body; None elsewhere. `expanded` is the
    set of exp_ids currently open. kinds map to colors in the renderer."""
    import textwrap
    expanded = expanded or ()
    trace = read_trace(task_num)
    lines = []
    if trace is None:
        return [(f"  task{task_num:03d}: no trace.jsonl (deterministic solve or not started)",
                 "plain", None)]
    wrap_w = max(20, width - 6)

    def wrap(text, indent, kind, eid=None):
        for para in str(text).splitlines() or [""]:
            for seg in (textwrap.wrap(para, wrap_w) or [""]):
                lines.append((indent + seg, kind, eid))

    # Index tool results from the "tool" trace lines so each call shows its
    # OUTPUT when expanded. Prefer matching by tool_call_id; fall back to
    # per-turn order for older traces that predate id/result logging.
    res_by_id, res_by_turn = {}, {}
    for e in trace:
        if "tool" in e and "assistant" not in e:
            entry = {"tool": e.get("tool"), "keys": e.get("result_keys", []),
                     "result": e.get("result")}
            if e.get("tool_call_id"):
                res_by_id[e["tool_call_id"]] = entry
            res_by_turn.setdefault(e.get("turn"), []).append(entry)

    eid = [0]  # sequential id per expandable (tool-call) item
    for e in trace:
        if "assistant" in e:
            turn, spend = e.get("turn"), e.get("spend")
            lines.append((f"── turn {turn}   (${spend})  " + "─" * 40, "turn", None))
            msg = e["assistant"] or {}
            reasoning = msg.get("reasoning")
            if not reasoning:
                rd = msg.get("reasoning_details") or []
                reasoning = "\n".join(d.get("text", "") for d in rd if d.get("text"))
            if reasoning:
                wrap(reasoning, "  ", "reason")
            content = msg.get("content")
            if content:
                wrap(content, "  ", "content")
            turn_q, qi = res_by_turn.get(turn, []), 0
            for tc in (msg.get("tool_calls") or []):
                eid[0] += 1
                me = eid[0]
                name = tc.get("function", {}).get("name", "?")
                opened = me in expanded
                marker = "▾" if opened else "▸"
                lines.append((f"  {marker} {name}({_arg_preview(tc)})", "tool", me))
                res = res_by_id.get(tc.get("id"))
                if res is None and qi < len(turn_q):
                    res = turn_q[qi]
                qi += 1
                if res:  # at-a-glance return keys (shown collapsed or expanded)
                    lines.append((f"    ↳ returns {res.get('keys')}", "toolres", me))
                if opened:
                    lines.append(("      ┄ input ┄", "toolres", me))
                    wrap(_arg_full(tc), "      ", "toolfull", me)
                    lines.append(("      ┄ output ┄", "toolres", me))
                    wrap(_fmt_result(res.get("result") if res else None),
                         "      ", "toolfull", me)
        elif "error" in e:
            wrap(f"ERROR: {e['error']}", "  ", "err")
        elif "handoff" in e:
            lines.append((f"  [handoff written: {e['handoff']}]", "plain", None))
    if not lines:
        lines.append(("  (trace empty — agent just started)", "plain", None))
    return lines


def render_curses(stdscr, interval):
    import curses
    curses.curs_set(0)
    stdscr.nodelay(True)

    def put(y, x, text, w, attr=0):
        """addnstr that never raises on the bottom-right cell or odd widths."""
        try:
            stdscr.addnstr(y, x, text, max(0, w - x - 1), attr)
        except curses.error:
            pass
    try:
        curses.start_color(); curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)     # running
        curses.init_pair(2, curses.COLOR_GREEN, -1)    # solved
        curses.init_pair(3, curses.COLOR_RED, -1)      # error/unsolved
        curses.init_pair(4, curses.COLOR_YELLOW, -1)   # stale
        curses.init_pair(5, curses.COLOR_MAGENTA, -1)  # tool
    except Exception:  # noqa: BLE001
        pass
    try:
        # Include the wheel buttons (4=up, 5=down): enabling mouse reporting at
        # all hands wheel events to us instead of the terminal's native
        # scrollback, so we must handle them or the log becomes unscrollable.
        # Use ONLY BUTTON1_CLICKED for the left button (not PRESSED+RELEASED):
        # masking both delivers two events per physical click, which toggles a
        # tool call twice and makes it appear to immediately collapse. Leaving
        # mouseinterval at its default lets curses synthesize the click.
        _wheel = getattr(curses, "BUTTON4_PRESSED", 0) | getattr(curses, "BUTTON5_PRESSED", 0)
        curses.mousemask(curses.BUTTON1_CLICKED | _wheel)
    except Exception:  # noqa: BLE001
        pass
    row_color = {"running": 1, "solved": 2, "error": 3, "unsolved": 3}
    kind_attr = {"turn": (curses.A_BOLD, 4), "reason": (curses.A_DIM, 0),
                 "content": (0, 0), "tool": (curses.A_BOLD, 5), "toolfull": (0, 1),
                 "toolres": (curses.A_DIM, 1),
                 "err": (curses.A_BOLD, 3), "plain": (curses.A_DIM, 0)}

    mode = "list"        # "list" | "detail"
    sel_task = None      # task number currently highlighted/opened
    scroll = 0           # detail-view scroll offset
    sel_line = 0         # selected line in the detail view (cursor)
    expanded = set()     # exp_ids currently expanded (reset per task)

    def draw_list():
        rows, t = collect()
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        tag = "OPTIMIZE" if _FILTER.get("optimize") or _FILTER.get("optimize_all") else "monitor"
        title = (f" harness {tag} ({t['n']})  running {t['running']} | solved {t['solved']} "
                 f"| unsolved {t['unsolved']} | ${t['spend']:.2f} | {t['points']:.1f} pts "
                 f"| {time.strftime('%H:%M:%S')} ")
        put(0, 0, title.ljust(w), w, curses.A_REVERSE)
        hint = ("↑↓ select · enter: view trace · q: quit"
                if not _FILTER.get("optimize")
                else "↑↓ select · enter: view trace · q: quit  (active opt:* workers)")
        put(1, 0, hint.ljust(w), w, curses.A_DIM)
        put(3, 0, "  " + HEADER, w, curses.A_BOLD)
        for i, r in enumerate(rows):
            y = 4 + i
            if y >= h - 1:
                put(h - 1, 0, f"  …and {len(rows) - i} more (resize window)", w)
                break
            attr = curses.color_pair(row_color.get(r["state"], 0))
            if r["state"] == "running" and r["age"] is not None and r["age"] > 90:
                attr = curses.color_pair(4)
            cursor = "▶ " if r["task"] == sel_task else "  "
            if r["task"] == sel_task:
                attr |= curses.A_REVERSE
            put(y, 0, cursor + _fmt_row(r), w, attr)
        stdscr.refresh()
        return rows

    # Cached detail lines so scrolling never re-parses the trace. Rebuilt only
    # on a task switch, an expand/collapse, the timed refresh tick, or a resize.
    dcache = {"task": None, "w": None, "exp": None, "lines": []}

    def rebuild_detail():
        dcache["task"] = sel_task
        dcache["w"] = stdscr.getmaxyx()[1]
        dcache["exp"] = frozenset(expanded)
        dcache["lines"] = build_detail_lines(sel_task, dcache["w"], expanded)

    def toggle_line(idx):
        """Expand/collapse the tool-call item at display line idx (if any)."""
        dlines = dcache["lines"]
        if not (0 <= idx < len(dlines)):
            return False
        eid = dlines[idx][2]
        if eid is None:
            return False
        expanded.discard(eid) if eid in expanded else expanded.add(eid)
        rebuild_detail()
        return True

    def paint_detail():
        """Fast repaint from cached lines — no file I/O, no re-wrapping."""
        nonlocal scroll, sel_line
        h, w = stdscr.getmaxyx()
        if dcache["task"] != sel_task or dcache["w"] != w or dcache["exp"] != frozenset(expanded):
            rebuild_detail()
        dlines = dcache["lines"]
        stdscr.erase()
        st = _read_json(RUNS_DIR / f"task{sel_task:03d}" / "status.json") or {}
        title = (f" task{sel_task:03d}  {st.get('model','?')}  {st.get('state','?')}  "
                 f"turn {st.get('turn',0)}/{st.get('max_turns',0)}  "
                 f"${st.get('spend',0)}  frac {st.get('best_frac','—')} ")
        put(0, 0, title.ljust(w), w, curses.A_REVERSE)
        put(1, 0, "↑↓/wheel scroll · click/enter: expand tool i/o · PgUp/PgDn · g/G · ←/esc back · q".ljust(w),
            w, curses.A_DIM)
        sm = st.get("stream")
        if sm and st.get("state") == "running":
            tail = " ".join(str(sm.get("tail", "")).split())
            live = (f"  < live {sm.get('phase','')} "
                    f"{_tokfmt(sm.get('tokens', 0))}tok {sm.get('tps', 0):.0f}/s: {tail}")
            put(2, 0, live.ljust(w), w, curses.color_pair(5))
        body_h = h - 3
        # clamp cursor, then scroll to keep it visible
        sel_line = max(0, min(sel_line, len(dlines) - 1))
        if sel_line < scroll:
            scroll = sel_line
        elif sel_line >= scroll + body_h:
            scroll = sel_line - body_h + 1
        maxscroll = max(0, len(dlines) - body_h)
        scroll = max(0, min(scroll, maxscroll))
        for i in range(body_h):
            idx = scroll + i
            if idx >= len(dlines):
                break
            text, kind, _eid = dlines[idx]
            a, cp = kind_attr.get(kind, (0, 0))
            attr = a | curses.color_pair(cp)
            if idx == sel_line:
                attr |= curses.A_REVERSE
            put(3 + i, 0, text, w, attr)
        if maxscroll:
            put(h - 1, 0,
                f"  [{scroll + 1}-{min(scroll + body_h, len(dlines))}/{len(dlines)}]"
                f"{'  ▼ more' if scroll < maxscroll else '  (end)'}".ljust(w),
                w, curses.A_DIM)
        stdscr.refresh()

    def page():
        return max(1, stdscr.getmaxyx()[0] - 5)

    rows = draw_list()
    while True:
        # timed refresh: pull fresh data for whichever mode we're in
        if mode == "list":
            rows = draw_list()
            if sel_task is None and rows:
                sel_task = rows[0]["task"]
        else:
            rebuild_detail(); paint_detail()  # live: re-read trace once per tick

        t_end = time.time() + interval
        while time.time() < t_end:
            try:
                c = stdscr.getch()
            except Exception:  # noqa: BLE001
                c = -1
            if c == -1:
                time.sleep(0.02); continue
            if c in (ord("q"), ord("Q")):
                return
            def open_detail():
                nonlocal mode, scroll, sel_line, expanded
                mode = "detail"; expanded = set(); sel_line = 10**9  # jump to latest
                scroll = 10**9
                rebuild_detail(); paint_detail()

            if mode == "list":
                tasks = [r["task"] for r in rows]
                if c == curses.KEY_MOUSE:
                    try:
                        _, _mx, my, _z, bstate = curses.getmouse()
                    except Exception:  # noqa: BLE001
                        continue
                    up = bstate & getattr(curses, "BUTTON4_PRESSED", 0)
                    down = bstate & getattr(curses, "BUTTON5_PRESSED", 0)
                    if (up or down) and tasks:        # wheel: move selection
                        i = tasks.index(sel_task) if sel_task in tasks else 0
                        sel_task = tasks[max(0, min(i + (-3 if up else 3), len(tasks) - 1))]
                        draw_list(); continue
                    ridx = my - 4  # rows start at y=4
                    if 0 <= ridx < len(tasks):
                        sel_task = tasks[ridx]; open_detail(); continue
                    continue
                if c in (curses.KEY_DOWN, ord("j")) and tasks:
                    i = tasks.index(sel_task) if sel_task in tasks else -1
                    sel_task = tasks[min(i + 1, len(tasks) - 1)]
                elif c in (curses.KEY_UP, ord("k")) and tasks:
                    i = tasks.index(sel_task) if sel_task in tasks else 0
                    sel_task = tasks[max(i - 1, 0)]
                elif c in (curses.KEY_ENTER, 10, 13, curses.KEY_RIGHT, ord("l")) and sel_task:
                    open_detail(); continue
                else:
                    continue
                draw_list()
            else:  # detail — cursor moves repaint from cache only (fast)
                if c == curses.KEY_MOUSE:
                    try:
                        _, _mx, my, _z, bstate = curses.getmouse()
                    except Exception:  # noqa: BLE001
                        continue
                    up = bstate & getattr(curses, "BUTTON4_PRESSED", 0)
                    down = bstate & getattr(curses, "BUTTON5_PRESSED", 0)
                    if up or down:                   # wheel: scroll the log
                        sel_line = max(0, sel_line + (-3 if up else 3))
                    else:                            # click: select + toggle
                        clicked = scroll + (my - 3)  # body starts at row 3
                        if 0 <= clicked < len(dcache["lines"]):
                            sel_line = clicked
                            toggle_line(clicked)     # no-op if line isn't a tool call
                    paint_detail(); continue
                if c in (curses.KEY_DOWN, ord("j")):
                    sel_line += 1
                elif c in (curses.KEY_UP, ord("k")):
                    sel_line = max(0, sel_line - 1)
                elif c == curses.KEY_NPAGE or c == ord(" "):
                    sel_line += page()
                elif c == curses.KEY_PPAGE or c == ord("b"):
                    sel_line = max(0, sel_line - page())
                elif c == ord("g"):
                    sel_line = 0
                elif c == ord("G"):
                    sel_line = 10**9
                elif c in (curses.KEY_ENTER, 10, 13, curses.KEY_RIGHT, ord("l")):
                    toggle_line(sel_line)
                elif c in (curses.KEY_LEFT, 27, ord("h")):  # 27 = esc
                    mode = "list"; rows = draw_list(); continue
                else:
                    continue
                paint_detail()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", action="store_true", help="one-shot text table, no curses")
    ap.add_argument("--interval", type=float, default=1.0, help="refresh seconds")
    ap.add_argument("--optimize", action="store_true",
                    help="show only active optimize workers (model opt:*, state running)")
    ap.add_argument("--optimize-all", action="store_true",
                    help="show every task with a stale opt:* status (incl. finished runs)")
    args = ap.parse_args()
    _FILTER["optimize"] = args.optimize or args.optimize_all
    _FILTER["optimize_all"] = args.optimize_all
    if args.plain:
        render_plain()
        return
    import curses
    try:
        curses.wrapper(render_curses, args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
