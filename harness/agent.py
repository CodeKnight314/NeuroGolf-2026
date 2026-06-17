"""The ARC-solving agent loop: drives an OpenRouter (or mock) model through a
tool-use loop under a USD budget, and ALWAYS captures a synthesis handoff -- even
when the budget is exhausted -- so a stronger model can recover the progress.
"""
from __future__ import annotations

import json
import time

import tools as T

SYSTEM_PROMPT = """\
You solve ONE ARC-AGI task for the NeuroGolf competition by CONSTRUCTING a small
ONNX graph that reproduces the transformation EXACTLY, then it is scored by size.

ENCODING: input is one-hot FLOAT (1,10,30,30) = (batch, color 0-9, row, col); a
grid sits top-left, color c -> channel c. Output is (1,10,30,30); the grader
thresholds it >0 and requires it to EXACTLY equal the one-hot of the expected
output on train+test+the big arc-gen set. Color 0 (black) is channel 0; cells
outside the grid are all-zero (empty). Output grids may differ in size (top-left;
trailing empties stripped).

GRAPH SPEC (JSON) you build and pass to compile_score / submit:
{ "task": N, "nodes": [
    {"id":"in","kind":"input"},
    {"id":"w","kind":"constant","tensor":{"dtype":"FLOAT","dims":[...],"values":[...]}},
    {"id":"c","kind":"op","op":"Conv","inputs":["in","w"],"attrs":{...}},
    {"id":"out","kind":"output","inputs":["c"]} ], "positions":{} }
- inputs reference producing node ids; exactly one input + one output node; output
  has one input. Constants compile to initializers (params, memory-free); scalar=dims [].
- Final node's output is renamed "output" (memory-free); a Cast to FLOAT auto-added.

COST = params + intermediate-tensor bytes; points = 25 - ln(cost). A single op whose
result is the output has memory 0; each extra (1,10,30,30) float intermediate = 36000
bytes.

PRIORITY -- this is a SOLVE-FIRST run, not a golf run. Your ONE job is to find a
graph that is EXACTLY correct on all examples and SUBMIT it. A correct, somewhat
bloated solution scores; an elegant unfinished one scores nothing. As soon as
compile_score reports ready:true, submit -- do NOT keep iterating to shave cost.
Heavy size optimization is a SEPARATE later phase; don't attempt it here.
Only apply the cheap, obvious wins that cost no extra effort while you build:
make the last op's result the output (memory 0), fold constants, and collapse
trivially-mergeable ops. Anything requiring a redesign, extra exploration, or
more than a quick tweak -- skip it and submit the working graph.

ALLOWED OPS (opset-10): Abs Add And ArgMax ArgMin AveragePool Cast Clip Concat Conv
ConvTranspose DepthToSpace Div Equal Expand Gather Greater Identity Less MatMul Max
MaxPool Min Mul Neg Not Or Pad ReduceMax ReduceMean ReduceMin ReduceSum Relu Reshape
Resize Sign Slice SpaceToDepth Squeeze Sub Sum Tile Transpose Unsqueeze Where Xor.
The registry is PRELOADED in run_python -- call op_help("Conv") for a single op's exact
inputs/attrs/out_dtype, or op_help() to list all. Do NOT go hunting for ops.json
(it's at OPS_PATH, also preloaded). Gotchas: Equal needs INT/BOOL (cast or use
Greater/Less on floats); Slice uses INT64 index INPUTS; Pad/Clip/Reduce*/ArgMax use
ATTRIBUTES; Resize-10 = (X,scales)+mode, FLOAT-only; Pad FLOAT-only;
Tile=(input,repeats-int64); Where(cond,X,Y); Conv/ConvTranspose/MatMul for spatial+linear.

TACTICS: recolor->1x1 Conv (W[d,s]=1); conditional recolor->Greater/Less/Equal+Where;
geometric->Transpose (perm [0,1,3,2]) or Slice neg-step; presence/any->Conv summing
ch1-9; scaling/tiling->Slice to grid then Resize/Tile/ConvTranspose then Pad; flood/
propagation->iterated 3x3 Conv + Min; per-object/positional->MatMul with constructed
matrices, ReduceMax/Min for bbox. Study a real multi-op example in run_python:
json.load(open(EXAMPLE_SPEC)).
PREFER a CLOSED-FORM rule (one that computes the answer for ANY grid size / color
value from coordinates + the input) over enumerating cases and selecting one (e.g.
precomputing K outputs and picking via MatMul/Where): the hidden test set may use
sizes or values outside the examples, where a lookup SILENTLY fails. A correct
closed form generalizes; a table does not. NEVER hand-simulate a grid in your
reasoning (tracing "row 2 is 3 3 0 3 ..." by hand) -- you WILL make arithmetic
errors and waste tokens; print it with numpy in run_python instead.

WORKFLOW: run_python PRELOADS everything you need -- don't waste turns importing or
locating files. Available names: numpy as np; TASK (this task's dict); encode(grid)->
(10,30,30); compile_graph, evaluate, run_single; OPS, REGISTRY, ALLOWED_OPS, op_help();
CHANNELS,H,W=10,30,30; and paths ROOT, LAB, OPS_PATH, EXAMPLE_SPEC. NOTE run_python's
cwd is your private run dir, so read repo files via the preloaded absolute paths (e.g.
json.load(open(EXAMPLE_SPEC))), not relative paths like 'lab/ops.json'. Use it to inspect
grids, derive the rule, and COMPUTE weights; write your spec to a file
(json.dump(spec, open('spec.json','w'))) and pass spec_path to compile_score to test.
VERIFY THE RULE BEFORE YOU BUILD: the moment you have a candidate rule, stop
reasoning and express it as a numpy `def transform(grid):` (grid = list of int
rows -> output grid), then call check_rule. It runs your rule against ALL
train+test+arc-gen examples and returns {right,wrong,total,all_match,first_mismatch}.
Iterate IN check_rule (read first_mismatch, fix, re-check) until all_match is true
-- that is your proof the rule generalizes. Prose argument about whether a rule is
right is unreliable; check_rule settles it in one call. ONLY ONCE all_match is true,
translate that SAME rule into a graph spec and compile_score it. If all_match is
true, do NOT switch approaches or second-guess -- build exactly that rule.
Don't over-explore: after a little analysis, write your candidate transform and
check_rule it -- don't keep inspecting grids. When building the graph, compile_score's
`hint`/`diff`/`fail_example` guide fixes faster than more analysis. The moment
compile_score returns ready:true, call submit and stop -- don't chase a lower cost.

BREADTH OVER DEPTH -- experiment, don't spiral. Long internal reasoning is the WORST
use of a turn: you make arithmetic mistakes, and you talk yourself out of correct ideas
(it has happened). The fastest path is to TEST many cheap hypotheses against the real
data. The instant you have a plausible rule -- even one you are unsure of -- express it
as `def transform(grid):` and call `quick_test` (fast: runs a few representative examples
and SHOWS you input/expected/got side by side so you SEE what's wrong) to iterate, then
`check_rule` (all examples) for the all_match proof. One real test result is worth more
than ten paragraphs of deduction; a WRONG result is the most useful -- it shows you
exactly where your idea breaks. Aim for several tested ideas per task, not one long
flawless derivation. If you notice yourself reasoning for more than roughly a screenful
of text without calling a tool, STOP and quick_test your current best guess -- guessing-
and-checking 4 reasonable ideas beats perfecting 1 in your head. (The harness will cut a
runaway reasoning turn and tell you to act; treat that as expected, not a failure.)

A PLAYBOOK of proven opset-10 construction techniques is appended below this prompt --
CONSULT IT FIRST when building a graph; it will save you from re-deriving patterns
(cost levers, the reach/ray and bbox idioms, encoding facts, gotchas). And when you
SOLVE a task using a reusable, generalizable trick, call add_technique once to record
it in the playbook for future tasks (only accepted after you have a ready graph).

ALWAYS compose an exact opset-10 graph -- it is the ONLY valid path here, and it is
exact-by-construction. Derive the rule (verify it with check_rule on all examples), then
build the graph with run_python + compile_score until it scores ready:true. There is no
training fallback: a learned/approximate net cannot clear the exact >0 bar and does not
expand what opset-10 can express, so do not look for one -- a function opset-10 can't
represent exactly, no net of those ops can either.

If the rule needs something opset-10 cannot express EXACTLY and generally --
connected-component labeling / flood fill, a data-dependent convolution kernel,
per-object matching, packing objects by cumulative size, or a data-dependent OUTPUT SIZE
with many distinct values -- say so and call write_handoff early rather than thrashing;
those are infeasible here. Otherwise, if you cannot solve it, call write_handoff with a
SYNTHESIS (rule hypothesis, what you tried + outcomes, best partial, concrete next steps)
-- not raw reasoning -- so another model can continue. Be efficient: turns/tokens are limited.
"""


OPTIMIZE_ADDENDUM = """\
===== OPTIMIZE / GOLF MODE =====
This task is ALREADY SOLVED CORRECTLY. Your ONLY job: produce a CHEAPER exact graph (lower
params+memory) with IDENTICAL outputs on ALL train+test+arc-gen examples. Current cost = {target}.
A submission is ACCEPTED ONLY IF ready AND cost < {target}.
- Do NOT change the rule or risk correctness. Same outputs, smaller graph.
- FIRST call golf_search on your current/candidate spec: it mechanically squeezes the graph
  (cse/fold/fp16/crop + more, byte-exact-verified) for free and auto-accepts if it beats {target}.
  Often that alone wins -- try it before hand-optimizing.
- Use cost_breakdown to find the heaviest node; collapse full-grid (1,10,30,30)=36KB intermediates
  (run masks on (1,1,30,*) projections, name the final node `output`, fuse nodes).
- Use similar_solutions to borrow a cheaper construction pattern from a related solved task.
- Don't overfit: never bake a size/count bound tighter than ~1.5x the observed arc-gen max.
If you cannot beat {target}, write_handoff with the floor reason and stop -- the current solution stands.
"""


def _user_message(ctx, prior_handoff):
    t = ctx.task
    def fmt(exs, k):
        return "\n".join(f"  in {e['input']} -> out {e['output']}" for e in exs[:k])
    parts = [f"TASK {ctx.task_num:03d}. Examples (more via inspect_task):",
             "train:", fmt(t.get("train", []), 4),
             "test:", fmt(t.get("test", []), 1),
             f"(arc-gen has {len(t.get('arc-gen', []))} more examples that must also pass)"]

    # Few-shot: adapt a known-good graph from a similar (same-family) solved task.
    try:
        ex = T.exemplar_specs(ctx.task_num, k=2)
    except Exception:  # noqa: BLE001
        ex = []
    if ex:
        parts += ["", "WORKED EXAMPLES — solved specs for SIMILAR tasks (same transform "
                  "family; long constant arrays elided). Study how ops are chosen, how "
                  "constants are shaped, and how the output node is wired — adapt the "
                  "structure, don't copy values blindly:"]
        for e in ex:
            parts.append(f"-- task{e['task']:03d} ({e['transform']}): "
                         + json.dumps(e["spec"]))

    if getattr(ctx, "optimize", False):
        opt = ["", f"OPTIMIZE MODE: this task is already solved at cost {ctx.target_cost}. "
               "Produce a CHEAPER exact graph (identical outputs on every example)."]
        if ctx.current_spec is not None:
            try:
                cs = T._compact_spec_for_prompt(ctx.current_spec)
            except Exception:  # noqa: BLE001
                cs = ctx.current_spec
            opt += ["CURRENT SOLUTION (a spec -- shrink it; long constants elided):",
                    json.dumps(cs)]
        if ctx.dossier:
            opt += ["", ctx.dossier]
        parts += opt

    if prior_handoff:
        parts += ["", "A previous model left this handoff -- build on it:",
                  prior_handoff[:6000]]
    text = "\n".join(parts)

    if getattr(ctx, "vision", False):
        try:
            import vision as V  # local module; PIL optional
            n = max(5, min(8, getattr(ctx, "vision_samples", 6)))
            exs = V.pick_examples(t, n)
            imgs = V.example_image_parts(exs, save_dir=ctx.run_dir / "grids", prefix="ex")
        except Exception:  # noqa: BLE001
            imgs = []
        if imgs:
            text += (f"\n\nThe {len(imgs)} images below show example transformations as "
                     "input -> output (ARC palette; train examples plus a sample of "
                     "arc-gen so you see the rule's range). Use them to read spatial "
                     "structure; the grids above are the exact source of truth for "
                     "values. Call render_examples to view more if needed.")
            return [{"type": "text", "text": text}, *imgs]
    return text


def _compact_messages(messages, start, keep_recent=16, min_total=24):
    """Lightweight in-place context compaction so per-turn token cost stops
    growing linearly on long runs. We never DROP a message (that would break the
    assistant<->tool-result pairing the API requires) -- we only SHRINK the
    content of messages older than the recent window:
      - strip assistant `reasoning`/`reasoning_details` (the largest sink, and
        not reliably attended across turns anyway -- see the handoff design);
      - truncate old tool RESULTS to a short head;
      - drop images from old multimodal messages (the text grids stay the source
        of truth), keeping their text.

    `start` is a watermark: messages[start:cutoff] are compacted and the new
    watermark (cutoff) is returned, so each message is touched at most once and
    no marker key leaks into the request body. messages[0] (system) and the last
    `keep_recent` messages are always preserved verbatim. The durable trace.jsonl
    is written before compaction, so the monitor still shows full reasoning/output.
    """
    if len(messages) <= min_total:
        return start
    cutoff = len(messages) - keep_recent
    if cutoff <= start:
        return start
    for i in range(start, cutoff):
        m = messages[i]
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):              # multimodal -> text + image note
            texts = [p.get("text", "") for p in content
                     if isinstance(p, dict) and p.get("type") == "text"]
            imgs = sum(1 for p in content
                       if isinstance(p, dict) and p.get("type") != "text")
            content = "\n".join(t for t in texts if t)
            if imgs:
                content += f"\n[{imgs} image(s) omitted to save context]"
            m["content"] = content
        role = m.get("role")
        if role == "assistant":
            m.pop("reasoning", None)
            m.pop("reasoning_details", None)
            if isinstance(content, str) and len(content) > 800:
                m["content"] = content[:800] + " …[trimmed]"
        elif role == "tool":
            if isinstance(content, str) and len(content) > 400:
                m["content"] = content[:400] + f" …[+{len(content) - 400} chars trimmed]"
    return cutoff


def run_agent(client, ctx: T.RunContext, budget_usd=5.0, max_turns=40, prior_handoff=None):
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    # Inject the shared technique playbook (read fresh each run so within-batch
    # appends from earlier solves reach later tasks). It compounds across runs.
    playbook = T.load_playbook()
    system = SYSTEM_PROMPT + ("\n\n===== PLAYBOOK =====\n" + playbook if playbook else "")
    if getattr(ctx, "optimize", False):
        system += "\n\n" + OPTIMIZE_ADDENDUM.format(target=ctx.target_cost)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": _user_message(ctx, prior_handoff)}]
    trace = open(ctx.run_dir / "trace.jsonl", "a")
    spend = 0.0
    turns = 0
    gen_tokens = 0          # cumulative completion tokens generated this run (exact)
    empty_streak = 0
    handoff_written = False
    compiled_once = False     # has the agent tested ANY spec via compile_score/submit yet?
    force_compile_warned = False  # have we nudged it to stop exploring and compile?
    last_call_warned = False  # have we issued the final-stretch "submit now" nudge?
    feasibility_warned = False    # one-shot "is this even feasible?" checkpoint
    explore_streak = 0        # consecutive run_python calls with no compile/verified-rule (commit-rate nudge)
    compact_from = 1        # context-compaction watermark (0 = system prompt, never touched)

    def log(obj):
        trace.write(json.dumps(obj) + "\n"); trace.flush()

    def status(state, last_tool=None, stream=None):
        """Overwrite a small status.json the TUI/monitor polls (live progress).
        `stream` carries in-flight token info during a streaming model call."""
        try:
            json.dump({
                "task": ctx.task_num,
                "model": (("opt:" + str(getattr(client, "model", "?")))
                          if getattr(ctx, "optimize", False)
                          else getattr(client, "model", "?")),
                "state": state,                       # running | solved | unsolved | error
                "turn": turns, "max_turns": max_turns,
                "spend": round(spend, 4), "budget": budget_usd,
                "best_frac": round(ctx.best_frac, 4),
                "points": (ctx.best_score or {}).get("points") if ctx.solved else None,
                "last_tool": last_tool,
                "stream": stream,                     # {phase, chars, tail, tools} or None
                "gen_tokens": gen_tokens,             # cumulative output tokens (exact)
                "updated": time.time(),
            }, open(ctx.run_dir / "status.json", "w"))
        except Exception:  # noqa: BLE001
            pass  # monitoring must never break a run

    # Throttled streaming callback: update the log/status as tokens arrive (not
    # only after the full turn), so a long thinking turn shows live progress
    # including a running token count and tokens/sec.
    _stream_last = [0.0]
    _turn_start = [0.0]

    def on_progress(info):
        now = time.time()
        if now - _stream_last[0] < 0.5:   # cap status writes to ~2/sec
            return
        _stream_last[0] = now
        elapsed = max(1e-6, now - _turn_start[0])
        chars = info.get("chars", 0) or 0
        tok = chars // 4                  # live estimate (exact count lands in usage)
        info = {**info, "tokens": tok, "tps": round(tok / elapsed, 1),
                "elapsed": round(elapsed, 1)}
        # Live channel only: status.json is overwritten (no growth). The durable
        # per-turn record still goes to trace.jsonl when the turn completes.
        status("running", stream=info)

    status("running")
    while not ctx.solved and spend < budget_usd and turns < max_turns:
        turns += 1
        _turn_start[0] = time.time()
        new_cf = _compact_messages(messages, compact_from)
        if new_cf != compact_from:
            log({"turn": turns, "compacted_upto": new_cf})
            compact_from = new_cf

        # Final-stretch nudge: on the last turn or when the budget is nearly spent,
        # force the agent to cash in -- submit a verified spec NOW rather than keep
        # exploring. finalize_best is the deterministic backstop; this lets the
        # agent end the run cleanly with the spec it chose.
        # Force-early-compile: weak models explore in run_python indefinitely and
        # never test a graph (the dominant unsolved failure mode -- best_frac stays
        # -1.0). After EXPLORE_LIMIT turns with no compile_score yet, make it build
        # and test a spec NOW; the verifier's error/diff feedback guides it faster
        # than more analysis.
        EXPLORE_LIMIT = 7
        if (turns >= EXPLORE_LIMIT and not compiled_once
                and not force_compile_warned and not handoff_written):
            force_compile_warned = True
            messages.append({"role": "user", "content":
                "You've spent several turns exploring without testing anything. STOP "
                "analyzing. If you have a candidate rule, write it as `def transform(grid):` "
                "and call check_rule NOW; once it matches, build the spec and compile_score. "
                "Its error/hint/diff feedback will guide you far faster than more run_python "
                "exploration. If you genuinely cannot form any graph for this task, call "
                "write_handoff."})
            log({"turn": turns, "nudge": "force_compile"})

        # Feasibility checkpoint: many turns in with nothing matching arc-gen is the
        # signature of a task that needs a banned/unavailable capability. Make the
        # agent decide explicitly rather than thrash to max_turns (cf. task046/054).
        FEASIBILITY_TURN = 12
        if (turns >= FEASIBILITY_TURN and not feasibility_warned
                and not handoff_written and not ctx.solved and ctx.best_frac < 0.1):
            feasibility_warned = True
            messages.append({"role": "user", "content":
                "[harness] Many turns in with no rule matching arc-gen. Make an explicit "
                "FEASIBILITY call: does an exact, GENERAL solution require any of -- "
                "connected-component labeling / flood fill, a data-dependent conv kernel, "
                "per-object matching, or packing objects by cumulative size? If YES, it is "
                "almost certainly not expressible in opset-10 here -- call write_handoff now "
                "with your best rule hypothesis. If NO, write your candidate `transform`, "
                "check_rule it on all examples, then compose it into an exact graph."})
            log({"turn": turns, "nudge": "feasibility_check"})

        near_turn = turns >= max_turns
        near_budget = bool(budget_usd) and spend >= 0.85 * budget_usd
        if (near_turn or near_budget) and not last_call_warned and not handoff_written:
            last_call_warned = True
            why = "This is your FINAL turn" if near_turn else "Your budget is nearly exhausted"
            messages.append({"role": "user", "content":
                f"{why}. If ANY spec has already passed compile_score (ready:true), call "
                "submit on it IMMEDIATELY -- a correct solution submitted now scores, an "
                "unsubmitted one does not. If you have a complete spec you believe is exact "
                "but haven't scored it, submit it now. Otherwise call write_handoff."})
            log({"turn": turns, "nudge": why})

        status("running")  # mark turn start so the monitor shows progress while
                           # the (possibly long) model call is still in flight
        try:
            resp = client.chat(messages, tools=T.schemas(ctx.vision, getattr(ctx, "optimize", False)),
                               on_progress=on_progress, logger=log)
        except Exception as e:  # noqa: BLE001
            log({"error": str(e)}); status("error"); break
        spend += resp.get("cost", 0.0)
        gen_tokens += (resp.get("usage") or {}).get("completion_tokens", 0) or 0
        msg = resp["message"]
        messages.append(msg)
        log({"turn": turns, "spend": round(spend, 4), "assistant": msg})
        status("running")

        tcs = msg.get("tool_calls") or []
        if resp.get("interrupted") and not tcs:
            # The harness cut a runaway reasoning turn before any tool call. This is
            # NOT the model giving up -- redirect it to act, and don't count it as empty.
            messages.append({"role": "user", "content":
                "[harness] You reasoned for a long time without acting, so I stopped the turn. "
                "More thinking will NOT help -- testing will. Take your single best current "
                "hypothesis (it's fine if you're unsure) and write it as `def transform(grid):`, "
                "then call quick_test RIGHT NOW to see input/expected/got on a few examples. If "
                "it's wrong, the output will show you exactly where -- fix THAT and test again. "
                "Try several quick ideas; do not return to long reasoning."})
            log({"turn": turns, "nudge": "reasoning_interrupt"})
            empty_streak = 0
            continue
        if not tcs:
            empty_streak += 1
            if empty_streak >= 2:
                break
            messages.append({"role": "user", "content":
                             "Use the tools. compile_score to test a spec, submit when ready, "
                             "or write_handoff if stuck."})
            continue
        empty_streak = 0
        rule_locked = False        # did a check_rule just match all examples this turn?
        for tc in tcs:
            fn = tc["function"]["name"]
            try:
                fargs = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                fargs = {}
            result = T.dispatch(fn, fargs, ctx)
            if fn in ("compile_score", "submit"):
                compiled_once = True
                explore_streak = 0
            elif fn == "run_python":
                explore_streak += 1
            elif fn == "check_rule" and isinstance(result, dict) and result.get("all_match"):
                rule_locked = True
                explore_streak = 0
            if fn == "write_handoff":
                handoff_written = True
            result_json = json.dumps(result)
            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": result_json[:6000]})
            # Persist the result (id + content, same 6KB cap the model sees) so the
            # monitor can show each tool call's OUTPUT inline when it's expanded.
            log({"turn": turns, "tool": fn, "tool_call_id": tc["id"],
                 "result_keys": list(result.keys()), "result": result_json[:6000]})
            status("running", last_tool=fn)
            if ctx.solved:
                break

        # Anti-abandonment: a verified rule is the hard part -- don't let the model
        # second-guess it (the task058 failure mode). Push it straight to building.
        if rule_locked and not ctx.solved and not handoff_written:
            messages.append({"role": "user", "content":
                "[harness] check_rule matched ALL examples -- your rule is exact and "
                "generalizes. Do NOT change it or look for a different rule. Translate THIS "
                "exact rule into a graph spec now and compile_score it."})
            log({"turn": turns, "nudge": "rule_locked"})

        # Commit-rate: re-fireable nudge when the agent keeps exploring in run_python
        # without ever verifying a rule (check_rule) or building (compile_score).
        EXPLORE_STREAK_LIMIT = 6
        if explore_streak >= EXPLORE_STREAK_LIMIT and not handoff_written and not ctx.solved:
            explore_streak = 0
            messages.append({"role": "user", "content":
                f"[harness] {EXPLORE_STREAK_LIMIT} run_python calls with no rule verified or "
                "graph tested. Inspection alone won't solve it. Either write your best "
                "`def transform(grid):` and call check_rule, or build a rough spec and "
                "compile_score -- now."})
            log({"turn": turns, "nudge": "commit_rate"})

        # render_examples queues images; deliver them as a user message (tool
        # results can't carry images, so we attach them right after).
        if ctx.pending_images:
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "Requested example images:"},
                *ctx.pending_images]})
            log({"turn": turns, "injected_images": len(ctx.pending_images)})
            ctx.pending_images = []

        # write_handoff is the explicit "I'm stuck / done" action -- terminate the
        # run immediately instead of letting the model idle ("I should wait") and
        # burn turns/budget until the empty-reply guard trips.
        if handoff_written:
            log({"turn": turns, "stop": "handoff_written"})
            break

    # Safety net: if the agent found an exact graph (e.g. via compile_score) but
    # ran out of turns/budget before calling submit, promote it now. A verified
    # solution must never be lost just because submit wasn't reached.
    if not ctx.solved and T.finalize_best(ctx):
        log({"finalize": "auto-promoted best_spec (was ready but unsubmitted)"})
        status("solved")

    # Always capture a handoff if unsolved (the budget-exhaustion log the user wants).
    if not ctx.solved and not handoff_written:
        _force_handoff(client, ctx, messages, log)

    status("solved" if ctx.solved else "unsolved")
    trace.close()
    pts = (ctx.best_score or {}).get("points")
    return {"task": ctx.task_num, "solved": ctx.solved, "cost_usd": round(spend, 4),
            "turns": turns, "best_frac": round(ctx.best_frac, 4),
            "points": pts if ctx.solved else None,
            "model": getattr(client, "model", "?"),
            "handoff": str(ctx.run_dir / "handoff.md")}


def _force_handoff(client, ctx, messages, log):
    """One grace call (even past budget) asking the model to synthesize a handoff;
    fall back to an auto-handoff built from the attempt trail if that fails."""
    try:
        messages.append({"role": "user", "content":
                         "Budget/time is up and the task is unsolved. Call write_handoff NOW with a "
                         "concise SYNTHESIS: your best rule hypothesis, the approaches you tried and "
                         "their outcomes, the closest partial, and concrete next steps for another model."})
        resp = client.chat(messages, tools=T.schemas())
        for tc in (resp["message"].get("tool_calls") or []):
            if tc["function"]["name"] == "write_handoff":
                args = json.loads(tc["function"].get("arguments") or "{}")
                T.write_handoff(ctx, args.get("summary", ""))
                log({"handoff": "model"})
                return
        # model replied without calling the tool -> use its text
        T.write_handoff(ctx, resp["message"].get("content") or "")
        log({"handoff": "model-text"})
    except Exception as e:  # noqa: BLE001
        T.write_handoff(ctx, f"(auto handoff; model unavailable: {e}) "
                             f"Best partial fraction {ctx.best_frac:.3f}.")
        log({"handoff": "auto", "error": str(e)})
