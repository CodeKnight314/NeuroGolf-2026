"""Offline self-test of the harness mechanics (no API key). Uses MockClient with
scripted tool calls to verify: the agent loop, run_python sandbox, compile_score
verifier, submit -> solved_specs, USD budget tracking, and forced handoff on
budget exhaustion.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import json

import agent
import llm
import tools as T

ROOT = HERE.parent

COLORMAP_CODE = """
mp = {}
for e in TASK['train'] + TASK['test'] + TASK['arc-gen']:
    for r,row in enumerate(e['input']):
        for c,s in enumerate(row): mp[s] = e['output'][r][c]
W = np.zeros((10,10,1,1), dtype=np.float32)
for s,d in mp.items(): W[d,s,0,0] = 1.0
spec = {'task':16,'nodes':[
  {'id':'in','kind':'input'},
  {'id':'w','kind':'constant','tensor':{'dtype':'FLOAT','dims':[10,10,1,1],'values':W.reshape(-1).tolist()}},
  {'id':'c','kind':'op','op':'Conv','inputs':['in','w'],'attrs':{'kernel_shape':[1,1],'pads':[0,0,0,0],'group':1}},
  {'id':'out','kind':'output','inputs':['c']}], 'positions':{}}
json.dump(spec, open('spec.json','w'))
print('wrote spec, colors mapped:', len(mp))
"""


def test_solve():
    task = json.load(open(ROOT / "neurogolf-2026" / "task016.json"))
    ctx = T.RunContext(task_num=16, task=task, run_dir=T.RUNS_DIR / "selftest_solve")
    script = [llm.tool_call("run_python", {"code": COLORMAP_CODE}),
              llm.tool_call("submit", {"spec_path": "spec.json"})]
    client = llm.MockClient("mock/solver", script, cost_per_call=0.02)
    res = agent.run_agent(client, ctx, budget_usd=5.0, max_turns=10)
    spec_file = T.SOLVED_DIR / "task016.json"
    print(f"[solve] solved={res['solved']} pts={res['points']} cost=${res['cost_usd']} "
          f"spec_written={spec_file.exists()}")
    assert res["solved"] and spec_file.exists(), "solve test failed"


def test_budget_handoff():
    task = json.load(open(ROOT / "neurogolf-2026" / "task005.json"))
    ctx = T.RunContext(task_num=5, task=task, run_dir=T.RUNS_DIR / "selftest_handoff")
    # first call burns the budget without solving; force_handoff's grace call writes the doc
    script = [llm.tool_call("inspect_task", {"n_arcgen": 2}),
              llm.tool_call("write_handoff", {"summary": "Hypothesis: per-object stamping. "
                            "Tried Conv presence + Tile; arc-gen failed on multi-stamp count. "
                            "Next: segment objects, per-color axis-swap."})]
    client = llm.MockClient("mock/cheap", script, cost_per_call=0.01)
    res = agent.run_agent(client, ctx, budget_usd=0.005, max_turns=10)  # exhausts after 1 call
    hp = ctx.run_dir / "handoff.md"
    txt = hp.read_text() if hp.exists() else ""
    print(f"[handoff] solved={res['solved']} cost=${res['cost_usd']} "
          f"handoff_written={hp.exists()} has_synthesis={'per-object' in txt}")
    assert hp.exists() and "Synthesis" in txt, "handoff test failed"


if __name__ == "__main__":
    test_solve()
    test_budget_handoff()
    print("\nALL HARNESS SELF-TESTS PASSED")
