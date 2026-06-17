export const meta = {
  name: 'derive-wave',
  description: 'One agent per high-cost task: derive the transform rule and build a cheaper exact opset-10 ONNX net, gated by work/gate.py',
  phases: [{ title: 'Derive', detail: 'one agent per target task' }],
}

// args: [{task, cost, points, hint}] — computed by the orchestrator from work/costs.json
const ROOT = '/Users/richardtang/Desktop/Projects/NeuroGolf-2026-main'
const targets = typeof args === 'string' ? JSON.parse(args) : args

const RESULT = {
  type: 'object',
  required: ['task', 'adopted', 'rule'],
  properties: {
    task: { type: 'integer' },
    adopted: { type: 'boolean', description: 'true iff gate.py adopt succeeded' },
    old_cost: { type: 'number' },
    new_cost: { type: ['number', 'null'] },
    gain: { type: 'number', description: 'points gained (0 if not adopted)' },
    rule: { type: 'string', description: 'one-sentence statement of the transform rule' },
    technique: { type: 'string', description: 'construction used (e.g. separable row x col, gather-to-K, matmul contraction)' },
    blocker: { type: 'string', description: 'why no improvement, if not adopted (e.g. infeasible: flood fill; current net already near floor)' },
  },
}

phase('Derive')
const results = await parallel(targets.map(t => () =>
  agent(`You are an expert ONNX golfer working on NeuroGolf 2026 task ${t.task} inside a shared multi-agent effort. Repo: ${ROOT} (run everything from there with python3).

THE GAME: build the CHEAPEST opset-10 ONNX net that byte-exactly reproduces this ARC task's transformation on every example (train+test+arc-gen, and Kaggle's hidden set). points = max(1, 25 - ln(cost)), cost = params + intermediate-tensor bytes. Our current net for task ${t.task} costs ${t.cost} (${t.points} pts). Every halving of cost ≈ +0.69 pts.

MANDATORY PROCESS (in order):
1. Read ${ROOT}/work/README.md (rules, gate protocol, footguns) and ${ROOT}/work/notes/techniques.md. Skim ${ROOT}/harness/playbook.md — it is the technique bible (separable row⊗col outputs, MatMul contractions, gather-to-small-K crops, fp16 interiors, variable-size-output masking, bbox recipes). grep ${ROOT}/work/notes/ for "task ${t.task}" and read any mined_*.md recipes mentioning it.${t.hint ? `\n   INTEL: ${t.hint}` : ''}
2. Understand the transform: load ${ROOT}/neurogolf-2026/task${String(t.task).padStart(3, '0')}.json (keys: train/test/arc-gen, each example {input, output} as 2-D color-int lists). Print several train examples side by side. Check the task${String(t.task).padStart(3, '0')} row of ${ROOT}/task_classification.csv.
3. Inspect our current net ${ROOT}/work/best/task${String(t.task).padStart(3, '0')}.onnx with python onnx: list ops, find which intermediate tensors dominate memory. If ${ROOT}/solved_specs/task${String(t.task).padStart(3, '0')}.json exists, read it.
4. Write the rule as a numpy transform(grid)->grid function and verify it on EVERY example in train+test+arc-gen (a 15-line loop). DO NOT write any ONNX until numpy passes 100%. If you cannot find an exact rule, or it needs flood-fill/connected-components/largest-rectangle (opset-10-infeasible), STOP and report blocker.
5. Build the minimal graph (onnx.helper directly, ir_version 10, input/output (1,10,30,30) float32). OPSET ≤14 IS CONFIRMED LEGAL (probe-verified on Kaggle today — see techniques.md): you may use float Equal, GreaterOrEqual/LessOrEqual, CumSum, ScatterND, Pad-11 dynamic pads, Clip-11 tensor bounds, Resize-11, GatherND, Trilu. Banned regardless: Loop/Scan/NonZero/Unique/Compress/Sequence*. Cost levers, in priority order: final node writes tensor named "output" (0 memory); work at KxK crop via Gather-to-small-K when content is small; separable per-row(1,C,30,1) ⊗ per-col(1,C,1,30) combined only in the final op; one MatMul contraction instead of full-grid pipelines; bool/fp16 interiors (NO fp16 Min/Max — local runtime cannot run them); constants as initializers (never Constant nodes); reuse one shared constant.
6. Gate it: python3 ${ROOT}/work/gate.py check ${t.task} /tmp/your_candidate.onnx → fix until ok+cheaper, then python3 ${ROOT}/work/gate.py adopt ${t.task} /tmp/your_candidate.onnx --tag derive. Iterate to push cost as low as you can while it still adopts.
7. SHARE: append exactly one line to ${ROOT}/work/notes/findings.md ("- (task ${t.task}) <reusable trick or blocker>"). Write ${ROOT}/work/notes/task${String(t.task).padStart(3, '0')}.md with: the rule, what you built, cost breakdown, dead ends. If you are NOT adopting, still write what you learned so the next agent doesn't repeat it.

HARD RULES: never fit train-only patterns (the hidden set punishes it — derive the actual rule); don't touch other tasks' files; work/best is read-only for you (the gate writes it); put scratch files in /tmp/derive${t.task}/. If our cost is already near the floor for this rule shape (e.g. same-size transform needs one full-grid intermediate ≈ 36k → 14.5 pts; ours is ${t.cost}), say so in blocker rather than forcing a sideways rebuild.`,
    { label: `derive:${t.task}`, phase: 'Derive', schema: RESULT })))

const ok = results.filter(Boolean)
const adopted = ok.filter(r => r.adopted)
log(`adopted ${adopted.length}/${targets.length}, est +${adopted.reduce((s, r) => s + (r.gain || 0), 0).toFixed(2)} pts`)
return {
  adopted: adopted.map(r => ({ task: r.task, gain: r.gain, technique: r.technique })),
  blocked: ok.filter(r => !r.adopted).map(r => ({ task: r.task, blocker: r.blocker })),
}
