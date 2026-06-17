"""Per-task trained-net solver (pilot for method B).

Trains a small fully-convolutional net to reproduce a same-size ARC
transformation EXACTLY, exports to opset-10 ONNX, and scores it with the
byte-exact scorer. A task is only "solved" if the net matches every example
(train+test+arc-gen) bit-for-bit after the >0 threshold.

Architecture: local 3x3 convs + a global-max context injection (broadcast) so
the net can use both neighborhood and whole-grid information, then a 1x1 head
to 10 logit channels. The grader thresholds logits at >0, so we train 10
independent BCE heads against the one-hot target (empty cells -> all channels 0).
"""

from __future__ import annotations

import io
import json
import math
import pathlib
import sys

import numpy as np
import onnx
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import scorer  # noqa: E402

TASK_DIR = ROOT / "neurogolf-2026"
CH, H, W = 10, 30, 30
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_task(n):
    with open(TASK_DIR / f"task{n:03d}.json") as f:
        return json.load(f)


def dims(g):
    return (len(g), len(g[0]) if g else 0)


def same_size(task):
    exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
    return all(dims(e["input"]) == dims(e["output"]) for e in exs) and len(exs) > 0


def encode(grid):
    a = np.zeros((CH, H, W), dtype=np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            a[v, r, c] = 1.0
    return a


class ARCNet(nn.Module):
    """Local conv stack + a zeroable global-max branch (alpha starts at 0, so the
    net begins as purely local and only uses global context if it helps)."""

    def __init__(self, c=32):
        super().__init__()
        self.c1 = nn.Conv2d(CH, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.c3 = nn.Conv2d(c, c, 3, padding=1)
        self.gproj = nn.Conv2d(c, c, 1)               # projects global-max context
        self.alpha = nn.Parameter(torch.zeros(1))     # gate, init 0 -> starts local
        self.head = nn.Conv2d(c, CH, 1)

    def forward(self, x):
        h = torch.relu(self.c1(x))
        h = torch.relu(self.c2(h))
        g = self.gproj(h.amax(dim=(2, 3), keepdim=True))   # (B,c,1,1) global context
        h = torch.relu(self.c3(h) + self.alpha * g)        # gated global injection
        return self.head(h)                                # raw logits (B,10,30,30)


def _tensors(examples):
    X = np.stack([encode(e["input"]) for e in examples])
    Y = np.stack([encode(e["output"]) for e in examples])
    return torch.from_numpy(X), torch.from_numpy(Y)


def exact_match(model, X, Y):
    """Fraction of examples matched exactly (>0 threshold == one-hot)."""
    model.eval()
    with torch.no_grad():
        pred = (model(X.to(DEVICE)) > 0.0).float().cpu()
    per_ex = (pred == Y.cpu()).reshape(len(X), -1).all(dim=1)
    return per_ex.float().mean().item(), per_ex


def _hinge(logits, Y, pos_w):
    """Margin loss that directly targets the >0 decision (exact when separable).

    Want logit>0 where target=1, logit<0 where target=0, with margin 1.
    Positive cells upweighted (they are rare relative to empty cells).
    """
    tpm = 2.0 * Y - 1.0                       # +/-1
    w = torch.where(Y > 0.5, pos_w, torch.ones_like(Y))
    return (w * torch.relu(1.0 - tpm * logits)).mean()


def train_task(n, c=32, epochs=2500, fit_cap=96, seed=0):
    task = load_task(n)
    if not same_size(task):
        return {"task": n, "skip": "not same-size"}
    torch.manual_seed(seed)
    all_ex = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
    fit_ex = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])[:fit_cap]
    Xf, Yf = _tensors(fit_ex)
    Xa, Ya = _tensors(all_ex)
    Xf, Yf = Xf.to(DEVICE), Yf.to(DEVICE)

    model = ARCNet(c).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_w = torch.tensor(8.0, device=DEVICE)

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = _hinge(model(Xf), Yf, pos_w)
        loss.backward()
        opt.step()
        sched.step()
        if ep % 25 == 24:
            fit_frac, _ = exact_match(model, Xf, Yf)
            if fit_frac >= 1.0 and exact_match(model, Xa, Ya)[0] >= 1.0:
                break

    frac_all, _ = exact_match(model, Xa, Ya)
    if frac_all < 1.0:
        return {"task": n, "exact_frac": round(frac_all, 4), "solved": False, "c": c}

    # Export to opset-10 ONNX and score byte-exactly.
    model_cpu = model.to("cpu").eval()
    dummy = torch.zeros(1, CH, H, W)
    buf = io.BytesIO()
    torch.onnx.export(model_cpu, (dummy,), buf, input_names=["input"],
                      output_names=["output"], opset_version=10, dynamic_axes=None)
    m = onnx.load_model_from_string(buf.getvalue())
    m.ir_version = 10
    res = scorer.evaluate(m, task, run_examples=True)
    return {"task": n, "solved": bool(res.get("ready")), "exact_frac": 1.0,
            "params": res.get("params"), "memory": res.get("memory"),
            "cost": res.get("cost"), "points": res.get("points"),
            "error": res.get("error"), "c": c, "onnx": m if res.get("ready") else None}


def points(cost):
    return max(1.0, 25.0 - math.log(cost)) if cost and cost > 0 else 25.0


if __name__ == "__main__":
    # Pilot: sample same-size tasks, report exact-match coverage + costs.
    nums = sorted(int(p.stem[4:]) for p in TASK_DIR.glob("task*.json"))
    same = [n for n in nums if same_size(load_task(n))]
    sample = same[:: max(1, len(same) // 40)][:40]
    print(f"device={DEVICE}  same-size tasks={len(same)}  piloting {len(sample)}")
    solved = []
    for i, n in enumerate(sample, 1):
        r = train_task(n)
        tag = "SOLVED" if r.get("solved") else ("ready-fail" if r.get("exact_frac") == 1.0
              else f"frac={r.get('exact_frac')}")
        extra = f" cost={r.get('cost')} pts={r.get('points'):.2f}" if r.get("solved") else ""
        print(f"  [{i:2d}/{len(sample)}] task{n:03d}: {tag}{extra}", flush=True)
        if r.get("solved"):
            solved.append(r)
    print("\n==================== PILOT SUMMARY ====================")
    print(f"  same-size tasks piloted : {len(sample)}")
    print(f"  solved exactly (net)    : {len(solved)}  ({100*len(solved)/len(sample):.0f}%)")
    if solved:
        costs = [r["cost"] for r in solved]
        pts = [r["points"] for r in solved]
        print(f"  cost   : min {min(costs)}  med {sorted(costs)[len(costs)//2]}  max {max(costs)}")
        print(f"  points : avg {sum(pts)/len(pts):.2f}  (range {min(pts):.1f}-{max(pts):.1f})")
        proj = 100 * len(solved) / len(sample)  # %
        print(f"  if this rate holds on 262 same-size -> ~{int(2.62*proj)} tasks @ avg "
              f"{sum(pts)/len(pts):.1f} = ~{int(2.62*proj*sum(pts)/len(pts))} pts from same-size alone")
