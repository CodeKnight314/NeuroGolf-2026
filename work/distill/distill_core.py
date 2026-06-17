"""Train-distill-prune core for NeuroGolf.

Hypothesis: many expensive hand-built solutions are local convolutions in disguise.
A Conv is translation-equivariant, so one learned kernel applies at every grid size
(the grader zero-pads all grids to 1x10x30x30) -- giving arc-gen/hidden-set
generalization for free IF the rule really is a stack of local convolutions.

Pipeline per task:
  1. load all examples, encode to padded (1,10,30,30) one-hot (mirrors the grader)
  2. train a small Conv stack with a margin-hinge loss matching the >0 threshold
  3. prune near-zero weights while training-exact
  4. emit ONNX: Conv stack -> Greater(.,0) -> bool 'output'
  5. score with lab/scorer.evaluate -> ready (all examples exact) + cost

Deterministic. The agent (mimo) only chooses architecture and reacts to failures;
the training is cheap CPU compute we can run at scale.
"""
import os, sys, json, math, argparse, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in ("lab", "src", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import time                       # noqa: E402
import torch                       # noqa: E402
import torch.nn as nn             # noqa: E402
torch.set_num_threads(int(os.environ.get("DISTILL_THREADS", "4")))
import onnx                        # noqa: E402
from onnx import helper, TensorProto  # noqa: E402
import scorer as S                 # noqa: E402  (lab/scorer.py)

C, H, W = 10, 30, 30
TASK_DIR = ROOT / "neurogolf-2026"


def load_task(n):
    return json.load(open(TASK_DIR / f"task{n:03d}.json"))


def to_onehot(grid):
    a = np.zeros((C, H, W), dtype=np.float32)
    for r, row in enumerate(grid):
        for c, color in enumerate(row):
            a[color, r, c] = 1.0
    return a


def tensors(task, subset=None):
    """Return (X, Y, n). If subset is set, take train+test first then fill up to
    `subset` arc-gen examples — train on few, verify exactness on all separately."""
    base = task.get("train", []) + task.get("test", [])
    gen = task.get("arc-gen", [])
    exs = base + gen
    exs = [e for e in exs if max(len(e["input"]), len(e["input"][0])) <= 30
           and max(len(e["output"]), len(e["output"][0])) <= 30]
    if subset is not None:
        keepbase = [e for e in base if max(len(e["input"]), len(e["input"][0])) <= 30]
        extra = [e for e in gen if max(len(e["input"]), len(e["input"][0])) <= 30]
        exs = keepbase + extra[: max(0, subset - len(keepbase))]
    X = np.stack([to_onehot(e["input"]) for e in exs])
    Y = np.stack([to_onehot(e["output"]) for e in exs])
    return torch.from_numpy(X), torch.from_numpy(Y), len(exs)


class ConvStack(nn.Module):
    def __init__(self, layers, hidden, kernel):
        super().__init__()
        p = kernel // 2
        mods, cin = [], C
        for i in range(layers):
            cout = C if i == layers - 1 else hidden
            mods.append(nn.Conv2d(cin, cout, kernel, padding=p))
            if i != layers - 1:
                mods.append(nn.ReLU())
            cin = cout
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


def margin_loss(logits, Y, margin):
    # want logit>0 where Y==1, logit<0 where Y==0; push past +-margin.
    # Average pos and neg terms SEPARATELY: the grid is ~97% zeros (padding + the
    # nine zero channels per one-hot cell), so a combined mean collapses to
    # "all-negative". Separate means balance the two classes.
    # Pure elementwise (no boolean indexing -> ~30x faster under autograd).
    pos = (torch.relu(margin - logits) * Y).sum() / Y.sum().clamp(min=1.0)
    neg = (torch.relu(margin + logits) * (1.0 - Y)).sum() / (1.0 - Y).sum().clamp(min=1.0)
    return pos + neg


def exact_frac(logits, Y):
    pred = (logits > 0).float()
    per_ex = (pred == Y).reshape(Y.shape[0], -1).all(dim=1)
    return per_ex.float().mean().item(), per_ex


def train(model, X, Y, epochs, lr, l1, margin, max_seconds=120):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    t0 = time.time()
    for ep in range(epochs):
        if time.time() - t0 > max_seconds:
            break
        opt.zero_grad()
        logits = model(X)
        loss = margin_loss(logits, Y, margin)
        if l1:
            loss = loss + l1 * sum(p.abs().sum() for n, p in model.named_parameters()
                                   if "weight" in n)
        loss.backward()
        opt.step()
        if ep % 50 == 0 or ep == epochs - 1:
            with torch.no_grad():
                fr, _ = exact_frac(model(X), Y)
            if best is None or fr > best:
                best = fr
            if os.environ.get("DISTILL_VERBOSE"):
                print(f"  ep{ep} loss={loss.item():.4f} exact={fr:.3f}", file=sys.stderr, flush=True)
            if fr >= 1.0:
                return fr, ep
    with torch.no_grad():
        fr, _ = exact_frac(model(X), Y)
    return fr, epochs


def prune(model, X, Y, frac_target=1.0):
    """Zero the smallest-magnitude weights while training stays exact."""
    with torch.no_grad():
        ws = [p for n, p in model.named_parameters() if "weight" in n]
        allw = torch.cat([w.abs().flatten() for w in ws])
        if allw.numel() == 0:
            return 0
        order = torch.sort(allw).values
        lo, hi, best_thr = 0, order.numel() - 1, 0.0
        base_state = [w.clone() for w in ws]
        while lo <= hi:
            mid = (lo + hi) // 2
            thr = order[mid].item()
            for w, b in zip(ws, base_state):
                w.copy_(b)
                w[w.abs() <= thr] = 0.0
            fr, _ = exact_frac(model(X), Y)
            if fr >= frac_target:
                best_thr = thr; lo = mid + 1
            else:
                hi = mid - 1
        for w, b in zip(ws, base_state):
            w.copy_(b)
            w[w.abs() <= best_thr] = 0.0
        nz = int(sum((w != 0).sum().item() for w in ws))
        return nz


def build_onnx(model):
    nodes, inits = [], []
    convs = [m for m in model.net if isinstance(m, nn.Conv2d)]
    relus = [isinstance(m, nn.ReLU) for m in model.net]
    cur = "input"
    li = 0
    for i, m in enumerate(model.net):
        if isinstance(m, nn.Conv2d):
            w = m.weight.detach().numpy().astype(np.float32)
            b = m.bias.detach().numpy().astype(np.float32)
            k = m.kernel_size[0]; p = m.padding[0]
            wn, bn, out = f"W{li}", f"b{li}", f"h{li}"
            inits.append(helper.make_tensor(wn, TensorProto.FLOAT, w.shape, w.flatten()))
            inits.append(helper.make_tensor(bn, TensorProto.FLOAT, b.shape, b.flatten()))
            nodes.append(helper.make_node(
                "Conv", [cur, wn, bn], [out], kernel_shape=[k, k],
                pads=[p, p, p, p], strides=[1, 1], dilations=[1, 1], group=1))
            cur = out; li += 1
        elif isinstance(m, nn.ReLU):
            out = f"r{i}"
            nodes.append(helper.make_node("Relu", [cur], [out]))
            cur = out
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    inits.append(zero)
    nodes.append(helper.make_node("Greater", [cur, "zero"], ["output"]))
    g = helper.make_graph(
        nodes, "distill", inits=None,
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, C, H, W])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.BOOL, [1, C, H, W])])
    g.initializer.extend(inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    return m


def distill(n, layers=1, hidden=16, kernel=3, epochs=1500, lr=0.01, l1=1e-4,
            margin=0.5, seed=0, current_cost=None, verbose=True,
            train_subset=48, max_seconds=120):
    torch.manual_seed(seed); np.random.seed(seed)
    task = load_task(n)
    Xtr, Ytr, ntr = tensors(task, subset=train_subset)   # train on few
    model = ConvStack(layers, hidden, kernel)
    fr, ep = train(model, Xtr, Ytr, epochs, lr, l1, margin, max_seconds=max_seconds)
    res = {"task": n, "layers": layers, "hidden": hidden, "kernel": kernel,
           "train_n": ntr, "train_exact_frac": round(fr, 4), "epochs_used": ep}
    if fr < 1.0:
        res.update({"ready": False, "reason": "not training-exact", "cost": None})
        if verbose:
            print(json.dumps(res))
        return res
    nz = prune(model, Xtr, Ytr)
    res["nonzero_weights"] = nz
    onnx_model = build_onnx(model)
    ev = S.evaluate(onnx_model, task, run_examples=True)
    res.update({"ready": ev["ready"], "cost": ev["cost"], "points": ev.get("points"),
                "params": ev["params"], "memory": ev["memory"], "error": ev["error"],
                "arc_gen_wrong": (ev.get("arc_gen") or {}).get("wrong")})
    if ev["ready"] and current_cost:
        res["delta_cost"] = current_cost - ev["cost"]
        res["beats_current"] = ev["cost"] < current_cost
    if ev["ready"]:
        outp = ROOT / "work" / "distill" / f"task{n:03d}.distilled.onnx"
        onnx.save(onnx_model, str(outp))
        res["onnx"] = str(outp)
    if verbose:
        print(json.dumps(res))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", type=int)
    ap.add_argument("--current-cost", type=float, default=None)
    ap.add_argument("--sweep", action="store_true", help="try a few architectures")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1500)
    a = ap.parse_args()
    if a.sweep:
        archs = [(1, 0, 3), (1, 0, 5), (1, 0, 7), (2, 16, 3), (2, 24, 5), (3, 24, 3), (3, 32, 5)]
        best = None
        for L, Hd, K in archs:
            r = distill(a.task, layers=L, hidden=max(Hd, C), kernel=K, epochs=a.epochs,
                        current_cost=a.current_cost, verbose=True)
            if r.get("ready") and (best is None or r["cost"] < best["cost"]):
                best = r
        print("BEST:", json.dumps(best) if best else "none exact")
    else:
        distill(a.task, layers=a.layers, hidden=a.hidden, kernel=a.kernel,
                epochs=a.epochs, current_cost=a.current_cost)
