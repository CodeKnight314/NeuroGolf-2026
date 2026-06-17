"""Golf one work/best net with the token-free rewrite search, adopt via gate if cheaper.

  python work/golf_one.py <task_num> [--seconds 90] [--no-crop]
"""
import sys, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab", "work"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)
import onnx                      # noqa: E402
from golf_search import golf_search  # noqa: E402
import gate                      # noqa: E402


def _record_dry(n):
    # adopted passes are recorded by the gate hook; only dry ones need us
    try:
        import scheduler
        scheduler.record(n, dry=True, tag="golfsearch")
    except Exception:  # noqa: BLE001
        pass


def main():
    n = int(sys.argv[1])
    secs = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 90.0
    allow_crop = "--no-crop" not in sys.argv
    if n in gate.LOCAL_UNEVALUABLE:
        print(f"task{n:03d}: locally unevaluable, skip")
        return
    p = ROOT / "work" / "best" / f"task{n:03d}.onnx"
    model = onnx.load(str(p))
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    res = golf_search(model, task, time_budget_s=secs, allow_crop=allow_crop)
    if not res.get("improved") or res.get("model") is None:
        print(f"task{n:03d}: no improvement (cost {res.get('start_cost')})")
        _record_dry(n)
        return
    out = ROOT / "work" / "candidates" / f"task{n:03d}.golfsearch.onnx"
    onnx.save(res["model"], str(out))
    v = gate.adopt(n, str(out), tag="golfsearch" + ("" if allow_crop else "-nocrop"))
    print(f"task{n:03d}: {res['start_cost']} -> {res['cost']} "
          f"[{','.join(res['applied'])}] adopt={v.get('adopted')} gain={v.get('gain')}")
    if not v.get("adopted"):
        _record_dry(n)
    out.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
