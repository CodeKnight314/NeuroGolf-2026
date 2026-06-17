"""NeuroGolf Lab -- local web GUI for hand-building & validating ARC ONNX nets.

Run:
    python3 lab/app.py            # then open http://localhost:8000

Backend responsibilities:
  * serve the static single-page UI
  * expose the opset-10 op registry (ops.json)
  * serve task examples from ../neurogolf-2026/taskNNN.json
  * compile a graph spec -> ONNX and score it byte-exactly (scorer.py)
  * run / validate against the real ARC-AGI + arc-gen benchmark on disk
  * export the .onnx file and save/load projects

All correctness/scoring goes through compiler.py + scorer.py, which mirror the
official neurogolf_utils validator.
"""

from __future__ import annotations

import csv
import io
import json
import pathlib
import sys
import zipfile

import onnx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from flask import Flask, jsonify, request, send_file, send_from_directory

import compiler
import scorer
import score_dist

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
TASK_DIR = ROOT / "neurogolf-2026"
SOLVED_SPEC_DIR = ROOT / "solved_specs"
SOLVED_ONNX_DIR = ROOT / "solved_onnx"
SCOREBOARD_PATH = ROOT / "scoreboard.csv"
CLASSIFICATION_PATH = ROOT / "task_classification.csv"
PROJECT_DIR = HERE / "projects"
PROJECT_DIR.mkdir(exist_ok=True)
NOTES_DIR = HERE / "notes"
NOTES_DIR.mkdir(exist_ok=True)

# default / max number of arc-gen ("Extra") examples returned per task. The full
# count is always reported separately as `arcgen_total`.
ARCGEN_DEFAULT = 50
ARCGEN_MAX = 200

app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------
def _task_path(n):
    return TASK_DIR / f"task{int(n):03d}.json"


def _load_task(n):
    p = _task_path(n)
    if not p.is_file():
        return None
    with open(p) as f:
        return json.load(f)


def _list_task_ids():
    ids = []
    for p in sorted(TASK_DIR.glob("task*.json")):
        try:
            ids.append(int(p.stem.replace("task", "")))
        except ValueError:
            continue
    return ids


_SCOREBOARD_CACHE = None
_SCOREBOARD_MTIME = None
_CLASSIFICATION_CACHE = None


def _scoreboard_rows():
    """Per-task rows from scoreboard.csv (build_final output), if present."""
    global _SCOREBOARD_CACHE, _SCOREBOARD_MTIME
    mtime = SCOREBOARD_PATH.stat().st_mtime if SCOREBOARD_PATH.is_file() else None
    if _SCOREBOARD_CACHE is not None and mtime == _SCOREBOARD_MTIME:
        return _SCOREBOARD_CACHE
    rows = {}
    if SCOREBOARD_PATH.is_file():
        for row in csv.DictReader(open(SCOREBOARD_PATH)):
            try:
                rows[int(row["task"])] = row
            except (KeyError, ValueError):
                continue
    _SCOREBOARD_CACHE = rows
    _SCOREBOARD_MTIME = mtime
    return rows


def _classification():
    global _CLASSIFICATION_CACHE
    if _CLASSIFICATION_CACHE is None:
        _CLASSIFICATION_CACHE = score_dist.load_classification(CLASSIFICATION_PATH)
    return _CLASSIFICATION_CACHE


def _dashboard_records():
    return score_dist.records_from_scoreboard(
        score_dist.load_scoreboard(SCOREBOARD_PATH),
    )


def _dashboard_payload():
    records = _dashboard_records()
    return score_dist.build_dashboard_payload(
        records,
        classification=_classification(),
        all_task_ids=_list_task_ids(),
    )


def _established_meta(n):
    """Whether we have a shipped solution on disk for this task (+ scoreboard stats)."""
    n = int(n)
    has_spec = (SOLVED_SPEC_DIR / f"task{n:03d}.json").is_file()
    has_onnx = (SOLVED_ONNX_DIR / f"task{n:03d}.onnx").is_file()
    sb = _scoreboard_rows().get(n, {})
    cost = sb.get("cost")
    points = sb.get("points")
    return {
        "has_spec": has_spec,
        "has_onnx": has_onnx,
        "source": "spec" if has_spec else ("onnx" if has_onnx else None),
        "scoreboard_ready": sb.get("ready") == "True",
        "cost": int(cost) if cost not in (None, "") else None,
        "points": float(points) if points not in (None, "") else None,
        "src": sb.get("src"),
    }


def _load_established_spec(n):
    """Graph spec from solved_specs/ (same shape the editor uses)."""
    p = SOLVED_SPEC_DIR / f"task{n:03d}.json"
    if not p.is_file():
        return None
    with open(p) as f:
        spec = json.load(f)
    spec["task"] = int(n)
    spec.setdefault("positions", {})
    return spec


def _resolve_model(spec, task_n, use_established=False):
    """Compile the editor spec, or load the established solve for this task."""
    if use_established:
        established = _load_established_spec(task_n)
        if established is not None:
            return _compile_or_error(established)
        onnx_path = SOLVED_ONNX_DIR / f"task{int(task_n):03d}.onnx"
        if onnx_path.is_file():
            try:
                return onnx.load(str(onnx_path)), None
            except Exception as e:  # noqa: BLE001
                return None, f"load established onnx: {e}"
        return None, f"no established solution for task{int(task_n):03d}"
    return _compile_or_error(spec)


# ---------------------------------------------------------------------------
# Pages & static
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(str(HERE / "static"), "index.html")


@app.route("/dashboard")
def dashboard_page():
    return send_from_directory(str(HERE / "static"), "dashboard.html")


@app.route("/api/ops")
def api_ops():
    return jsonify(compiler.REGISTRY)


@app.route("/api/dashboard")
def api_dashboard():
    """Bucketed score distribution + per-task classification (scoreboard.csv)."""
    if not SCOREBOARD_PATH.is_file():
        return jsonify({
            "error": "scoreboard.csv missing — run build_final.py first",
            "summary": None,
        }), 404
    payload = _dashboard_payload()
    payload["scoreboard_mtime"] = SCOREBOARD_PATH.stat().st_mtime
    return jsonify(payload)


@app.route("/api/dashboard/task/<int:n>")
def api_dashboard_task(n):
    """One task: scoreboard row, classification, established artifact meta."""
    sb = _scoreboard_rows().get(n, {})
    cls = _classification().get(n, {})
    meta = _established_meta(n)
    out = {
        "task": n,
        "scoreboard": {
            "ready": sb.get("ready") == "True",
            "src": sb.get("src"),
            "cost": int(sb["cost"]) if sb.get("cost") not in (None, "") else None,
            "points": float(sb["points"]) if sb.get("points") not in (None, "") else None,
            "agi_pass": int(sb.get("agi_pass") or 0),
            "agi_tot": int(sb.get("agi_tot") or 0),
            "gen_pass": int(sb.get("gen_pass") or 0),
            "gen_tot": int(sb.get("gen_tot") or 0),
        } if sb else None,
        "classification": cls or None,
        "established": meta,
    }
    t = _load_task(n)
    if t is not None:
        out["counts"] = {
            "train": len(t.get("train", [])),
            "test": len(t.get("test", [])),
            "arcgen": len(t.get("arc-gen", [])),
        }
    return jsonify(out)


@app.route("/api/tasks")
def api_tasks():
    out = []
    for n in _list_task_ids():
        t = _load_task(n)
        if t is None:
            continue
        meta = _established_meta(n)
        out.append({
            "id": n,
            "train": len(t.get("train", [])),
            "test": len(t.get("test", [])),
            "arcgen": len(t.get("arc-gen", [])),
            "established": meta["source"] is not None,
            "established_cost": meta.get("cost"),
        })
    return jsonify(out)


@app.route("/api/task/<int:n>")
def api_task(n):
    t = _load_task(n)
    if t is None:
        return jsonify({"error": f"task{n:03d} not found"}), 404
    arcgen = t.get("arc-gen", [])
    # Optional ?arcgen=N controls how many arc-gen examples to return (the UI
    # uses this so you can browse more than a handful). Clamped for payload sanity.
    try:
        limit = int(request.args.get("arcgen", ARCGEN_DEFAULT))
    except (TypeError, ValueError):
        limit = ARCGEN_DEFAULT
    limit = max(1, min(limit, ARCGEN_MAX))
    meta = _established_meta(n)
    payload = {
        "id": n,
        "train": t.get("train", []),
        "test": t.get("test", []),
        "arcgen": arcgen[:limit],
        "arcgen_total": len(arcgen),
        "established": meta,
    }
    if meta["has_spec"]:
        payload["established_spec"] = _load_established_spec(n)
    return jsonify(payload)


# ---------------------------------------------------------------------------
# Compile / run / validate
# ---------------------------------------------------------------------------
def _compile_or_error(spec):
    """Returns (model, None) or (None, error_message)."""
    try:
        return compiler.compile_graph(spec), None
    except compiler.CompileError as e:
        return None, str(e)
    except Exception as e:  # noqa: BLE001
        return None, f"Unexpected compile error: {e}"


@app.route("/api/compile", methods=["POST"])
def api_compile():
    spec = (request.get_json(silent=True) or {}).get("spec", {})
    model, err = _compile_or_error(spec)
    if err:
        return jsonify({"ok": False, "error": err})
    res = scorer.evaluate(model, {"train": [], "test": [], "arc-gen": []}, run_examples=False)
    res["ok"] = res["ok"]
    return jsonify(res)


@app.route("/api/run", methods=["POST"])
def api_run():
    body = request.get_json(silent=True) or {}
    spec = body.get("spec", {})
    task_n = body.get("task")
    which = body.get("which", "train")
    index = int(body.get("index", 0))
    use_established = bool(body.get("use_established"))
    model, err = _resolve_model(spec, task_n, use_established=use_established)
    if err:
        return jsonify({"ok": False, "error": err})
    t = _load_task(task_n)
    if t is None:
        return jsonify({"ok": False, "error": f"task {task_n} not found"})
    key = {"train": "train", "test": "test", "extra": "arc-gen", "arcgen": "arc-gen"}.get(which, "train")
    examples = t.get(key, [])
    if index < 0 or index >= len(examples):
        return jsonify({"ok": False, "error": f"example index {index} out of range"})
    ex = examples[index]
    try:
        predicted = scorer.run_single(model, ex["input"])
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": f"run failed: {e}"})
    return jsonify({
        "ok": True,
        "input": ex["input"],
        "expected": ex["output"],
        "predicted": predicted,
        "match": predicted == ex["output"],
    })


@app.route("/api/validate", methods=["POST"])
def api_validate():
    body = request.get_json(silent=True) or {}
    spec = body.get("spec", {})
    task_n = body.get("task")
    use_established = bool(body.get("use_established"))
    model, err = _resolve_model(spec, task_n, use_established=use_established)
    if err:
        return jsonify({"ok": False, "error": err})
    t = _load_task(task_n)
    if t is None:
        return jsonify({"ok": False, "error": f"task {task_n} not found"})
    res = scorer.evaluate(model, t, run_examples=True)
    if use_established:
        res["established"] = True
    return jsonify(res)


@app.route("/api/export", methods=["POST"])
def api_export():
    body = request.get_json(silent=True) or {}
    spec = body.get("spec", {})
    task_n = body.get("task", 0)
    use_established = bool(body.get("use_established"))
    model, err = _resolve_model(spec, task_n, use_established=use_established)
    if err or model is None:
        return jsonify({"ok": False, "error": err or "compile failed"}), 400
    try:
        data = model.SerializeToString()
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 400
    name = f"task{int(task_n):03d}.onnx"
    return send_file(io.BytesIO(data), mimetype="application/octet-stream",
                     as_attachment=True, download_name=name)


# ---------------------------------------------------------------------------
# Projects (saved graph specs)
# ---------------------------------------------------------------------------
def _safe_project_name(name):
    keep = "".join(c for c in str(name) if c.isalnum() or c in "-_")
    return keep or "untitled"


def _list_projects():
    out = []
    for p in sorted(PROJECT_DIR.glob("*.json")):
        try:
            with open(p) as f:
                data = json.load(f)
            out.append({"name": p.stem, "task": data.get("task")})
        except (OSError, json.JSONDecodeError):
            continue
    return out


@app.route("/api/projects")
def api_projects():
    return jsonify(_list_projects())


@app.route("/api/project/<name>")
def api_project_get(name):
    p = PROJECT_DIR / f"{_safe_project_name(name)}.json"
    if not p.is_file():
        return jsonify({"error": "not found"}), 404
    with open(p) as f:
        return jsonify(json.load(f))


@app.route("/api/project/save", methods=["POST"])
def api_project_save():
    body = request.get_json(silent=True) or {}
    name = _safe_project_name(body.get("name", "untitled"))
    spec = body.get("spec", {})
    spec.setdefault("task", body.get("task"))
    with open(PROJECT_DIR / f"{name}.json", "w") as f:
        json.dump(spec, f, indent=2)
    return jsonify({"ok": True, "name": name, "projects": _list_projects()})


@app.route("/api/project/delete", methods=["POST"])
def api_project_delete():
    body = request.get_json(silent=True) or {}
    p = PROJECT_DIR / f"{_safe_project_name(body.get('name', ''))}.json"
    if p.is_file():
        p.unlink()
    return jsonify({"ok": True, "projects": _list_projects()})


# ---------------------------------------------------------------------------
# Per-task solve notes (free-text, saved to disk as notes/taskNNN.md)
# ---------------------------------------------------------------------------
def _notes_path(n):
    return NOTES_DIR / f"task{int(n):03d}.md"


@app.route("/api/notes/<int:n>")
def api_notes_get(n):
    p = _notes_path(n)
    text = ""
    if p.is_file():
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            text = ""
    return jsonify({"task": n, "text": text})


@app.route("/api/notes/save", methods=["POST"])
def api_notes_save():
    body = request.get_json(silent=True) or {}
    task_n = body.get("task")
    text = body.get("text", "")
    if task_n is None:
        return jsonify({"ok": False, "error": "missing task"}), 400
    try:
        n = int(task_n)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "bad task"}), 400
    p = _notes_path(n)
    try:
        if str(text) == "":
            # empty note -> remove the file so notes/ stays tidy
            if p.is_file():
                p.unlink()
        else:
            p.write_text(str(text), encoding="utf-8")
    except OSError as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": True, "task": n})


# ---------------------------------------------------------------------------
# Export all saved projects as a submission.zip (one .onnx per task)
# ---------------------------------------------------------------------------
def _evaluate_saved_projects():
    """Validate every saved project against its task's full benchmark.

    Returns (entries, best) where:
      entries = per-project dicts {name, task, ready, params, memory, cost, points, error}
      best    = {task_num: {"name","model","cost","points"}} keeping the lowest-cost
                READY project per task (one .onnx per task in a submission).
    """
    entries, best = [], {}
    for p in sorted(PROJECT_DIR.glob("*.json")):
        try:
            with open(p) as f:
                spec = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            entries.append({"name": p.stem, "task": None, "ready": False,
                            "error": f"unreadable: {e}"})
            continue
        task_n = spec.get("task")
        model, err = _compile_or_error(spec)
        if err or model is None:
            entries.append({"name": p.stem, "task": task_n, "ready": False,
                            "error": err or "compile failed"})
            continue
        t = _load_task(task_n)
        if t is None:
            entries.append({"name": p.stem, "task": task_n, "ready": False,
                            "error": f"task {task_n} not found"})
            continue
        res = scorer.evaluate(model, t, run_examples=True)
        entries.append({
            "name": p.stem, "task": task_n, "ready": bool(res.get("ready")),
            "params": res.get("params"), "memory": res.get("memory"),
            "cost": res.get("cost"), "points": res.get("points"),
            "error": res.get("error"),
        })
        if res.get("ready") and task_n is not None and res.get("cost") is not None:
            cur = best.get(task_n)
            if cur is None or res["cost"] < cur["cost"]:
                best[task_n] = {"name": p.stem, "model": model,
                                "cost": res["cost"], "points": res.get("points", 0.0)}
    return entries, best


@app.route("/api/export_all/manifest")
def api_export_all_manifest():
    entries, best = _evaluate_saved_projects()
    included = sorted(best.keys())
    return jsonify({
        "projects": entries,
        "included": [{"task": t, "name": best[t]["name"], "cost": best[t]["cost"],
                      "points": best[t]["points"]} for t in included],
        "task_count": len(included),
        "total_points": sum(best[t]["points"] for t in included),
        "skipped": [e for e in entries if not e.get("ready")],
    })


@app.route("/api/export_all")
def api_export_all():
    _, best = _evaluate_saved_projects()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for task_n in sorted(best):
            zf.writestr(f"task{int(task_n):03d}.onnx",
                        best[task_n]["model"].SerializeToString())
    buf.seek(0)
    return send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name="submission.zip")


if __name__ == "__main__":
    print("NeuroGolf Lab -> http://localhost:8000")
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=False)
