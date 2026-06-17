/* NeuroGolf Lab -- app.js
 * Defines window.Lab (shared state + helpers) and bootstraps the UI on
 * DOMContentLoaded: fetches the op registry + task list, builds the ADD NODE
 * palette, wires header buttons + view toggles + PROJECT controls.
 *
 * Plain <script> tag. No modules. Talks to render.js / editor.js via globals
 * (TaskBrowser / Examples / Editor / Inspector) and to the backend via Lab.api.
 */
(function () {
  "use strict";

  // ARC palette index -> "r,g,b" (rendering lives in render.js/editor.js but we
  // expose it here so every module shares one source of truth).
  var PALETTE = [
    [0, 0, 0],        // 0
    [30, 147, 255],   // 1
    [250, 61, 49],    // 2
    [78, 204, 48],    // 3
    [255, 221, 0],    // 4
    [153, 153, 153],  // 5
    [229, 59, 163],   // 6
    [255, 133, 28],   // 7
    [136, 216, 241],  // 8
    [147, 17, 49],    // 9
    [240, 240, 240],  // 10 -- empty / "no color"
    [146, 117, 86]    // 11 -- error: multi-color cell
  ];

  var Lab = {
    // --- from /api/ops ---
    ops: [],            // array of op definitions
    opMap: {},          // opName -> opDef
    dtypes: [],         // [{name,value}]
    special: {},        // {input,output,constant}

    // --- from /api/tasks ---
    tasks: [],          // [{id,train,test,arcgen}]

    // --- current selection / data ---
    currentTask: null,  // int
    taskData: null,     // {id,train,test,arcgen,arcgen_total,established,...}
    established: null,  // meta from /api/task/<n> (solved_specs / solved_onnx)
    useEstablished: false,  // run/validate the shipped solve, not the skeleton
    view: "train",      // "train" | "test" | "extra"
    arcgenCount: 50,    // how many arc-gen ("Extra") examples to fetch/show

    // --- graph spec the editor builds ---
    spec: { task: null, nodes: [], positions: {} },
    selectedNodeId: null,
    lastScore: null,

    // shared constants
    PALETTE: PALETTE,

    // ------------------------------------------------------------------
    // fetch helper: GET when body is null/undefined, else POST JSON.
    // Returns the parsed JSON. (/api/export is handled separately as a blob.)
    // ------------------------------------------------------------------
    api: function (path, body) {
      var opts;
      if (body === null || body === undefined) {
        opts = { method: "GET" };
      } else {
        opts = {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body)
        };
      }
      return fetch(path, opts).then(function (resp) {
        return resp.json();
      });
    },

    // ------------------------------------------------------------------
    // unique id like "conv_3" -- guaranteed not to collide with any existing
    // node id in the current spec.
    // ------------------------------------------------------------------
    uid: function (prefix) {
      var p = String(prefix || "n").toLowerCase().replace(/[^a-z0-9]+/g, "");
      if (!p) p = "n";
      var used = {};
      var nodes = (Lab.spec && Lab.spec.nodes) || [];
      for (var i = 0; i < nodes.length; i++) used[nodes[i].id] = true;
      var k = 1;
      var id = p + "_" + k;
      while (used[id]) {
        k += 1;
        id = p + "_" + k;
      }
      return id;
    },

    // ------------------------------------------------------------------
    // reset spec to a fresh Input('in') -> Output('out') skeleton.
    // ------------------------------------------------------------------
    newSpec: function (taskNum) {
      Lab.spec = {
        task: (taskNum === undefined || taskNum === null) ? Lab.currentTask : taskNum,
        nodes: [
          { id: "in", kind: "input" },
          { id: "out", kind: "output", inputs: [] }
        ],
        positions: {
          "in": { x: 60, y: 60 },
          "out": { x: 520, y: 60 }
        }
      };
      Lab.selectedNodeId = null;
      Lab.lastScore = null;
      Lab.useEstablished = false;
    },

    // POST body flag: score/run the established solve when set.
    _runPayload: function () {
      return {
        spec: Lab.spec,
        task: Lab.currentTask,
        use_established: !!Lab.useEstablished
      };
    },

    // ------------------------------------------------------------------
    // render the params/memory/cost/points + READY/NOT-READY badge strip into
    // #status-bar. Shows an error message instead when score.error is present.
    // ------------------------------------------------------------------
    setStatus: function (score) {
      Lab.lastScore = score || null;
      var bar = document.getElementById("status-bar");
      if (!bar) return;
      bar.innerHTML = "";

      if (!score) {
        return;
      }

      // Error path: compile/validate failed.
      if (score.error || score.ok === false) {
        var err = document.createElement("span");
        err.className = "stat-error";
        err.textContent = "Error: " + (score.error || "compile failed");
        bar.appendChild(err);
        return;
      }

      function metric(label, value) {
        var wrap = document.createElement("span");
        wrap.className = "stat";
        var l = document.createElement("span");
        l.className = "stat-label";
        l.textContent = label;
        var v = document.createElement("span");
        v.className = "stat-value";
        v.textContent = value;
        wrap.appendChild(l);
        wrap.appendChild(v);
        return wrap;
      }

      function fmt(n) {
        if (n === undefined || n === null) return "-";
        if (typeof n === "number" && !Number.isInteger(n)) {
          return (Math.round(n * 100) / 100).toString();
        }
        return String(n);
      }

      bar.appendChild(metric("params", fmt(score.params)));
      bar.appendChild(metric("memory", fmt(score.memory)));
      bar.appendChild(metric("cost", fmt(score.cost)));
      bar.appendChild(metric("points", fmt(score.points)));

      // Correctness summary if present (validate response).
      if (score.arc_agi || score.arc_gen) {
        var agi = score.arc_agi || {};
        var gen = score.arc_gen || {};
        bar.appendChild(metric(
          "arc-agi",
          fmt(agi.right) + "/" + fmt((agi.right || 0) + (agi.wrong || 0))
        ));
        bar.appendChild(metric(
          "arc-gen",
          fmt(gen.right) + "/" + fmt((gen.right || 0) + (gen.wrong || 0))
        ));
      }

      // READY badge -- only when validate reported "ready".
      if (score.ready !== undefined) {
        var badge = document.createElement("span");
        badge.className = "stat " + (score.ready ? "stat-ready" : "stat-notready");
        badge.textContent = score.ready ? "READY" : "NOT READY";
        bar.appendChild(badge);
      }
    },

    // ------------------------------------------------------------------
    // re-render every panel that depends on shared state.
    // ------------------------------------------------------------------
    refreshAll: function () {
      if (typeof Examples !== "undefined" && Examples.render) Examples.render();
      if (typeof Editor !== "undefined" && Editor.render) Editor.render();
      if (Lab.selectedNodeId && typeof Inspector !== "undefined" && Inspector.show) {
        Inspector.show(Lab.selectedNodeId);
      }
    }
  };

  window.Lab = Lab;

  // ====================================================================
  // ADD NODE palette
  // ====================================================================
  function buildPalette() {
    var palette = document.getElementById("node-palette");
    if (!palette) return;
    palette.innerHTML = "";

    // Group ops by category, preserving first-seen order.
    var order = [];
    var byCat = {};
    for (var i = 0; i < Lab.ops.length; i++) {
      var op = Lab.ops[i];
      var cat = op.category || "misc";
      if (!byCat[cat]) {
        byCat[cat] = [];
        order.push(cat);
      }
      byCat[cat].push(op);
    }

    function addButton(parent, label, value, extraClass) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = extraClass ? "palette-btn " + extraClass : "palette-btn";
      btn.textContent = label;
      btn.title = value;
      btn.addEventListener("click", function () {
        if (typeof Editor !== "undefined" && Editor.addNode) {
          Editor.addNode(value);
        }
      });
      parent.appendChild(btn);
    }

    // "Constant" group first -- it's the most-used building block.
    var constGroup = document.createElement("div");
    constGroup.className = "palette-group";
    var constHead = document.createElement("div");
    constHead.className = "palette-group-title";
    constHead.textContent = "constant";
    constGroup.appendChild(constHead);
    var constRow = document.createElement("div");
    constRow.className = "palette-buttons";
    addButton(constRow, "Constant", "Constant", "palette-special");
    constGroup.appendChild(constRow);
    palette.appendChild(constGroup);

    for (var c = 0; c < order.length; c++) {
      var category = order[c];
      var group = document.createElement("div");
      group.className = "palette-group";
      var head = document.createElement("div");
      head.className = "palette-group-title";
      head.textContent = category;
      group.appendChild(head);
      var row = document.createElement("div");
      row.className = "palette-buttons";
      var list = byCat[category];
      for (var j = 0; j < list.length; j++) {
        addButton(row, list[j].label || list[j].op, list[j].op);
      }
      group.appendChild(row);
      palette.appendChild(group);
    }
  }

  // ====================================================================
  // header view toggles
  // ====================================================================
  function setView(view) {
    Lab.view = view;
    var map = { train: "view-train", test: "view-test", extra: "view-extra" };
    Object.keys(map).forEach(function (v) {
      var el = document.getElementById(map[v]);
      if (el) {
        if (v === view) el.classList.add("is-active");
        else el.classList.remove("is-active");
      }
    });
    if (typeof Examples !== "undefined" && Examples.render) Examples.render();
  }

  function wireViewToggles() {
    var pairs = [
      ["view-train", "train"],
      ["view-test", "test"],
      ["view-extra", "extra"]
    ];
    pairs.forEach(function (p) {
      var el = document.getElementById(p[0]);
      if (el) el.addEventListener("click", function () { setView(p[1]); });
    });
  }

  // ====================================================================
  // header actions: Compile / Run / Export
  // ====================================================================
  function doCompile() {
    Lab.spec.task = Lab.currentTask;
    return Lab.api("/api/compile", { spec: Lab.spec }).then(function (res) {
      Lab.setStatus(res);
    }).catch(function (e) {
      Lab.setStatus({ ok: false, error: String(e) });
    });
  }

  function doRun() {
    Lab.spec.task = Lab.currentTask;
    // Authoritative correctness + score (full benchmark from neurogolf-2026/).
    return Lab.api("/api/validate", Lab._runPayload())
      .then(function (res) {
        Lab.setStatus(res);
        if (res.ok === false || res.error) return;
        // Preview each currently-visible example via /api/run.
        var which = Lab.view; // "train" | "test" | "extra"
        var key = which === "extra" ? "arcgen" : which;
        var examples = (Lab.taskData && Lab.taskData[key]) || [];
        var jobs = [];
        for (var i = 0; i < examples.length; i++) {
          (function (idx) {
            var body = Lab._runPayload();
            body.which = which;
            body.index = idx;
            jobs.push(Lab.api("/api/run", body).then(function (r) {
              r.index = idx;
              return r;
            }).catch(function (e) {
              return { ok: false, error: String(e), index: idx };
            }));
          })(i);
        }
        return Promise.all(jobs).then(function (results) {
          if (typeof Examples !== "undefined" && Examples.showRun) {
            Examples.showRun(results);
          }
        });
      }).catch(function (e) {
        Lab.setStatus({ ok: false, error: String(e) });
      });
  }

  function doExport() {
    Lab.spec.task = Lab.currentTask;
    var fallback = "task" + String(Lab.currentTask == null ? 0 : Lab.currentTask)
      .padStart(3, "0") + ".onnx";
    return fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Lab._runPayload())
    }).then(function (resp) {
      var ct = resp.headers.get("Content-Type") || "";
      if (!resp.ok || ct.indexOf("application/json") !== -1) {
        // Error payload -- surface it in the status bar.
        return resp.json().then(function (j) {
          Lab.setStatus({ ok: false, error: (j && j.error) || "export failed" });
        });
      }
      // Pull filename from Content-Disposition if present.
      var name = fallback;
      var cd = resp.headers.get("Content-Disposition") || "";
      var m = /filename\*?=(?:UTF-8'')?\"?([^\";]+)\"?/i.exec(cd);
      if (m && m[1]) name = decodeURIComponent(m[1]);
      return resp.blob().then(function (blob) {
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = name;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
      });
    }).catch(function (e) {
      Lab.setStatus({ ok: false, error: String(e) });
    });
  }

  // Export all saved projects as submission.zip (one best .onnx per task).
  // Validates every saved project against its full benchmark, shows a summary,
  // then downloads the zip if anything is READY.
  function doExportAll() {
    var bar = document.getElementById("status-bar");
    if (bar) {
      bar.innerHTML = "";
      var wait = document.createElement("span");
      wait.className = "stat-value";
      wait.textContent = "Validating saved projects…";
      bar.appendChild(wait);
    }
    return Lab.api("/api/export_all/manifest", null).then(function (m) {
      var bar2 = document.getElementById("status-bar");
      if (bar2) bar2.innerHTML = "";
      var skipped = (m && m.skipped && m.skipped.length) || 0;

      if (!m || !m.task_count) {
        if (bar2) {
          var none = document.createElement("span");
          none.className = "stat-error";
          none.textContent = skipped
            ? "Export All: " + skipped + " saved project(s), none READY — Save & Run to validate first."
            : "Export All: no saved projects — Save a validated graph first.";
          bar2.appendChild(none);
        }
        return;
      }

      if (bar2) {
        var ready = document.createElement("span");
        ready.className = "stat-ready";
        ready.textContent = "submission.zip → " + m.task_count + " task(s), " +
          (Math.round((m.total_points || 0) * 100) / 100) + " pts";
        bar2.appendChild(ready);
        var tasks = document.createElement("span");
        tasks.className = "stat-value";
        tasks.textContent = (m.included || []).map(function (e) {
          return "task" + String(e.task).padStart(3, "0");
        }).join(", ");
        bar2.appendChild(tasks);
        if (skipped) {
          var sk = document.createElement("span");
          sk.className = "stat-error";
          sk.textContent = skipped + " skipped (not ready)";
          bar2.appendChild(sk);
        }
      }

      // Trigger the zip download (GET endpoint streams submission.zip).
      var a = document.createElement("a");
      a.href = "/api/export_all";
      a.download = "submission.zip";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    }).catch(function (e) {
      Lab.setStatus({ ok: false, error: String(e) });
    });
  }

  function wireHeaderButtons() {
    var compile = document.getElementById("btn-compile");
    var run = document.getElementById("btn-run");
    var exportBtn = document.getElementById("btn-export");
    var exportAllBtn = document.getElementById("btn-export-all");
    if (compile) compile.addEventListener("click", doCompile);
    if (run) run.addEventListener("click", doRun);
    if (exportBtn) exportBtn.addEventListener("click", doExport);
    if (exportAllBtn) exportAllBtn.addEventListener("click", doExportAll);
  }

  // ====================================================================
  // PROJECT controls
  // ====================================================================
  function populateProjects(projects) {
    var sel = document.getElementById("project-select");
    if (!sel) return Promise.resolve();
    function fill(list) {
      sel.innerHTML = "";
      var blank = document.createElement("option");
      blank.value = "";
      blank.textContent = list.length ? "-- select project --" : "(no projects)";
      sel.appendChild(blank);
      for (var i = 0; i < list.length; i++) {
        var p = list[i];
        var opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = p.name + (p.task != null ? " (task" +
          String(p.task).padStart(3, "0") + ")" : "");
        sel.appendChild(opt);
      }
    }
    if (projects) {
      fill(projects);
      return Promise.resolve();
    }
    return Lab.api("/api/projects", null).then(function (list) {
      fill(list || []);
    });
  }

  function doProjectNew() {
    Lab.newSpec(Lab.currentTask);
    Lab.setStatus(null);
    Lab.refreshAll();
  }

  function doProjectSave() {
    var nameEl = document.getElementById("project-name");
    var name = (nameEl && nameEl.value.trim()) || "untitled";
    Lab.spec.task = Lab.currentTask;
    return Lab.api("/api/project/save", {
      name: name,
      task: Lab.currentTask,
      spec: Lab.spec
    }).then(function (res) {
      if (res && res.projects) {
        populateProjects(res.projects);
        var sel = document.getElementById("project-select");
        if (sel && res.name) sel.value = res.name;
      } else {
        populateProjects();
      }
    });
  }

  function doProjectLoad() {
    var sel = document.getElementById("project-select");
    if (!sel || !sel.value) return Promise.resolve();
    var name = sel.value;
    return Lab.api("/api/project/" + encodeURIComponent(name), null)
      .then(function (spec) {
        if (!spec || spec.error) return;
        // Normalize the loaded spec.
        spec.nodes = spec.nodes || [];
        spec.positions = spec.positions || {};
        Lab.spec = spec;
        Lab.selectedNodeId = null;
        Lab.lastScore = null;
        var nameEl = document.getElementById("project-name");
        if (nameEl) nameEl.value = name;

        var taskNum = spec.task;
        if (taskNum != null && typeof TaskBrowser !== "undefined" &&
            TaskBrowser.selectTask) {
          // Load the task but DO NOT let it reset our just-loaded spec.
          TaskBrowser.selectTask(taskNum, { keepSpec: true });
        } else {
          Lab.refreshAll();
        }
      });
  }

  function wireProjectControls() {
    var nw = document.getElementById("btn-project-new");
    var sv = document.getElementById("btn-project-save");
    var ld = document.getElementById("btn-project-load");
    if (nw) nw.addEventListener("click", doProjectNew);
    if (sv) sv.addEventListener("click", doProjectSave);
    if (ld) ld.addEventListener("click", doProjectLoad);
  }

  // ====================================================================
  // bootstrap
  // ====================================================================
  function boot() {
    wireViewToggles();
    wireHeaderButtons();
    wireProjectControls();

    // Default spec skeleton so the editor has something before a task loads.
    Lab.newSpec(null);

    var opsP = Lab.api("/api/ops", null).then(function (reg) {
      reg = reg || {};
      Lab.ops = reg.ops || [];
      Lab.dtypes = reg.dtypes || [];
      Lab.special = reg.special || {};
      Lab.opMap = {};
      for (var i = 0; i < Lab.ops.length; i++) {
        Lab.opMap[Lab.ops[i].op] = Lab.ops[i];
      }
      buildPalette();
    });

    var tasksP = Lab.api("/api/tasks", null).then(function (tasks) {
      Lab.tasks = tasks || [];
    });

    var projP = populateProjects();

    Promise.all([opsP, tasksP, projP]).then(function () {
      setView(Lab.view);
      if (typeof TaskBrowser !== "undefined" && TaskBrowser.init) {
        TaskBrowser.init();
        var q = new URLSearchParams(window.location.search).get("task");
        if (q != null) {
          var n = parseInt(q, 10);
          if (!isNaN(n) && TaskBrowser.selectTask) {
            TaskBrowser.selectTask(n);
          }
        }
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
