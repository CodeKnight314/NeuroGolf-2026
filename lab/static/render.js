/* NeuroGolf Lab -- render.js
 * TaskBrowser: the left-rail TASK picker (number input + prev/next + a
 *   5-column grid of task numbers); selectTask(n) loads /api/task/<n>.
 * Examples: renders input->output grid pairs for the active view, and
 *   showRun(results) overlays the predicted grid + pass/fail markers.
 *
 * Plain <script> tag. Relies on window.Lab (app.js) and the ARC palette there.
 */
(function () {
  "use strict";

  // ------------------------------------------------------------------
  // grid rendering shared by Examples
  // ------------------------------------------------------------------
  function paletteColor(v) {
    var p = (window.Lab && window.Lab.PALETTE) || [];
    var rgb = p[v];
    if (!rgb) rgb = p[10] || [240, 240, 240];
    return "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")";
  }

  // Build a CSS-grid of small divs from a 2-D int array.
  function makeGrid(grid) {
    var wrap = document.createElement("div");
    wrap.className = "grid";
    if (!grid || !grid.length || !grid[0] || !grid[0].length) {
      wrap.classList.add("placeholder");
      wrap.textContent = "(empty)";
      return wrap;
    }
    var rows = grid.length;
    var cols = grid[0].length;
    wrap.style.gridTemplateColumns = "repeat(" + cols + ", 16px)";
    for (var r = 0; r < rows; r++) {
      var rowArr = grid[r] || [];
      for (var c = 0; c < cols; c++) {
        var cell = document.createElement("div");
        cell.className = "grid-cell";
        cell.style.background = paletteColor(rowArr[c]);
        wrap.appendChild(cell);
      }
    }
    return wrap;
  }

  function dims(grid) {
    if (!grid || !grid.length) return "0x0";
    return grid.length + "x" + (grid[0] ? grid[0].length : 0);
  }

  function deepEqualGrid(a, b) {
    if (!a || !b) return false;
    if (a.length !== b.length) return false;
    for (var r = 0; r < a.length; r++) {
      var ra = a[r], rb = b[r];
      if (!ra || !rb || ra.length !== rb.length) return false;
      for (var c = 0; c < ra.length; c++) {
        if (ra[c] !== rb[c]) return false;
      }
    }
    return true;
  }

  // ==================================================================
  // TaskBrowser
  // ==================================================================
  var TaskBrowser = {
    // build the task-number grid + wire prev/next + the number input.
    init: function () {
      var grid = document.getElementById("task-grid");
      if (grid) {
        grid.innerHTML = "";
        var tasks = (window.Lab && window.Lab.tasks) || [];
        for (var i = 0; i < tasks.length; i++) {
          (function (n, established) {
            var btn = document.createElement("button");
            btn.type = "button";
            btn.className = "task-cell" + (established ? " is-established" : "");
            btn.dataset.task = String(n);
            btn.textContent = String(n).padStart(3, "0");
            btn.addEventListener("click", function () {
              TaskBrowser.selectTask(n);
            });
            grid.appendChild(btn);
          })(tasks[i].id, tasks[i].established);
        }
      }

      var prev = document.getElementById("task-prev");
      var next = document.getElementById("task-next");
      var num = document.getElementById("task-num");
      if (prev) prev.addEventListener("click", function () { TaskBrowser.step(-1); });
      if (next) next.addEventListener("click", function () { TaskBrowser.step(1); });
      if (num) {
        num.addEventListener("change", function () {
          var v = parseInt(num.value, 10);
          if (!isNaN(v)) TaskBrowser.selectTask(v);
        });
      }

      TaskBrowser._wireCollapse();

      // Auto-select the first task on load.
      var tlist = (window.Lab && window.Lab.tasks) || [];
      if (tlist.length) {
        TaskBrowser.selectTask(tlist[0].id);
      }
    },

    // wire the collapsible TASK list: chevron toggles #task-grid, the choice is
    // persisted in localStorage, and a count badge shows how many tasks exist.
    _wireCollapse: function () {
      var toggle = document.getElementById("task-collapse-toggle");
      var gridEl = document.getElementById("task-grid");
      var badge = document.getElementById("task-count-badge");
      var KEY = "ng_lab_task_collapsed";

      var n = ((window.Lab && window.Lab.tasks) || []).length;
      if (badge) badge.textContent = n ? "(" + n + ")" : "";
      if (!toggle || !gridEl) return;

      function apply(collapsed) {
        gridEl.classList.toggle("is-collapsed", collapsed);
        toggle.classList.toggle("is-collapsed", collapsed);
        toggle.setAttribute("aria-expanded", String(!collapsed));
      }

      var start = false;
      try { start = window.localStorage.getItem(KEY) === "1"; } catch (e) {}
      apply(start);

      toggle.addEventListener("click", function () {
        var collapsed = !gridEl.classList.contains("is-collapsed");
        apply(collapsed);
        try { window.localStorage.setItem(KEY, collapsed ? "1" : "0"); } catch (e) {}
      });
    },

    // move to the prev/next available task id.
    step: function (delta) {
      var tasks = (window.Lab && window.Lab.tasks) || [];
      if (!tasks.length) return;
      var ids = tasks.map(function (t) { return t.id; });
      var cur = window.Lab.currentTask;
      var idx = ids.indexOf(cur);
      if (idx === -1) idx = 0;
      else idx += delta;
      if (idx < 0) idx = 0;
      if (idx >= ids.length) idx = ids.length - 1;
      TaskBrowser.selectTask(ids[idx]);
    },

    // load a task. opts.keepSpec=true skips Lab.newSpec (used when a project
    // was just loaded and its graph must survive the task switch).
    selectTask: function (n, opts) {
      opts = opts || {};
      n = parseInt(n, 10);
      if (isNaN(n)) return Promise.resolve();
      var prevTask = window.Lab.currentTask;
      var count = window.Lab.arcgenCount || 50;
      return window.Lab.api("/api/task/" + n + "?arcgen=" + count, null).then(function (data) {
        if (!data || data.error) return;
        window.Lab.currentTask = n;
        window.Lab.taskData = data;

        // load this task's saved notes (only when the task actually changes, so
        // re-fetching for a different sample count doesn't disturb the textarea).
        if (n !== prevTask && typeof Notes !== "undefined" && Notes.load) {
          Notes.load(n);
        }

        // sync number input + grid highlight
        var num = document.getElementById("task-num");
        if (num) num.value = n;
        TaskBrowser.highlight(n);
        TaskBrowser.updateTitle(data);

        var est = data.established || {};
        window.Lab.established = est;
        if (data.established_spec) {
          window.Lab.spec = data.established_spec;
          window.Lab.spec.task = n;
          window.Lab.selectedNodeId = null;
          window.Lab.useEstablished = false;
          window.Lab.setStatus(null);
        } else if (!opts.keepSpec) {
          window.Lab.newSpec(n);
          window.Lab.useEstablished = est.source === "onnx";
          window.Lab.setStatus(null);
        } else {
          window.Lab.spec.task = n;
        }
        window.Lab.refreshAll();
      });
    },

    highlight: function (n) {
      var grid = document.getElementById("task-grid");
      if (!grid) return;
      var cells = grid.querySelectorAll(".task-cell");
      for (var i = 0; i < cells.length; i++) {
        if (parseInt(cells[i].dataset.task, 10) === n) {
          cells[i].classList.add("is-selected");
        } else {
          cells[i].classList.remove("is-selected");
        }
      }
    },

    updateTitle: function (data) {
      var title = document.getElementById("task-title");
      var counts = document.getElementById("task-counts");
      if (title) {
        title.textContent = "Task " + String(data.id).padStart(3, "0");
      }
      if (counts) {
        var nTrain = (data.train || []).length;
        var nTest = (data.test || []).length;
        var nExtra = data.arcgen_total != null
          ? data.arcgen_total
          : (data.arcgen || []).length;
        var line = nTrain + " train, " + nTest + " test, " + nExtra + " extra";
        var est = data.established;
        if (est && est.source) {
          line += " · established " + est.source;
          if (est.cost != null) line += " (cost " + est.cost + ")";
        }
        counts.textContent = line;
      }
    }
  };

  // ==================================================================
  // Examples
  // ==================================================================
  var Examples = {
    // map Lab.view -> the array key on Lab.taskData
    _key: function () {
      return window.Lab.view === "extra" ? "arcgen" : window.Lab.view;
    },

    _examples: function () {
      var td = window.Lab.taskData;
      if (!td) return [];
      return td[Examples._key()] || [];
    },

    _viewLabel: function () {
      var v = window.Lab.view;
      if (v === "train") return "Train";
      if (v === "test") return "Test";
      return "Extra";
    },

    // Update the card-head meta: a plain count for train/test, and a "showing X
    // of TOTAL" line + a count selector for the (capped) arc-gen Extra view.
    _renderMeta: function () {
      var meta = document.getElementById("examples-meta");
      if (!meta) return;
      meta.innerHTML = "";
      var examples = Examples._examples();
      if (window.Lab.view !== "extra") {
        var n = examples.length;
        meta.textContent = n + " example" + (n === 1 ? "" : "s");
        return;
      }
      var td = window.Lab.taskData || {};
      var total = td.arcgen_total != null ? td.arcgen_total : examples.length;
      var lbl = document.createElement("span");
      lbl.textContent = "showing " + examples.length + " of " + total + " · ";
      meta.appendChild(lbl);

      var sel = document.createElement("select");
      sel.className = "examples-count-select";
      sel.title = "How many arc-gen examples to load";
      var cur = window.Lab.arcgenCount || 50;
      var choices = [10, 25, 50, 100, 200];
      for (var i = 0; i < choices.length; i++) {
        var o = document.createElement("option");
        o.value = String(choices[i]);
        o.textContent = "show " + choices[i];
        if (choices[i] === cur) o.selected = true;
        sel.appendChild(o);
      }
      sel.addEventListener("change", function () {
        window.Lab.arcgenCount = parseInt(sel.value, 10) || 50;
        if (window.Lab.currentTask != null && TaskBrowser.selectTask) {
          // re-fetch the same task with the new count; keep the graph intact.
          TaskBrowser.selectTask(window.Lab.currentTask, { keepSpec: true });
        }
      });
      meta.appendChild(sel);
    },

    // draw input->output grid pairs for the current view.
    render: function () {
      var host = document.getElementById("examples");
      if (!host) return;
      Examples._renderMeta();
      host.innerHTML = "";
      var examples = Examples._examples();
      if (!examples.length) {
        var empty = document.createElement("div");
        empty.className = "placeholder";
        empty.textContent = "No examples for this view.";
        host.appendChild(empty);
        return;
      }
      var label = Examples._viewLabel();
      for (var i = 0; i < examples.length; i++) {
        host.appendChild(Examples._exampleRow(examples[i], label, i + 1, null));
      }
    },

    // results from /api/run keyed by .index -> overlay predicted + marker.
    showRun: function (results) {
      var host = document.getElementById("examples");
      if (!host) return;
      Examples._renderMeta();
      var byIdx = {};
      (results || []).forEach(function (r) {
        if (r && r.index != null) byIdx[r.index] = r;
      });
      host.innerHTML = "";
      var examples = Examples._examples();
      var label = Examples._viewLabel();
      for (var i = 0; i < examples.length; i++) {
        host.appendChild(Examples._exampleRow(examples[i], label, i + 1, byIdx[i]));
      }
    },

    // build one example card. If `run` is given, append predicted + marker.
    _exampleRow: function (ex, label, n, run) {
      var card = document.createElement("div");
      card.className = "example-row";

      var head = document.createElement("div");
      head.className = "example-head";
      var name = document.createElement("span");
      name.className = "example-label";
      name.textContent = label + " " + n;
      head.appendChild(name);
      var d = document.createElement("span");
      d.className = "example-dims";
      d.textContent = dims(ex.input) + " -> " + dims(ex.output);
      head.appendChild(d);
      card.appendChild(head);

      var pairs = document.createElement("div");
      pairs.className = "example-pair";

      pairs.appendChild(Examples._cell("INPUT " + dims(ex.input), ex.input));
      pairs.appendChild(Examples._cell("OUTPUT " + dims(ex.output), ex.output));

      if (run) {
        if (run.ok === false || run.error) {
          var errCell = document.createElement("div");
          errCell.className = "example-cell";
          var lbl = document.createElement("div");
          lbl.className = "example-cell-title";
          lbl.textContent = "PREDICTED";
          var msg = document.createElement("div");
          msg.className = "example-status is-mismatch";
          msg.textContent = run.error || "run failed";
          errCell.appendChild(lbl);
          errCell.appendChild(msg);
          pairs.appendChild(errCell);
        } else {
          var pass = deepEqualGrid(run.predicted, run.expected !== undefined
            ? run.expected : ex.output);
          var predCell = Examples._cell(
            "PREDICTED " + dims(run.predicted), run.predicted);
          var predGrid = predCell.querySelector(".grid");
          if (predGrid) predGrid.classList.add(pass ? "is-match" : "is-mismatch");
          var marker = document.createElement("span");
          marker.className = "example-status " + (pass ? "is-match" : "is-mismatch");
          marker.textContent = pass ? "PASS" : "FAIL";
          predCell.querySelector(".example-cell-title").appendChild(marker);
          pairs.appendChild(predCell);
        }
      }

      card.appendChild(pairs);
      return card;
    },

    _cell: function (labelText, grid) {
      var cell = document.createElement("div");
      cell.className = "example-cell";
      var lbl = document.createElement("div");
      lbl.className = "example-cell-title";
      lbl.textContent = labelText + " ";
      cell.appendChild(lbl);
      cell.appendChild(makeGrid(grid));
      return cell;
    }
  };

  window.TaskBrowser = TaskBrowser;
  window.Examples = Examples;
})();
