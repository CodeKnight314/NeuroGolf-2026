/* NeuroGolf Lab — interactive score distribution dashboard */
(function () {
  "use strict";

  var state = {
    data: null,
    dim: "points",
    bucket: null,
    task: null,
    loading: false,
  };

  function $(id) { return document.getElementById(id); }

  function api(path, body) {
    var opts = body === undefined
      ? { method: "GET" }
      : { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body) };
    return fetch(path, opts).then(function (r) { return r.json(); });
  }

  function fmt(n, dec) {
    if (n === undefined || n === null) return "—";
    if (typeof n === "number" && dec != null) return n.toFixed(dec);
    return String(n);
  }

  function statBlock(label, value) {
    var d = document.createElement("div");
    d.className = "dash-stat";
    var s = document.createElement("strong");
    s.textContent = value;
    var l = document.createElement("span");
    l.textContent = label;
    d.appendChild(s);
    d.appendChild(l);
    return d;
  }

  function renderSummary(data) {
    var el = $("dash-stats");
    var meta = $("dash-meta");
    if (!el || !data || !data.summary) return;
    var s = data.summary;
    el.innerHTML = "";
    el.appendChild(statBlock("solved", s.passed + " / 400"));
    el.appendChild(statBlock("total pts", fmt(s.total_points, 1)));
    el.appendChild(statBlock("avg / task", fmt(s.avg_points, 2)));
    el.appendChild(statBlock("vs 6300", (s.target_gap >= 0 ? "+" : "") + s.target_gap));
    el.appendChild(statBlock("checked", String(s.checked)));
    if (s.unsolved) el.appendChild(statBlock("unsolved", String(s.unsolved)));
    if (s.failed) el.appendChild(statBlock("failed val", String(s.failed)));
    if (meta && data.scoreboard_mtime) {
      var t = new Date(data.scoreboard_mtime * 1000);
      meta.textContent = "scoreboard · " + t.toLocaleString();
    }
  }

  function bucketsForDim() {
    if (!state.data) return [];
    if (state.dim === "points") return state.data.points_buckets || [];
    if (state.dim === "cost") return state.data.cost_buckets || [];
    return [];
  }

  function renderChart() {
    var chart = $("dash-chart");
    if (!chart) return;
    chart.innerHTML = "";

    if (state.dim === "unsolved") {
      var uns = (state.data && state.data.unsolved) || [];
      var row = document.createElement("button");
      row.type = "button";
      row.className = "dash-bar-row is-selected";
      row.innerHTML = '<span class="dash-bar-lbl">no solve</span>' +
        '<span class="dash-bar-track"><span class="dash-bar-fill" style="width:100%"></span></span>' +
        '<span class="dash-bar-cnt">' + uns.length + "</span>";
      row.addEventListener("click", function () { selectUnsolved(); });
      chart.appendChild(row);
      selectUnsolved();
      return;
    }

    if (state.dim === "failed") {
      var fail = (state.data && state.data.failed) || [];
      var rowF = document.createElement("button");
      rowF.type = "button";
      rowF.className = "dash-bar-row" + (fail.length ? " is-selected" : "");
      rowF.innerHTML = '<span class="dash-bar-lbl">failed</span>' +
        '<span class="dash-bar-track"><span class="dash-bar-fill" style="width:100%"></span></span>' +
        '<span class="dash-bar-cnt">' + fail.length + "</span>";
      rowF.addEventListener("click", function () { selectFailed(); });
      chart.appendChild(rowF);
      if (fail.length) selectFailed();
      else clearBucket("No failed validations");
      return;
    }

    var buckets = bucketsForDim();
    if (!buckets.length) {
      chart.textContent = "No data";
      return;
    }
    var vmax = Math.max.apply(null, buckets.map(function (b) { return b.count; }));
    buckets.forEach(function (b, i) {
      var pct = Math.max(4, Math.round(100 * b.count / vmax));
      var row = document.createElement("button");
      row.type = "button";
      row.className = "dash-bar-row";
      row.dataset.key = String(b.key);
      if (i === 0 && !state.bucket) row.classList.add("is-selected");
      row.innerHTML =
        '<span class="dash-bar-lbl">' + b.label + "</span>" +
        '<span class="dash-bar-track"><span class="dash-bar-fill" style="width:' +
        pct + '%"></span></span>' +
        '<span class="dash-bar-cnt">' + b.count + "</span>";
      row.addEventListener("click", function () {
        selectBucket(b, row);
      });
      chart.appendChild(row);
    });
    if (!state.bucket && buckets[0]) {
      var first = chart.querySelector(".dash-bar-row");
      selectBucket(buckets[0], first);
    }
  }

  function selectBucket(bucket, rowEl) {
    state.bucket = bucket;
    var rows = document.querySelectorAll(".dash-bar-row");
    for (var i = 0; i < rows.length; i++) rows[i].classList.remove("is-selected");
    if (rowEl) rowEl.classList.add("is-selected");
    var title = $("bucket-title");
    if (title) {
      title.textContent = (state.dim === "points" ? "Points " : "Cost ") + bucket.label;
    }
    renderBucketGroups(bucket.groups, bucket.tasks);
  }

  function selectUnsolved() {
    state.bucket = { label: "unsolved", groups: [] };
    var title = $("bucket-title");
    if (title) title.textContent = "Unsolved";
    var uns = (state.data && state.data.unsolved) || [];
    var byGuess = {};
    uns.forEach(function (u) {
      var g = (u.classification && u.classification.transform_guess) || "unknown";
      if (!byGuess[g]) byGuess[g] = [];
      byGuess[g].push(u.task);
    });
    var groups = Object.keys(byGuess).map(function (k) {
      return { label: k, count: byGuess[k].length, tasks: byGuess[k].sort(function (a, b) { return a - b; }) };
    }).sort(function (a, b) { return b.count - a.count; });
    renderBucketGroups(groups, uns.map(function (u) { return { task: u.task }; }));
  }

  function selectFailed() {
    state.bucket = { label: "failed" };
    var title = $("bucket-title");
    if (title) title.textContent = "Failed validation";
    var fail = (state.data && state.data.failed) || [];
    renderBucketGroups([{
      label: "all",
      count: fail.length,
      tasks: fail.map(function (f) { return f.task; }),
    }], fail.map(function (f) { return { task: f.task }; }));
  }

  function clearBucket(msg) {
    var g = $("bucket-groups");
    if (g) g.innerHTML = "<p class=\"dash-hint\">" + msg + "</p>";
  }

  function renderBucketGroups(groups, tasks) {
    var el = $("bucket-groups");
    if (!el) return;
    el.innerHTML = "";
    if (!groups || !groups.length) {
      (tasks || []).forEach(function (t) {
        el.appendChild(taskChip(typeof t === "number" ? t : t.task));
      });
      return;
    }
    groups.forEach(function (grp) {
      var block = document.createElement("div");
      block.className = "bucket-group";
      var head = document.createElement("div");
      head.className = "bucket-group-head";
      head.textContent = grp.label + " (" + grp.count + ")";
      block.appendChild(head);
      var chips = document.createElement("div");
      chips.className = "bucket-chips";
      grp.tasks.forEach(function (n) {
        chips.appendChild(taskChip(n));
      });
      block.appendChild(chips);
      el.appendChild(block);
    });
  }

  function taskChip(n) {
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "task-chip";
    if (state.task === n) btn.classList.add("is-selected");
    btn.textContent = String(n).padStart(3, "0");
    btn.addEventListener("click", function () {
      selectTask(n);
    });
    return btn;
  }

  function selectTask(n) {
    state.task = n;
    document.querySelectorAll(".task-chip").forEach(function (c) {
      c.classList.toggle("is-selected", parseInt(c.textContent, 10) === n);
    });
    var open = $("btn-open-lab");
    if (open) open.href = "/?task=" + n;
    loadTaskDetail(n);
  }

  function loadTaskDetail(n) {
    var body = $("detail-body");
    var actions = $("detail-actions");
    var scoreEl = $("detail-score");
    var runEl = $("detail-run");
    var title = $("detail-title");
    if (title) title.textContent = "Task " + String(n).padStart(3, "0");
    if (body) body.innerHTML = "<p class=\"dash-hint\">Loading…</p>";
    if (scoreEl) scoreEl.textContent = "";
    if (runEl) runEl.innerHTML = "";

    api("/api/dashboard/task/" + n).then(function (d) {
      if (!body) return;
      body.innerHTML = "";
      if (actions) actions.hidden = false;

      var sb = d.scoreboard;
      var cls = d.classification || {};
      var est = d.established || {};

      function line(label, val) {
        var p = document.createElement("p");
        p.className = "detail-line";
        p.innerHTML = "<span class=\"detail-k\">" + label + "</span> " + (val || "—");
        body.appendChild(p);
      }

      if (sb && sb.ready) {
        line("points", fmt(sb.points, 3) + " · cost " + sb.cost + " · " + (sb.src || ""));
        line("arc-agi", sb.agi_pass + "/" + sb.agi_tot);
        line("arc-gen", sb.gen_pass + "/" + sb.gen_tot);
      } else if (sb) {
        line("scoreboard", "not ready · " + (sb.src || ""));
      } else {
        line("scoreboard", "not in submission");
      }

      line("artifact", est.source
        ? est.source + (est.cost != null ? " (cost " + est.cost + ")" : "")
        : "none on disk");
      line("transform", cls.transform_guess);
      line("size", cls.size_relation);
      line("palette", cls.palette_behavior);
      if (d.counts) {
        line("examples", d.counts.train + " train · " + d.counts.test + " test · " +
          d.counts.arcgen + " arc-gen");
      }

      state._detail = d;
      state._useEstablished = !!(est.source && !est.has_spec);
    }).catch(function (e) {
      if (body) body.textContent = "Error: " + e;
    });
  }

  function doValidate() {
    if (state.task == null) return;
    var scoreEl = $("detail-score");
    if (scoreEl) scoreEl.textContent = "Validating…";
    api("/api/validate", {
      spec: { task: state.task, nodes: [], positions: {} },
      task: state.task,
      use_established: true,
    }).then(function (res) {
      if (scoreEl) scoreEl.textContent = JSON.stringify(res, null, 2);
    }).catch(function (e) {
      if (scoreEl) scoreEl.textContent = String(e);
    });
  }

  function doRunOne() {
    if (state.task == null) return;
    var runEl = $("detail-run");
    if (runEl) runEl.innerHTML = "Running…";
    api("/api/run", {
      spec: { task: state.task, nodes: [], positions: {} },
      task: state.task,
      which: "train",
      index: 0,
      use_established: true,
    }).then(function (res) {
      if (!runEl) return;
      runEl.innerHTML = "";
      if (!res.ok) {
        runEl.textContent = res.error || "run failed";
        return;
      }
      var palette = [
        [0,0,0],[30,147,255],[250,61,49],[78,204,48],[255,221,0],
        [153,153,153],[229,59,163],[255,133,28],[136,216,241],[147,17,49],
        [240,240,240],[146,117,86]
      ];
      function makeGrid(grid) {
        var div = document.createElement("div");
        div.className = "grid";
        if (!grid || !grid.length) return div;
        var cols = grid[0].length;
        div.style.gridTemplateColumns = "repeat(" + cols + ", 14px)";
        for (var ri = 0; ri < grid.length; ri++) {
          for (var ci = 0; ci < cols; ci++) {
            var cell = document.createElement("div");
            cell.className = "grid-cell";
            var v = grid[ri][ci];
            var rgb = palette[v] || palette[10];
            cell.style.background = "rgb(" + rgb.join(",") + ")";
            div.appendChild(cell);
          }
        }
        return div;
      }
      var wrap = document.createElement("div");
      wrap.className = "detail-example";
      function addGrid(label, grid) {
        var col = document.createElement("div");
        col.className = "detail-grid-col";
        var lab = document.createElement("div");
        lab.className = "detail-grid-label";
        lab.textContent = label;
        col.appendChild(lab);
        col.appendChild(makeGrid(grid));
        wrap.appendChild(col);
      }
      addGrid("input", res.input);
      addGrid("expected", res.expected);
      addGrid("predicted", res.predicted);
      var badge = document.createElement("span");
      badge.className = res.match ? "stat-ready" : "stat-notready";
      badge.textContent = res.match ? "match" : "mismatch";
      runEl.appendChild(badge);
      runEl.appendChild(wrap);
    });
  }

  function doExport() {
    if (state.task == null) return;
    fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        spec: { task: state.task, nodes: [], positions: {} },
        task: state.task,
        use_established: true,
      }),
    }).then(function (resp) {
      return resp.blob().then(function (blob) {
        var a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "task" + String(state.task).padStart(3, "0") + ".onnx";
        a.click();
        URL.revokeObjectURL(a.href);
      });
    });
  }

  function setDim(dim) {
    state.dim = dim;
    state.bucket = null;
    document.querySelectorAll(".dash-tab").forEach(function (t) {
      t.classList.toggle("is-active", t.dataset.dim === dim);
    });
    renderChart();
  }

  function boot() {
    document.querySelectorAll(".dash-tab").forEach(function (tab) {
      tab.addEventListener("click", function () {
        setDim(tab.dataset.dim);
      });
    });
    var v = $("btn-validate");
    var r = $("btn-run-one");
    var e = $("btn-export-onnx");
    if (v) v.addEventListener("click", doValidate);
    if (r) r.addEventListener("click", doRunOne);
    if (e) e.addEventListener("click", doExport);

    api("/api/dashboard").then(function (data) {
      if (data.error) {
        var err = $("dash-error");
        if (err) {
          err.hidden = false;
          err.textContent = data.error;
        }
        return;
      }
      state.data = data;
      renderSummary(data);
      renderChart();
      var q = new URLSearchParams(location.search).get("task");
      if (q != null) {
        var n = parseInt(q, 10);
        if (!isNaN(n)) selectTask(n);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();