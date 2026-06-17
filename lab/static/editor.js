/* NeuroGolf Lab -- editor.js
 * Editor: draggable node canvas (#graph-canvas) + curved SVG edges
 *   (#graph-edges) rebuilt from Lab.spec.nodes / Lab.spec.positions.
 * Inspector: right-panel editor for the selected node (input dropdowns +
 *   typed attribute editors + Delete Node).
 *
 * Plain <script> tag. Relies on window.Lab (app.js).
 */
(function () {
  "use strict";

  var NODE_W = 150;   // nominal node card width (for edge port geometry)
  var NODE_H = 56;    // nominal node card height

  // ------------------------------------------------------------------
  // helpers
  // ------------------------------------------------------------------
  function nodeById(id) {
    var nodes = window.Lab.spec.nodes || [];
    for (var i = 0; i < nodes.length; i++) {
      if (nodes[i].id === id) return nodes[i];
    }
    return null;
  }

  // op def for a node (null for input/output/constant kinds).
  function opDef(node) {
    if (!node || node.kind !== "op") return null;
    return window.Lab.opMap[node.op] || null;
  }

  // a node "produces a tensor" if it is anything other than the output node.
  function producesTensor(node) {
    return node && node.kind !== "output";
  }

  // human label for a node.
  function nodeLabel(node) {
    if (!node) return "?";
    if (node.kind === "input") return "Input";
    if (node.kind === "output") return "Output";
    if (node.kind === "constant") return "Constant";
    return node.op || "Op";
  }

  function position(id) {
    var p = window.Lab.spec.positions[id];
    if (!p) {
      p = { x: 200, y: 200 };
      window.Lab.spec.positions[id] = p;
    }
    return p;
  }

  // pick a free-ish spot near the center of the canvas for a new node.
  function placeNew(id) {
    var canvas = document.getElementById("graph-canvas");
    var cx = 260, cy = 160;
    if (canvas) {
      cx = Math.max(40, (canvas.clientWidth || 600) / 2 - NODE_W / 2);
      cy = Math.max(40, (canvas.clientHeight || 400) / 2 - NODE_H / 2);
    }
    // nudge to avoid exact overlap with existing nodes
    var positions = window.Lab.spec.positions;
    var tries = 0;
    while (tries < 40) {
      var clash = false;
      for (var k in positions) {
        if (!positions.hasOwnProperty(k)) continue;
        if (Math.abs(positions[k].x - cx) < 30 &&
            Math.abs(positions[k].y - cy) < 30) {
          clash = true;
          break;
        }
      }
      if (!clash) break;
      cx += 36;
      cy += 28;
      tries += 1;
    }
    window.Lab.spec.positions[id] = { x: cx, y: cy };
  }

  // ==================================================================
  // Editor
  // ==================================================================
  var Editor = {
    _drag: null,

    render: function () {
      var canvas = document.getElementById("graph-canvas");
      if (!canvas) return;

      // Keep the SVG edge layer; rebuild node cards each render.
      var svg = document.getElementById("graph-edges");

      // Remove existing node cards.
      var old = canvas.querySelectorAll(".node");
      for (var i = 0; i < old.length; i++) {
        canvas.removeChild(old[i]);
      }

      var nodes = window.Lab.spec.nodes || [];
      for (var n = 0; n < nodes.length; n++) {
        Editor._renderNode(canvas, nodes[n]);
      }

      Editor._renderEdges(svg);
    },

    _renderNode: function (canvas, node) {
      var pos = position(node.id);
      var card = document.createElement("div");
      // op nodes get just `.node`; input/output/constant add their tint class.
      card.className = "node";
      if (node.kind === "input" || node.kind === "output" ||
          node.kind === "constant") {
        card.classList.add("node-" + node.kind);
      }
      if (node.id === window.Lab.selectedNodeId) card.classList.add("is-selected");
      card.dataset.id = node.id;
      card.style.left = pos.x + "px";
      card.style.top = pos.y + "px";

      var header = document.createElement("div");
      header.className = "node-header";

      var title = document.createElement("div");
      title.className = "node-title";
      title.textContent = nodeLabel(node);
      header.appendChild(title);

      var sub = document.createElement("div");
      sub.className = "node-subtitle";
      sub.textContent = node.id;
      header.appendChild(sub);

      card.appendChild(header);

      // click selects; mousedown starts drag (we distinguish via movement).
      card.addEventListener("mousedown", function (e) {
        Editor._startDrag(e, node.id);
      });

      canvas.appendChild(card);
    },

    // draw one cubic-bezier per consumed input (producer -> consumer).
    _renderEdges: function (svg) {
      if (!svg) return;
      while (svg.firstChild) svg.removeChild(svg.firstChild);

      var nodes = window.Lab.spec.nodes || [];
      for (var i = 0; i < nodes.length; i++) {
        var node = nodes[i];
        var inputs = node.inputs || [];
        for (var s = 0; s < inputs.length; s++) {
          var srcId = inputs[s];
          if (!srcId) continue; // skipped optional input
          var src = nodeById(srcId);
          if (!src) continue;
          var p1 = position(srcId);
          var p2 = position(node.id);
          // output port = right-center of producer; input port = left-center
          // of consumer (offset vertically by slot index for readability).
          var x1 = p1.x + NODE_W;
          var y1 = p1.y + NODE_H / 2;
          var x2 = p2.x;
          var y2 = p2.y + 18 + s * 12;
          var dx = Math.max(40, Math.abs(x2 - x1) * 0.5);
          var path = document.createElementNS(
            "http://www.w3.org/2000/svg", "path");
          path.setAttribute("d",
            "M " + x1 + " " + y1 +
            " C " + (x1 + dx) + " " + y1 + " " +
            (x2 - dx) + " " + y2 + " " + x2 + " " + y2);
          path.setAttribute("class", "graph-edge");
          path.setAttribute("fill", "none");
          svg.appendChild(path);
        }
      }
    },

    // live-redraw just the edges (used during drag for performance).
    _redrawEdges: function () {
      Editor._renderEdges(document.getElementById("graph-edges"));
    },

    _startDrag: function (e, id) {
      e.preventDefault();
      var pos = position(id);
      var canvas = document.getElementById("graph-canvas");
      var rect = canvas.getBoundingClientRect();
      Editor._drag = {
        id: id,
        moved: false,
        startX: e.clientX,
        startY: e.clientY,
        offX: e.clientX - rect.left - pos.x,
        offY: e.clientY - rect.top - pos.y,
        canvasRect: rect,
        el: canvas.querySelector('.node[data-id="' +
          (window.CSS && CSS.escape ? CSS.escape(id) : id) + '"]')
      };
      document.addEventListener("mousemove", Editor._onDragMove);
      document.addEventListener("mouseup", Editor._onDragEnd);
    },

    _onDragMove: function (e) {
      var d = Editor._drag;
      if (!d) return;
      if (Math.abs(e.clientX - d.startX) > 3 ||
          Math.abs(e.clientY - d.startY) > 3) {
        d.moved = true;
      }
      var x = e.clientX - d.canvasRect.left - d.offX;
      var y = e.clientY - d.canvasRect.top - d.offY;
      x = Math.max(0, x);
      y = Math.max(0, y);
      window.Lab.spec.positions[d.id] = { x: x, y: y };
      if (d.el) {
        d.el.style.left = x + "px";
        d.el.style.top = y + "px";
      }
      Editor._redrawEdges();
    },

    _onDragEnd: function (e) {
      var d = Editor._drag;
      document.removeEventListener("mousemove", Editor._onDragMove);
      document.removeEventListener("mouseup", Editor._onDragEnd);
      Editor._drag = null;
      if (d && !d.moved) {
        // treat as a click -> select node
        window.Lab.selectedNodeId = d.id;
        // re-render to update selection highlight
        Editor.render();
        if (typeof Inspector !== "undefined" && Inspector.show) {
          Inspector.show(d.id);
        }
      }
    },

    // create a node from a palette button (op name) or "Constant".
    addNode: function (opOrKind) {
      var node;
      if (opOrKind === "Constant" || opOrKind === "constant") {
        node = {
          id: window.Lab.uid("const"),
          kind: "constant",
          tensor: { dtype: "FLOAT", dims: [], values: [0] }
        };
      } else {
        var def = window.Lab.opMap[opOrKind];
        if (!def) return;
        var attrs = {};
        (def.attrs || []).forEach(function (a) {
          attrs[a.name] = Editor._cloneDefault(a.default);
        });
        node = {
          id: window.Lab.uid(opOrKind),
          kind: "op",
          op: opOrKind,
          inputs: [],
          attrs: attrs
        };
      }
      window.Lab.spec.nodes.push(node);
      placeNew(node.id);
      window.Lab.selectedNodeId = node.id;
      Editor.render();
      if (typeof Inspector !== "undefined" && Inspector.show) {
        Inspector.show(node.id);
      }
    },

    _cloneDefault: function (v) {
      if (Array.isArray(v)) return v.slice();
      return v;
    }
  };

  // ==================================================================
  // Inspector
  // ==================================================================
  var Inspector = {
    show: function (id) {
      var host = document.getElementById("inspector");
      if (!host) return;
      host.innerHTML = "";
      var node = nodeById(id);
      if (!node) {
        var hint = document.createElement("div");
        hint.className = "placeholder";
        hint.textContent = "Select a node to edit it.";
        host.appendChild(hint);
        return;
      }
      window.Lab.selectedNodeId = id;

      // title
      var titleWrap = document.createElement("div");
      titleWrap.className = "insp-title";
      var lab = document.createElement("span");
      lab.className = "insp-node-kind";
      lab.textContent = "Node";
      var name = document.createElement("div");
      name.className = "insp-node-title";
      name.textContent = nodeLabel(node) + "  ";
      var idTag = document.createElement("span");
      idTag.className = "insp-node-id";
      idTag.textContent = node.id;
      name.appendChild(idTag);
      titleWrap.appendChild(lab);
      titleWrap.appendChild(name);
      host.appendChild(titleWrap);

      if (node.kind === "input") {
        Inspector._note(host, "Graph input (FLOAT 1x10x30x30 one-hot grid). " +
          "No editable fields.");
      } else if (node.kind === "output") {
        Inspector._renderOutput(host, node);
      } else if (node.kind === "constant") {
        Inspector._renderConstant(host, node);
      } else if (node.kind === "op") {
        Inspector._renderOp(host, node);
      }

      // Delete (not for input/output -- those are required singletons).
      if (node.kind === "constant" || node.kind === "op") {
        var del = document.createElement("button");
        del.type = "button";
        del.className = "btn btn-danger";
        del.textContent = "Delete Node";
        del.addEventListener("click", function () {
          Inspector._deleteNode(node.id);
        });
        host.appendChild(del);
      }
    },

    _note: function (host, text) {
      var n = document.createElement("div");
      n.className = "insp-doc";
      n.textContent = text;
      host.appendChild(n);
    },

    // every node except the output node produces a tensor that can be wired.
    _producerOptions: function (excludeId) {
      var nodes = window.Lab.spec.nodes || [];
      var opts = [];
      for (var i = 0; i < nodes.length; i++) {
        var nd = nodes[i];
        if (nd.id === excludeId) continue;
        if (!producesTensor(nd)) continue;
        opts.push({ id: nd.id, label: nodeLabel(nd) + " (" + nd.id + ")" });
      }
      return opts;
    },

    // a labeled <select> writing into node.inputs[slot].
    _inputSelect: function (node, slot, slotLabel) {
      var wrap = document.createElement("div");
      wrap.className = "insp-field";
      var lbl = document.createElement("label");
      lbl.className = "insp-label";
      lbl.textContent = slotLabel;
      wrap.appendChild(lbl);

      var sel = document.createElement("select");

      var blank = document.createElement("option");
      blank.value = "";
      blank.textContent = "-- none --";
      sel.appendChild(blank);

      var opts = Inspector._producerOptions(node.id);
      for (var i = 0; i < opts.length; i++) {
        var o = document.createElement("option");
        o.value = opts[i].id;
        o.textContent = opts[i].label;
        sel.appendChild(o);
      }

      node.inputs = node.inputs || [];
      sel.value = node.inputs[slot] || "";

      sel.addEventListener("change", function () {
        node.inputs = node.inputs || [];
        // pad with blanks so the slot index is valid
        while (node.inputs.length <= slot) node.inputs.push("");
        node.inputs[slot] = sel.value;
        Inspector._mutated();
      });

      wrap.appendChild(sel);
      return wrap;
    },

    _renderOutput: function (host, node) {
      node.inputs = node.inputs || [];
      var sec = document.createElement("div");
      sec.className = "insp-section";
      var h = document.createElement("div");
      h.className = "insp-section-head";
      h.textContent = "Inputs";
      sec.appendChild(h);
      sec.appendChild(Inspector._inputSelect(node, 0, "source"));
      host.appendChild(sec);
    },

    _renderOp: function (host, node) {
      var def = opDef(node);
      node.inputs = node.inputs || [];
      node.attrs = node.attrs || {};

      // ---- inputs ----
      var inSec = document.createElement("div");
      inSec.className = "insp-section";
      var inHead = document.createElement("div");
      inHead.className = "insp-section-head";
      inHead.textContent = "Inputs";
      inSec.appendChild(inHead);

      var slots = (def && def.inputs) || [];
      for (var s = 0; s < slots.length; s++) {
        var slotName = slots[s].name + (slots[s].optional ? " (optional)" : "");
        inSec.appendChild(Inspector._inputSelect(node, s, slotName));
      }

      // variadic: allow extra input rows beyond the declared slots.
      if (def && def.variadic) {
        var base = slots.length;
        // render any extra inputs already present
        for (var e = base; e < node.inputs.length; e++) {
          inSec.appendChild(Inspector._variadicRow(node, e));
        }
        var addBtn = document.createElement("button");
        addBtn.type = "button";
        addBtn.className = "btn insp-add-input";
        addBtn.textContent = "+ add input";
        addBtn.addEventListener("click", function () {
          node.inputs = node.inputs || [];
          node.inputs.push("");
          Inspector._mutated();
        });
        inSec.appendChild(addBtn);
      }
      host.appendChild(inSec);

      // ---- attrs ----
      var attrs = (def && def.attrs) || [];
      if (attrs.length) {
        var atSec = document.createElement("div");
        atSec.className = "insp-section";
        var atHead = document.createElement("div");
        atHead.className = "insp-section-head";
        atHead.textContent = "Attributes";
        atSec.appendChild(atHead);
        for (var a = 0; a < attrs.length; a++) {
          atSec.appendChild(Inspector._attrEditor(node, attrs[a]));
        }
        host.appendChild(atSec);
      }
    },

    // a variadic extra-input row with a remove button.
    _variadicRow: function (node, slot) {
      var wrap = document.createElement("div");
      wrap.className = "insp-variadic-row";

      var sel = Inspector._inputSelect(node, slot, "data_" + slot);
      // make the inner select shrink so the remove button fits beside it
      sel.classList.add("insp-variadic-select");
      wrap.appendChild(sel);

      var rm = document.createElement("button");
      rm.type = "button";
      rm.className = "insp-remove-input";
      rm.textContent = "x";
      rm.title = "remove this input";
      rm.addEventListener("click", function () {
        node.inputs.splice(slot, 1);
        Inspector._mutated();
      });
      wrap.appendChild(rm);
      return wrap;
    },

    // typed attribute editor based on attr.type.
    _attrEditor: function (node, attr) {
      var wrap = document.createElement("div");
      wrap.className = "insp-field";
      var lbl = document.createElement("label");
      lbl.className = "insp-label";
      lbl.textContent = attr.name;
      wrap.appendChild(lbl);

      node.attrs = node.attrs || {};
      var cur = node.attrs[attr.name];
      if (cur === undefined) cur = attr.default;

      var input;
      switch (attr.type) {
        case "int":
        case "float":
          input = document.createElement("input");
          input.type = "number";
          if (attr.type === "float") input.step = "any";
          input.value = (cur === undefined || cur === null) ? "" : cur;
          input.addEventListener("input", function () {
            var v = input.value === "" ? 0 : Number(input.value);
            node.attrs[attr.name] = (attr.type === "int")
              ? Math.trunc(v) : v;
            // don't full re-render on every keystroke (keeps focus)
            window.Lab.lastScore = null;
          });
          break;

        case "ints":
        case "floats":
          input = document.createElement("input");
          input.type = "text";
          input.value = Array.isArray(cur) ? cur.join(", ")
            : (cur == null ? "" : String(cur));
          input.placeholder = "comma-separated";
          input.addEventListener("input", function () {
            node.attrs[attr.name] = Inspector._parseNumList(
              input.value, attr.type === "ints");
            window.Lab.lastScore = null;
          });
          break;

        case "dtype":
          input = document.createElement("select");
          var dtypes = window.Lab.dtypes || [];
          for (var i = 0; i < dtypes.length; i++) {
            var o = document.createElement("option");
            o.value = dtypes[i].value;
            o.textContent = dtypes[i].name;
            input.appendChild(o);
          }
          input.value = (cur == null) ? (dtypes[0] && dtypes[0].value) : cur;
          input.addEventListener("change", function () {
            node.attrs[attr.name] = Number(input.value);
            window.Lab.lastScore = null;
          });
          break;

        case "string":
        default:
          input = document.createElement("input");
          input.type = "text";
          input.value = (cur == null) ? "" : String(cur);
          input.addEventListener("input", function () {
            node.attrs[attr.name] = input.value;
            window.Lab.lastScore = null;
          });
          break;
      }
      wrap.appendChild(input);
      return wrap;
    },

    _renderConstant: function (host, node) {
      node.tensor = node.tensor || { dtype: "FLOAT", dims: [], values: [0] };
      var t = node.tensor;

      var sec = document.createElement("div");
      sec.className = "insp-section";
      var head = document.createElement("div");
      head.className = "insp-section-head";
      head.textContent = "Tensor";
      sec.appendChild(head);

      // dtype select
      var dWrap = document.createElement("div");
      dWrap.className = "insp-field";
      var dLbl = document.createElement("label");
      dLbl.className = "insp-label";
      dLbl.textContent = "dtype";
      dWrap.appendChild(dLbl);
      var dSel = document.createElement("select");
      var dtypes = window.Lab.dtypes || [];
      for (var i = 0; i < dtypes.length; i++) {
        var o = document.createElement("option");
        o.value = dtypes[i].name;       // spec carries the dtype NAME
        o.textContent = dtypes[i].name;
        dSel.appendChild(o);
      }
      dSel.value = t.dtype || "FLOAT";
      dSel.addEventListener("change", function () {
        t.dtype = dSel.value;
        window.Lab.lastScore = null;
      });
      dWrap.appendChild(dSel);
      sec.appendChild(dWrap);

      // dims
      var dimWrap = document.createElement("div");
      dimWrap.className = "insp-field";
      var dimLbl = document.createElement("label");
      dimLbl.className = "insp-label";
      dimLbl.textContent = "dims";
      dimWrap.appendChild(dimLbl);
      var dimIn = document.createElement("input");
      dimIn.type = "text";
      dimIn.placeholder = "e.g. 10, 10, 1, 1   (blank = scalar)";
      dimIn.value = Array.isArray(t.dims) ? t.dims.join(", ") : "";
      dimIn.addEventListener("input", function () {
        t.dims = Inspector._parseNumList(dimIn.value, true);
        window.Lab.lastScore = null;
      });
      dimWrap.appendChild(dimIn);
      sec.appendChild(dimWrap);

      // values
      var valWrap = document.createElement("div");
      valWrap.className = "insp-field";
      var valLbl = document.createElement("label");
      valLbl.className = "insp-label";
      valLbl.textContent = "values";
      valWrap.appendChild(valLbl);
      var valIn = document.createElement("textarea");
      valIn.placeholder = "comma-separated; length must equal prod(dims)";
      valIn.value = Array.isArray(t.values) ? t.values.join(", ")
        : (t.values == null ? "" : String(t.values));
      valIn.addEventListener("input", function () {
        t.values = Inspector._parseNumList(valIn.value, false);
        window.Lab.lastScore = null;
      });
      valWrap.appendChild(valIn);

      // small hint about expected length
      var hint = document.createElement("div");
      hint.className = "insp-doc";
      function updateHint() {
        var prod = 1;
        var dims = Array.isArray(t.dims) ? t.dims : [];
        for (var k = 0; k < dims.length; k++) prod *= dims[k];
        var have = Array.isArray(t.values) ? t.values.length : 0;
        hint.textContent = "need " + prod + " value(s), have " + have;
      }
      updateHint();
      dimIn.addEventListener("input", updateHint);
      valIn.addEventListener("input", updateHint);
      valWrap.appendChild(hint);
      sec.appendChild(valWrap);

      host.appendChild(sec);
    },

    // parse "1, 2, 3" -> [1,2,3]; integer=true truncates. Empty -> [].
    _parseNumList: function (str, integer) {
      if (str == null) return [];
      var parts = String(str).split(",");
      var out = [];
      for (var i = 0; i < parts.length; i++) {
        var s = parts[i].trim();
        if (s === "") continue;
        var v = Number(s);
        if (isNaN(v)) continue;
        out.push(integer ? Math.trunc(v) : v);
      }
      return out;
    },

    // remove a node and any references to it, then re-render.
    _deleteNode: function (id) {
      var nodes = window.Lab.spec.nodes || [];
      var kept = [];
      for (var i = 0; i < nodes.length; i++) {
        if (nodes[i].id === id) continue;
        var nd = nodes[i];
        if (nd.inputs) {
          nd.inputs = nd.inputs.map(function (x) {
            return x === id ? "" : x;
          });
        }
        kept.push(nd);
      }
      window.Lab.spec.nodes = kept;
      delete window.Lab.spec.positions[id];
      if (window.Lab.selectedNodeId === id) window.Lab.selectedNodeId = null;
      window.Lab.lastScore = null;

      Editor.render();
      var host = document.getElementById("inspector");
      if (host) {
        host.innerHTML = "";
        var hint = document.createElement("div");
        hint.className = "placeholder";
        hint.textContent = "Select a node to edit it.";
        host.appendChild(hint);
      }
    },

    // an edit that changes graph topology -> rebuild canvas + edges + inspector.
    _mutated: function () {
      window.Lab.lastScore = null;
      Editor.render();
      if (window.Lab.selectedNodeId) Inspector.show(window.Lab.selectedNodeId);
    }
  };

  window.Editor = Editor;
  window.Inspector = Inspector;
})();
