/* NeuroGolf Lab -- notes.js
 * Notes: a per-task free-text scratchpad in the right rail. Loads the saved
 *   note when a task is selected (render.js calls Notes.load), debounce-saves
 *   while you type, flushes on blur / task-switch / page unload, and shows a
 *   small save-status indicator. Notes live on disk as notes/taskNNN.md
 *   (GET /api/notes/<n>, POST /api/notes/save).
 *
 * Plain <script> tag. Relies on window.Lab (app.js).
 */
(function () {
  "use strict";

  var COLLAPSE_KEY = "ng_lab_notes_collapsed";
  var SAVE_DELAY = 700;  // ms of idle typing before an auto-save

  var Notes = {
    _task: null,        // task whose note is currently in the textarea
    _timer: null,       // pending debounce timer
    _lastSaved: "",     // last text known to be persisted for _task

    // ----------------------------------------------------------------
    init: function () {
      var ta = document.getElementById("notes-text");
      if (ta) {
        ta.addEventListener("input", function () {
          Notes._setStatus("unsaved");
          Notes._schedule();
        });
        ta.addEventListener("blur", function () { Notes.flush(); });
      }

      // collapsible body (same pattern as the Task list)
      var toggle = document.getElementById("notes-collapse-toggle");
      var body = document.getElementById("notes-body");
      if (toggle && body) {
        function apply(collapsed) {
          body.classList.toggle("is-collapsed", collapsed);
          toggle.classList.toggle("is-collapsed", collapsed);
          toggle.setAttribute("aria-expanded", String(!collapsed));
        }
        var start = false;
        try { start = window.localStorage.getItem(COLLAPSE_KEY) === "1"; } catch (e) {}
        apply(start);
        toggle.addEventListener("click", function () {
          var collapsed = !body.classList.contains("is-collapsed");
          apply(collapsed);
          try { window.localStorage.setItem(COLLAPSE_KEY, collapsed ? "1" : "0"); } catch (e) {}
        });
      }

      // best-effort save if the page is closed mid-edit
      window.addEventListener("beforeunload", function () { Notes._flushSync(); });
    },

    // ----------------------------------------------------------------
    // load the saved note for `taskNum` into the textarea. Flushes any pending
    // edits for the previously-loaded task first so nothing is lost.
    load: function (taskNum) {
      Notes.flush();
      var ta = document.getElementById("notes-text");
      Notes._task = taskNum;
      if (!ta) return;
      if (taskNum == null) {
        ta.value = "";
        Notes._lastSaved = "";
        Notes._setStatus("idle");
        return;
      }
      window.Lab.api("/api/notes/" + taskNum, null).then(function (res) {
        // ignore a stale response if the user already moved on to another task
        if (Notes._task !== taskNum) return;
        var text = (res && res.text) || "";
        ta.value = text;
        Notes._lastSaved = text;
        Notes._setStatus(text ? "saved" : "idle");
      }).catch(function () {
        if (Notes._task === taskNum) Notes._setStatus("idle");
      });
    },

    // ----------------------------------------------------------------
    _schedule: function () {
      if (Notes._timer) clearTimeout(Notes._timer);
      Notes._timer = setTimeout(function () { Notes.flush(); }, SAVE_DELAY);
    },

    // persist the current textarea contents for the current task (if changed).
    flush: function () {
      if (Notes._timer) { clearTimeout(Notes._timer); Notes._timer = null; }
      var ta = document.getElementById("notes-text");
      if (!ta || Notes._task == null) return;
      var text = ta.value;
      if (text === Notes._lastSaved) return;  // nothing to do
      var task = Notes._task;                 // capture: may change before resolve
      Notes._setStatus("saving");
      window.Lab.api("/api/notes/save", { task: task, text: text }).then(function (res) {
        var ok = res && res.ok;
        // only touch shared state / status if we're still on the same task
        if (Notes._task === task) {
          if (ok) {
            Notes._lastSaved = text;
            Notes._setStatus(text ? "saved" : "idle");
          } else {
            Notes._setStatus("error");
          }
        }
      }).catch(function () {
        if (Notes._task === task) Notes._setStatus("error");
      });
    },

    // synchronous best-effort save for page unload (uses sendBeacon).
    _flushSync: function () {
      var ta = document.getElementById("notes-text");
      if (!ta || Notes._task == null) return;
      var text = ta.value;
      if (text === Notes._lastSaved) return;
      try {
        var blob = new Blob([JSON.stringify({ task: Notes._task, text: text })],
          { type: "application/json" });
        if (navigator.sendBeacon) navigator.sendBeacon("/api/notes/save", blob);
      } catch (e) { /* ignore */ }
    },

    // ----------------------------------------------------------------
    _setStatus: function (state) {
      var el = document.getElementById("notes-status");
      if (!el) return;
      el.className = "panel-toggle-count notes-status";
      var txt = "";
      if (state === "saving") { txt = "saving…"; }
      else if (state === "saved") { txt = "saved ✓"; el.classList.add("is-saved"); }
      else if (state === "error") { txt = "save failed"; el.classList.add("is-error"); }
      else if (state === "unsaved") { txt = "unsaved"; el.classList.add("is-unsaved"); }
      el.textContent = txt;
    }
  };

  window.Notes = Notes;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () { Notes.init(); });
  } else {
    Notes.init();
  }
})();
