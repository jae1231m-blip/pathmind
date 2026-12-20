(() => {
  "use strict";

  const card = document.getElementById("card");
  const input = document.getElementById("q");
  const results = document.getElementById("results");
  const statusEl = document.getElementById("status");

  let api = null; // window.go.main.App
  let rt = null; // window.runtime
  let items = [];
  let selected = -1;
  let reqId = 0;
  let debounceTimer = null;

  const call = (method, ...args) => api[method](...args);

  // The Wails runtime (window.go / window.runtime) is injected into the page by
  // the backend; wait for it before wiring anything up.
  function waitForRuntime(done, tries = 240) {
    if (window.go && window.go.main && window.go.main.App && window.runtime) {
      api = window.go.main.App;
      rt = window.runtime;
      done();
      return;
    }
    if (tries <= 0) {
      statusEl.textContent = "Connecting to pathmind…";
      return;
    }
    setTimeout(() => waitForRuntime(done, tries - 1), 50);
  }

  function render(list, query) {
    items = list || [];
    selected = items.length ? 0 : -1;
    results.innerHTML = "";

    if (items.length === 0) {
      if (query) {
        const li = document.createElement("li");
        li.className = "empty";
        li.textContent = "No results";
        results.appendChild(li);
      }
      return;
    }

    const frag = document.createDocumentFragment();
    items.forEach((it, i) => {
      const li = document.createElement("li");
      li.className = "result" + (i === selected ? " selected" : "");
      li.setAttribute("role", "option");
      li.dataset.index = String(i);

      const name = document.createElement("div");
      name.className = "name";
      name.setAttribute("dir", "auto");
      name.textContent = it.name || it.path;

      const dir = document.createElement("div");
      dir.className = "dir";
      dir.setAttribute("dir", "auto");
      dir.textContent = it.dir || "";

      li.appendChild(name);
      li.appendChild(dir);
      li.addEventListener("click", () => {
        selected = i;
        updateSelection();
        openSelected();
      });
      li.addEventListener("mousemove", () => {
        if (selected !== i) {
          selected = i;
          updateSelection();
        }
      });
      frag.appendChild(li);
    });
    results.appendChild(frag);
    updateSelection();
  }

  function updateSelection() {
    const rows = results.querySelectorAll(".result");
    rows.forEach((r, i) => r.classList.toggle("selected", i === selected));
    if (selected >= 0 && rows[selected]) {
      rows[selected].scrollIntoView({ block: "nearest" });
    }
  }

  function doSearch() {
    const q = input.value.trim();
    const id = ++reqId;
    if (!q) {
      render([], "");
      return;
    }
    call("Search", q)
      .then((list) => {
        if (id !== reqId) return; // a newer keystroke superseded this one
        render(list, q);
      })
      .catch((err) => {
        if (id !== reqId) return;
        render([], q);
        statusEl.textContent = "Search failed";
        console.error("pathmind search:", err);
      });
  }

  function openSelected() {
    if (selected < 0 || selected >= items.length) return;
    call("OpenPath", items[selected].path).catch((e) => console.error("pathmind open:", e));
  }

  function move(delta) {
    if (items.length === 0) return;
    selected = selected < 0 ? 0 : (selected + delta + items.length) % items.length;
    updateSelection();
  }

  input.addEventListener("input", () => {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(doSearch, 160);
  });

  document.addEventListener("keydown", (e) => {
    switch (e.key) {
      case "ArrowDown":
        e.preventDefault();
        move(1);
        break;
      case "ArrowUp":
        e.preventDefault();
        move(-1);
        break;
      case "Enter":
        e.preventDefault();
        openSelected();
        break;
      case "Escape":
        e.preventDefault();
        call("HideOverlay").catch(() => {});
        break;
    }
  });

  // Invoked by the backend right after the overlay is shown.
  window.pathmindShow = () => {
    card.classList.remove("show");
    void card.offsetWidth; // restart the pop-in animation
    card.classList.add("show");
    input.focus();
    input.select();
  };

  function applyStatus(s) {
    if (!s) return;
    if (typeof s === "string") {
      statusEl.textContent = s;
      return;
    }
    if (s.message) statusEl.textContent = s.message;
  }

  function refreshStatus() {
    call("Status")
      .then(applyStatus)
      .catch(() => {});
  }

  waitForRuntime(() => {
    if (rt && typeof rt.EventsOn === "function") {
      rt.EventsOn("pathmind:status", (...args) => {
        // Wails may deliver the payload directly or wrapped in an arguments list.
        const payload = Array.isArray(args[0]) ? args[0][0] : args[0];
        applyStatus(payload);
      });
    }
    refreshStatus();
    input.focus();
  });
})();
