// Document parsing inside the chat UI: "Parse documents" in the sidebar (under New chat and Search) goes to #/parse,
// where lion's parse page (/parse, hyperparse) fills the UI's main area, beside the sidebar.
//
// Loaded by index.html (brand/rebrand.py adds the <script>). The UI's router has no #/parse route (it shows its 404
// there), so this script lays the page over that area: a frame fixed to the main area's box, kept there as the sidebar
// opens, closes or is resized. The frame is made once and only hidden when another route is opened, so a parsed
// document is still there on coming back (back / forward and reload work too: the route is in the URL).
// The entry changes the URL with pushState, which the router does not see: for a hash route it does not know, it would
// load the whole page again.
// The sidebar entry is a copy of the Search entry (same look in both themes) with its own icon and label, added again
// whenever the sidebar is rendered anew. If the UI's markup changes so that no Search entry is found, nothing is added
// and #/parse still shows the page, over the whole window right of the sidebar.
// PDF attachments: the UI turns a PDF into text for the chat (text mode, and the text beside the page images in image
// mode) with pdf.js, joining each page's text items. rebrand.py makes that function ask lionPdfText(file) first: the
// PDF goes to hyperparse (POST /parse?format=markdown), so the model gets Markdown with headings, lists, tables, formulas
// and reading order, and OCR for scans. The UI extracts a file's text when it is attached and again when the message is
// sent, so each file is parsed once and its result kept. Any failure (hyperparse not installed, an error) returns
// nothing and the UI uses pdf.js as before. localStorage "lion.pdfText" = "pdfjs" turns this off.
// A parse stops the running model server (they share the GPU); the next message starts it again.
(() => {
  // Results by content, not by File object: the UI hands over a new File for the same PDF when the message is sent.
  // Key: name, size and the SHA-256 of the bytes (name and size alone where crypto.subtle is missing: plain http from
  // another host). The last 16 are kept.
  const parsed = new Map();   // key -> Promise<string | null>
  async function key(file) {
    let k = `${file.name || ""}|${file.size}`;
    if (globalThis.crypto && crypto.subtle) {
      const d = new Uint8Array(await crypto.subtle.digest("SHA-256", await file.arrayBuffer()));
      k += "|" + Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
    }
    return k;
  }
  globalThis.lionPdfText = async (file) => {
    try { if (localStorage.getItem("lion.pdfText") === "pdfjs") return null; } catch (_) {}
    if (!(file instanceof Blob)) return null;
    const k = await key(file);
    if (!parsed.has(k)) {
      const job = fetch("/parse?format=markdown", { method: "POST", headers: { "Content-Type": "application/pdf" }, body: file })
        .then(async (r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}: ${(await r.text()).slice(0, 300)}`);
          const text = await r.text();
          return text.trim() ? text : null;
        })
        .catch((e) => {
          console.warn("lion: hyperparse could not parse the PDF, using pdf.js:", e);
          parsed.delete(k);   // the next try asks again
          return null;
        });
      parsed.set(k, job);
      while (parsed.size > 16) parsed.delete(parsed.keys().next().value);
    }
    return parsed.get(k);
  };
})();

(() => {
  const ID = "lion-parse-entry";
  const ROUTE = "#/parse";
  const PAGE = "/parse";
  const TITLE = "Parse documents - Lion";
  // lucide "file-text", the icon set the UI uses
  const ICON = '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>' +
               '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>';
  const onRoute = () => location.hash === ROUTE || location.hash.startsWith(ROUTE + "/") || location.hash.startsWith(ROUTE + "?");

  // ── the sidebar entry ──
  function searchEntry() {
    for (const b of document.querySelectorAll("aside button, button")) {
      const label = [...b.querySelectorAll("span")].find((s) => !s.children.length && s.textContent.trim() === "Search");
      if (label && b.querySelector("svg")) return b;
    }
    return null;
  }

  function entry() {
    let copy = document.getElementById(ID);
    if (!copy) {
      const search = searchEntry();
      const wrapper = search && search.parentElement;   // one wrapper per entry; the group holds New chat and Search
      if (!wrapper || !wrapper.parentElement) return null;
      copy = wrapper.cloneNode(true);                   // no event handlers come with it
      copy.id = ID;
      const button = copy.querySelector("button");
      for (const a of [...button.attributes]) if (a.name !== "class" && a.name !== "type") button.removeAttribute(a.name);
      button.setAttribute("title", "Parse documents with hyperparse");
      button.querySelectorAll("kbd").forEach((k) => k.remove());   // Search's shortcut hint
      const svg = button.querySelector("svg");
      svg.innerHTML = ICON;
      svg.removeAttribute("aria-label");
      const label = [...button.querySelectorAll("span")].find((s) => !s.children.length && s.textContent.trim() === "Search");
      if (label) label.textContent = "Parse documents";
      button.addEventListener("click", (e) => {
        e.preventDefault();
        if (e.ctrlKey || e.metaKey) window.open("/" + ROUTE, "_blank");
        // pushState, not location.hash: the router loads the whole page again for a hash route it does not know
        // (losing the parse view's results); a pushState it does not see, and the route under the view stays as it is
        else if (!onRoute()) { history.pushState(history.state, "", ROUTE); update(); }
      });
      wrapper.parentElement.appendChild(copy);
    }
    const button = copy.querySelector("button");
    const on = onRoute();
    button.style.background = on ? "var(--surface-selected)" : "";   // as the UI marks its current route
    if (on) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
    return copy;
  }

  // ── the page in the main area ──
  let box = null, frame = null, watched = null;
  const resize = new ResizeObserver(() => place());

  function mainArea() {   // the sidebar's sibling: the box the UI's routes are drawn in
    const aside = document.querySelector("aside");
    return aside && aside.parentElement ? [...aside.parentElement.children].find((k) => k !== aside && k.tagName !== "SCRIPT") : null;
  }

  function place() {
    if (!box || box.hidden) return;
    const area = mainArea();
    if (area !== watched) {
      if (watched) resize.unobserve(watched);
      if (area) resize.observe(area);
      watched = area;
    }
    let left = 0, right = innerWidth;
    if (area) {
      const r = area.getBoundingClientRect();
      left = Math.max(0, r.left);
      right = Math.min(innerWidth, r.right);
    }
    box.style.left = left + "px";
    box.style.width = Math.max(0, right - left) + "px";
  }

  function show() {
    if (!box) {
      box = document.createElement("div");
      box.id = "lion-parse-view";
      // under the sidebar (z-index 20: on narrow screens it opens over the main area) and the UI's dialogs
      box.style.cssText = "position:fixed;top:0;bottom:0;z-index:10;background:var(--surface-page)";
      frame = document.createElement("iframe");
      frame.src = PAGE;
      frame.title = "Parse documents";
      frame.style.cssText = "display:block;width:100%;height:100%;border:0;background:transparent";
      box.appendChild(frame);
      document.body.appendChild(box);   // outside the UI's own root, which the UI re-renders
    }
    box.hidden = false;
    place();
    if (document.title !== TITLE) { appTitle = document.title; document.title = TITLE; }
  }

  let appTitle = "";
  function update() {
    entry();
    if (onRoute()) show();
    else if (box && !box.hidden) {
      box.hidden = true;
      // the router did not see #/parse, so going back to the route under it does not title the page again
      if (document.title === TITLE && appTitle) document.title = appTitle;
    }
  }

  addEventListener("hashchange", update);
  addEventListener("popstate", update);
  // the router changes the URL with pushState / replaceState, which fire no event: look after each
  for (const m of ["pushState", "replaceState"]) {
    const orig = history[m];
    history[m] = function (...args) {
      const r = orig.apply(this, args);
      queueMicrotask(update);
      return r;
    };
  }
  addEventListener("resize", place);
  let queued = false;
  const later = () => {   // the UI changes a lot (streamed replies): look again at most once per frame
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; update(); });
  };
  new MutationObserver(later).observe(document.body, { childList: true, subtree: true });
  new MutationObserver(later).observe(document.head, { childList: true, subtree: true, characterData: true });   // <title>
  update();
})();
