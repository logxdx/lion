// "Parse documents" in the chat UI's sidebar, under "New chat" and "Search": opens lion's parse page (/parse, hyperparse).
// Loaded by index.html (brand/rebrand.py adds the <script>). The entry is a copy of the sidebar's Search entry (same look
// in both themes) with its own icon and label, added at the end of that group and added again whenever the sidebar is
// rendered anew (opened, resized). If the UI's markup changes so that no Search entry is found, nothing is added.
(() => {
  const ID = "lion-parse-entry";
  const PAGE = "/parse";
  // lucide "file-text", the icon set the UI uses
  const ICON = '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>' +
               '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>';

  function searchEntry() {
    for (const b of document.querySelectorAll("button")) {
      const label = [...b.querySelectorAll("span")].find((s) => !s.children.length && s.textContent.trim() === "Search");
      if (label && b.querySelector("svg")) return { button: b, label };
    }
    return null;
  }

  function add() {
    if (document.getElementById(ID)) return;
    const found = searchEntry();
    if (!found) return;
    const wrapper = found.button.parentElement;   // one wrapper per entry; the group holds New chat and Search
    const group = wrapper && wrapper.parentElement;
    if (!group) return;
    const copy = wrapper.cloneNode(true);         // no event handlers come with it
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
      if (e.ctrlKey || e.metaKey) window.open(PAGE, "_blank");
      else location.assign(PAGE);
    });
    group.appendChild(copy);
  }

  let queued = false;
  new MutationObserver(() => {   // the UI changes a lot (streamed replies): look again at most once per frame
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; add(); });
  }).observe(document.body, { childList: true, subtree: true });
  add();
})();
