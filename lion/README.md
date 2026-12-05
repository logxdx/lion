# lion

One web UI and one OpenAI-compatible API in front of the local inference servers of this repo. Each server starts
when a request needs one of its models and stops after 10 minutes idle. Only one runs at a time: they share the GPU.

- **Port:** `http://127.0.0.1:11434/`. The web UI is at `/`; API clients use base URL `http://127.0.0.1:11434/v1`.
- **Models** (`backends.json`):

  | model | server | what for |
  |---|---|---|
  | `lfm3`, `lfm3-vl` | liquid-engine | text; images and video |
  | `d1` | liquid-engine | decisions, at `/v1/systemone` |
  | `raon-1-nano` | raon-engine | text |

- **Web UI:** llama.cpp's chat UI (MIT), branded **Lion**. It runs in llama-server's router mode, so it shows a
  model picker over all models.
- **Document parsing:** [hyperparse](#document-parsing-hyperparse) (PDF to Markdown / JSON on the GPU): the page
  `http://127.0.0.1:11434/parse`, the API at `POST /parse`.
- **Server tools** (`web_search`, `web_fetch`, `pdf`) run in lion itself, so using one never loads a model.

## Document parsing (hyperparse)

hyperparse is the document parsing API: PDF in, Markdown or JSON out (layout, text, OCR, tables, formulas). lion
starts `hyperparse_server` on demand like the other servers, on port 11502, and stops the running model server first
(they share the GPU). Its own API documentation is at `/hyperparse/docs`.

| path | what |
|---|---|
| `GET /parse` | the parse page (`parse.html`), shown inside the chat UI at `/#/parse` (opened on its own, it forwards there) |
| `GET /parse/status` | the page's status: whether hyperparse runs (then its `/models`), which server a parse would stop |
| `POST /parse` | the whole document: JSON (`{"pages": [...], "stats": {...}}`), or Markdown with `?format=markdown` |
| `POST /parse/stream` | NDJSON, one line per page as soon as it is ready |
| `/hyperparse/...` | the rest of hyperparse's API, without the prefix: `/hyperparse/models`, `/hyperparse/metrics`, `/hyperparse/docs` |

**Parse documents in the chat UI.** The sidebar's "Parse documents" entry (under New chat and Search) opens the parse
view in the UI's main area, beside the sidebar, at `/#/parse` (Ctrl+click opens it in a new tab). Back, forward and
reload work. The view stays alive while you use the chat, so a parsed document is still there when you come back.
It looks like the rest of the UI: lion links the UI's own stylesheets into the page (fonts, design tokens), and the page
follows the UI's light / dark theme. Opening it starts nothing: its status comes from lion, and hyperparse starts at the
first Parse. The status line says when a parse would stop a running model server. The view shows the PDF beside the
parsed pages, scrolled together, and the rendered Markdown, the raw Markdown, the JSON and any extracted images, each
to copy or download. The PDF preview (pdf.js) and math (KaTeX) load from jsDelivr; offline, the browser's PDF viewer and
raw TeX are shown instead. The OCR model switch of hyperparse's UI is left out, since a switch would last only until
lion stops hyperparse. A browser opening hyperparse's own UI (`/hyperparse`, `/hyperparse/ui`) is sent to the parse view.
Through lion, that UI's status polling would start hyperparse every 5 s.

**PDF attachments in the chat go through hyperparse.** When a PDF is attached to a message as text (the default; also
the text sent beside the page images when "PDF as images" is on with a vision model), the model gets hyperparse's
Markdown: headings, lists, tables, formulas, reading order, and OCR for scanned pages. Before, it got pdf.js's raw
text items joined. Each file is parsed once, when it is attached; sending reuses that result. If hyperparse fails or is
not installed, the UI falls back to pdf.js as before. Parsing stops the running model server, which the next message
starts again: about 4 s each way, plus re-reading the conversation. To go back to pdf.js, run
`localStorage.setItem("lion.pdfText", "pdfjs")` in the browser console on the Lion page; remove the key to undo.

The PDF goes in as the raw body, a multipart field `file`, or JSON `{"pdf": "<base64>"}`. Options are query parameters:
`ocr=auto|all|none`, `dpi`, `formulas`, `tables`, `table_model`, `order`, `markdown`, `extract`.

```sh
curl --data-binary @doc.pdf -H 'Content-Type: application/pdf' 'http://127.0.0.1:11434/parse?format=markdown'
```

Measured through lion (RTX 4050 Laptop, 193-page born-digital PDF): 4.9 s when hyperparse has to start (it is ready
3.3-3.5 s after the start), 1.4 s once it runs. A swap to or from a model server costs about 4-5 s. hyperparse's GPU memory
peaks at about 3.4 GB in use on the card.

Needs hyperparse installed (`~/.local/bin/hyperparse_server`, from the hyperparse repo's `cmake --install build`) and its
models prepared once (`hyperparse --prepare-models`, about 12 minutes); a start without them would exceed
`start_timeout_s`.

## How a request is served

1. **Pick the server.** The request's `model` decides it. Without a model, the running server is used, or the
   default model's.
2. **Swap if needed.** When another server runs, lion waits until it has no request in flight, then stops it
   (SIGTERM to its process group). Requests for it that arrive meanwhile wait too, so a swap is not starved.
3. **Start the server** and wait for its `/health`. A streamed request gets SSE comments (`: loading ...`) meanwhile,
   so the UI and clients do not time out.
4. **Forward the request.** Streams pass through as they arrive. A client that disconnects closes the upstream
   connection, which cancels the generation there.
5. **Unload when idle.** A server with nothing in flight for `idle_unload_s` (600 s) is stopped.

A swap costs the stop plus the start: a few seconds for these engines.

`/props?model=X` and `/v1/models` never start a server. Props are cached (`~/.cache/lion/props.json`) from the last
time the model's server ran, or built from `backends.json`. Server logs are in `~/.cache/lion/logs/`.

## Run

```sh
make webui                 # the Lion web UI bundle (pinned llama.cpp release, checksum-verified)
make webtools              # node dependencies of the tools (the repo's tools/webtools, shared with both engines)
./serve.sh                 # or: python3 lion.py --config backends.json [--listen host:port] [--idle S] [--no-tools]
```

**The servers.** `backends.json` starts each server as `servers/<name>/serve.sh` (paths are relative to the config) on
an internal port (11500, 11501), with `--no-ui --no-tools`. In this repo, `servers/liquine` and `servers/raon` are
symlinks to `../liquid-engine` and `../raon-engine`. Add another server by editing that file. A server needs:

- `/health`, answering 200 once it is ready;
- the OpenAI routes (for its `models`);
- exit on SIGTERM.

A server can own paths instead of (or besides) models:

- `routes`: paths forwarded to it as they are, whatever the method and body (hyperparse: `/parse`, `/parse/stream`);
- `mount`: a prefix under which every path goes to it without the prefix (`/hyperparse`);
- `page`: lion's own page for it, `{"path", "file", "instead_of"}`. lion serves the file at `path` and the server's
  state at `path/status`, neither of which starts it. A browser asking for a path in `instead_of` is redirected to the
  page.

`ui_dir` and `tools_dir` take a list of candidates; the first present wins (`webui`, then `build/webui`).

**Web UI defaults** (nothing is built into the code; edit the files, no restart needed: they are read at each page
load):

- `system_prompt_file` (default `system_prompt.md`): its text becomes the UI's default system message. The shipped
  one asks for math as `$...$` / `$$...$$`, never in code blocks, so formulas render (KaTeX) instead of showing as
  code. An empty file means no default.
- `ui_settings`: any other setting of the UI's Settings dialog, by its key (e.g. `{"theme": "dark"}`).

The UI applies these defaults on a browser's first visit and on Settings → "Reset to default"; anything changed in
the Settings dialog stays the user's own. A browser that used the UI before keeps its saved settings until reset.

**Installed copy.** Everything lives under `~/lion`, and lion starts as `lion` (`~/.local/bin/lion` → `~/lion/serve.sh`):

```
~/lion/
  serve.sh  lion.py  backends.json  README.md    the gateway
  system_prompt.md                              the web UI's default system message (editable)
  parse.html                                    the parse page (hyperparse)
  webui/                                        the Lion web UI
  tools/webtools/                               web_search, web_fetch, pdf (one copy, shared)
  servers/liquine/                              liquid-server, liquid, its web UI; serve.sh  (liquid-serve)
  servers/raon/                                 raon-server, raon, its web UI; serve.sh      (raon-serve)
```

Each server's `tools` is a symlink to `../../tools`. Its standalone script (`~/.local/bin/liquid-serve`, `raon-serve`)
still runs it alone, with its own UI and tools.

**Port 11434** is also liquid-serve's default: run either lion or a standalone liquid-serve, not both. A standalone
server you start yourself (for example raon-serve on :11435) holds GPU memory that lion then cannot use.

## Checks

`python3 tests/gateway_test.py` runs lion on two fake servers (no GPU) and checks:

- routing by model, start on demand, and no swap between models of one server;
- a swap waits for the request in flight;
- pings while a server starts;
- a disconnected client does not block the next swap;
- idle unload;
- paths owned by a server (a fake hyperparse): raw `/parse` bodies, NDJSON streams, the mount, the parse page and
  its status (neither starts the server), the redirect from the server's own UI;
- the router-mode endpoints and the UI.

## Brand

`brand/` holds:

- `lion-mark.svg`;
- `build_assets.py` (icons and splash screens, `make assets`);
- `rebrand.py` (names, help texts, logo, icons; renames each content-hashed file it changes);
- `lion-parse.js`, which `rebrand.py` adds to the UI's `index.html`:
  - "Parse documents" in the sidebar, as a copy of the Search entry, so it matches both themes. If a new UI bundle has
    no Search entry, the sidebar stays as it is.
  - The parse view at `#/parse`. The UI's router has no such route, so the script places a frame over the main area
    and keeps it there as the sidebar opens, closes or is resized. The entry changes the URL with `pushState`: for a
    hash route it doesn't know, the router would reload the whole page and lose the view's results.
  - `lionPdfText(file)`, which sends PDF attachments to hyperparse. `rebrand.py` makes the UI's PDF-to-text function
    call it first, finding that function by its body rather than its minified name. If the body isn't found exactly
    once, `make webui` stops with an error.
- `rebrand.py` puts a hash of itself and `lion-parse.js` into the service worker's cache name. After a rebuilt UI is
  installed, one plain reload picks up the change, even when the upstream bundle version is the same.
