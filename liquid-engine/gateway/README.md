# liquine-tg: Telegram gateway with an agent loop and observational memory

A small Telegram bot for any OpenAI-compatible `/v1` server: lion or our engines, llama-server, vLLM, SGLang,
Ollama, LM Studio, OpenAI, OpenRouter. Python stdlib only, no pip installs. It runs as its own process and reaches
the model only through the chat completions API. Node is needed only for the web tools.

## Run

```sh
cp gateway/.env.example gateway/.env        # token from @BotFather, your Telegram user id, the server's URL/models
python3 gateway/liquine_tg.py               # or: --env /path/to/file
```

Don't know your user id? Message the bot: it refuses you and tells you your id. Add it to `TELEGRAM_ALLOWED_USERS`.
All settings are listed at the top of `liquine_tg.py`. With no `LIQUINE_MODEL` the bot uses the first model the
server lists; with no `LIQUINE_VL_MODEL` images go to that same model.

## What it does

- Streams replies live, then sends the final text as MarkdownV2.
  - **Private chats** use Telegram's native draft (Bot API `sendMessageDraft`, every 0.5 s). It shows "Thinking…",
    then the tool steps as they run (`🔎 query …` → `✓`) and the answer as it is written.
    - The draft vanishes when the final message is sent, so the steps go with it; the answer ends with a one-line
      🔧 summary.
    - Its own stop button stops the reply.
    - An idle draft (a slow tool) is refreshed every 15 s, since Telegram drops a draft after about 30 s.
  - **Groups**, or `LIQUINE_TG_DRAFTS=0`, or a draft call that fails: a preview message is edited (about once a
    second) and finally replaced by the answer.
  - If Telegram rejects the markup, the final text falls back to plain text. Long replies are split at the 4096 limit,
    and code fences are closed and reopened across the pieces.
- Runs tools in a loop (below): web search and fetch, reminders and scheduled tasks.
- Photos and image documents go to `LIQUINE_VL_MODEL` (e.g. `lfm3-vl`) for that turn only, without tools.
  Later turns see `[image]` plus the reply, so the text model stays loaded.
- One worker per chat keeps turns in order. Different chats run in parallel, up to the server's slots.
- In groups the bot answers only replies to it, `@mentions` and commands.

Commands answer with Telegram inline buttons wherever one fits. Tapped menus update in place, and typed arguments
still work.

| command | buttons | typed form |
|---|---|---|
| `/start` `/help` | a menu: New, Resume, Tools, Model, Reasoning, Reminders, Memory, Status, System prompt, Tool rounds | |
| `/new` | ↩️ back to the previous session, 📂 all sessions | |
| `/resume` | one per recent session, 🆕 New session | `/resume N`, `/resume #id` |
| `/clear` | 🧹 Clear / Cancel confirmation | `/clear now` |
| `/forget` | 🗑 Forget / Cancel confirmation | `/forget now` |
| `/memory` | 🧠 Compact now, 🗑 Forget… | |
| `/think` | On / Off | `/think on\|off` |
| `/model` | one per model the server lists | `/model NAME` |
| `/system` | ✏️ Change (asks for the new prompt with a forced reply), ↩️ Reset to default | `/system <text>`, `/system reset` |
| `/tools` | one toggle per tool; All / None / Default | `/tools on\|off NAME…`, `/tools all\|none\|default` |
| `/rounds` | presets 1, 3, 6, 10, 20, 50, 100 and Default | `/rounds N` (1-100), `/rounds default` |
| `/reminders` | ❌ one per reminder | `/reminders cancel N` |
| `/status` | Model, Tools, Reasoning, Memory, Reminders | |
| `/retry` `/undo` `/stop` `/compact` | see below | |

Buttons on replies:
- **While a reply is generated**, the draft's stop button (private chats) or the preview message's ⏹ **Stop**
  (groups) acts at once, like `/stop`.
- **The newest answer** has 🔁 **Retry** and ↩️ **Undo**. They move to each new answer, so an older reply can't be
  retried by mistake.
- **A reminder** comes with 😴 **10 min** / **1 hour** snooze buttons, plus 🛑 **Stop repeating** for a recurring
  one.

Button taps are acknowledged at once, even while a reply is running, and the action then runs in the chat's queue.

## Agent loop and tools (`tools.py`)

Each reply is a loop. The model is called with the chat's tools (OpenAI `tools`, native `tool_calls`). While it
asks for tools, the bot runs them, appends the results and calls the model again. The preview message shows each
step (`🔎 query ✓`, `🌐 site ✓`), and the answer ends with the tools used (`🔧 web_search ×2 · web_fetch`).

- **Round cap**: at most `LIQUINE_TG_MAX_ROUNDS` (default 50, up to 100) tool rounds per reply, per chat with
  `/rounds`. After the last one the model is called once more without tools and told to answer with what it has, so
  a looping model still replies. The preview shows only the newest 8 steps. A long loop stays inside the context
  through auto-compaction (below).
- **Allowlist per chat**: `/tools` switches tools on and off for that chat (default `LIQUINE_TG_TOOLS`:
  `web_search,web_fetch,python,reminder`; `pdf` is available but off). Only the chat's tools are sent to the model, and
  a call to any other tool is refused with an error the model sees. `/tools none` makes it a plain chat bot.
- **Guards**:
  - An identical call (same tool, same arguments) runs once per reply; a repeat gets a note to use the earlier
    result.
  - Malformed JSON arguments go back to the model as an error.
  - Long results go to files (below). Once a turn is over, its results shrink to `LIQUINE_TG_OLD_TOOL_CHARS` (2000)
    in the context.
  - `pdf` only reads http(s) URLs, never files on the machine.
  - `/stop` also abandons a running tool call.
- **Storage**: a turn is stored as user → assistant (`tool_calls`) → tool results → … → answer, and only once it
  has an answer. A stopped or failed turn leaves just your message (`/retry` runs it again). `/undo` removes the
  whole turn. The Observer only cuts after a final answer, so a call is never separated from its result.

**Web tools** (`web_search`, `web_fetch`, `pdf`) are the repo's `tools/webtools`. The gateway runs them itself with
node (`LIQUINE_TG_WEBTOOLS`: a folder, default the repo's, once `npm ci` has run there), so they work with any model
server. `LIQUINE_TG_WEBTOOLS=server` uses the model server's `/tools` instead (lion, liquid-server, raon-server or
llama-server serve them), and `off` drops them.

**Reminders and scheduled tasks** (`reminder` tool, one tool with `action` = add / list / cancel):
- *When*: `in_minutes`, or `at` (`HH:MM` for the next one, or `YYYY-MM-DD HH:MM`, local time).
- *Repeat*: `hourly`, `daily`, `weekdays`, `weekly`, `monthly`, or any 5-field cron expression such as
  `30 8 * * 1-5`. The first firing is always a match, so "weekdays at 9", set on a Saturday, starts Monday.
- *Task*: `task=true` makes it a scheduled task. When it fires, the bot carries out the text as an instruction
  (e.g. "search today's AI news and summarise it") and sends the result. Without it, the text is sent as a reminder.
- *Storage and timing*: reminders live in the same sqlite file and survive restarts. Missed ones fire late, with a
  note. Repeats are at least `LIQUINE_TG_MIN_REPEAT` minutes (5) apart, and a chat has at most
  `LIQUINE_TG_MAX_REMINDERS` (50).
- *Ordering*: a scheduled task runs as a turn of its chat, queued behind the reply in progress, and cannot schedule
  further reminders. A reminder is noted in the session after the running turn, so it never lands inside one.

## Python (`tools.py`: `Sandbox`)

The `python` tool runs a short Python 3 program and returns what it prints. It is for calculations (arithmetic,
percentages, dates, units, statistics) and for processing text or data, including saved outputs, which it opens by
their "Full output" path. It is on by default, and the prompt tells the model to use it for maths and not search
the web.

- **Sandbox** (`LIQUINE_TG_PYTHON=bwrap`, the default): `python3 -I` under bubblewrap.
  - Its own namespaces, so no network; `/usr` read-only, a fresh `/tmp`, and no `/home`.
  - The only writable folder is the session's saved-output folder, mounted at its real path and used as the current
    directory.
  - An empty environment, plus limits: `LIQUINE_TG_PYTHON_TIMEOUT` (20 s, then killed), `LIQUINE_TG_PYTHON_MEM_MB`
    (1024), CPU time, 64 MB per written file, 256 open files.
- **Libraries**: the standard library only (`math`, `fractions`, `decimal`, `statistics`, `datetime`, `re`, `json`,
  `csv`…), with no packages.
- **Output**: stdout, then stderr and the exit code when the program failed. Long output goes to a file like any
  tool's.
- **Without bubblewrap** the tool is not offered at all. `LIQUINE_TG_PYTHON=none` runs it without a sandbox (rlimits
  only; only for a bot that nobody else can reach), and `off` removes it.

## Long outputs go to files (`tools.py`: `FileStore`, `read_file`)

This works as pi's `bash`/`read` tools and pi-operator's `spill()` do.

- **The limit**: a tool output longer than `LIQUINE_TG_INLINE_LINES` (200) lines or `LIQUINE_TG_INLINE_CHARS` (4000)
  characters, whichever comes first, is saved whole to a file.
- **What the model sees**: the head (whole lines only), then
  `[Showing lines 1-N of T (C characters). Full output: PATH - read_file(path, offset=N+1) continues, read_file(path, pattern=...) searches it.]`
  It reads the rest when it needs to.
- **`read_file`** returns numbered lines: `offset`/`limit` page through the file, and a page that stops early ends
  with `Use offset=N to continue.` With `pattern` (a case-insensitive regex) it returns only the matching lines,
  with their numbers, each cut at 500 characters as pi's `grep` does.
  - It comes with any other tool, can only read this chat's saved outputs, and its own results are never saved again.
- **Long lines** (minified pages) are wrapped at 1000 characters, so line paging works on them too.
- **Storage**: files live in `files/<chat>/s<session>/` next to the database (`LIQUINE_TG_FILES`). `/clear` deletes
  the session's files, and a daily sweep removes files older than `LIQUINE_TG_FILE_DAYS` (30). Only the head and the
  path are stored in the session.

## Auto-compaction (`compaction.py`)

This follows pi's compaction (pi-coding-agent `core/compaction`).

- **When**: before every model call of a reply, the context is measured as the last call's real token usage plus a
  4-characters-per-token estimate of what came after it. Compaction starts when that passes
  *context window − reserve*.
  - The window comes from the server: `meta.n_ctx` from lion and our engines, `max_model_len` from vLLM,
    `context_length` from OpenRouter, or llama-server's `/props`. Otherwise it is `LIQUINE_TG_CONTEXT_TOKENS`
    (32768).
  - The reserve is `LIQUINE_TG_RESERVE_TOKENS` (16384, at most a quarter of the window). For LFM3 on lion that is
    128k − 16k: compaction starts above 111k.
- **What, in order**:
  1. *History* before this reply goes to the Observer, which turns it into observations (the observational memory
     below).
  2. *The reply's own earlier tool rounds*, if it is still too big (pi's "split turn"), become one checkpoint
     message, written with pi's turn-prefix prompt: original request, progress so far, context needed to continue.
     - The newest `LIQUINE_TG_KEEP_RECENT_TOKENS` (20000) of rounds stay verbatim, and the cut is never at a tool
       result.
     - The paths of saved outputs are listed after the summary, so they can still be read.
     - The summarizer sees pi's serialization (`[User]:`, `[Assistant tool calls]:`, `[Tool result]:`, results cut at
       2000 characters).
     - If the summary call fails, the earlier rounds become one-line stubs.
  3. If even that cannot make room, the model answers now.
- **Overflow recovery**: if the server still refuses with a context-size error, the reply compacts once, keeping only
  the last round, and retries (pi's overflow recovery).
- **Visibility**: the preview shows `🧠 compacted 98k → 31k tokens`, and `/status` shows the context used, the window
  and the compaction point.
- **Between replies**, nothing changes: the Observer compacts history once it passes `OM_OBSERVE_AT`.

## Working with any server (`llm.py`)

Only standard chat completions fields are required. Two extras help our engines and are dropped by themselves when a
server refuses them:
- `chat_template_kwargs.enable_thinking`: `/think`. llama.cpp, vLLM, SGLang and our engines read it; OpenAI rejects it.
- `stream_options.include_usage`: token counts.

After a 400 with either present, the request is retried without them, and they stay off. If a server refuses
`tools` (llama-server without `--jinja`, vLLM without `--enable-auto-tool-choice`, a model without tool support),
that turn is retried without tools. The model then stays tool-less until restart, and `/tools` says why.
Reasoning arrives as `reasoning_content` or `reasoning`; `<think>…</think>` left in the content by servers without a
reasoning parser is hidden and not stored.

## Observational memory (`memory.py`)

This follows Mastra's *Observational Memory*. Instead of retrieving old messages (RAG) or summarising the
whole chat, a background **Observer** writes a dated log of observations, and each turn the model sees:

```
system prompt + <observations> log </observations>   <- changes only when observing; prompt cache keeps hitting
+ the messages not yet observed, verbatim
```

```
Date: 2026-11-24
- 🔴 23:25 User's name is Priya; moving from Pune to Berlin in March for a job at Zalando; has a cat named Mochi.
- 🟡 23:25 User wants a flat in Friedrichshain or Kreuzberg, max 1100 EUR warm, cats allowed.
- 🟡 23:26 Assistant suggested WG-Gesucht, ImmoScout24, Kleinanzeigen.
Current task: finding a flat in Berlin.
```

- **Observer**: runs after a reply once the unobserved messages pass `OM_OBSERVE_AT` tokens (default 6000).
  It turns all but the newest `OM_KEEP_TAIL` messages into observation lines with a priority
  (🔴 user facts and goals, 🟡 context, 🟢 minor), and those messages leave the context.
  They stay in sqlite for `/resume`.
- **Reflector**: once the log passes `OM_REFLECT_AT` tokens (default 3000), it rewrites the log shorter:
  duplicates merged, newest version of changed facts, stale 🟢 lines dropped.
  A rewrite that is not shorter, or not in the log format, is rejected.
- Both are one non-streaming call to the same model, with reasoning off. LFM3-1.7B takes about 1-4 s per call.
  Reasoning on was about 6x slower and ran out of tokens before writing the log.
  Output is filtered down to the log format (the small model sometimes adds preambles, or drafts and then
  rewrites after a stray `</think>`).
- `OM_SCOPE=session` (default): each session has its own memory, and `/new` starts blank.
  `OM_SCOPE=chat`: one log shared by all sessions of a chat, so the bot remembers you across `/new`
  (`/forget` wipes it).

`memory.py` knows nothing about Telegram or the engine. `ObservationalMemory(store, complete)` only needs a
`complete(messages) -> str` callable, so another front end can reuse it.

## Test

```sh
python3 gateway/test_tools.py        # offline: cron, time parsing, the reminder tool
python3 gateway/test_agent.py        # offline: the agent loop against a scripted fake server and fake Telegram
python3 gateway/test_gateway.py      # live: needs a running server (default lion, lfm3 + lfm3-vl); fakes Telegram
```

- `test_agent.py` needs no GPU. It covers:
  - tool rounds, with tool-call deltas streamed OpenAI style;
  - the round cap and its final answer, and dedupe of repeated calls;
  - the allowlist (commands, buttons, refused calls), bad JSON, the `pdf` guard, and `/stop` mid-tool;
  - storage and replay of tool turns, `/undo`, and the Observer boundary;
  - reminders, scheduled tasks, `/reminders` and snooze;
  - the round presets up to 100; long outputs saved to files and read back with read_file; auto-compaction of a
    12-round reply on a model with a 6k window; compact-and-retry after a context overflow;
  - every widget: menus updated in place, Retry/Undo moving to the newest answer, ⏹ Stop on the preview, the
    confirmations, and the ForceReply prompt edit;
  - a strict server that rejects the extras and `tools`.
- `test_gateway.py` covers, with the real model:
  - the commands, streaming and MarkdownV2, sessions, `/stop`, and images (VL swap);
  - recall answered from observations after the raw messages left the context, and the Reflector;
  - tool use: no tool for 12 × 12, `web_search` for a current fact, and a reminder set for the right time that
    fires.

The MarkdownV2 conversion in `tgformat.py` is adapted from
[hermes-agent](https://github.com/NousResearch/hermes-agent) (MIT, Nous Research).
