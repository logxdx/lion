# liquine-tg: Telegram gateway with observational memory

A small Telegram bot in front of `liquid-server` (or any OpenAI-compatible `/v1` server). Python stdlib only,
no pip installs. It runs as its own process and reaches the engine only over HTTP.

## Run

```sh
./serve.sh                                  # the engine, as usual
cp gateway/.env.example gateway/.env        # token from @BotFather + your Telegram user id
python3 gateway/liquine_tg.py               # or: --env /path/to/file
```

Don't know your user id? Message the bot: it refuses you and tells you your id. Add it to `TELEGRAM_ALLOWED_USERS`.
All settings are listed at the top of `liquine_tg.py`.

## What it does

- Streams replies by editing one message (about 1 edit/s), then sends the final text as MarkdownV2.
  If Telegram rejects the markup, it falls back to plain text. Long replies are split at the 4096 limit,
  and code fences are closed and reopened across the pieces.
- Photos and image documents go to `lfm3-vl` for that turn only. Later turns see `[image]` plus the
  reply, so the text model stays loaded.
- One worker per chat keeps turns in order. Different chats run in parallel, up to the server's slots.
- In groups the bot answers only replies to it, `@mentions` and commands.

| command | |
|---|---|
| `/new` | start a new session (the old one stays, `/resume` brings it back) |
| `/resume` | recent sessions as buttons; `/resume N` (list position) or `/resume #id` |
| `/clear` | wipe the current session's messages (and its memory, in session scope) |
| `/retry` `/undo` | regenerate the last reply / drop the last exchange |
| `/stop` | cancel the reply in progress (the connection is closed, so the server frees the slot) |
| `/memory` `/compact` `/forget` | show the observations / observe and reflect now / wipe them |
| `/think on\|off` `/model` `/system` | per-chat reasoning, model, system prompt (`/system reset`) |
| `/status` `/help` | |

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
python3 gateway/test_gateway.py      # needs a running liquid-server; fakes the Telegram Bot API
```

It covers the commands, streaming and MarkdownV2, sessions, `/stop`, images (VL swap), recall answered from
observations after the raw messages left the context, and the Reflector.

The MarkdownV2 conversion in `tgformat.py` is adapted from
[hermes-agent](https://github.com/NousResearch/hermes-agent) (MIT, Nous Research).
