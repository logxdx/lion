#!/usr/bin/env python3
"""liquine-tg: a small Telegram gateway for any OpenAI-compatible /v1 server (lion, liquid-server, llama-server,
vLLM, SGLang, Ollama, LM Studio, OpenAI, OpenRouter, ...), stdlib only.

Long-polls the Bot API, streams replies by editing a message, keeps sessions in sqlite and compresses old
turns with observational memory (memory.py). Replies run an agent loop over tools (web search/fetch, reminders and
scheduled tasks). Runs as its own process; the model server is only reached over the OpenAI chat API.

Configuration: environment variables, or KEY=value lines in gateway/.env (or the file given with --env):
  TELEGRAM_BOT_TOKEN       token from @BotFather (required)
  TELEGRAM_ALLOWED_USERS   comma-separated Telegram user ids allowed to talk to the bot (required unless
                           TELEGRAM_ALLOW_ALL=1); a stranger is told their id so it can be added
  LIQUINE_URL              server base URL, with /v1 (or OPENAI_BASE_URL; default http://127.0.0.1:11434/v1)
  LIQUINE_MODEL            default model (or OPENAI_MODEL); unset: the server's own default (lion and llama-server
                           report it in /props; followed when it changes), else the first model it lists
  LIQUINE_VL_MODEL         model for turns with an image (default: the chat's model)
  LIQUINE_API_KEY          bearer token, if the server needs one (or OPENAI_API_KEY)
  LIQUINE_TG_WEBTOOLS      where web_search/web_fetch/pdf come from: a tools/webtools folder the gateway runs with
                           node (default: the repo's, when its node_modules is installed), "server" (the model
                           server's GET/POST /tools: lion, liquid-server, raon-server, llama-server) or "off"
  LIQUINE_TG_THINK         1/0: reasoning on by default (default 1; per chat with /think)
  LIQUINE_TG_SYSTEM        default system prompt
  LIQUINE_TG_MAX_TOKENS    per reply, reasoning included (default 8192)
  LIQUINE_TG_DB            sqlite file (default ~/.local/state/liquine-tg/gateway.db)
  OM_SCOPE                 session (default) | chat  - observations per session, or shared by all of a chat's sessions
  OM_OBSERVE_AT            unobserved-message tokens that trigger the Observer (default 6000)
  OM_REFLECT_AT            observation tokens that trigger the Reflector (default 3000)
  OM_KEEP_TAIL             newest messages always kept verbatim (default 4)
  LIQUINE_TG_TOOLS         tools a chat starts with (default web_search,web_fetch,python,reminder; per chat: /tools).
  LIQUINE_TG_PYTHON        the python tool's sandbox: bwrap (default: bubblewrap, no network, only the session's
                           folder writable), none (no sandbox, rlimits only) or off; LIQUINE_TG_PYTHON_TIMEOUT
                           seconds (20) and LIQUINE_TG_PYTHON_MEM_MB (1024) per run
                           The server's tools (GET /tools: web_search, web_fetch, pdf) plus the gateway's `reminder`
  LIQUINE_TOOLS_URL        with LIQUINE_TG_WEBTOOLS=server: where /tools lives (default LIQUINE_URL without /v1)
  LIQUINE_TG_DRAFTS        1 (default): private chats stream into a native Telegram draft (sendMessageDraft) that
                           shows the answer and the tool steps live and vanishes when the reply is sent; 0: edit a
                           preview message instead (always the case in groups)
  LIQUINE_TG_MAX_ROUNDS    tool rounds per reply before the model must answer (default 50, at most 100; /rounds)
  LIQUINE_TG_INLINE_LINES / LIQUINE_TG_INLINE_CHARS  a tool output longer than this (default 200 lines / 4000
                           characters, whichever comes first) is saved to a file; the model gets its head and the path,
                           and reads the rest with read_file (pages, or lines matching a pattern)
  LIQUINE_TG_FILES         where saved outputs go (default: files/ next to the database); kept LIQUINE_TG_FILE_DAYS
                           days (default 30), and /clear deletes the session's
  LIQUINE_TG_CONTEXT_TOKENS  the model's context window (default: what the server reports, else 32768)
  LIQUINE_TG_RESERVE_TOKENS  auto-compaction starts when the context passes window - reserve (default 16384, at
                           most a quarter of the window)
  LIQUINE_TG_KEEP_RECENT_TOKENS  newest tool rounds kept verbatim when a reply itself is compacted (default 20000)
  LIQUINE_TG_OLD_TOOL_CHARS  tool results of earlier turns are clipped to this in the context (default 2000)
  LIQUINE_TG_TOOL_TIMEOUT  seconds per server tool call (default 180)
  LIQUINE_TG_MIN_REPEAT    shortest repeat interval of a reminder, minutes (default 5)
  LIQUINE_TG_MAX_REMINDERS active reminders per chat (default 50)
  TELEGRAM_API_BASE        Bot API base (default https://api.telegram.org; tests point it at a fake)
"""
import argparse
import base64
import collections
import http.client
import json
import os
import queue
import random
import re
import socket
import ssl
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compaction import OVERFLOW, compact_turn, est_tokens  # noqa: E402
from llm import LLM, ServerError  # noqa: E402
from memory import ObservationalMemory, Store  # noqa: E402
import tgformat  # noqa: E402
from tools import (PYTHON_DEF, READ_FILE_DEF, REMINDER_DEF, FileStore, LocalTools, NoTools, Reminders,  # noqa: E402
                   Sandbox, ServerTools, fmt_time)

HERE = os.path.dirname(os.path.abspath(__file__))
WEBTOOLS_DIRS = [os.path.join(HERE, "..", "tools", "webtools"), os.path.join(HERE, "..", "..", "tools", "webtools")]
DEFAULT_SYSTEM = ("You are a helpful, friendly assistant chatting on Telegram. Answer clearly and concisely; "
                  "use short paragraphs and Markdown only when it helps.")
TOOLS_NOTE = ("You can call tools. Call one when it helps: for information you do not have, or for work such as "
              "calculations that you should not do in your head. Answer general knowledge, writing and conversation "
              "directly.")
TOOL_HINTS = {
    "python": "For any calculation (arithmetic, percentages, dates, units, statistics), use python and print() the "
              "result; never search the web for maths.",
    "web_search": "For recent events and current facts (news, prices, versions, schedules, weather), use web_search, "
                  "then web_fetch the best result if the snippets are not enough; cite the links you used.",
    "reminder": "When the user asks to be reminded, or for something to be done at a time or on a schedule, use reminder.",
}
LAST_ROUND = ("You have used all your tool calls for this reply. Answer now from what you already have, and say "
              "briefly if something is still missing.")
MAX_ROUNDS_CAP = 100
ROUND_PRESETS = (1, 3, 6, 10, 20, 50, 100)
MENU = [[("🆕 New session", "cmd:new"), ("📂 Resume", "cmd:resume")],
        [("🧰 Tools", "cmd:tools"), ("🤖 Model", "cmd:model"), ("💭 Reasoning", "cmd:think")],
        [("⏰ Reminders", "cmd:reminders"), ("🧠 Memory", "cmd:memory"), ("📊 Status", "cmd:status")],
        [("📝 System prompt", "cmd:system"), ("🔁 Tool rounds", "cmd:rounds")]]
STOP_KB = [[("⏹ Stop", "stop")]]
ANSWER_KB = [[("🔁 Retry", "act:retry"), ("↩️ Undo", "act:undo")]]
COMMANDS = [
    ("new", "start a new session (the current one is kept for /resume)"),
    ("resume", "list recent sessions, or /resume N to switch"),
    ("clear", "clear the current session, after a confirm button (/clear now skips it)"),
    ("retry", "regenerate the last reply"),
    ("undo", "remove the last exchange"),
    ("stop", "stop the reply being generated"),
    ("memory", "show what the bot remembers (observations)"),
    ("compact", "compress the conversation into memory now"),
    ("forget", "wipe the observation memory, after a confirm button"),
    ("think", "reasoning on/off (buttons; or /think on|off)"),
    ("model", "pick the model (buttons)"),
    ("system", "show the system prompt, with Change / Reset buttons (or /system <text>)"),
    ("tools", "switch tools on/off (buttons; or /tools on|off NAME, all|none|default)"),
    ("rounds", "tool rounds per reply (buttons; or /rounds N, /rounds default)"),
    ("reminders", "reminders and scheduled tasks, tap to cancel"),
    ("status", "session, memory and server status"),
    ("help", "the commands and a button menu"),
]


def visible(text):
    """Content without <think> blocks (servers without a reasoning parser leave them in); an unclosed one hides the rest."""
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
    return text.split("<think>", 1)[0] if "<think>" in text else text


def kb(rows):
    """Inline keyboard from rows of (label, callback data); empty rows are skipped."""
    return {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row] for row in rows if row]}


def mark(on, label):
    return f"✅ {label}" if on else label


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def load_env(path):
    if not path or not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class TGError(Exception):
    def __init__(self, code, desc, retry_after=0):
        super().__init__(f"{code} {desc}")
        self.code, self.desc, self.retry_after = code, desc, retry_after


CONNECT_TIMEOUT = 5  # per address: a dead route (often IPv6) costs this, not the whole request timeout


class NotSent(Exception):
    """A Telegram request that failed before any byte was sent (safe to retry for any method)."""


class Telegram:
    """Bot API client. Connections try each address of the host with a short connect timeout and remember which
    address family worked, so a broken IPv6 route doesn't stall every request (urllib waits the full timeout on the
    first address before trying the next)."""

    def __init__(self, token, base="https://api.telegram.org"):
        u = urllib.parse.urlsplit(base.rstrip("/"))
        self.https, self.host, self.port = u.scheme == "https", u.hostname, u.port or (443 if u.scheme == "https" else 80)
        self.prefix = u.path
        self.api, self.files = f"{u.path}/bot{token}/", f"{u.path}/file/bot{token}/"
        self.family = None  # the address family that last connected
        self.ctx = ssl.create_default_context() if self.https else None

    def _connect(self, timeout):
        addrs = socket.getaddrinfo(self.host, self.port, 0, socket.SOCK_STREAM)
        addrs.sort(key=lambda a: a[0] != self.family)  # the family that worked last goes first
        err = None
        for family, kind, proto, _, addr in addrs:
            s = socket.socket(family, kind, proto)
            s.settimeout(CONNECT_TIMEOUT)
            try:
                s.connect(addr)
            except OSError as e:
                err = e
                s.close()
                continue
            if self.family != family:
                if self.family is not None or family != addrs[0][0]:
                    log(f"telegram: connecting over {'IPv6' if family == socket.AF_INET6 else 'IPv4'}")
                self.family = family
            s.settimeout(timeout)
            return self.ctx.wrap_socket(s, server_hostname=self.host) if self.https else s
        raise err or OSError(f"cannot resolve {self.host}")

    def _request(self, method, path, body, timeout):
        conn = (http.client.HTTPSConnection if self.https else http.client.HTTPConnection)(self.host, self.port,
                                                                                            timeout=timeout)
        try:
            conn.sock = self._connect(timeout)
        except OSError as err:  # connect or TLS handshake: the request was never sent
            raise NotSent() from err
        try:
            conn.request(method, path, body, {"Content-Type": "application/json"} if body is not None else {})
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    # methods that are safe to send twice (a lost response is retried); others are retried only if nothing was sent
    IDEMPOTENT = {"getMe", "getUpdates", "getFile", "setMyCommands", "editMessageText", "editMessageReplyMarkup",
                  "answerCallbackQuery", "sendChatAction", "deleteMessage", "sendMessageDraft"}

    def __call__(self, method, **params):
        """Every keyword goes to Telegram, `timeout` too (getUpdates' long poll: Telegram holds the request that many
        seconds while there is nothing new); the HTTP timeout is that plus 30 s. Network failures are retried
        (3 tries, 1 s then 2 s apart) when the request never left (connect or TLS handshake failed) or the method is
        idempotent."""
        body, timeout = json.dumps(params).encode(), 30 + int(params.get("timeout") or 0)
        for attempt in range(3):
            try:
                status, data = self._request("POST", self.api + method, body, timeout)
                break
            except NotSent as err:
                cause = err.__cause__
            except OSError as err:
                if method not in self.IDEMPOTENT:
                    raise
                cause = err
            if attempt == 2:
                raise cause
            log(f"telegram {method}: {type(cause).__name__}: {cause}; retrying")
            time.sleep(1 + attempt)
        try:
            j = json.loads(data)
        except ValueError:
            raise TGError(status, data[:200].decode(errors="replace")) from None
        if not j.get("ok"):
            raise TGError(j.get("error_code", status), j.get("description", ""),
                          (j.get("parameters") or {}).get("retry_after", 0))
        return j["result"]

    def download(self, file_id):
        path = self("getFile", file_id=file_id)["file_path"]
        status, data = self._request("GET", self.files + path, None, 60)
        if status != 200:
            raise TGError(status, f"file download failed ({status})")
        return data, path


class Gateway:
    def __init__(self):
        e = os.environ.get
        self.tg = Telegram(e("TELEGRAM_BOT_TOKEN", ""), e("TELEGRAM_API_BASE", "https://api.telegram.org"))
        self.allowed = {int(x) for x in e("TELEGRAM_ALLOWED_USERS", "").replace(" ", "").split(",") if x}
        self.allow_all = e("TELEGRAM_ALLOW_ALL", "0") == "1"
        self.llm = LLM(e("LIQUINE_URL") or e("OPENAI_BASE_URL") or "http://127.0.0.1:11434/v1",
                       e("LIQUINE_MODEL") or e("OPENAI_MODEL") or "", e("LIQUINE_API_KEY") or e("OPENAI_API_KEY"),
                       log=log)
        self.model_pinned = bool(self.llm.model)  # LIQUINE_MODEL set: never follow the server's default
        self.vl_model = e("LIQUINE_VL_MODEL", "")
        self.think_default = e("LIQUINE_TG_THINK", "1") == "1"
        self.system_default = e("LIQUINE_TG_SYSTEM", DEFAULT_SYSTEM)
        self.max_tokens = int(e("LIQUINE_TG_MAX_TOKENS", "8192"))
        db = os.path.expanduser(e("LIQUINE_TG_DB", "~/.local/state/liquine-tg/gateway.db"))
        os.makedirs(os.path.dirname(db), exist_ok=True)
        self.store = Store(db)
        self.mem = ObservationalMemory(
            self.store, self._complete, scope=e("OM_SCOPE", "session"), observe_at=int(e("OM_OBSERVE_AT", "6000")),
            reflect_at=int(e("OM_REFLECT_AT", "3000")), keep_tail=int(e("OM_KEEP_TAIL", "4")), log=log,
            old_tool_chars=int(e("LIQUINE_TG_OLD_TOOL_CHARS", "2000")))
        timeout, where = int(e("LIQUINE_TG_TOOL_TIMEOUT", "180")), e("LIQUINE_TG_WEBTOOLS", "")
        if where == "off":
            self.web_tools = NoTools()
        elif where == "server":
            self.web_tools = ServerTools(e("LIQUINE_TOOLS_URL") or re.sub(r"/v1/?$", "", self.llm.base),
                                         self.llm.api_key, timeout, log)
        else:  # a folder, or the first usable default one; the gateway runs the tools itself
            d = where or next((p for p in WEBTOOLS_DIRS if LocalTools.usable(p)), WEBTOOLS_DIRS[0])
            self.web_tools = LocalTools(os.path.realpath(d), e("LIQUINE_TG_NODE", "node"), timeout, log)
        self.sandbox = Sandbox(e("LIQUINE_TG_PYTHON", "bwrap"), timeout=int(e("LIQUINE_TG_PYTHON_TIMEOUT", "20")),
                               mem_mb=int(e("LIQUINE_TG_PYTHON_MEM_MB", "1024")))
        self.tools_default = [x for x in e("LIQUINE_TG_TOOLS", "web_search,web_fetch,python,reminder").replace(" ", "").split(",")
                              if x]
        self.max_rounds = max(1, min(MAX_ROUNDS_CAP, int(e("LIQUINE_TG_MAX_ROUNDS", "50"))))
        self.drafts = e("LIQUINE_TG_DRAFTS", "1") == "1"  # stream private chats into native drafts
        self.files = FileStore(os.path.expanduser(e("LIQUINE_TG_FILES") or os.path.join(os.path.dirname(db), "files")),
                               int(e("LIQUINE_TG_INLINE_LINES", "200")), int(e("LIQUINE_TG_INLINE_CHARS", "4000")),
                               keep_days=int(e("LIQUINE_TG_FILE_DAYS", "30")), log=log)
        self.ctx_override = int(e("LIQUINE_TG_CONTEXT_TOKENS", "0"))
        self.reserve = int(e("LIQUINE_TG_RESERVE_TOKENS", "16384"))
        self.keep_recent = int(e("LIQUINE_TG_KEEP_RECENT_TOKENS", "20000"))
        self.ctx_cache = {}     # model -> (window tokens, when looked up)
        self.last_answer = {}   # chat -> message id of the newest answer (the one with Retry/Undo buttons)
        self.awaiting = {}      # chat -> (what, prompt message id): a ForceReply question waiting for its answer
        self.reminders = Reminders(self.store, self.fire_reminder, int(e("LIQUINE_TG_MIN_REPEAT", "5")),
                                   int(e("LIQUINE_TG_MAX_REMINDERS", "50")), log)
        self.queues, self.cancels, self.lock = {}, {}, threading.Lock()
        self.me = None

    # ---- plumbing -------------------------------------------------------------------------------------------
    def _complete(self, messages):
        """One memory (Observer/Reflector) call: reasoning off, low temperature."""
        return self.llm.chat(messages, think=False, temperature=0.3, max_tokens=3000)["content"]

    def send(self, chat_id, text, md=True, edit=None, buttons=None, **kw):
        """Send (or edit message `edit` into) `text`, split at Telegram's limit; MarkdownV2 with a plain-text
        fallback when Telegram rejects the markup. `buttons` (rows of (label, callback data)) go on the last piece.
        Returns the id of the last message."""
        mid, pieces = None, tgformat.split(text or "(empty)")
        for i, piece in enumerate(pieces):
            extra = {"reply_markup": kb(buttons)} if buttons and i == len(pieces) - 1 else {}
            mid = self._send_piece(chat_id, piece, edit if i == 0 else None, md, **kw, **extra)
        return mid

    def panel(self, chat_id, text, buttons, edit=None):
        """A message with inline buttons; with `edit`, the tapped message is updated in place."""
        if not edit:
            return self.send(chat_id, text, md=False, buttons=buttons)
        extra = {"reply_markup": kb(buttons)} if buttons else {}
        try:
            self.tg("editMessageText", chat_id=chat_id, message_id=edit, text=text[:4000], **extra)
        except TGError as err:
            if "not modified" not in err.desc:
                raise
        return edit

    def strip_buttons(self, chat_id, mid):
        if mid:
            try:
                self.tg("editMessageReplyMarkup", chat_id=chat_id, message_id=mid)
            except TGError:
                pass

    def _send_piece(self, chat_id, piece, target, md, **kw):
        if md:
            try:
                return self._send1(chat_id, tgformat.format_md2(piece), target, parse_mode="MarkdownV2", **kw)
            except TGError as err:
                if "not modified" in err.desc:
                    return target
                if err.code != 400:
                    raise
                log(f"MarkdownV2 rejected ({err.desc}); sending plain text")
        try:
            return self._send1(chat_id, piece, target, **kw)
        except TGError as err:
            if "not modified" in err.desc:
                return target
            raise

    def _send1(self, chat_id, text, edit=None, **kw):
        if edit:
            self.tg("editMessageText", chat_id=chat_id, message_id=edit, text=text, **kw)
            return edit
        return self.tg("sendMessage", chat_id=chat_id, text=text, **kw)["message_id"]

    def settings(self, chat_id):
        sid, s = self.store.chat(chat_id)
        return sid, {"think": s.get("think", self.think_default), "system": s.get("system", self.system_default),
                     "model": s.get("model") or self.default_model(), "tools": s.get("tools", self.tools_default),
                     "rounds": s.get("rounds", self.max_rounds)}

    def default_model(self):
        """LIQUINE_MODEL when set; else the server's own default (a router such as lion reports it in /props),
        else the first model it lists. Looked up again every 5 min (every 30 s while nothing answered), so changing
        lion's default_model changes the bot's."""
        if self.model_pinned:
            return self.llm.model
        wait = 300 if self.llm.model else 30
        if time.time() - getattr(self, "_model_tried", 0) > wait:
            self._model_tried = time.time()
            m = self.llm.server_default()
            if not m:
                try:
                    m = (self.llm.models() or [""])[0]
                except Exception:
                    m = None
            if m and m != self.llm.model:
                if self.llm.model:
                    log(f"default model is now {m} (was {self.llm.model})")
                self.llm.model = m
        return self.llm.model

    def all_tools(self):
        """{name: (title, definition)} for every tool a chat can enable right now."""
        wt = self.web_tools
        out = {n: (wt.titles.get(n, n), d) for n, d in wt.available().items()}
        if self.sandbox.ok:
            out["python"] = ("Python, sandboxed: calculations and data", PYTHON_DEF)
        out["reminder"] = ("Reminders and scheduled tasks", REMINDER_DEF)
        return out

    # ---- update loop ----------------------------------------------------------------------------------------
    def run(self):
        delay = 3
        while True:  # Telegram unreachable at startup: keep trying rather than exit
            try:
                self.me = self.tg("getMe")
                break
            except TGError:
                raise  # a real answer (bad token...): retrying will not help
            except Exception as err:
                log(f"telegram unreachable ({type(err).__name__}: {err}); retrying in {delay} s")
                time.sleep(delay)
                delay = min(delay * 2, 60)
        try:
            self.tg("setMyCommands", commands=[{"command": c, "description": d} for c, d in COMMANDS])
        except TGError as err:
            log("setMyCommands failed:", err)
        try:
            log("server models:", ", ".join(self.llm.models()), f"(default {self.default_model()})")
        except Exception as err:
            log(f"warning: server not reachable at {self.llm.base}: {err}")
        if not self.allowed and not self.allow_all:
            log("warning: TELEGRAM_ALLOWED_USERS is empty: every user is refused (they are told their id)")
        log(f"tools: {', '.join(self.all_tools())} (default {', '.join(self.tools_default)}; "
            f"{self.max_rounds} rounds per reply); web tools: {self.web_tools.where}"
            + (f" UNAVAILABLE: {self.web_tools.error}" if self.web_tools.error else ""))
        threading.Thread(target=self.reminders.run, daemon=True, name="reminders").start()

        def sweep():  # saved outputs older than LIQUINE_TG_FILE_DAYS go, at start and then daily
            while True:
                self.files.sweep()
                time.sleep(86400)
        threading.Thread(target=sweep, daemon=True, name="sweep").start()
        log(f"long tool outputs: over {self.files.max_lines} lines / {self.files.max_chars} chars go to {self.files.root}")
        log(f"python tool: {'sandbox ' + self.sandbox.mode if self.sandbox.ok else 'UNAVAILABLE: ' + self.sandbox.error}")
        log(f"@{self.me.get('username')} polling; memory scope={self.mem.scope}, db={self.store.path}")
        offset = 0
        while True:
            try:
                ups = self.tg("getUpdates", timeout=55, offset=offset,
                              allowed_updates=["message", "callback_query", "stopped_message_generation"])
            except Exception as err:
                log("getUpdates:", err)
                time.sleep(3)
                continue
            for u in ups:
                offset = u["update_id"] + 1
                try:
                    self.dispatch(u)
                except Exception:
                    traceback.print_exc()

    def dispatch(self, u):
        if "stopped_message_generation" in u:  # the stop button of a streaming draft: like /stop, right away
            smg = u["stopped_message_generation"]
            chat_id = (smg.get("chat") or {}).get("id") or smg.get("chat_id")
            ev = self.cancels.get(chat_id)
            if ev:
                ev.set()
            return
        if "callback_query" in u:  # a button: acknowledged at once (the spinner stops), acted on in the chat's queue
            cq = u["callback_query"]
            ok = self.authorized(cq["from"]["id"]) and cq.get("message")
            toast = None if ok else "Not allowed"
            if ok and cq.get("data") == "stop":  # like /stop: right away, not behind the running reply
                ev = self.cancels.get(cq["message"]["chat"]["id"])
                toast = "Stopping…" if ev and not ev.is_set() else "Nothing is running"
                if ev:
                    ev.set()
            try:
                self.tg("answerCallbackQuery", callback_query_id=cq["id"], **({"text": toast} if toast else {}))
            except TGError:
                pass
            if ok and cq.get("data") != "stop":
                self.enqueue(cq["message"]["chat"]["id"], u)
            return
        msg = u.get("message")
        if not msg or "from" not in msg:
            return
        chat_id, chat_type = msg["chat"]["id"], msg["chat"]["type"]
        text = msg.get("text") or msg.get("caption") or ""
        if chat_type != "private" and not self.addressed(msg, text):
            return
        if not self.authorized(msg["from"]["id"]):
            self.tg("sendMessage", chat_id=chat_id, text=f"Not allowed. Your Telegram user id is {msg['from']['id']}; "
                    "add it to TELEGRAM_ALLOWED_USERS to use this bot.")
            return
        if self.command(text)[0] == "stop":  # handled right away, not behind the running reply
            ev = self.cancels.get(chat_id)
            if ev and not ev.is_set():
                ev.set()
            else:
                self.send(chat_id, "Nothing is running.", md=False)
            return
        self.enqueue(chat_id, u)

    def authorized(self, user_id):
        return self.allow_all or user_id in self.allowed

    def addressed(self, msg, text):
        """In groups: answer replies to the bot, @mentions, and commands not aimed at another bot."""
        uname = "@" + (self.me.get("username") or "").lower()
        if (msg.get("reply_to_message") or {}).get("from", {}).get("id") == self.me["id"] or uname in text.lower():
            return True
        head = text.split()[0].lower() if text.startswith("/") else ""
        return bool(head) and ("@" not in head or head.endswith(uname))

    def command(self, text):
        if not text.startswith("/"):
            return None, ""
        head, _, arg = text.partition(" ")
        return head[1:].split("@")[0].lower(), arg.strip()

    def enqueue(self, chat_id, u):
        with self.lock:
            q = self.queues.get(chat_id)
            if q is None:
                q = self.queues[chat_id] = queue.Queue()
                threading.Thread(target=self.worker, args=(chat_id, q), daemon=True).start()
        q.put(u)

    def worker(self, chat_id, q):
        while True:
            u = q.get()
            try:
                self.handle(chat_id, u)
            except Exception as err:
                traceback.print_exc()
                try:
                    self.send(chat_id, f"⚠️ {type(err).__name__}: {err}", md=False)
                except Exception:
                    pass

    # ---- handling -------------------------------------------------------------------------------------------
    def handle(self, chat_id, u):
        if "_task" in u:  # a scheduled task is due: run it as a turn of this chat, after whatever was running
            sid, _ = self.settings(chat_id)
            self.store.add(sid, "user", f"⏰ Scheduled task #{u['_rid']}: {u['_task']}\n"
                                        "Carry it out now and reply with the result.")
            return self.generate(chat_id, exclude=("reminder",), header=f"⏰ {u['_task']}{u.get('_late', '')}")
        if "_note" in u:  # a reminder that went out: recorded in order, never inside a running turn
            sid, _ = self.settings(chat_id)
            self.store.add(sid, "assistant", u["_note"])
            return
        if "callback_query" in u:
            return self.button(chat_id, u["callback_query"])
        msg = u["message"]
        text = msg.get("text") or msg.get("caption") or ""
        if self.me and self.me.get("username"):
            text = text.replace("@" + self.me["username"], "").strip()
        aw = self.awaiting.pop(chat_id, None)
        if aw and text and not text.startswith("/") and \
                ((msg.get("reply_to_message") or {}).get("message_id") == aw[1] or msg["chat"]["type"] == "private"):
            if aw[0] == "system":  # the answer to "✏️ Change" (a ForceReply question)
                self.store.set_setting(chat_id, "system", text)
                return self.system_menu(chat_id, note="✅ System prompt set.")
        cmd, arg = self.command(text)
        if cmd:
            fn = getattr(self, "cmd_" + cmd, None)
            if fn is None:
                return self.send(chat_id, f"Unknown command /{cmd}. /help lists them.", md=False)
            return fn(chat_id, arg)
        image = self.image_of(msg)
        if not text and not image:
            return self.send(chat_id, "I can read text and images.", md=False)
        sid, _ = self.settings(chat_id)
        self.store.add(sid, "user", text or "What is in this image?", image=image)
        self.generate(chat_id)

    def image_of(self, msg):
        fid, mime = None, "image/jpeg"
        if msg.get("photo"):
            fid = msg["photo"][-1]["file_id"]
        elif (msg.get("document") or {}).get("mime_type", "").startswith("image/"):
            fid, mime = msg["document"]["file_id"], msg["document"]["mime_type"]
        if not fid:
            return None
        data, _ = self.tg.download(fid)
        return f"data:{mime};base64,{base64.b64encode(data).decode()}"

    def generate(self, chat_id, exclude=(), header=""):
        """One reply: the agent loop. Each round streams the model with the chat's tools; while it asks for tools
        they run and the next round sees their results. After `rounds` rounds the model is called once more without
        tools and told to answer. The turn (calls, results, answer) is stored only once it has an answer, so a
        stopped or failed turn leaves just the user's message (/retry runs it again)."""
        sid, s = self.settings(chat_id)
        avail = self.all_tools()
        model = s["model"]
        names = [] if model in self.llm.no_tools else [n for n in s["tools"] if n in avail and n not in exclude]
        system = self.system_prompt(s["system"], names)
        msgs = self.mem.context(chat_id, sid, system)
        if isinstance(msgs[-1]["content"], list) and self.vl_model:  # images go to the vision model, without tools
            model, names = self.vl_model, []
            system = msgs[0]["content"] = self.system_prompt(s["system"], [])
        tools = [avail[n][1] for n in names]
        if any(n != "reminder" for n in names):  # long outputs go to files, so read_file comes with the tools that make them
            names, tools = names + ["read_file"], tools + [READ_FILE_DEF]
        window = self.context_window(model)
        cancel = self.cancels[chat_id] = threading.Event()
        done = threading.Event()

        # private chats stream into a native draft (Bot API sendMessageDraft): the answer and the tool steps show live
        # and vanish when the final message is sent; groups (and any chat where drafts fail) edit a preview message
        ui = {"header": header, "steps": [], "preview": None, "last": 0.0, "hold": 0.0, "content": "",
              "mode": "draft" if self.drafts and int(chat_id) > 0 else "edit", "draft_id": random.randint(1, 2**31 - 1)}

        def typing():  # edit mode: the typing indicator; draft mode: keep the draft alive (it lasts ~30 s unrefreshed)
            while not done.wait(4.5):
                try:
                    if ui["mode"] == "draft":
                        if time.time() - ui["last"] > 15:
                            self.preview(chat_id, ui, ui["content"], force=True)
                    else:
                        self.tg("sendChatAction", chat_id=chat_id, action="typing")
                except Exception:
                    pass

        try:
            if ui["mode"] == "draft":
                self.preview(chat_id, ui, "", force=True)  # "Thinking…" until the first token or tool step
            if ui["mode"] == "edit":
                self.tg("sendChatAction", chat_id=chat_id, action="typing")
        except Exception:
            pass
        threading.Thread(target=typing, daemon=True).start()
        turn, seen, rounds, content, info = [], {}, 0, "", {}
        start = len(msgs)       # msgs[start:] are this reply's tool rounds
        usage = None            # (tokens the server counted at the last call, index of the first message after it)
        recovered, overfull = False, False
        tool_tokens = len(json.dumps(tools)) // 4 if tools else 0
        try:
            while True:
                # pi's rule: compact when the context passes window - reserve, checked before every call
                tokens = usage[0] + est_tokens(msgs[usage[1]:]) if usage else est_tokens(msgs) + tool_tokens
                if tokens > self.compact_at(window):
                    msgs, start, overfull = self.compact_context(chat_id, sid, system, msgs, start, window, ui,
                                                                 measured=tokens)
                    usage = None
                # the model must answer once the rounds are used up, or when even compaction cannot make room
                final = rounds >= s["rounds"] or not tools or overfull
                req = msgs + [{"role": "user", "content": LAST_ROUND}] if final and rounds else msgs
                try:
                    content, info = self.stream_round(chat_id, ui, req, s["think"], model, None if final else tools, cancel)
                except ServerError as err:
                    if recovered or not OVERFLOW.search(err.msg):
                        raise
                    recovered, usage = True, None  # pi: one compact-and-retry after a context overflow
                    log(f"chat {chat_id}: context overflow ({err.msg[:120]}); compacting and retrying")
                    msgs, start, overfull = self.compact_context(chat_id, sid, system, msgs, start, window, ui, hard=True)
                    continue
                u = info.get("usage") or {}
                if u.get("prompt_tokens"):
                    usage = (u["prompt_tokens"] + (u.get("completion_tokens") or 0), len(msgs) + 1)
                calls = info.get("tool_calls") or []
                if final or not calls or info.get("finish") in ("cancelled", "length"):
                    break
                rounds += 1
                msgs.append({"role": "assistant", "content": content, "tool_calls": calls})
                pair = [("assistant", content, {"tool_calls": calls})]
                for c in calls:
                    if cancel.is_set():
                        break
                    name, raw = c["function"]["name"], c["function"]["arguments"] or ""
                    ui["steps"].append([self.step_label(name, raw), "…"])
                    self.preview(chat_id, ui, content, force=True)
                    result = self.run_tool(chat_id, name, raw, names, cancel, seen, sid)
                    if name not in ("read_file", "reminder"):  # past the limits: the head + "Full output: PATH"
                        result = self.files.fit(chat_id, sid, name, result)
                    ui["steps"][-1][1] = "⚠️" if result.startswith("error") else "✓"
                    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result})
                    pair.append(("tool", result, {"tool_call_id": c["id"], "name": name}))
                    log(f"chat {chat_id} round {rounds}: {name} {raw[:120]} -> {len(result)} chars"
                        f"{' (error)' if result.startswith('error') else ''}")
                if cancel.is_set():
                    content, info = "", {"finish": "cancelled"}
                    break
                turn += pair
        except urllib.error.URLError as err:
            done.set()
            self.send(chat_id, f"⚠️ the model server is not reachable at {self.llm.base} ({err.reason}). "
                      "Send /retry once it is up.", md=False, edit=ui["preview"])
            return
        except Exception as err:
            done.set()
            self.send(chat_id, f"⚠️ {err}. /retry to try again.", md=False, edit=ui["preview"])
            return
        finally:
            done.set()
            self.cancels.pop(chat_id, None)
        answer = content.strip()
        if info.get("finish") == "cancelled":
            answer = (answer + "\n\n*(stopped)*") if answer else "*(stopped)*"
        elif info.get("finish") == "length":
            answer = (answer or "(the reply ran out of tokens while reasoning)") + "\n\n*(cut off: token limit)*"
        stored = bool(content.strip())
        if stored:
            for role, text, extra in turn:
                self.store.add(sid, role, text, extra=extra)
            self.store.add(sid, "assistant", content.strip())
        used = collections.Counter(c["function"]["name"] for _, _, x in turn for c in x.get("tool_calls", []))
        foot = ("\n\n🔧 " + " · ".join(f"{n} ×{k}" if k > 1 else n for n, k in used.items())) if used else ""
        self.strip_buttons(chat_id, self.last_answer.pop(chat_id, None))  # Retry/Undo only on the newest answer
        mid = self.send(chat_id, (header + "\n\n" if header else "") + (answer or "(no answer)") + foot,
                        edit=ui["preview"], buttons=ANSWER_KB)
        self.last_answer[chat_id] = mid
        self.compress(chat_id, sid)

    def context_window(self, model):
        """LIQUINE_TG_CONTEXT_TOKENS, else what the server reports for the model (looked up again after 5 min while
        it reported nothing), else 32768."""
        if self.ctx_override:
            return self.ctx_override
        w, t, known = self.ctx_cache.get(model, (None, 0.0, False))
        if w is None or (not known and time.time() - t > 300):
            v = self.llm.context_window(model)
            w, known = (v, True) if v else (32768, False)
            self.ctx_cache[model] = (w, time.time(), known)
            log(f"context window of {model}: {w} tokens ({'from the server' if known else 'default'})")
        return w

    def compact_at(self, window):
        return window - min(self.reserve, window // 4)

    def compact_context(self, chat_id, sid, system, msgs, start, window, ui, hard=False, measured=None):
        """Auto-compaction (pi's order): the history before this reply goes to observations (the Observer), then,
        if the reply itself is still too big, its earlier tool rounds become one checkpoint summary.
        `measured`: the token count that triggered it (the server's usage plus estimates); the chars/4 estimate is
        corrected by the same offset, so the two never disagree about whether compaction is needed.
        -> (msgs, start, still too big)."""
        limit = self.compact_at(window) // (2 if hard else 1)
        offset = max(0, (measured or 0) - est_tokens(msgs))

        def size(m):  # the estimate, corrected to what the server counted
            return est_tokens(m) + offset
        before, hows = size(msgs), []
        if est_tokens(msgs[1:start]) > 1000:
            rep = self.compress(chat_id, sid, force=True)
            if rep and not any(r.startswith("error") for r in rep):
                base = self.mem.context(chat_id, sid, system)
                msgs, start = base + msgs[start:], len(base)
                hows.append("history to observations")
        if (hard or size(msgs) > limit) and len(msgs) > start:
            # after an overflow the server has proven the estimate wrong: keep only the last round
            keep = 0 if hard else min(self.keep_recent, limit // 2)
            msgs, how = compact_turn(msgs, start, keep, self._summarize, log)
            if how:
                hows.append(f"earlier rounds to a {how}")
                log(f"chat {chat_id}: checkpoint: {msgs[start]['content'][:400]!r}")
        after = size(msgs)
        ui["steps"].append([f"🧠 compacted {before // 1000}k → {after // 1000}k tokens", "✓" if hows else "⚠️"])
        log(f"chat {chat_id}: compacted {before} -> {after} tokens (window {window}): {'; '.join(hows) or 'nothing'}")
        return msgs, start, after > limit

    def _summarize(self, messages):
        """One compaction summary call: reasoning off, low temperature."""
        return self.llm.chat(messages, think=False, temperature=0.2, max_tokens=2000)["content"]

    def system_prompt(self, system, names):
        hints = [TOOL_HINTS[n] for n in names if n in TOOL_HINTS]
        tools = ("\n\n" + " ".join([TOOLS_NOTE] + hints)) if names else ""
        return system + tools + time.strftime("\nToday is %A, %d %B %Y.")

    def stream_round(self, chat_id, ui, msgs, think, model, tools, cancel):
        """One model call, streamed into the preview message. -> (content, info with tool_calls)."""
        content, info = "", {}
        kw = {"tools": tools} if tools else {}
        for kind, val in self.llm.stream(msgs, think=think, model=model, cancel=cancel, max_tokens=self.max_tokens, **kw):
            if kind == "content":
                content += val
            elif kind == "done":
                info = val
            if kind != "done":
                self.preview(chat_id, ui, content)
        t = info.get("timings") or {}
        if t:
            log(f"chat {chat_id}: {t.get('prompt_n', 0)} prompt ({t.get('cache_n', 0)} cached), "
                f"{t.get('predicted_n', 0)} out @ {t.get('predicted_per_second', 0):.0f} tok/s"
                f"{', ' + str(len(info.get('tool_calls') or [])) + ' tool calls' if info.get('tool_calls') else ''}")
        return visible(content), info

    def preview(self, chat_id, ui, content, force=False):
        """The live view of a reply: header, tool steps, then the text so far. Draft mode: a native draft (every 0.5 s;
        its own stop button); edit mode: the preview message, edited about once a second, with a ⏹ Stop button."""
        ui["content"] = content
        now = time.time()
        if now < ui["hold"] or (not force and now - ui["last"] <= (0.5 if ui["mode"] == "draft" else 1.0)):
            return
        parts = [ui["header"][:300]] if ui["header"] else []
        if ui["steps"]:  # the newest steps only: a 50-round loop must still fit one message
            shown = ui["steps"][-8:]
            more = [f"… {len(ui['steps']) - len(shown)} earlier steps"] if len(ui["steps"]) > len(shown) else []
            parts.append("\n".join(more + [f"{label} {m}" for label, m in shown]))
        body = visible(content).strip()
        if ui["mode"] == "draft":
            if body:
                parts.append(body[:3500])
            try:  # empty text: Telegram shows its "Thinking…" placeholder
                self.tg("sendMessageDraft", chat_id=chat_id, draft_id=ui["draft_id"], text="\n\n".join(parts)[:4096],
                        can_stop=True)
                ui["last"] = now
                return
            except TGError as err:
                if err.retry_after:
                    ui["hold"] = now + err.retry_after
                    return
                log(f"sendMessageDraft failed ({err}); streaming by editing a message from now on")
                self.drafts, ui["mode"] = False, "edit"
        parts.append((body[:3000] + " ▌") if body else ("💭 thinking…" if not ui["steps"] else "▌"))
        try:
            ui["preview"] = self._send1(chat_id, "\n\n".join(parts), ui["preview"], reply_markup=kb(STOP_KB))
        except TGError as err:
            if "not modified" not in err.desc:
                ui["hold"] = now + (err.retry_after or 2)
        ui["last"] = now

    @staticmethod
    def step_label(name, raw):
        try:
            a = json.loads(raw) if raw.strip() else {}
        except ValueError:
            a = {}
        a = a if isinstance(a, dict) else {}
        if name == "web_search":
            return f"🔎 {str(a.get('query', ''))[:80]}"
        if name == "web_fetch":
            return f"🌐 {urllib.parse.urlparse(str(a.get('url', ''))).netloc or str(a.get('url', ''))[:60]}"
        if name == "pdf":
            return f"📄 {str(a.get('file', ''))[:60]} {a.get('command', '')}".rstrip()
        if name == "reminder":
            return f"⏰ {a.get('action', '')} {str(a.get('text', ''))[:60]}".rstrip()
        if name == "read_file":
            what = f"/{a['pattern']}/" if a.get("pattern") else f"from line {a.get('offset') or 1}"
            return f"📖 {os.path.basename(str(a.get('path', '')))[:50]} {str(what)[:40]}"
        if name == "python":
            lines = [ln.strip() for ln in str(a.get("code", "")).splitlines() if ln.strip() and not ln.startswith("import")]
            return f"🐍 {(lines[-1] if lines else 'python')[:70]}"
        return f"🔧 {name}"

    def run_tool(self, chat_id, name, raw, allowed, cancel, seen, sid=None):
        """Runs one call and returns its result text ("error: ..." for anything the model should correct)."""
        if name not in allowed:
            return f"error: there is no tool {name!r} here; available: {', '.join(allowed) or 'none'}"
        try:
            args = json.loads(raw) if raw.strip() else {}
        except ValueError as err:
            return f"error: the arguments are not valid JSON ({err}); send one JSON object"
        if not isinstance(args, dict):
            return "error: the arguments must be a JSON object"
        key = (name, json.dumps(args, sort_keys=True))
        if key in seen:  # small models repeat themselves; don't run the same call twice in one reply
            return "(this exact call was already made in this reply; its result is above: use it or change the arguments)"
        if name == "reminder":
            res = self.reminders.tool(chat_id, args)
        elif name == "read_file":
            res = self.files.read(chat_id, args)
        elif name == "pdf" and not str(args.get("file", "")).startswith(("http://", "https://")):
            res = "error: from Telegram, pdf only reads http(s) URLs"  # never files on the server's disk
        else:  # web tools and python run in a thread, so /stop can abandon them
            if name == "python":
                work = self.files.session_dir(chat_id, sid)  # the saved outputs are there, at their real paths
                job = lambda: self.sandbox.run(str(args.get("code", "")), work)  # noqa: E731
            else:
                job = lambda: self.web_tools.call(name, args)  # noqa: E731
            box = []
            th = threading.Thread(target=lambda: box.append(job()), daemon=True)
            th.start()
            while th.is_alive() and not cancel.is_set():
                th.join(0.2)
            res = box[0] if box else "error: stopped"
        seen[key] = res
        return res

    def compress(self, chat_id, sid, force=False):
        try:
            t0 = time.time()
            rep = self.mem.maybe_compress(chat_id, sid, force=force)
            if rep:
                log(f"chat {chat_id} s{sid} memory: {'; '.join(rep)} ({time.time() - t0:.1f} s)")
            return rep
        except Exception as err:
            log(f"memory error (chat {chat_id}): {err}")
            return [f"error: {err}"]

    def fire_reminder(self, chat_id, r, late=False):
        """Called by the scheduler thread. A reminder goes out at once, with snooze buttons (and is noted in the
        session through the chat's queue, so never inside a running turn); a task is queued as a turn of its own."""
        rid, _chat, text, due, cron, task = r[:6]
        note = f" (was due {fmt_time(due)}; I was offline)" if late else ""
        if task:
            return self.enqueue(chat_id, {"_task": text, "_rid": rid, "_late": note})
        rows = [[("😴 10 min", f"snooze:{rid},10"), ("😴 1 hour", f"snooze:{rid},60")],
                [("🛑 Stop repeating", f"unrepeat:{rid}")] if cron else []]
        self.send(chat_id, f"⏰ {text}{note}" + (f"\n\nRepeats ({cron})." if cron else ""), md=False, buttons=rows)
        self.enqueue(chat_id, {"_note": f"⏰ Reminder sent: {text}"})

    # ---- buttons --------------------------------------------------------------------------------------------
    def button(self, chat_id, cq):
        """A tapped inline button (acknowledged in dispatch). Menus update in place; ⏹ Stop never gets here."""
        mid = cq["message"]["message_id"]
        kind, _, val = (cq.get("data") or "").partition(":")
        if kind == "cmd" and val in {c for c, _ in COMMANDS}:
            return getattr(self, "cmd_" + val)(chat_id, "")
        if kind == "resume":
            return self.resume(chat_id, int(val))
        if kind == "act":  # 🔁 Retry / ↩️ Undo under the newest answer
            if mid != self.last_answer.get(chat_id):
                self.strip_buttons(chat_id, mid)
                return self.send(chat_id, "Only the newest reply can be retried or undone.", md=False)
            return (self.cmd_retry if val == "retry" else self.cmd_undo)(chat_id, "")
        if kind == "tool":
            _, s = self.settings(chat_id)
            cur = list(s["tools"])
            self.store.set_setting(chat_id, "tools", [n for n in cur if n != val] if val in cur else cur + [val])
            return self.tools_menu(chat_id, edit=mid)
        if kind == "tools":
            return self.cmd_tools(chat_id, val, edit=mid)
        if kind == "think":
            self.store.set_setting(chat_id, "think", val == "on")
            return self.think_menu(chat_id, edit=mid)
        if kind == "model":
            return self.cmd_model(chat_id, val, edit=mid)
        if kind == "rounds":
            return self.cmd_rounds(chat_id, val, edit=mid)
        if kind == "sys":
            if val == "reset":
                self.store.set_setting(chat_id, "system", None)
                return self.system_menu(chat_id, note="↩️ System prompt reset to the default.")
            if val == "edit":  # ForceReply: the user's client opens a reply to this question
                q = self.tg("sendMessage", chat_id=chat_id, text="✏️ Send the new system prompt as a reply to this message.",
                            reply_markup={"force_reply": True, "input_field_placeholder": "You are …"})
                self.awaiting[chat_id] = ("system", q["message_id"])
            return None
        if kind in ("clear", "forget"):  # confirmations
            if val != "yes":
                return self.panel(chat_id, "Kept as it is.", None, edit=mid)
            return self.panel(chat_id, self.do_clear(chat_id) if kind == "clear" else self.do_forget(chat_id), None,
                              edit=mid)
        if kind == "rm":
            self.reminders.cancel(chat_id, int(val))
            return self.reminders_menu(chat_id, edit=mid)
        if kind in ("snooze", "unrepeat"):
            text = cq["message"].get("text", "")
            if kind == "unrepeat":
                note = "🛑 Won't repeat any more." if self.reminders.cancel(chat_id, int(val)) else "(already cancelled)"
            else:
                rid, minutes = (int(x) for x in val.split(","))
                due = self.reminders.snooze(chat_id, rid, minutes)
                note = f"😴 Snoozed until {fmt_time(due)}." if due else "(that reminder is gone)"
            return self.panel(chat_id, f"{text}\n\n{note}", None, edit=mid)
        return None

    # ---- commands -------------------------------------------------------------------------------------------
    def cmd_start(self, chat_id, arg):
        self.send(chat_id, "Hi! Just talk to me, or send a photo. The buttons open the settings.\n\n" + self.help_text(),
                  md=False, buttons=MENU)

    def cmd_help(self, chat_id, arg):
        self.send(chat_id, self.help_text(), md=False, buttons=MENU)

    def help_text(self):
        return "\n".join(f"/{c} - {d}" for c, d in COMMANDS)

    def cmd_tools(self, chat_id, arg, edit=None):
        _, s = self.settings(chat_id)
        avail = self.all_tools()
        words = arg.split()
        if words:
            op, names = words[0].lower(), words[1:]
            cur = list(s["tools"])
            if op == "default":
                new = None
            elif op == "all":
                new = list(avail)
            elif op == "none" or (op == "off" and not names):
                new = []
            elif op in ("on", "off") and names:
                bad = [n for n in names if n not in avail]
                if bad:
                    return self.send(chat_id, f"Unknown tool {', '.join(bad)}. Available: {', '.join(avail)}", md=False)
                new = cur + [n for n in names if n not in cur] if op == "on" else [n for n in cur if n not in names]
            else:
                return self.send(chat_id, "Usage: /tools, /tools on|off NAME..., /tools all|none|default", md=False)
            self.store.set_setting(chat_id, "tools", new)
        return self.tools_menu(chat_id, edit=edit)

    def tools_menu(self, chat_id, edit=None):
        _, s = self.settings(chat_id)
        avail = self.all_tools()
        lines, rows = [], []
        for n in dict.fromkeys(list(avail) + list(s["tools"])):
            on = n in s["tools"]
            title = avail[n][0] if n in avail else "unavailable: not offered right now"
            lines.append(f"{'✅' if on else '▫️'} {n}: {title}")
            if n in avail:
                rows.append([(f"{'✅' if on else '▫️'} {n}", f"tool:{n}")])
        lines.append("📖 read_file: on with any other tool; reads the long outputs saved to files")
        rows.append([("All", "tools:all"), ("None", "tools:none"), ("Default", "tools:default")])
        err = f"\n⚠️ web tools unavailable: {self.web_tools.error}" if self.web_tools.error else ""
        if s["model"] in self.llm.no_tools:
            err += f"\n⚠️ the server refused tool calling for {s['model']}: {self.llm.no_tools[s['model']]}"
        return self.panel(chat_id, f"🧰 Tools for this chat ({s['rounds']} rounds per reply; tap to switch):\n"
                          + "\n".join(lines) + err, rows, edit=edit)

    def cmd_rounds(self, chat_id, arg, edit=None):
        a = arg.strip().lower()
        if a == "default":
            self.store.set_setting(chat_id, "rounds", None)
        elif a.isdigit() and 1 <= int(a) <= MAX_ROUNDS_CAP:
            self.store.set_setting(chat_id, "rounds", int(a))
        elif a:
            return self.send(chat_id, f"Usage: /rounds N (1-{MAX_ROUNDS_CAP}) or /rounds default", md=False)
        _, s = self.settings(chat_id)
        custom = "rounds" in self.store.chat(chat_id)[1]
        presets = sorted(set(ROUND_PRESETS) | {s["rounds"]})
        rows = [[(mark(custom and n == s["rounds"], str(n)), f"rounds:{n}") for n in presets[i:i + 4]]
                for i in range(0, len(presets), 4)]
        rows.append([(mark(not custom, f"Default ({self.max_rounds})"), "rounds:default")])
        return self.panel(chat_id, f"🔁 Up to {s['rounds']} tool rounds per reply; after that the model answers with what "
                          "it has. A long reply is compacted automatically when it nears the model's context window.",
                          rows, edit=edit)

    def cmd_reminders(self, chat_id, arg):
        a = arg.split()
        if len(a) == 2 and a[0].lower() == "cancel" and a[1].lstrip("#").isdigit():
            ok = self.reminders.cancel(chat_id, int(a[1].lstrip("#")))
            return self.send(chat_id, "Cancelled." if ok else "No such reminder.", md=False)
        return self.reminders_menu(chat_id)

    def reminders_menu(self, chat_id, edit=None):
        rows = self.reminders.active(chat_id)
        text = ("⏰ Reminders (tap one to cancel):\n" + "\n".join(self.reminders.describe(r) for r in rows)) if rows else \
            "⏰ No reminders. Ask me, e.g. “remind me in 20 minutes to stretch” or “every weekday at 8 send me the news”."
        return self.panel(chat_id, text, [[(f"❌ #{r[0]} {r[2][:40]}", f"rm:{r[0]}")] for r in rows], edit=edit)

    def cmd_new(self, chat_id, arg):
        old, _ = self.settings(chat_id)
        had = self.store.one("SELECT COUNT(*) FROM messages WHERE session_id=?", old)[0]
        sid = self.store.new_session(chat_id)
        self.strip_buttons(chat_id, self.last_answer.pop(chat_id, None))
        note = " Memory carries over (chat scope)." if self.mem.scope == "chat" else ""
        self.send(chat_id, f"🆕 New session #{sid}.{note}", md=False,
                  buttons=[[(f"↩️ Back to #{old}", f"resume:{old}"), ("📂 All sessions", "cmd:resume")]] if had else None)

    def cmd_clear(self, chat_id, arg):
        if arg.lower() in ("now", "yes", "y"):
            return self.send(chat_id, self.do_clear(chat_id), md=False)
        sid, _ = self.settings(chat_id)
        n = self.store.one("SELECT COUNT(*) FROM messages WHERE session_id=?", sid)[0]
        what = " and its memory" if self.mem.scope == "session" else ""
        return self.panel(chat_id, f"Clear session #{sid} ({n} messages{what})? This can't be undone.",
                          [[("🧹 Clear", "clear:yes"), ("Cancel", "clear:no")]])

    def do_clear(self, chat_id):
        sid, _ = self.settings(chat_id)
        self.store.delete_session_messages(sid)
        self.files.delete_session(chat_id, sid)
        if self.mem.scope == "session":
            self.mem.forget(chat_id, sid)
        self.strip_buttons(chat_id, self.last_answer.pop(chat_id, None))
        return f"🧹 Session #{sid} cleared."

    def cmd_forget(self, chat_id, arg):
        if arg.lower() in ("now", "yes", "y"):
            return self.send(chat_id, self.do_forget(chat_id), md=False)
        return self.panel(chat_id, "Wipe the observation memory? Recent messages stay in context (Clear drops them too).",
                          [[("🗑 Forget", "forget:yes"), ("Cancel", "forget:no")]])

    def do_forget(self, chat_id):
        sid, _ = self.settings(chat_id)
        self.mem.forget(chat_id, sid)
        return "🧠 Observation memory wiped (recent messages are still in context; /clear drops them too)."

    def cmd_resume(self, chat_id, arg):
        cur, _ = self.settings(chat_id)
        rows = [r for r in self.store.sessions(chat_id, 10) if r[3] or r[0] == cur]
        if arg:
            a = arg.lstrip("#")
            if not a.isdigit():
                return self.send(chat_id, "Usage: /resume, /resume N (from the list) or /resume #id", md=False)
            n = int(a)
            sid = n if arg.startswith("#") else (rows[n - 1][0] if 0 < n <= len(rows) else None)
            return self.resume(chat_id, sid) if sid else self.send(chat_id, "No such session.", md=False)
        if not rows:
            return self.send(chat_id, "No sessions yet.", md=False)
        lines, kbd = [], []
        for i, (sid, title, upd, n) in enumerate(rows, 1):
            when = time.strftime("%d %b %H:%M", time.localtime(upd))
            cur_mark = " (current)" if sid == cur else ""
            lines.append(f"{i}. #{sid} {title or '(empty)'} - {n} msgs, {when}{cur_mark}")
            kbd.append([(f"{'▶️ ' if sid == cur else ''}{i}. {(title or '(empty)')[:40]}", f"resume:{sid}")])
        kbd.append([("🆕 New session", "cmd:new")])
        return self.panel(chat_id, "📂 Recent sessions:\n" + "\n".join(lines), kbd)

    def resume(self, chat_id, sid):
        if not self.store.switch(chat_id, sid):
            return self.send(chat_id, "No such session.", md=False)
        self.strip_buttons(chat_id, self.last_answer.pop(chat_id, None))
        rows = self.store.messages(sid)
        title = self.store.one("SELECT title FROM sessions WHERE id=?", sid)[0] or "(empty)"
        last = next((r[2] for r in reversed(rows) if r[1] == "assistant" and r[2] and not r[5]), None)
        tail = f"\n\nLast reply:\n{last[:400]}{'…' if len(last) > 400 else ''}" if last else ""
        return self.send(chat_id, f"↩️ Resumed #{sid}: {title} ({len(rows)} messages){tail}", md=False)

    def _last_user(self, sid):
        rows = self.store.messages(sid, self.store.observed_upto(sid))
        return next((r for r in reversed(rows) if r[1] == "user"), None)

    def cmd_retry(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        u = self._last_user(sid)
        if not u:
            return self.send(chat_id, "Nothing to retry.", md=False)
        self.store.drop_from(sid, u[0] + 1)
        return self.generate(chat_id)

    def cmd_undo(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        u = self._last_user(sid)
        if not u:
            return self.send(chat_id, "Nothing to undo (older messages are already in memory).", md=False)
        self.store.drop_from(sid, u[0])
        self.strip_buttons(chat_id, self.last_answer.pop(chat_id, None))
        return self.send(chat_id, f"↩️ Removed: “{u[2][:80]}” and its reply.", md=False)

    def cmd_stop(self, chat_id, arg):  # only reached when queued behind nothing; dispatch() handles the live case
        self.send(chat_id, "Nothing is running.", md=False)

    def cmd_memory(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        obs = self.store.obs(self.mem.key(chat_id, sid))[0]
        st = self.mem.stats(chat_id, sid)
        head = (f"🧠 Memory ({st['scope']} scope): {st['observation_tokens']} tokens of observations, "
                f"{st['observed']} messages observed, {st['in_context']} in context (~{st['context_tokens']} tokens).")
        body = obs or (f"(no observations yet: they start once the conversation passes ~{self.mem.observe_at} tokens, "
                       "or with Compact now)")
        self.send(chat_id, head + "\n\n" + body, md=False,
                  buttons=[[("🧠 Compact now", "cmd:compact"), ("🗑 Forget…", "cmd:forget")]])

    def cmd_compact(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        self.tg("sendChatAction", chat_id=chat_id, action="typing")
        rep = self.compress(chat_id, sid, force=True)
        self.send(chat_id, "🧠 " + ("; ".join(rep) if rep else "nothing to compress yet") + ". /memory shows it.", md=False)

    def cmd_think(self, chat_id, arg):
        if arg.lower() in ("on", "off"):
            self.store.set_setting(chat_id, "think", arg.lower() == "on")
        elif arg:
            return self.send(chat_id, "Usage: /think, /think on, /think off", md=False)
        return self.think_menu(chat_id)

    def think_menu(self, chat_id, edit=None):
        on = self.settings(chat_id)[1]["think"]
        return self.panel(chat_id, f"💭 Reasoning is {'on' if on else 'off'}"
                          f"{': the model thinks before it answers (slower, better on hard questions)' if on else '.'}",
                          [[(mark(on, "On"), "think:on"), (mark(not on, "Off"), "think:off")]], edit=edit)

    def cmd_model(self, chat_id, arg, edit=None):
        _, s = self.settings(chat_id)
        try:
            models = self.llm.models()
        except Exception as err:
            return self.send(chat_id, f"⚠️ server not reachable: {err}", md=False)
        if arg:
            if arg not in models:
                return self.send(chat_id, f"Unknown model. Available: {', '.join(models)}", md=False)
            self.store.set_setting(chat_id, "model", arg)
            s["model"] = arg
        vl = f"\nImages go to {self.vl_model}." if self.vl_model else ""
        rows = [[(mark(m == s["model"], m), f"model:{m}")] for m in models if len(f"model:{m}".encode()) <= 64]
        return self.panel(chat_id, f"🤖 Model: {s['model']}{vl}\nAvailable: {', '.join(models)}", rows, edit=edit)

    def cmd_system(self, chat_id, arg):
        if arg:
            reset = arg.lower() == "reset"
            self.store.set_setting(chat_id, "system", None if reset else arg)
            return self.system_menu(chat_id, note="↩️ System prompt reset to the default." if reset else
                                    "✅ System prompt set.")
        return self.system_menu(chat_id)

    def system_menu(self, chat_id, note=""):
        s = self.settings(chat_id)[1]
        default = s["system"] == self.system_default
        return self.send(chat_id, (note + "\n\n" if note else "") +
                         f"📝 System prompt{' (default)' if default else ''}:\n{s['system']}", md=False,
                         buttons=[[("✏️ Change", "sys:edit")] + ([] if default else [("↩️ Reset to default", "sys:reset")])])

    def cmd_status(self, chat_id, arg):
        sid, s = self.settings(chat_id)
        st = self.mem.stats(chat_id, sid)
        try:
            server = f"up ({', '.join(self.llm.models())})"
        except Exception as err:
            server = f"DOWN ({err})"
        w = self.context_window(s["model"])
        ctx = (f"\nContext: ~{est_tokens(self.mem.context(chat_id, sid, self.system_prompt(s['system'], s['tools'])))// 1000}k"
               f" of {w // 1000}k tokens; auto-compacts above {self.compact_at(w) // 1000}k")
        self.send(chat_id, (f"Session #{sid}: {st['messages']} messages ({st['in_context']} in context, ~{st['context_tokens']} "
                            f"tokens; {st['observed']} observed)\nMemory: {st['scope']} scope, {st['observation_tokens']} "
                            f"tokens, {st['observe_calls']} observer / {st['reflect_calls']} reflector runs\n"
                            f"Model: {s['model']}, reasoning {'on' if s['think'] else 'off'}\n"
                            f"Tools: {', '.join(s['tools']) or 'none'} (up to {s['rounds']} rounds); "
                            f"{len(self.reminders.active(chat_id))} reminders\nServer: {self.llm.base} {server}{ctx}"),
                  md=False, buttons=[[("🤖 Model", "cmd:model"), ("🧰 Tools", "cmd:tools"), ("💭 Reasoning", "cmd:think")],
                                     [("🧠 Memory", "cmd:memory"), ("⏰ Reminders", "cmd:reminders")]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
                    help="KEY=value file loaded before reading the environment (default gateway/.env)")
    load_env(ap.parse_args().env)
    if not os.environ.get("TELEGRAM_BOT_TOKEN"):
        sys.exit("TELEGRAM_BOT_TOKEN is not set (get one from @BotFather); see gateway/README.md")
    Gateway().run()


if __name__ == "__main__":
    main()
