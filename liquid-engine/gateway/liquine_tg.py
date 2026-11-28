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
  LIQUINE_MODEL            default model (or OPENAI_MODEL; default the first model the server lists)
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
  LIQUINE_TG_TOOLS         tools a chat starts with (default web_search,web_fetch,reminder; per chat with /tools).
                           The server's tools (GET /tools: web_search, web_fetch, pdf) plus the gateway's `reminder`
  LIQUINE_TOOLS_URL        with LIQUINE_TG_WEBTOOLS=server: where /tools lives (default LIQUINE_URL without /v1)
  LIQUINE_TG_MAX_ROUNDS    tool rounds per reply before the model must answer (default 6, at most 20; /rounds)
  LIQUINE_TG_TOOL_CHARS    a tool result is cut to this many characters (default 12000)
  LIQUINE_TG_OLD_TOOL_CHARS  ...and to this many once its turn is over (default 2000)
  LIQUINE_TG_TOOL_TIMEOUT  seconds per server tool call (default 180)
  LIQUINE_TG_MIN_REPEAT    shortest repeat interval of a reminder, minutes (default 5)
  LIQUINE_TG_MAX_REMINDERS active reminders per chat (default 50)
  TELEGRAM_API_BASE        Bot API base (default https://api.telegram.org; tests point it at a fake)
"""
import argparse
import base64
import collections
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm import LLM  # noqa: E402
from memory import ObservationalMemory, Store  # noqa: E402
import tgformat  # noqa: E402
from tools import REMINDER_DEF, LocalTools, NoTools, Reminders, ServerTools, fmt_time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEBTOOLS_DIRS = [os.path.join(HERE, "..", "tools", "webtools"), os.path.join(HERE, "..", "..", "tools", "webtools")]
DEFAULT_SYSTEM = ("You are a helpful, friendly assistant chatting on Telegram. Answer clearly and concisely; "
                  "use short paragraphs and Markdown only when it helps.")
TOOLS_NOTE = ("You can call tools. Call one only for information you do not have; answer arithmetic, general "
              "knowledge, writing and conversation directly, without tools.")
TOOL_HINTS = {
    "web_search": "For recent events and current facts (news, prices, versions, schedules, weather), use web_search, "
                  "then web_fetch the best result if the snippets are not enough; cite the links you used.",
    "reminder": "When the user asks to be reminded, or for something to be done at a time or on a schedule, use reminder.",
}
LAST_ROUND = ("You have used all your tool calls for this reply. Answer now from what you already have, and say "
              "briefly if something is still missing.")
MAX_ROUNDS_CAP = 20
COMMANDS = [
    ("new", "start a new session (the current one is kept for /resume)"),
    ("resume", "list recent sessions, or /resume N to switch"),
    ("clear", "clear the current session (messages and its memory)"),
    ("retry", "regenerate the last reply"),
    ("undo", "remove the last exchange"),
    ("stop", "stop the reply being generated"),
    ("memory", "show what the bot remembers (observations)"),
    ("compact", "compress the conversation into memory now"),
    ("forget", "wipe the observation memory"),
    ("think", "toggle reasoning: /think on|off"),
    ("model", "show or switch the model"),
    ("system", "show, set (/system <text>) or reset (/system reset) the system prompt"),
    ("tools", "show or switch tools: /tools on|off NAME, /tools all|none|default"),
    ("rounds", "tool rounds per reply: /rounds N or /rounds default"),
    ("reminders", "list reminders and scheduled tasks, with cancel buttons"),
    ("status", "session, memory and server status"),
    ("help", "show the commands"),
]


def visible(text):
    """Content without <think> blocks (servers without a reasoning parser leave them in); an unclosed one hides the rest."""
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
    return text.split("<think>", 1)[0] if "<think>" in text else text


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


class Telegram:
    def __init__(self, token, base="https://api.telegram.org"):
        self.api, self.files = f"{base.rstrip('/')}/bot{token}/", f"{base.rstrip('/')}/file/bot{token}/"

    def __call__(self, method, timeout=30, **params):
        req = urllib.request.Request(self.api + method, json.dumps(params).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.load(r)
        except urllib.error.HTTPError as e:
            try:
                j = json.load(e)
            except Exception:
                raise TGError(e.code, str(e)) from None
        if not j.get("ok"):
            raise TGError(j.get("error_code", 0), j.get("description", ""), (j.get("parameters") or {}).get("retry_after", 0))
        return j["result"]

    def download(self, file_id):
        path = self("getFile", file_id=file_id)["file_path"]
        with urllib.request.urlopen(self.files + path, timeout=60) as r:
            return r.read(), path


class Gateway:
    def __init__(self):
        e = os.environ.get
        self.tg = Telegram(e("TELEGRAM_BOT_TOKEN", ""), e("TELEGRAM_API_BASE", "https://api.telegram.org"))
        self.allowed = {int(x) for x in e("TELEGRAM_ALLOWED_USERS", "").replace(" ", "").split(",") if x}
        self.allow_all = e("TELEGRAM_ALLOW_ALL", "0") == "1"
        self.llm = LLM(e("LIQUINE_URL") or e("OPENAI_BASE_URL") or "http://127.0.0.1:11434/v1",
                       e("LIQUINE_MODEL") or e("OPENAI_MODEL") or "", e("LIQUINE_API_KEY") or e("OPENAI_API_KEY"),
                       log=log)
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
        self.tools_default = [x for x in e("LIQUINE_TG_TOOLS", "web_search,web_fetch,reminder").replace(" ", "").split(",")
                              if x]
        self.max_rounds = max(1, min(MAX_ROUNDS_CAP, int(e("LIQUINE_TG_MAX_ROUNDS", "6"))))
        self.tool_chars = int(e("LIQUINE_TG_TOOL_CHARS", "12000"))
        self.reminders = Reminders(self.store, self.fire_reminder, int(e("LIQUINE_TG_MIN_REPEAT", "5")),
                                   int(e("LIQUINE_TG_MAX_REMINDERS", "50")), log)
        self.queues, self.cancels, self.lock = {}, {}, threading.Lock()
        self.me = None

    # ---- plumbing -------------------------------------------------------------------------------------------
    def _complete(self, messages):
        """One memory (Observer/Reflector) call: reasoning off, low temperature."""
        return self.llm.chat(messages, think=False, temperature=0.3, max_tokens=3000)["content"]

    def send(self, chat_id, text, md=True, edit=None, **kw):
        """Send (or edit message `edit` into) `text`, split at Telegram's limit; MarkdownV2 with a plain-text
        fallback when Telegram rejects the markup. Returns the id of the last message."""
        mid = None
        for i, piece in enumerate(tgformat.split(text or "(empty)")):
            mid = self._send_piece(chat_id, piece, edit if i == 0 else None, md, **kw)
        return mid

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
        """LIQUINE_MODEL, or the first model the server lists (looked up at most every 30 s until the server answers)."""
        if not self.llm.model and time.time() - getattr(self, "_model_tried", 0) > 30:
            self._model_tried = time.time()
            try:
                self.llm.model = (self.llm.models() or [""])[0]
            except Exception:
                pass
        return self.llm.model

    def all_tools(self):
        """{name: (title, definition)} for every tool a chat can enable right now."""
        wt = self.web_tools
        out = {n: (wt.titles.get(n, n), d) for n, d in wt.available().items()}
        out["reminder"] = ("Reminders and scheduled tasks", REMINDER_DEF)
        return out

    # ---- update loop ----------------------------------------------------------------------------------------
    def run(self):
        self.me = self.tg("getMe")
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
        log(f"@{self.me.get('username')} polling; memory scope={self.mem.scope}, db={self.store.path}")
        offset = 0
        while True:
            try:
                ups = self.tg("getUpdates", timeout=55, offset=offset, allowed_updates=["message", "callback_query"])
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
        if "callback_query" in u:
            cq = u["callback_query"]
            if self.authorized(cq["from"]["id"]) and cq.get("message"):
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
            cq = u["callback_query"]
            self.tg("answerCallbackQuery", callback_query_id=cq["id"])
            kind, _, val = (cq.get("data") or "").partition(":")
            if kind == "resume":
                self.resume(chat_id, int(val))
            elif kind == "tool":
                _, s = self.settings(chat_id)
                cur = list(s["tools"])
                self.store.set_setting(chat_id, "tools", [n for n in cur if n != val] if val in cur else cur + [val])
                self.tools_menu(chat_id, edit=cq["message"]["message_id"])
            elif kind == "rm":
                self.reminders.cancel(chat_id, int(val))
                self.reminders_menu(chat_id, edit=cq["message"]["message_id"])
            return
        msg = u["message"]
        text = msg.get("text") or msg.get("caption") or ""
        if self.me and self.me.get("username"):
            text = text.replace("@" + self.me["username"], "").strip()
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
        msgs = self.mem.context(chat_id, sid, self.system_prompt(s["system"], names))
        if isinstance(msgs[-1]["content"], list) and self.vl_model:  # images go to the vision model, without tools
            model, names = self.vl_model, []
            msgs[0]["content"] = self.system_prompt(s["system"], [])
        tools = [avail[n][1] for n in names]
        cancel = self.cancels[chat_id] = threading.Event()
        done = threading.Event()

        def typing():
            while not done.wait(4.5):
                try:
                    self.tg("sendChatAction", chat_id=chat_id, action="typing")
                except Exception:
                    pass

        try:
            self.tg("sendChatAction", chat_id=chat_id, action="typing")
        except Exception:
            pass
        threading.Thread(target=typing, daemon=True).start()
        ui = {"header": header, "steps": [], "preview": None, "last": 0.0, "hold": 0.0}
        turn, seen, rounds, content, info = [], {}, 0, "", {}
        try:
            while True:
                final = rounds >= s["rounds"] or not tools
                req = msgs + [{"role": "user", "content": LAST_ROUND}] if final and rounds else msgs
                content, info = self.stream_round(chat_id, ui, req, s["think"], model, None if final else tools, cancel)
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
                    result = self.run_tool(chat_id, name, raw, names, cancel, seen)
                    if len(result) > self.tool_chars:
                        result = result[:self.tool_chars] + f"\n[... cut: {len(result)} chars in all]"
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
        if content.strip():
            for role, text, extra in turn:
                self.store.add(sid, role, text, extra=extra)
            self.store.add(sid, "assistant", content.strip())
        used = collections.Counter(c["function"]["name"] for _, _, x in turn for c in x.get("tool_calls", []))
        foot = ("\n\n🔧 " + " · ".join(f"{n} ×{k}" if k > 1 else n for n, k in used.items())) if used else ""
        self.send(chat_id, (header + "\n\n" if header else "") + (answer or "(no answer)") + foot, edit=ui["preview"])
        self.compress(chat_id, sid)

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
        """Edit the preview message (about once a second): header, tool steps, then the text so far."""
        now = time.time()
        if now < ui["hold"] or (not force and now - ui["last"] <= 1.0):
            return
        parts = [ui["header"]] if ui["header"] else []
        if ui["steps"]:
            parts.append("\n".join(f"{label} {mark}" for label, mark in ui["steps"]))
        body = visible(content).strip()
        parts.append((body[:3500] + " ▌") if body else ("💭 thinking…" if not ui["steps"] else "▌"))
        try:
            ui["preview"] = self._send1(chat_id, "\n\n".join(parts), ui["preview"])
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
        return f"🔧 {name}"

    def run_tool(self, chat_id, name, raw, allowed, cancel, seen):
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
        elif name == "pdf" and not str(args.get("file", "")).startswith(("http://", "https://")):
            res = "error: from Telegram, pdf only reads http(s) URLs"  # never files on the server's disk
        else:
            box = []
            th = threading.Thread(target=lambda: box.append(self.web_tools.call(name, args)), daemon=True)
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
        """Called by the scheduler thread. A reminder goes out at once (and is noted in the session through the chat's
        queue, so never inside a running turn); a task is queued as a turn of its own."""
        rid, _chat, text, due, cron, task = r[:6]
        note = f" (was due {fmt_time(due)}; I was offline)" if late else ""
        if task:
            return self.enqueue(chat_id, {"_task": text, "_rid": rid, "_late": note})
        self.send(chat_id, f"⏰ {text}{note}" + (f"\n\nRepeats ({cron}): /reminders to manage" if cron else ""), md=False)
        self.enqueue(chat_id, {"_note": f"⏰ Reminder sent: {text}"})

    # ---- commands -------------------------------------------------------------------------------------------
    def cmd_tools(self, chat_id, arg):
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
        self.tools_menu(chat_id)

    def tools_menu(self, chat_id, edit=None):
        _, s = self.settings(chat_id)
        avail = self.all_tools()
        lines, kb = [], []
        for n in dict.fromkeys(list(avail) + list(s["tools"])):
            on = n in s["tools"]
            title = avail[n][0] if n in avail else "unavailable: the server does not list it"
            lines.append(f"{'✅' if on else '▫️'} {n}: {title}")
            if n in avail:
                kb.append([{"text": f"{'✅' if on else '▫️'} {n}", "callback_data": f"tool:{n}"}])
        err = f"\n⚠️ web tools unavailable: {self.web_tools.error}" if self.web_tools.error else ""
        if s["model"] in self.llm.no_tools:
            err += f"\n⚠️ the server refused tool calling for {s['model']}: {self.llm.no_tools[s['model']]}"
        text = (f"Tools for this chat ({s['rounds']} rounds per reply; tap to switch):\n" + "\n".join(lines) + err)
        kw = {"reply_markup": {"inline_keyboard": kb}}
        if edit:
            try:
                self.tg("editMessageText", chat_id=chat_id, message_id=edit, text=text, **kw)
            except TGError as err:
                if "not modified" not in err.desc:
                    raise
        else:
            self.tg("sendMessage", chat_id=chat_id, text=text, **kw)

    def cmd_rounds(self, chat_id, arg):
        _, s = self.settings(chat_id)
        a = arg.strip().lower()
        if not a:
            return self.send(chat_id, f"Up to {s['rounds']} tool rounds per reply (default {self.max_rounds}).", md=False)
        if a == "default":
            self.store.set_setting(chat_id, "rounds", None)
        elif a.isdigit() and 1 <= int(a) <= MAX_ROUNDS_CAP:
            self.store.set_setting(chat_id, "rounds", int(a))
        else:
            return self.send(chat_id, f"Usage: /rounds N (1-{MAX_ROUNDS_CAP}) or /rounds default", md=False)
        self.send(chat_id, f"Up to {self.settings(chat_id)[1]['rounds']} tool rounds per reply.", md=False)

    def cmd_reminders(self, chat_id, arg):
        a = arg.split()
        if len(a) == 2 and a[0].lower() == "cancel" and a[1].lstrip("#").isdigit():
            ok = self.reminders.cancel(chat_id, int(a[1].lstrip("#")))
            return self.send(chat_id, "Cancelled." if ok else "No such reminder.", md=False)
        self.reminders_menu(chat_id)

    def reminders_menu(self, chat_id, edit=None):
        rows = self.reminders.active(chat_id)
        text = ("Reminders (tap to cancel):\n" + "\n".join(self.reminders.describe(r) for r in rows)) if rows else \
            "No reminders. Ask me, e.g. “remind me in 20 minutes to stretch”."
        kw = {"reply_markup": {"inline_keyboard": [[{"text": f"❌ #{r[0]} {r[2][:40]}", "callback_data": f"rm:{r[0]}"}]
                                                   for r in rows]}} if rows else {}
        if edit:
            try:
                self.tg("editMessageText", chat_id=chat_id, message_id=edit, text=text, **kw)
            except TGError as err:
                if "not modified" not in err.desc:
                    raise
        else:
            self.tg("sendMessage", chat_id=chat_id, text=text, **kw)

    def cmd_start(self, chat_id, arg):
        self.send(chat_id, "Hi! Just talk to me, or send a photo.\n\n" + self.help_text())

    def cmd_help(self, chat_id, arg):
        self.send(chat_id, self.help_text())

    def help_text(self):
        return "\n".join(f"/{c} - {d}" for c, d in COMMANDS)

    def cmd_new(self, chat_id, arg):
        sid = self.store.new_session(chat_id)
        note = " Memory carries over (chat scope)." if self.mem.scope == "chat" else ""
        self.send(chat_id, f"🆕 New session #{sid}.{note} /resume to go back to an earlier one.", md=False)

    def cmd_clear(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        self.store.delete_session_messages(sid)
        if self.mem.scope == "session":
            self.mem.forget(chat_id, sid)
        self.send(chat_id, f"🧹 Session #{sid} cleared.", md=False)

    def cmd_forget(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        self.mem.forget(chat_id, sid)
        self.send(chat_id, "🧠 Observation memory wiped (recent messages are still in context; /clear drops them too).",
                  md=False)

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
        lines, kb = [], []
        for i, (sid, title, upd, n) in enumerate(rows, 1):
            when = time.strftime("%d %b %H:%M", time.localtime(upd))
            mark = " (current)" if sid == cur else ""
            lines.append(f"{i}. #{sid} {title or '(empty)'} - {n} msgs, {when}{mark}")
            kb.append([{"text": f"{i}. {(title or '(empty)')[:40]}", "callback_data": f"resume:{sid}"}])
        self.tg("sendMessage", chat_id=chat_id, text="Recent sessions:\n" + "\n".join(lines),
                reply_markup={"inline_keyboard": kb})

    def resume(self, chat_id, sid):
        if not self.store.switch(chat_id, sid):
            return self.send(chat_id, "No such session.", md=False)
        rows = self.store.messages(sid)
        title = self.store.one("SELECT title FROM sessions WHERE id=?", sid)[0] or "(empty)"
        last = next((r[2] for r in reversed(rows) if r[1] == "assistant" and r[2] and not r[5]), None)
        tail = f"\n\nLast reply:\n{last[:400]}{'…' if len(last) > 400 else ''}" if last else ""
        self.send(chat_id, f"↩️ Resumed #{sid}: {title} ({len(rows)} messages){tail}", md=False)

    def _last_user(self, sid):
        rows = self.store.messages(sid, self.store.observed_upto(sid))
        return next((r for r in reversed(rows) if r[1] == "user"), None)

    def cmd_retry(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        u = self._last_user(sid)
        if not u:
            return self.send(chat_id, "Nothing to retry.", md=False)
        self.store.drop_from(sid, u[0] + 1)
        self.generate(chat_id)

    def cmd_undo(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        u = self._last_user(sid)
        if not u:
            return self.send(chat_id, "Nothing to undo (older messages are already in memory).", md=False)
        self.store.drop_from(sid, u[0])
        self.send(chat_id, f"↩️ Removed: “{u[2][:80]}” and its reply.", md=False)

    def cmd_stop(self, chat_id, arg):  # only reached when queued behind nothing; dispatch() handles the live case
        self.send(chat_id, "Nothing is running.", md=False)

    def cmd_memory(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        obs = self.store.obs(self.mem.key(chat_id, sid))[0]
        st = self.mem.stats(chat_id, sid)
        head = (f"🧠 Memory ({st['scope']} scope): {st['observation_tokens']} tokens of observations, "
                f"{st['observed']} messages observed, {st['in_context']} in context (~{st['context_tokens']} tokens).")
        self.send(chat_id, head + "\n\n" + (obs or "(no observations yet: they start once the conversation passes "
                                                   f"~{self.mem.observe_at} tokens, or with /compact)"), md=False)

    def cmd_compact(self, chat_id, arg):
        sid, _ = self.settings(chat_id)
        self.tg("sendChatAction", chat_id=chat_id, action="typing")
        rep = self.compress(chat_id, sid, force=True)
        self.send(chat_id, "🧠 " + ("; ".join(rep) if rep else "nothing to compress yet") + ". /memory shows it.", md=False)

    def cmd_think(self, chat_id, arg):
        _, s = self.settings(chat_id)
        on = {"on": True, "off": False}.get(arg.lower(), not s["think"])
        self.store.set_setting(chat_id, "think", on)
        self.send(chat_id, f"💭 Reasoning {'on' if on else 'off'}.", md=False)

    def cmd_model(self, chat_id, arg):
        _, s = self.settings(chat_id)
        try:
            models = self.llm.models()
        except Exception as err:
            return self.send(chat_id, f"⚠️ server not reachable: {err}", md=False)
        if arg:
            if arg not in models:
                return self.send(chat_id, f"Unknown model. Available: {', '.join(models)}", md=False)
            self.store.set_setting(chat_id, "model", arg)
            return self.send(chat_id, f"Model: {arg}", md=False)
        vl = f" (images go to {self.vl_model})" if self.vl_model else ""
        self.send(chat_id, f"Model: {s['model']}{vl}\nAvailable: {', '.join(models)}", md=False)

    def cmd_system(self, chat_id, arg):
        _, s = self.settings(chat_id)
        if not arg:
            return self.send(chat_id, f"System prompt:\n{s['system']}", md=False)
        self.store.set_setting(chat_id, "system", None if arg.lower() == "reset" else arg)
        self.send(chat_id, "System prompt reset." if arg.lower() == "reset" else "System prompt set.", md=False)

    def cmd_status(self, chat_id, arg):
        sid, s = self.settings(chat_id)
        st = self.mem.stats(chat_id, sid)
        try:
            server = f"up ({', '.join(self.llm.models())})"
        except Exception as err:
            server = f"DOWN ({err})"
        self.send(chat_id, (f"Session #{sid}: {st['messages']} messages ({st['in_context']} in context, ~{st['context_tokens']} "
                            f"tokens; {st['observed']} observed)\nMemory: {st['scope']} scope, {st['observation_tokens']} "
                            f"tokens, {st['observe_calls']} observer / {st['reflect_calls']} reflector runs\n"
                            f"Model: {s['model']}, reasoning {'on' if s['think'] else 'off'}\n"
                            f"Tools: {', '.join(s['tools']) or 'none'} (up to {s['rounds']} rounds); "
                            f"{len(self.reminders.active(chat_id))} reminders\nServer: {self.llm.base} {server}"),
                  md=False)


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
