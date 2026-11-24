#!/usr/bin/env python3
"""liquine-tg: a small Telegram gateway for liquid-server (or any OpenAI-compatible /v1 server), stdlib only.

Long-polls the Bot API, streams replies by editing a message, keeps sessions in sqlite and compresses old
turns with observational memory (memory.py). Runs as its own process; the engine is only reached over HTTP.

Configuration: environment variables, or KEY=value lines in gateway/.env (or the file given with --env):
  TELEGRAM_BOT_TOKEN       token from @BotFather (required)
  TELEGRAM_ALLOWED_USERS   comma-separated Telegram user ids allowed to talk to the bot (required unless
                           TELEGRAM_ALLOW_ALL=1); a stranger is told their id so it can be added
  LIQUINE_URL              server base URL            (default http://127.0.0.1:11434/v1)
  LIQUINE_MODEL            default model              (default lfm3)
  LIQUINE_VL_MODEL         model for turns with an image (default lfm3-vl)
  LIQUINE_API_KEY          bearer token, if the server needs one
  LIQUINE_TG_THINK         1/0: reasoning on by default (default 1; per chat with /think)
  LIQUINE_TG_SYSTEM        default system prompt
  LIQUINE_TG_MAX_TOKENS    per reply, reasoning included (default 8192)
  LIQUINE_TG_DB            sqlite file (default ~/.local/state/liquine-tg/gateway.db)
  OM_SCOPE                 session (default) | chat  - observations per session, or shared by all of a chat's sessions
  OM_OBSERVE_AT            unobserved-message tokens that trigger the Observer (default 6000)
  OM_REFLECT_AT            observation tokens that trigger the Reflector (default 3000)
  OM_KEEP_TAIL             newest messages always kept verbatim (default 4)
  TELEGRAM_API_BASE        Bot API base (default https://api.telegram.org; tests point it at a fake)
"""
import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm import LLM  # noqa: E402
from memory import ObservationalMemory, Store  # noqa: E402
import tgformat  # noqa: E402

DEFAULT_SYSTEM = ("You are Liquine, a helpful, friendly assistant chatting on Telegram. Answer clearly and concisely; "
                  "use short paragraphs and Markdown only when it helps.")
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
    ("status", "session, memory and server status"),
    ("help", "show the commands"),
]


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
        self.llm = LLM(e("LIQUINE_URL", "http://127.0.0.1:11434/v1"), e("LIQUINE_MODEL", "lfm3"), e("LIQUINE_API_KEY"))
        self.vl_model = e("LIQUINE_VL_MODEL", "lfm3-vl")
        self.think_default = e("LIQUINE_TG_THINK", "1") == "1"
        self.system_default = e("LIQUINE_TG_SYSTEM", DEFAULT_SYSTEM)
        self.max_tokens = int(e("LIQUINE_TG_MAX_TOKENS", "8192"))
        db = os.path.expanduser(e("LIQUINE_TG_DB", "~/.local/state/liquine-tg/gateway.db"))
        os.makedirs(os.path.dirname(db), exist_ok=True)
        self.store = Store(db)
        self.mem = ObservationalMemory(
            self.store, self._complete, scope=e("OM_SCOPE", "session"), observe_at=int(e("OM_OBSERVE_AT", "6000")),
            reflect_at=int(e("OM_REFLECT_AT", "3000")), keep_tail=int(e("OM_KEEP_TAIL", "4")), log=log)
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
                     "model": s.get("model", self.llm.model)}

    # ---- update loop ----------------------------------------------------------------------------------------
    def run(self):
        self.me = self.tg("getMe")
        try:
            self.tg("setMyCommands", commands=[{"command": c, "description": d} for c, d in COMMANDS])
        except TGError as err:
            log("setMyCommands failed:", err)
        try:
            log("server models:", ", ".join(self.llm.models()))
        except Exception as err:
            log(f"warning: server not reachable at {self.llm.base}: {err}")
        if not self.allowed and not self.allow_all:
            log("warning: TELEGRAM_ALLOWED_USERS is empty: every user is refused (they are told their id)")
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
        if "callback_query" in u:
            cq = u["callback_query"]
            self.tg("answerCallbackQuery", callback_query_id=cq["id"])
            kind, _, val = (cq.get("data") or "").partition(":")
            if kind == "resume":
                self.resume(chat_id, int(val))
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

    def generate(self, chat_id):
        sid, s = self.settings(chat_id)
        system = s["system"] + time.strftime("\nToday is %A, %d %B %Y.")
        msgs = self.mem.context(chat_id, sid, system)
        model = self.vl_model if isinstance(msgs[-1]["content"], list) else s["model"]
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
        content, reasoning, preview_id, last_edit, info, hold = "", "", None, 0.0, {}, 0.0
        try:
            for kind, val in self.llm.stream(msgs, think=s["think"], model=model, cancel=cancel,
                                             max_tokens=self.max_tokens):
                if kind == "content":
                    content += val
                elif kind == "reasoning":
                    reasoning += val
                elif kind == "done":
                    info = val
                now = time.time()
                if kind != "done" and now - last_edit > 1.0 and now > hold:
                    body = content.strip()
                    shown = (body[:3900] + " ▌") if body else "💭 thinking…"
                    try:
                        preview_id = self._send1(chat_id, shown, preview_id)
                    except TGError as err:
                        hold = now + (err.retry_after or 2)
                    last_edit = now
        except urllib.error.URLError as err:
            done.set()
            self.send(chat_id, f"⚠️ liquid-server is not reachable at {self.llm.base} ({err.reason}). "
                      "Send /retry once it is up.", md=False, edit=preview_id)
            return
        except Exception as err:
            done.set()
            self.send(chat_id, f"⚠️ {err}. /retry to try again.", md=False, edit=preview_id)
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
            self.store.add(sid, "assistant", content.strip())
        self.send(chat_id, answer or "(no answer)", edit=preview_id)
        t = info.get("timings") or {}
        if t:
            log(f"chat {chat_id} s{sid}: {t.get('prompt_n', 0)} prompt ({t.get('cache_n', 0)} cached), "
                f"{t.get('predicted_n', 0)} out @ {t.get('predicted_per_second', 0):.0f} tok/s")
        self.compress(chat_id, sid)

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

    # ---- commands -------------------------------------------------------------------------------------------
    def cmd_start(self, chat_id, arg):
        self.send(chat_id, "Hi! I'm running on liquid-engine. Just talk to me, or send a photo.\n\n" + self.help_text())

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
        last = next((r[2] for r in reversed(rows) if r[1] == "assistant"), None)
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
        self.send(chat_id, f"Model: {s['model']} (images always go to the vision model)\nAvailable: {', '.join(models)}",
                  md=False)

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
                            f"Model: {s['model']}, reasoning {'on' if s['think'] else 'off'}\nServer: {self.llm.base} {server}"),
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
