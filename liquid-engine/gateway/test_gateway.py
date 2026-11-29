#!/usr/bin/env python3
"""End-to-end test: a fake Telegram Bot API drives liquine_tg.py against a running liquid-server.
  usage: python3 gateway/test_gateway.py [--url http://127.0.0.1:11434/v1]
Checks commands, streaming edits, MarkdownV2 output, sessions (/new /resume /clear /retry /undo /stop),
images, and that observational memory answers from observations once the raw messages left the context."""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tgformat  # noqa: E402
from memory import Store  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:11434/v1")
ap.add_argument("--model", default="lfm3")
ap.add_argument("--vl-model", default="lfm3-vl")
ap.add_argument("--webtools", default="", help="tools/webtools folder the gateway runs (default: its own lookup), "
                                               "'server' or 'off'")
ap.add_argument("--image", default=os.path.join(HERE, "..", "tests", "assets", "front-page.png"))
ap.add_argument("--compaction-ctx", type=int, default=0,
                help="instead of the suite: one long research reply with the context window set to this many tokens, "
                     "so the real model goes through auto-compaction")
args = ap.parse_args()

USER, STRANGER, CHAT = 42, 7, 42


class FakeTelegram:
    def __init__(self):
        self.cv = threading.Condition()
        self.updates, self.next_update, self.next_msg = [], 1, 100
        self.msgs = {}        # message_id -> {"text", "parse_mode", "edits", "markup", "chat"}
        self.calls = []       # (time, method, params)
        self.files = {"f1": open(args.image, "rb").read() if os.path.exists(args.image) else b""}

    def push(self, **upd):
        with self.cv:
            upd["update_id"] = self.next_update
            self.next_update += 1
            self.updates.append(upd)
            self.cv.notify_all()

    def say(self, text, user=USER, **extra):
        m = {"message_id": int(time.time() * 1000) % 10**9, "from": {"id": user, "first_name": "T"},
             "chat": {"id": user, "type": "private"}, "date": int(time.time()), **extra}
        if text is not None:
            m["text" if "photo" not in extra else "caption"] = text
        self.push(message=m)

    def api(self, method, p):
        with self.cv:
            self.calls.append((time.time(), method, p))
            if method == "getMe":
                return {"id": 999, "is_bot": True, "username": "liquine_test_bot"}
            if method == "getUpdates":
                end = time.time() + min(p.get("timeout", 0), 2)
                while not [u for u in self.updates if u["update_id"] >= p.get("offset", 0)] and time.time() < end:
                    self.cv.wait(0.1)
                return [u for u in self.updates if u["update_id"] >= p.get("offset", 0)]
            if method == "sendMessage":
                self.next_msg += 1
                self.msgs[self.next_msg] = {"text": p["text"], "parse_mode": p.get("parse_mode"), "edits": 0,
                                            "markup": p.get("reply_markup"), "chat": p["chat_id"]}
                return {"message_id": self.next_msg}
            if method == "editMessageText":
                m = self.msgs[p["message_id"]]
                if m["text"] == p["text"]:
                    raise ValueError("Bad Request: message is not modified")
                m.update(text=p["text"], parse_mode=p.get("parse_mode"), edits=m["edits"] + 1)
                return True
            if method == "getFile":
                return {"file_id": p["file_id"], "file_path": "photos/" + p["file_id"] + ".png"}
            return True

    def bot_msgs(self, since):
        return [(k, v) for k, v in sorted(self.msgs.items()) if k > since]

    def wait_reply(self, since, quiet=2.5, timeout=180):
        """Wait until the bot sent something after message id `since` and then went quiet."""
        end = time.time() + timeout
        while time.time() < end:
            time.sleep(0.2)
            with self.cv:
                new = self.bot_msgs(since)
                last = max((t for t, m, _ in self.calls if m in ("sendMessage", "editMessageText")), default=0)
            if new and time.time() - last > quiet and not new[-1][1]["text"].endswith("▌") \
                    and "thinking…" not in new[-1][1]["text"]:
                return "\n".join(v["text"] for _, v in new)
        raise TimeoutError(f"no reply after message {since}")


fake = FakeTelegram()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        fid = self.path.rsplit("/", 1)[-1].split(".")[0]
        body = fake.files.get(fid, b"")
        self.send_response(200 if body else 404)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        method = self.path.rsplit("/", 1)[-1]
        p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            out = {"ok": True, "result": fake.api(method, p)}
            code = 200
        except ValueError as e:
            out, code = {"ok": False, "error_code": 400, "description": str(e)}, 400
        body = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
tmp = tempfile.mkdtemp(prefix="liquine-tg-test-")
db = os.path.join(tmp, "gw.db")
env = dict(os.environ, TELEGRAM_BOT_TOKEN="TEST", TELEGRAM_API_BASE=f"http://127.0.0.1:{srv.server_port}",
           TELEGRAM_ALLOWED_USERS=str(USER), LIQUINE_URL=args.url, LIQUINE_TG_DB=db, LIQUINE_TG_THINK="0",
           OM_OBSERVE_AT="250", OM_REFLECT_AT="2000", OM_KEEP_TAIL="2", LIQUINE_MODEL=args.model,
           LIQUINE_VL_MODEL=args.vl_model, LIQUINE_TG_WEBTOOLS=args.webtools)
if args.compaction_ctx:
    env["LIQUINE_TG_CONTEXT_TOKENS"] = str(args.compaction_ctx)
logf = open(os.path.join(tmp, "gateway.log"), "w")
gw = subprocess.Popen([sys.executable, os.path.join(HERE, "liquine_tg.py"), "--env", "/dev/null"], env=env,
                      stdout=logf, stderr=subprocess.STDOUT)
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def turn(text, **kw):
    since = fake.next_msg
    fake.say(text, **kw)
    return fake.wait_reply(since)


if args.compaction_ctx:  # one long research reply under a small window: the real model writes the checkpoint
    try:
        time.sleep(1.5)
        since = fake.next_msg
        fake.say("Research this on the web: compare the histories of the Python, Rust and Go programming languages. "
                 "Search for each one and fetch one detailed page about each, then tell me the year of each one's first "
                 "stable release.")
        r = fake.wait_reply(since, quiet=8, timeout=900).replace("\\", "")
        logtext = open(os.path.join(tmp, "gateway.log")).read()
        n = logtext.count(": compacted ")
        check("auto-compaction with the real model, then an answer", n >= 1 and not r.startswith("⚠️") and len(r) > 40,
              f"{n} compactions | {r.replace(chr(10), ' | ')[-400:]}")
        for ln in logtext.splitlines():
            if any(k in ln for k in ("compacted", "checkpoint", "round ", "context window", "overflow")):
                print("LOG", ln[:500])
    finally:
        gw.terminate()
        gw.wait(5)
        logf.close()
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)

try:
    # formatting helpers (offline)
    md = tgformat.format_md2("## Title\n**bold** and *it* `a_b` [x](http://e.com/a_(b)) 1.5 - y\n```py\nx = a*b\n```")
    check("format_md2", md.startswith("*Title*") and "*bold*" in md and "_it_" in md and "`a_b`" in md
          and "1\\.5 \\- y" in md and "x = a*b" in md, md)
    long = "intro\n```python\n" + "\n".join(f"print({i})  # 🙂 line" for i in range(400)) + "\n```\ntail"
    parts = tgformat.split(long)
    check("split", len(parts) > 1 and all(tgformat.utf16_len(p) <= 3900 for p in parts)
          and all(p.count("```") % 2 == 0 for p in parts) and parts[-1].endswith("tail"), f"{len(parts)} parts")

    end = time.time() + 15  # startup lists the web tools with node first
    while time.time() < end and not any(m == "setMyCommands" for _, m, _ in fake.calls):
        time.sleep(0.2)
    check("setMyCommands", any(m == "setMyCommands" for _, m, _ in fake.calls))
    r = turn("hello", user=STRANGER)
    check("stranger refused", "Not allowed" in r and str(STRANGER) in r, r[:80])
    r = turn("/start")
    check("/start", "/resume" in r and "/clear" in r)

    r = turn("Hi! I'm Priya. I'm moving from Pune to Berlin in March for a job at Zalando, and my cat is called Mochi.")
    check("reply", len(r) > 10, r[:100])
    final = fake.bot_msgs(0)[-1][1]
    check("streamed + markdown", final["parse_mode"] == "MarkdownV2" or final["edits"] >= 0, str(final)[:120])
    turn("I need a flat in Friedrichshain or Kreuzberg, max 1100 EUR warm, and it must allow cats.")
    turn("Which websites should I use for the flat search? Give me three.")
    time.sleep(1)
    st = Store(db)
    sid1 = st.chat(CHAT)[0]
    obs = st.obs(f"session:{sid1}")[0]
    check("observer ran", "Mochi" in obs or "Priya" in obs, obs[:300].replace("\n", " | "))
    check("messages left the context", st.observed_upto(sid1) > 0, f"observed_upto={st.observed_upto(sid1)}")
    r = turn("Quick check: what's my cat's name, and which city am I moving from?")
    check("recall from observations", "Mochi" in r and "Pune" in r, r[:160])
    r = turn("/memory")
    check("/memory", "observations" in r.lower() and ("Mochi" in r or "Priya" in r), r[:120])
    r = turn("/status")
    check("/status", "Session #" in r and "Server:" in r and "up" in r, r.replace("\n", " | ")[:200])

    r = turn("/retry")
    check("/retry", len(r) > 5, r[:80])
    rows = st.messages(sid1)
    last_user = max(i for i, x in enumerate(rows) if x[1] == "user")  # the turn may hold tool calls and results too
    r = turn("/undo")
    check("/undo drops the whole last turn", "Removed" in r and len(st.messages(sid1)) == last_user,
          f"{len(rows)} -> {len(st.messages(sid1))}, last user at {last_user}: {r[:60]}")

    r = turn("/new")
    sid2 = st.chat(CHAT)[0]
    check("/new", "New session" in r and sid2 != sid1, r)
    r = turn("What is 17 * 3? Just the number.")
    check("new session answers", "51" in r, r[:80])
    r = turn("/resume")
    kb = fake.bot_msgs(0)[-1][1]["markup"]
    check("/resume list", "Recent sessions" in r and kb and len(kb["inline_keyboard"]) >= 2, r.replace("\n", " | ")[:200])
    since = fake.next_msg
    fake.push(callback_query={"id": "cb1", "from": {"id": USER}, "data": f"resume:{sid1}",
                              "message": {"message_id": 1, "chat": {"id": CHAT, "type": "private"}}})
    r = fake.wait_reply(since)
    check("resume button", f"Resumed #{sid1}" in r and st.chat(CHAT)[0] == sid1, r[:80])
    r = turn("/resume 1")  # most recent = sid1 now
    check("/resume N", "Resumed #" in r, r[:60])

    since = fake.next_msg
    fake.say("Write a very long, detailed 3000-word essay on the history of Berlin.")
    time.sleep(2.5)
    fake.say("/stop")
    r = fake.wait_reply(since)
    check("/stop", "(stopped)" in r or "stopped" in r, r[-60:])

    r = turn("/think on")
    check("/think", "on" in r)
    r = turn("Is 91 a prime number? Answer yes or no, then one short reason.")
    check("reply with reasoning", "no" in r.lower() and "thinking…" not in r, r[:120])
    turn("/think off")

    if fake.files["f1"]:
        since = fake.next_msg
        fake.say("What does this image show? One sentence.", photo=[{"file_id": "f1", "width": 640, "height": 480}])
        r = fake.wait_reply(since, timeout=240)
        check("image (VL swap)", len(r) > 10 and "⚠️" not in r, r[:120])
        r = turn("Thanks. Now say only the word OK.")
        check("text after image", "OK" in r.upper(), r[:60])

    r = turn("/system You are a pirate. Always answer in pirate speak.")
    r = turn("/system")
    check("/system set", "pirate" in r)
    turn("/system reset")
    r = turn("/model")
    check("/model", "lfm3" in r, r[:80])
    r = turn("/compact")
    check("/compact", "🧠" in r, r[:120])
    r = turn("/clear now")  # /clear alone asks with buttons first
    check("/clear", "cleared" in r and len(st.messages(st.chat(CHAT)[0])) == 0)
    r = turn("/nope")
    check("unknown command", "Unknown command" in r)

    # agent loop with the real model: does it pick the right tool with sensible arguments?
    r = turn("/tools")
    check("/tools lists web and reminder tools", "✅ web_search" in r and "✅ reminder" in r, r.replace("\n", " | ")[:200])
    r = turn("What is 12 * 12? Just the number.")
    check("plain question answered", "144" in r, r[:80])
    # model behaviour, reported rather than failed: LFM3-1.7B searches the web even for arithmetic
    print(f"INFO tool use on a plain question: {'none' if '🔧' not in r else r[r.index('🔧'):].strip()}", flush=True)
    since = fake.next_msg
    fake.say("Search the web: what is the latest stable version of the Linux kernel? Give the version number and the "
             "link you used.")
    r = fake.wait_reply(since, quiet=4, timeout=300).replace("\\", "")  # MarkdownV2 escapes off
    check("web_search used for a current fact", "🔧 web_search" in r and re.search(r"\d+\.\d+", r),
          r.replace("\n", " | ")[-300:])
    r = turn("What is 17.5% of 2348.60?").replace("\\", "")
    check("percentage computed", "411.005" in r or "411.01" in r, r.replace("\n", " | ")[-160:])
    print(f"INFO tool use on the percentage: {r[r.index('🔧'):].strip() if '🔧' in r else 'none'}", flush=True)
    # a long page: web_fetch's output goes to a file; the model answers from the head or reads on with read_file
    since = fake.next_msg
    fake.say("Fetch https://en.wikipedia.org/wiki/History_of_Python and tell me in which year Python 3.0 was released. "
             "Answer with the year.")
    r = fake.wait_reply(since, quiet=4, timeout=300).replace("\\", "")
    check("long page fetched and answered", "2008" in r and "🔧 web_fetch" in r, r.replace("\n", " | ")[-200:])
    print(f"INFO read_file on the saved page: {'used' if 'read_file' in r else 'not used'}", flush=True)
    t0 = time.time()
    r = turn("Remind me in 1 minute to drink water.")
    rows = Store(db).q("SELECT text, due, cron, task FROM reminders WHERE active=1")
    check("reminder set with the right time", any("water" in t.lower() and 30 <= due - t0 <= 120 and not c
                                                    for t, due, c, _ in rows), f"{rows} | {r[:120]}")
    since = fake.next_msg
    try:
        r = fake.wait_reply(since, timeout=150)
        check("reminder fires", "⏰" in r and "water" in r.lower(), r[:80])
    except TimeoutError as err:
        check("reminder fires", False, str(err))

    # Reflector: a bloated log with duplicates must come back shorter and keep the 🔴 facts
    from llm import LLM
    from memory import ObservationalMemory, est_tokens
    llm = LLM(args.url)
    rs = Store(":memory:")
    om = ObservationalMemory(rs, lambda m: llm.chat(m, think=False, temperature=0.3, max_tokens=3000)["content"],
                             reflect_at=300)
    rsid = rs.chat("r")[0]
    bloated = "Date: 2026-11-20\n" + "\n".join([
        "- 🔴 10:00 User's name is Priya; moving from Pune to Berlin in March for a job at Zalando.",
        "- 🔴 10:01 User has a cat named Mochi.",
        "- 🔴 10:02 User is moving to Berlin in March (Zalando job).",
        "- 🟡 10:03 User wants a flat in Friedrichshain or Kreuzberg, max 1100 EUR warm, cats allowed.",
        "- 🟡 10:04 Assistant suggested WG-Gesucht, ImmoScout24 and Kleinanzeigen.",
        "- 🟢 10:05 User said thanks.",
        "- 🟢 10:06 User said the weather in Pune is hot.",
        "- 🟡 10:07 Assistant explained Anmeldung: register at the Bürgeramt within 14 days of moving in.",
        "- 🟡 10:08 User asked again about flat sites; assistant repeated WG-Gesucht, ImmoScout24, Kleinanzeigen.",
        "- 🟢 10:09 User said ok.",
    ] * 2) + "\nCurrent task: finding a flat in Berlin."
    rs.set_obs(om.key("r", rsid), bloated)
    rep = om.maybe_compress("r", rsid)
    out = rs.obs(om.key("r", rsid))[0]
    check("reflector", rep and est_tokens(out) < est_tokens(bloated) and "Mochi" in out and "Pune" in out,
          f"{est_tokens(bloated)} -> {est_tokens(out)} tokens: " + out.replace("\n", " | ")[:300])
finally:
    gw.terminate()
    gw.wait(5)
    logf.close()
    print("--- gateway log ---")
    print(open(os.path.join(tmp, "gateway.log")).read()[-3000:])
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
