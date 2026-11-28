#!/usr/bin/env python3
"""Offline end-to-end test of the agent loop: liquine_tg.py runs against a fake Telegram Bot API and a scripted
fake server (/v1/chat/completions streaming OpenAI tool-call deltas, /v1/models, GET/POST /tools). No GPU needed.
  usage: python3 gateway/test_agent.py
Checks tool rounds, the round cap and its final tools-off answer, repeated-call dedupe, the per-chat allowlist
(/tools, buttons, calls to tools that are off), pdf path guard, /stop during a tool, storage of tool turns and their
replay in later turns, /undo, the Observer never cutting a turn, reminders, scheduled tasks and /reminders."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from memory import Store  # noqa: E402

USER = CHAT = 42
TOOLDEFS = [{"tool": n, "display_name": t, "type": "server", "definition": {"type": "function", "function": {
    "name": n, "description": t, "parameters": {"type": "object", "properties": {k: {"type": "string"}}}}}}
    for n, t, k in (("web_search", "Web Search", "query"), ("web_fetch", "Web Fetch", "url"), ("pdf", "PDF Reader", "file"))]
LAST_ROUND_MARK = "used all your tool calls"


class Fake:
    def __init__(self):
        self.cv = threading.Condition()
        self.updates, self.next_update, self.next_msg = [], 1, 100
        self.msgs, self.calls = {}, []
        self.llm = []         # chat completion request bodies, in order
        self.tool_posts = []  # POST /tools bodies
        self.strict = False   # behave like a strict server: 400 on non-OpenAI fields and on tools
        self.rejected = []

    def push(self, **upd):
        with self.cv:
            upd["update_id"] = self.next_update
            self.next_update += 1
            self.updates.append(upd)
            self.cv.notify_all()

    def say(self, text):
        self.push(message={"message_id": self.next_update, "from": {"id": USER, "first_name": "T"},
                           "chat": {"id": CHAT, "type": "private"}, "date": int(time.time()), "text": text})

    def tg(self, method, p):
        with self.cv:
            self.calls.append((time.time(), method, p))
            if method == "getMe":
                return {"id": 999, "is_bot": True, "username": "agent_test_bot"}
            if method == "getUpdates":
                end = time.time() + min(p.get("timeout", 0), 1)
                while not [u for u in self.updates if u["update_id"] >= p.get("offset", 0)] and time.time() < end:
                    self.cv.wait(0.05)
                return [u for u in self.updates if u["update_id"] >= p.get("offset", 0)]
            if method == "sendMessage":
                self.next_msg += 1
                self.msgs[self.next_msg] = {"text": p["text"], "markup": p.get("reply_markup"), "edits": 0}
                return {"message_id": self.next_msg}
            if method == "editMessageText":
                m = self.msgs[p["message_id"]]
                if m["text"] == p["text"] and m["markup"] == p.get("reply_markup", m["markup"]):
                    raise ValueError("Bad Request: message is not modified")
                m.update(text=p["text"], markup=p.get("reply_markup", m["markup"]), edits=m["edits"] + 1)
                return True
            return True

    def wait_reply(self, since, quiet=1.2, timeout=30, want=None):
        end = time.time() + timeout
        while time.time() < end:
            time.sleep(0.1)
            with self.cv:
                new = [v["text"] for k, v in sorted(self.msgs.items()) if k > since]
                last = max((t for t, m, _ in self.calls if m in ("sendMessage", "editMessageText")), default=0)
            text = "\n".join(new)
            if new and time.time() - last > quiet and not new[-1].endswith("▌") and "thinking…" not in new[-1] \
                    and (want is None or want in text):
                return text
        raise TimeoutError(f"no reply after message {since} (want={want!r}); got {new!r}")


fake = Fake()


def call(name, args, cid):
    return {"id": cid, "name": name, "args": json.dumps(args)}


def script(body):
    """The fake model: decides from the conversation what to say or which tools to call."""
    msgs = body["messages"]
    sysmsg = msgs[0]["content"] if isinstance(msgs[0]["content"], str) else ""
    if "memory observer" in sysmsg:
        return "Date: 2026-11-29\n- 🔴 10:00 User is testing the agent loop.\nCurrent task: testing.", []
    if "long-term memory" in sysmsg:
        return "Date: 2026-11-29\n- 🔴 10:00 User is testing.", []
    tools = [t["function"]["name"] for t in body.get("tools") or []]
    users = [m for m in msgs if m["role"] == "user"]
    text = users[-1]["content"] if users else ""
    if LAST_ROUND_MARK in text:
        return "FINAL after cap", []
    since = msgs[max(i for i, m in enumerate(msgs) if m["role"] == "user"):]
    results = [m for m in since if m["role"] == "tool"]
    n = len(results)
    if "Scheduled task" in text:
        return f"TASKOK tools={','.join(tools)}", []
    if "LOOP" in text and tools:
        return "", [call("web_search", {"query": f"q{n}"}, f"c{n}")]
    if "REPEAT" in text and tools:
        return "", [call("web_search", {"query": "same"}, f"c{n}")]
    if results:
        return f"ANSWER from {n} results: {results[-1]['content'][:60]}", []
    if text.startswith("search ") and "web_search" in tools:
        return "Let me look.", [call("web_search", {"query": text[7:]}, "s1")]
    if text == "thinker":
        return "<think>secret plan</think>\nThe answer is 4.", []
    if text == "two calls":
        return "", [call("web_search", {"query": "a"}, "t1"), call("web_fetch", {"url": "https://example.com/x"}, "t2")]
    if text == "forcecall":
        return "", [call("web_search", {"query": "forced"}, "f1")]
    if text == "ghost":
        return "", [call("shell", {"cmd": "ls"}, "g1")]
    if text == "badjson":
        return "", [{"id": "b1", "name": "web_search", "args": "{not json"}]
    if text == "pdf local":
        return "", [call("pdf", {"file": "/etc/passwd"}, "p1")]
    if text == "slow":
        return "", [call("web_search", {"query": "slow"}, "w1")]
    if text == "remind me":
        return "", [call("reminder", {"action": "add", "text": "stretch", "in_minutes": 0.03}, "r1")]
    if text == "task":
        return "", [call("reminder", {"action": "add", "text": "say TASKOK", "in_minutes": 0.03, "task": True}, "r2")]
    if text == "every minute":
        return "", [call("reminder", {"action": "add", "text": "spam", "repeat": "* * * * *"}, "r3")]
    if text == "daily water":
        return "", [call("reminder", {"action": "add", "text": "water", "at": "23:59", "repeat": "daily"}, "r4")]
    return f"plain reply tools={','.join(tools)}", []


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/v1/models":
            return self.reply({"data": [{"id": "lfm3"}, {"id": "lfm3-vl"}]})
        if self.path == "/tools":
            return self.reply(TOOLDEFS)
        self.reply({}, 404)

    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.startswith("/bot"):
            try:
                return self.reply({"ok": True, "result": fake.tg(self.path.rsplit("/", 1)[-1], p)})
            except ValueError as e:
                return self.reply({"ok": False, "error_code": 400, "description": str(e)}, 400)
        if self.path == "/tools":
            fake.tool_posts.append(p)
            q = (p.get("params") or {})
            if q.get("query") == "slow":
                time.sleep(6)
            return self.reply({"plain_text_response": f"RESULT[{p['tool']}:{q.get('query') or q.get('url')}]"})
        if self.path == "/v1/chat/completions":
            if fake.strict:
                bad = [k for k in ("chat_template_kwargs", "stream_options") if k in p]
                if bad or p.get("tools"):
                    fake.rejected.append(p)
                    msg = f"Unrecognized request argument supplied: {bad[0]}" if bad else "tools param requires --jinja flag"
                    return self.reply({"error": {"message": msg, "type": "invalid_request_error"}}, 400)
            fake.llm.append(p)
            content, calls = script(p)
            if not p.get("stream"):
                return self.reply({"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()

            def ev(delta, finish=None):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta,
                                                                      "finish_reason": finish}]}).encode() + b"\n\n")
                self.wfile.flush()
            try:
                ev({"role": "assistant", "content": None})
                for i in range(0, len(content), 7):
                    ev({"content": content[i:i + 7]})
                for i, c in enumerate(calls):  # OpenAI style: id + name first, arguments in two fragments
                    half = len(c["args"]) // 2
                    ev({"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": c["args"][:half]}}]})
                    ev({"tool_calls": [{"index": i, "function": {"arguments": c["args"][half:]}}]})
                ev({}, "tool_calls" if calls else "stop")
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self.reply({}, 404)


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}"
tmp = tempfile.mkdtemp(prefix="liquine-agent-test-")
db = os.path.join(tmp, "gw.db")
env = dict(os.environ, TELEGRAM_BOT_TOKEN="T", TELEGRAM_API_BASE=base, TELEGRAM_ALLOWED_USERS=str(USER),
           LIQUINE_URL=base + "/v1", LIQUINE_TG_DB=db, LIQUINE_TG_THINK="0", OM_OBSERVE_AT="60", OM_KEEP_TAIL="2",
           OM_REFLECT_AT="5000", LIQUINE_TG_MAX_ROUNDS="4", LIQUINE_TG_WEBTOOLS="server")
for k in ("LIQUINE_MODEL", "OPENAI_MODEL", "LIQUINE_VL_MODEL", "OPENAI_BASE_URL"):  # defaults come from the server
    env.pop(k, None)
logf = open(os.path.join(tmp, "gateway.log"), "w")
gw = subprocess.Popen([sys.executable, os.path.join(HERE, "liquine_tg.py"), "--env", "/dev/null"], env=env,
                      stdout=logf, stderr=subprocess.STDOUT)
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def turn(text, **kw):
    """-> (the bot's reply with MarkdownV2 escapes removed, the streamed chat requests of the turn)."""
    since, n0 = fake.next_msg, len(fake.llm)
    fake.say(text)
    r = fake.wait_reply(since, **kw)
    return r.replace("\\", ""), [q for q in fake.llm[n0:] if q.get("stream")]


def tool_names(req):
    return [t["function"]["name"] for t in req.get("tools") or []]


st = Store(db)
try:
    time.sleep(1)
    r, reqs = turn("hello")
    check("plain turn sends the default tools", r.startswith("plain reply") and tool_names(reqs[0]) ==
          ["web_search", "web_fetch", "reminder"], f"{r} {tool_names(reqs[0])}")
    check("system prompt has the tool note", "You can call tools" in reqs[0]["messages"][0]["content"])
    check("default model = the server's first", reqs[0]["model"] == "lfm3", reqs[0]["model"])
    r, reqs = turn("thinker")
    rows = st.messages(st.chat(CHAT)[0])
    check("<think> in content is hidden and not stored", r.startswith("The answer is 4.") and "secret" not in r
          and rows[-1][2] == "The answer is 4.", f"{r!r} / {rows[-1][2]!r}")

    r, reqs = turn("search berlin flats")
    sid = st.chat(CHAT)[0]
    rows = st.messages(sid)
    check("tool round then answer", "ANSWER from 1 results: RESULT[web_search:berlin flats]" in r and len(reqs) == 2, r)
    check("footer names the tool", "🔧 web_search" in r, r[-40:])
    a, t = reqs[1]["messages"][-2], reqs[1]["messages"][-1]
    check("streamed call assembled", a.get("tool_calls") and a["tool_calls"][0]["function"]["arguments"] ==
          '{"query": "berlin flats"}' and a["content"] == "Let me look.", json.dumps(a)[:200])
    check("tool result follows its call", t["role"] == "tool" and t["tool_call_id"] == "s1", json.dumps(t)[:120])
    check("turn stored: user, call, result, answer", [r_[1] for r_ in rows[-4:]] == ["user", "assistant", "tool", "assistant"]
          and rows[-3][5].get("tool_calls") and rows[-2][5] == {"tool_call_id": "s1", "name": "web_search"},
          str([(r_[1], r_[5]) for r_ in rows[-4:]]))

    r, reqs = turn("two calls")
    check("two calls in one round", "ANSWER from 2 results" in r and "web_search" in r and "web_fetch" in r, r)
    r, reqs = turn("hello again")
    roles = [m["role"] for m in reqs[0]["messages"]]
    check("later turns replay stored tool turns", "tool" in roles and roles[1] == "user", str(roles))
    check("context never starts mid-turn", all(m["messages"][1]["role"] == "user" for m in fake.llm
                                               if m.get("stream") and len(m["messages"]) > 1))

    r, reqs = turn("LOOP")
    rounds = [q for q in reqs if q.get("tools")]
    check("round cap (4) then a final call without tools", r.startswith("FINAL after cap") and len(rounds) == 4
          and not reqs[-1].get("tools") and LAST_ROUND_MARK in reqs[-1]["messages"][-1]["content"], f"{len(reqs)} calls")
    r, _ = turn("/rounds 2")
    check("/rounds", "Up to 2" in r, r)
    r, reqs = turn("LOOP")
    check("per-chat round cap", len([q for q in reqs if q.get("tools")]) == 2 and r.startswith("FINAL"), f"{len(reqs)}")
    n0 = len(fake.tool_posts)
    r, reqs = turn("REPEAT")
    same = [m for m in reqs[-1]["messages"] if m["role"] == "tool"]
    check("identical repeated call runs once", len(fake.tool_posts) - n0 == 1 and "already made" in same[-1]["content"],
          f"{len(fake.tool_posts) - n0} runs")
    turn("/rounds default")

    r, _ = turn("/tools")
    kb = fake.msgs[fake.next_msg]["markup"]["inline_keyboard"]
    check("/tools menu", "✅ web_search" in r and "▫️ pdf" in r and len(kb) == 4, r.replace("\n", " | "))
    r, _ = turn("/tools off web_search")
    r, reqs = turn("hello")
    check("/tools off removes it from requests", tool_names(reqs[0]) == ["web_fetch", "reminder"], str(tool_names(reqs[0])))
    r, reqs = turn("forcecall")
    res = [m for m in reqs[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    check("a tool that is off is refused", res.startswith("error: there is no tool 'web_search'"), res[:80])
    since = fake.next_msg
    menu = since
    turn("/tools")
    menu = fake.next_msg
    fake.push(callback_query={"id": "cb", "from": {"id": USER}, "data": "tool:web_search",
                              "message": {"message_id": menu, "chat": {"id": CHAT, "type": "private"}}})
    time.sleep(1.5)
    check("button switches a tool back on", "✅ web_search" in fake.msgs[menu]["text"] and
          st.chat(CHAT)[1].get("tools", [])[-1] == "web_search", fake.msgs[menu]["text"].replace("\n", " | ")[:120])
    r, reqs = turn("ghost")
    res = [m for m in reqs[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    check("unknown tool refused", "no tool 'shell'" in res, res[:80])
    r, reqs = turn("badjson")
    res = [m for m in reqs[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    check("bad JSON arguments reported", "not valid JSON" in res, res[:80])
    turn("/tools on pdf")
    n0 = len(fake.tool_posts)
    r, reqs = turn("pdf local")
    res = [m for m in reqs[-1]["messages"] if m["role"] == "tool"][-1]["content"]
    check("pdf refuses server paths", "only reads http" in res and len(fake.tool_posts) == n0, res[:80])
    turn("/tools default")

    since = fake.next_msg
    fake.say("slow")
    time.sleep(1.5)
    t0 = time.time()
    fake.say("/stop")
    r = fake.wait_reply(since, want="stopped")
    rows = st.messages(st.chat(CHAT)[0])
    check("/stop during a tool call", time.time() - t0 < 3 and rows[-1][1] == "user" and rows[-1][2] == "slow",
          f"{time.time() - t0:.1f} s; last={rows[-1][1:3]}")

    r, _ = turn("search undo me")
    n = len(st.messages(st.chat(CHAT)[0]))
    r, _ = turn("/undo")
    check("/undo drops the whole tool turn", len(st.messages(st.chat(CHAT)[0])) == n - 4, r)

    sid = st.chat(CHAT)[0]
    upto = st.observed_upto(sid)
    row = [x for x in st.messages(sid) if x[0] == upto] or [None]
    allrows = st.q("SELECT id, role, extra FROM messages WHERE id=?", upto)
    check("observer cut after a final answer", upto > 0 and allrows and allrows[0][1] == "assistant"
          and "tool_calls" not in (allrows[0][2] or ""), f"observed_upto={upto} {allrows}")

    r, _ = turn("remind me")
    check("reminder tool answers", "Scheduled #" in r and "stretch" in r, r[:100])
    since = fake.next_msg
    r = fake.wait_reply(since - 1, want="⏰ stretch", timeout=10)
    check("reminder fires", "⏰ stretch" in r)
    time.sleep(0.5)
    check("fired reminder noted in the session", st.messages(st.chat(CHAT)[0])[-1][2] == "⏰ Reminder sent: stretch")

    n0 = len(fake.llm)
    r, _ = turn("task")
    since = fake.next_msg
    r = fake.wait_reply(since, want="TASKOK", timeout=10)
    task_req = [q for q in fake.llm[n0:] if "Scheduled task" in str(q["messages"][-1].get("content"))]
    check("scheduled task runs as a turn", r.startswith("⏰ say TASKOK") and "TASKOK" in r, r[:80])
    check("a task cannot schedule more tasks", task_req and "reminder" not in tool_names(task_req[-1]),
          str(tool_names(task_req[-1]) if task_req else None))

    r, _ = turn("every minute")
    check("minimum repeat enforced", "minimum is 5 min" in r, r[:120])
    r, _ = turn("daily water")
    rid = st.q("SELECT id FROM reminders WHERE text='water' AND active=1")[0][0]
    r, _ = turn("/reminders")
    menu = fake.next_msg
    check("/reminders lists with cancel buttons", "water" in r and "(30 23 * * *)" not in r and "repeats (59 23 * * *)" in r
          and fake.msgs[menu]["markup"]["inline_keyboard"][0][0]["callback_data"] == f"rm:{rid}", r.replace("\n", " | "))
    fake.push(callback_query={"id": "cb2", "from": {"id": USER}, "data": f"rm:{rid}",
                              "message": {"message_id": menu, "chat": {"id": CHAT, "type": "private"}}})
    time.sleep(1.5)
    check("cancel button", st.q("SELECT active FROM reminders WHERE id=?", rid)[0][0] == 0
          and "No reminders" in fake.msgs[menu]["text"], fake.msgs[menu]["text"][:60])
    r, _ = turn("/status")
    check("/status shows tools", "Tools: web_search, web_fetch, reminder (up to 4 rounds); 0 reminders" in r,
          r.replace("\n", " | "))

    # a strict server (OpenAI, llama-server without --jinja): non-standard fields and tools are refused with a 400
    fake.strict = True
    r, reqs = turn("search strictly")
    check("strict server: answers without the extras and without tools", r.startswith("plain reply tools=")
          and len(fake.rejected) >= 2 and reqs and not reqs[-1].get("tools")
          and not any(k in reqs[-1] for k in ("chat_template_kwargs", "stream_options")),
          f"{r[:60]!r}, {len(fake.rejected)} rejected")
    n_rej = len(fake.rejected)
    r, reqs = turn("hello strict")
    check("strict server: no further rejected requests", len(fake.rejected) == n_rej and r.startswith("plain reply"),
          f"{len(fake.rejected) - n_rej} more")
    r, _ = turn("/tools")
    check("/tools says the server refused tools", "refused tool calling for lfm3" in r, r.replace("\n", " | ")[-160:])
    r, _ = turn("/compact")
    check("memory calls work on a strict server", "🧠" in r and len(fake.rejected) == n_rej, r[:80])
finally:
    gw.terminate()
    gw.wait(5)
    logf.close()
    if fails:
        print("--- gateway log ---")
        print(open(os.path.join(tmp, "gateway.log")).read()[-3000:])
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
