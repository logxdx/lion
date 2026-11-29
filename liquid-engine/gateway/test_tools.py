#!/usr/bin/env python3
"""Offline unit tests for tools.py (cron, time parsing, the reminder tool). No server needed.
  usage: python3 gateway/test_tools.py"""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from memory import Store  # noqa: E402
from tools import Reminders, cron_next, parse_at  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))


def ts(*a):
    return dt.datetime(*a).timestamp()


def show(t):
    return dt.datetime.fromtimestamp(t).strftime("%a %Y-%m-%d %H:%M")


sat = ts(2026, 11, 28, 10, 0)  # a Saturday
check("weekdays 08:30 from Saturday -> Monday", cron_next("30 8 * * 1-5", sat) == ts(2026, 11, 30, 8, 30),
      show(cron_next("30 8 * * 1-5", sat)))
check("*/15", cron_next("*/15 * * * *", ts(2026, 11, 28, 10, 7)) == ts(2026, 11, 28, 10, 15))
check("strictly after", cron_next("*/15 * * * *", ts(2026, 11, 28, 10, 15)) == ts(2026, 11, 28, 10, 30))
check("1st of month", cron_next("0 0 1 * *", sat) == ts(2026, 12, 1, 0, 0))
check("month rollover into next year", cron_next("0 9 * 1 *", sat) == ts(2027, 1, 1, 9, 0))
check("Sunday as 0 and 7", cron_next("0 12 * * 0", sat) == cron_next("0 12 * * 7", sat) == ts(2026, 11, 29, 12, 0))
# day-of-month and day-of-week both restricted: either matches (cron's OR rule); Fri 4 Dec comes before the 13th
check("dom OR dow", cron_next("0 9 13 * 5", sat) == ts(2026, 12, 4, 9, 0), show(cron_next("0 9 13 * 5", sat)))
check("list and range/step", cron_next("5,35 9-17/4 * * *", ts(2026, 11, 28, 13, 6)) == ts(2026, 11, 28, 13, 35))
for bad in ("* * *", "60 * * * *", "* 24 * * *", "*/0 * * * *", "a * * * *", "0 0 31 2 *"):
    try:
        cron_next(bad, sat)
        check(f"invalid cron {bad!r} rejected", False)
    except ValueError as err:
        check(f"invalid cron {bad!r} rejected", True, str(err)[:60])

check("HH:MM later today", parse_at("18:30", sat) == ts(2026, 11, 28, 18, 30))
check("HH:MM already past -> tomorrow", parse_at("09:00", sat) == ts(2026, 11, 29, 9, 0))
check("12h clock", parse_at("6:05 pm", sat) == ts(2026, 11, 28, 18, 5) and parse_at("12:00 am", sat) == ts(2026, 11, 29, 0, 0))
check("full date", parse_at("2026-12-24 07:15", sat) == ts(2026, 12, 24, 7, 15)
      and parse_at("2026-12-24T07:15:00", sat) == ts(2026, 12, 24, 7, 15))
for bad in ("tomorrow", "25:00", "18h30"):
    try:
        parse_at(bad, sat)
        check(f"bad time {bad!r} rejected", False)
    except ValueError:
        check(f"bad time {bad!r} rejected", True)

st = Store(":memory:")
fired = []
rem = Reminders(st, lambda c, r, late=False: fired.append((c, r, late)), min_repeat_min=5, max_per_chat=3)
out = rem.tool(1, {"action": "add", "text": "stretch", "in_minutes": 20}, now=sat)
check("add in_minutes", out.startswith("Scheduled #1 reminder today 10:20: stretch"), out)
out = rem.tool(1, {"action": "add", "text": "standup", "at": "09:00", "repeat": "weekdays"}, now=sat)
row = rem.active(1)[-1]
check("weekdays alias -> cron; first firing skips the weekend", row[4] == "0 9 * * 1-5" and row[3] == ts(2026, 11, 30, 9, 0),
      out)
out = rem.tool(2, {"action": "add", "text": "lunch", "at": "12:30", "repeat": "daily"}, now=sat)
check("daily: first firing at the given time", rem.active(2)[-1][3] == ts(2026, 11, 28, 12, 30), out)
rem.cancel(2, rem.active(2)[-1][0])
out = rem.tool(1, {"action": "add", "text": "news", "repeat": "0 8 * * *", "task": True}, now=sat)
check("cron needs no time; task flag", "task tomorrow 08:00" in out and "(0 8 * * *)" in out, out)
check("limit per chat", rem.tool(1, {"action": "add", "text": "x", "in_minutes": 5}, now=sat).startswith("error: this chat"))
check("min repeat", "minimum is 5 min" in rem.tool(2, {"action": "add", "text": "x", "repeat": "*/2 * * * *"}, now=sat))
check("min repeat catches close pairs", "minimum" in rem.tool(2, {"action": "add", "text": "x", "repeat": "0,1 9 * * *"},
                                                               now=sat))
check("daily needs a time", "needs a first time" in rem.tool(2, {"action": "add", "text": "x", "repeat": "daily"}, now=sat))
check("past full date", "in the past" in rem.tool(2, {"action": "add", "text": "x", "at": "2020-01-01 10:00"}, now=sat))
check("no text", rem.tool(2, {"action": "add", "in_minutes": 3}, now=sat) == "error: add needs text")
lst = rem.tool(1, {"action": "list"}, now=sat)
check("list", lst.count("\n") == 2 and "#1" in lst and "#4 task" in lst, lst.replace("\n", " | "))
check("cancel", rem.tool(1, {"action": "cancel", "id": 1}) == "Cancelled reminder #1." and len(rem.active(1)) == 2)
check("cancel is per chat", rem.tool(2, {"action": "cancel", "id": 2}).startswith("error"))
check("other chat sees nothing", rem.tool(2, {"action": "list"}) == "No reminders.")
# ---- long outputs to files (FileStore + read_file)
import tempfile  # noqa: E402
import time  # noqa: E402
from tools import FileStore  # noqa: E402
from compaction import compact_turn, cut_index, est_tokens, serialize  # noqa: E402

root = tempfile.mkdtemp(prefix="filestore-test-")
fs = FileStore(root, max_lines=50, max_chars=2000, wrap=300)
small = "short result\nline 2"
check("short output stays inline", fs.fit(1, 7, "web_fetch", small) == small)
big = "\n".join(f"line {i}: " + "x" * 30 for i in range(1, 1001))
out = fs.fit(1, 7, "web_fetch", big)
path = out.rsplit("Full output: ", 1)[1].split(" - ")[0]
check("long output: head + path", out.startswith("line 1: ") and "[Showing lines 1-" in out and os.path.isfile(path)
      and path.startswith(os.path.join(root, "1", "s7")) and len(out) < 2300, out[-160:])
check("the file holds everything", open(path).read() == big)
r = fs.read(1, {"path": path, "offset": 500, "limit": 3})
check("read_file pages", r.splitlines()[1:4] == [f"{i}: line {i}: " + "x" * 30 for i in (500, 501, 502)]
      and "Use offset=503 to continue." in r, r[-80:])
r = fs.read(1, {"path": os.path.relpath(path, os.path.join(root, "1")), "pattern": r"line 77\d:"})
check("read_file pattern, relative path", r.startswith("10 matching lines") and "770: line 770:" in r, r[:80])
r = fs.read(1, {"path": path})
check("a default page stops at the limits", "Use offset=" in r and len(r) < 2200, r[-60:])
check("other chat refused", fs.read(2, {"path": path}).startswith("error: no saved output"))
check("paths outside refused", all(fs.read(1, {"path": p}).startswith("error") for p in
                                   ("/etc/passwd", "../../etc/passwd", os.path.join(root, "1", "..", "x"))))
check("bad pattern / offset", fs.read(1, {"path": path, "pattern": "("}).startswith("error: bad pattern")
      and fs.read(1, {"path": path, "offset": 5000}).startswith("error: offset"))
one_line = "y" * 5000
o = fs.fit(1, 7, "web_fetch", one_line)
p2 = o.rsplit("Full output: ", 1)[1].split(" - ")[0]
check("a huge single line is wrapped for paging", "of 17 (5000 characters)" in o
      and fs.read(1, {"path": p2, "offset": 17, "limit": 1}).splitlines()[1] == "17: " + "y" * 200, o[-120:])
old = os.path.join(root, "1", "s7", "old.txt")
open(old, "w").write("x")
os.utime(old, (time.time() - 40 * 86400,) * 2)
fs.sweep()
check("sweep drops old files", not os.path.exists(old) and os.path.exists(path))
fs.delete_session(1, 7)
check("delete_session", not os.path.exists(os.path.join(root, "1", "s7")))

# ---- compaction of one reply (pi's split turn)
def rnd(i, size):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {
        "name": "web_search", "arguments": f'{{"query": "q{i}"}}'}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i} " + "z" * size +
             (f"\n[Full output: /tmp/f{i}.txt - read_file]" if i == 1 else "")}]


base = [{"role": "system", "content": "sys"}, {"role": "user", "content": "find things"}]
msgs = base + [m for i in range(6) for m in rnd(i, 4000)]
c = cut_index(msgs, 2, 1500)
check("cut lands on an assistant message, keeps the newest rounds", msgs[c]["role"] == "assistant" and c == len(msgs) - 4, c)
seen = []
new, how = compact_turn(msgs, 2, 1500, lambda m: seen.append(m) or "## Original Request\nfind things\n## Progress So Far\n- q0-q3")
check("turn prefix summarized into one checkpoint", how == "summary" and len(new) == 2 + 1 + 4
      and new[2]["role"] == "user" and new[2]["content"].startswith("[Checkpoint") and "/tmp/f1.txt" in new[2]["content"]
      and new[3]["role"] == "assistant" and est_tokens(new) < est_tokens(msgs) / 2, f"{est_tokens(msgs)} -> {est_tokens(new)}")
check("summarizer gets pi's serialized text, results cut at 2000",
      "[Assistant tool calls]: web_search" in seen[0][1]["content"] and "more characters]" in seen[0][1]["content"]
      and seen[0][0]["role"] == "system")
new, how = compact_turn(msgs, 2, 2500, lambda m: 1 / 0, log=lambda *a: None)
check("summary failure falls back to stubs", how == "stubs" and "called web_search" in new[2]["content"]
      and "full output /tmp/f1.txt" in new[2]["content"])
check("nothing to cut in a single round", compact_turn(base + rnd(0, 9000), 2, 100, lambda m: "x" * 50)[1] is None)
check("serialize labels", serialize([{"role": "user", "content": "hi"}]) == "[User]: hi")
# ---- the python tool (bubblewrap sandbox)
from tools import Sandbox  # noqa: E402

sb = Sandbox(timeout=5, mem_mb=512)
if not sb.ok:
    print(f"SKIP python sandbox: {sb.error}")
else:
    wd = tempfile.mkdtemp(prefix="sandbox-test-")
    open(os.path.join(wd, "saved.txt"), "w").write("alpha\nbeta\n")
    check("arithmetic", sb.run("print(round(17.5 / 100 * 2348.60, 3))", wd) == "411.005")
    check("exact maths with the stdlib", sb.run("from fractions import Fraction as F\nprint(F(1,3)+F(1,6))", wd) == "1/2")
    r = sb.run("print('before')\nprint(1/0)", wd)
    check("exception: output, traceback, exit code", r.startswith("before") and "ZeroDivisionError" in r
          and "exit code 1" in r, r[-80:])
    t0 = time.time()
    r = sb.run("while True: pass", wd)
    check("endless loop is killed", "killed" in r and time.time() - t0 < 9, f"{time.time() - t0:.1f} s: {r[-60:]}")
    r = sb.run("x = bytearray(2 * 1024**3)", wd)
    check("memory limit", "MemoryError" in r, r[-60:])
    r = sb.run("import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=2)", wd)
    check("no network", "exit code" in r and ("OSError" in r or "unreachable" in r.lower()), r[-80:])
    r = sb.run("import os\nprint(os.path.exists('/home'), os.path.exists(os.path.expanduser('~/.ssh')))", wd)
    check("home is not visible", r == "False False", r)
    r = sb.run("import os\nprint(os.getcwd())\nprint(open('saved.txt').read().split())\n"
               "open('made.txt', 'w').write('ok')", wd)
    check("works in its folder, at the real path", r.splitlines() == [wd, "['alpha', 'beta']"]
          and open(os.path.join(wd, "made.txt")).read() == "ok", r)
    r = sb.run(f"open({os.path.expanduser('~/.bashrc')!r}).read()", wd)
    check("files outside the folder are not there", "FileNotFoundError" in r, r[-60:])
    check("no print -> a hint", sb.run("x = 1", wd) == "(no output: print() the result)")
    check("off and missing modes", not Sandbox(mode="off").ok and "python3_nonexistent" in
          Sandbox(python="python3_nonexistent").error)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
