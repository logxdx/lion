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
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
