"""Tools for the gateway's agent loop (stdlib only).

  LocalTools   the web tools (web_search, web_fetch, pdf) run by the gateway itself: tools/webtools/tools.ts under
               node, so they work with any OpenAI-compatible model server (the default when the folder is there).
  ServerTools  the same tools served by the model server over llama-server's /tools contract (lion, liquid-server,
               raon-server): GET /tools -> [{tool, display_name, definition}], POST /tools {tool, params} ->
               {"plain_text_response"} | {"error"}.
  Reminders    the `reminder` tool: one-off or recurring (5-field cron) reminders and scheduled tasks per chat,
               kept in the gateway's sqlite database and fired by a scheduler thread.
  Sandbox      the `python` tool: a short Python 3 program run under bubblewrap (no network, no home, read-only
               /usr, only the session's saved-output folder writable, at its real path) with time, memory and
               file-size limits; standard library only.
  FileStore    long tool outputs, as pi does it: past the line or character limit (whichever comes first, whole
               lines only) the full text goes to a file and the model sees the head plus
               "[Showing lines 1-N of T. Full output: PATH ...]"; the `read_file` tool pages through such files
               (offset/limit, "Use offset=N to continue.") or greps them (pattern), confined to the chat's folder.
  cron_next    next time a cron expression matches (minute hour day-of-month month day-of-week, local time).
"""
import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------------------------------- cron

_ALIASES = {"hourly": "{m} * * * *", "daily": "{m} {h} * * *", "weekdays": "{m} {h} * * 1-5",
            "weekly": "{m} {h} * * {dow}", "monthly": "{m} {h} {dom} * *"}
_RANGES = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]


def _field(spec, lo, hi):
    out = set()
    for part in spec.split(","):
        body, _, step = part.partition("/")
        step = int(step) if step else 1
        if step < 1:
            raise ValueError(f"bad step in {part!r}")
        if body == "*":
            a, b = lo, hi
        elif "-" in body:
            a, b = (int(x) for x in body.split("-", 1))
        else:
            a = int(body)
            b = hi if step > 1 else a
        if not (lo <= a <= hi and lo <= b <= hi and a <= b):
            raise ValueError(f"{part!r} is outside {lo}-{hi}")
        out.update(range(a, b + 1, step))
    return out


def cron_parse(expr):
    """-> (minutes, hours, days, months, weekdays (0=Monday), dom_restricted, dow_restricted). Raises ValueError."""
    f = expr.split()
    if len(f) != 5:
        raise ValueError("a cron expression has 5 fields: minute hour day-of-month month day-of-week")
    names = ("minute", "hour", "day-of-month", "month", "day-of-week")
    sets = []
    for s, (lo, hi), name in zip(f, _RANGES, names):
        try:
            sets.append(_field(s, lo, hi))
        except ValueError as err:
            msg = str(err) if "outside" in str(err) or "step" in str(err) else f"{s!r} is not a number, range or list"
            raise ValueError(f"cron {name}: {msg}") from None
    dow = {(d - 1) % 7 for d in sets[4]}  # cron: 0 and 7 = Sunday, 1 = Monday; Python: 0 = Monday
    return sets[0], sets[1], sets[2], sets[3], dow, f[2] != "*", f[4] != "*"


def cron_next(expr, after):
    """First matching minute strictly after the timestamp `after` (local time). Day-of-month and day-of-week
    combine with OR when both are restricted, as in cron."""
    mins, hours, days, months, dows, dom_r, dow_r = cron_parse(expr)
    t = dt.datetime.fromtimestamp(after).replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    end = t + dt.timedelta(days=366 * 5)
    while t < end:
        if t.month not in months:
            t = (t.replace(day=1) + dt.timedelta(days=32)).replace(day=1, hour=0, minute=0)
            continue
        dom_ok, dow_ok = t.day in days, t.weekday() in dows
        if not ((dom_ok or dow_ok) if dom_r and dow_r else (dom_ok and dow_ok)):
            t = (t + dt.timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if t.hour not in hours:
            t = (t + dt.timedelta(hours=1)).replace(minute=0)
            continue
        if t.minute not in mins:
            t += dt.timedelta(minutes=1)
            continue
        return t.timestamp()
    raise ValueError(f"{expr!r} never matches")


def parse_at(text, now):
    """'HH:MM' (next occurrence) or 'YYYY-MM-DD HH:MM' (also with T or seconds), local time -> timestamp."""
    text = text.strip()
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2})(?::\d{2})?", text)
    if m:
        d = dt.datetime.strptime(m.group(1), "%Y-%m-%d").replace(hour=int(m.group(2)), minute=int(m.group(3)))
        return d.timestamp()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?", text, re.I)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if m.group(3):
            h = h % 12 + (12 if m.group(3).lower().startswith("p") else 0)
        if not (0 <= h <= 23 and 0 <= mi <= 59):
            raise ValueError(f"no such time {text!r}")
        base = dt.datetime.fromtimestamp(now)
        d = base.replace(hour=h, minute=mi, second=0, microsecond=0)
        if d.timestamp() <= now:
            d += dt.timedelta(days=1)
        return d.timestamp()
    raise ValueError(f"cannot read the time {text!r}: use 'HH:MM' or 'YYYY-MM-DD HH:MM'")


def fmt_time(ts, now=None):
    now = now or time.time()
    d, n = dt.datetime.fromtimestamp(ts), dt.datetime.fromtimestamp(now)
    if d.date() == n.date():
        return d.strftime("today %H:%M")
    if d.date() == (n + dt.timedelta(days=1)).date():
        return d.strftime("tomorrow %H:%M")
    return d.strftime("%a %d %b %Y %H:%M")


# ---------------------------------------------------------------------------------------------------- web tools

class LocalTools:
    """tools.ts run by the gateway (`node tools.ts list`, `node tools.ts call NAME` with the params on stdin)."""

    def __init__(self, tools_dir, node="node", timeout=180, log=print):
        self.dir, self.node, self.timeout, self.log = tools_dir, node, timeout, log
        self.defs, self.titles, self.error = {}, {}, ""
        self.where = f"{tools_dir} (run by the gateway)"
        script = os.path.join(tools_dir, "tools.ts")
        if not os.path.exists(script):
            self.error = script + " not found"
        elif not os.path.isdir(os.path.join(tools_dir, "node_modules")):
            self.error = f"{tools_dir}/node_modules missing (npm ci there)"
        elif not shutil.which(node):
            self.error = f"{node} not found"
        else:
            try:
                r = subprocess.run([node, script, "list"], capture_output=True, timeout=60)
                if r.returncode != 0:
                    raise RuntimeError(r.stderr.decode(errors="replace")[-300:])
                lst = json.loads(r.stdout)
                self.defs = {t["tool"]: t["definition"] for t in lst if t.get("definition")}
                self.titles = {t["tool"]: t.get("display_name") or t["tool"] for t in lst}
            except Exception as err:
                self.error = f"tools.ts list failed: {err}"

    @staticmethod
    def usable(tools_dir):
        return bool(tools_dir) and os.path.exists(os.path.join(tools_dir, "tools.ts")) \
            and os.path.isdir(os.path.join(tools_dir, "node_modules"))

    def available(self):
        return dict(self.defs)

    def call(self, name, params):
        p = subprocess.Popen([self.node, os.path.join(self.dir, "tools.ts"), "call", name], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            out, err = p.communicate(json.dumps(params).encode(), timeout=self.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return f"error: {name} timed out after {self.timeout} s"
        try:
            j = json.loads(out)
        except ValueError:
            return f"error: {name} failed (exit {p.returncode}): {(err or out).decode(errors='replace')[-500:]}"
        if isinstance(j, dict) and "error" in j:
            e = j["error"]
            return "error: " + (e.get("message") if isinstance(e, dict) else str(e))
        return j.get("plain_text_response", json.dumps(j)) if isinstance(j, dict) else json.dumps(j)


class NoTools:
    """Web tools switched off (LIQUINE_TG_WEBTOOLS=off)."""
    defs, titles, error, where = {}, {}, "", "off"

    def available(self):
        return {}

    def call(self, name, params):
        return "error: web tools are off"


class ServerTools:
    """The server's tools, listed lazily (the server may start after the gateway) and re-listed every few minutes."""

    def __init__(self, base, api_key=None, timeout=180, log=print):
        self.base, self.api_key, self.timeout, self.log = base.rstrip("/"), api_key, timeout, log
        self.defs, self.titles, self.checked, self.error = {}, {}, 0.0, ""
        self.where = f"{self.base}/tools (served by the model server)"
        self.lock = threading.Lock()

    def _req(self, body=None, timeout=10):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode() if body is not None else None
        with urllib.request.urlopen(urllib.request.Request(self.base + "/tools", data, h), timeout=timeout) as r:
            return json.load(r)

    def available(self):
        """{name: OpenAI tool definition}; re-listed after 5 min, or after 30 s while the server was unreachable."""
        with self.lock:
            if time.time() - self.checked > (300 if self.defs else 30):
                self.checked = time.time()
                try:
                    lst = self._req()
                    self.defs = {t["tool"]: t["definition"] for t in lst if t.get("definition")}
                    self.titles = {t["tool"]: t.get("display_name") or t["tool"] for t in lst}
                    self.error = ""
                except Exception as err:  # keep the last good list
                    self.error = str(err)
                    if not self.defs:
                        self.log(f"server tools unavailable at {self.base}/tools: {err}")
            return dict(self.defs)

    def call(self, name, params):
        try:
            j = self._req({"tool": name, "params": params}, timeout=self.timeout)
        except urllib.error.HTTPError as err:
            try:
                return "error: " + json.load(err)["error"]["message"]
            except Exception:
                return f"error: HTTP {err.code}"
        except Exception as err:
            return f"error: {err}"
        if isinstance(j, dict) and "error" in j:
            e = j["error"]
            return "error: " + (e.get("message") if isinstance(e, dict) else str(e))
        return j.get("plain_text_response", json.dumps(j)) if isinstance(j, dict) else json.dumps(j)


# ---------------------------------------------------------------------------------------------------- python

PYTHON_DEF = {"type": "function", "function": {
    "name": "python",
    "description": (
        "Run a short Python 3 program and get what it prints. Use it for every calculation (arithmetic, percentages, "
        "dates and times, unit conversions, statistics, counting) and to process text or data, such as a saved "
        "output file (open it by its Full output path). Standard library only (math, fractions, decimal, "
        "statistics, datetime, re, json, csv, itertools ...); no network, no packages. print() the results."),
    "parameters": {"type": "object", "properties": {
        "code": {"type": "string", "description": "the program; print() what you need to see"}},
        "required": ["code"]}}}


class Sandbox:
    """Runs python3 -I under bubblewrap: its own namespaces (no network), /usr read-only, a fresh /tmp, and only
    `workdir` (bound at its real path, the current directory) writable; rlimits on memory, CPU and file size,
    a wall-clock timeout. mode "none" runs without bubblewrap (rlimits only), "off" disables the tool."""

    def __init__(self, mode="bwrap", python="python3", timeout=20, mem_mb=1024):
        self.mode, self.python, self.timeout, self.mem_mb = mode, python, timeout, mem_mb
        self.error = ""
        if mode == "off":
            self.error = "switched off (LIQUINE_TG_PYTHON=off)"
        elif mode == "bwrap" and not shutil.which("bwrap"):
            self.error = "bubblewrap (bwrap) is not installed; set LIQUINE_TG_PYTHON=none to run without a sandbox"
        elif not shutil.which(python):
            self.error = f"{python} not found"
        self.ok = not self.error

    def _limits(self):
        import resource
        mem = self.mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (self.timeout + 1, self.timeout + 2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))

    def command(self, workdir):
        py = [shutil.which(self.python), "-I", "-"]
        if self.mode != "bwrap":
            return py
        return ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--symlink", "usr/bin", "/bin", "--ro-bind-try", "/etc/localtime", "/etc/localtime",
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", workdir, workdir, "--chdir", workdir,
                "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", workdir, "--setenv", "LANG", "C.UTF-8",
                "--setenv", "PYTHONIOENCODING", "utf-8"] + py

    def run(self, code, workdir):
        """-> the program's stdout (+ stderr and the exit code when it failed)."""
        if not self.ok:
            return f"error: python is unavailable: {self.error}"
        os.makedirs(workdir, exist_ok=True)
        p = subprocess.Popen(self.command(workdir), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             cwd=workdir, preexec_fn=self._limits, start_new_session=True,
                             env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"})
        try:
            out, err = p.communicate(code.encode(), timeout=self.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
            return (out.decode(errors="replace") + f"\nerror: timed out after {self.timeout} s (killed)").strip()
        out, err = out.decode(errors="replace"), err.decode(errors="replace")
        if p.returncode != 0:
            killed = " (killed: CPU, memory or file-size limit)" if p.returncode < 0 else ""
            return (out + ("\n" if out else "") + err.strip() + f"\nerror: exit code {p.returncode}{killed}").strip()
        text = out + (("\n[stderr]\n" + err) if err.strip() else "")
        return text.rstrip("\n") if text.strip() else "(no output: print() the result)"


# ---------------------------------------------------------------------------------------------------- long outputs

READ_FILE_DEF = {"type": "function", "function": {
    "name": "read_file",
    "description": (
        "Read a file that a long tool output was saved to (such a result ends with \"Full output: PATH\"). Returns "
        "numbered lines: offset is the first line (1-based) and limit the number of lines; a page that stops early "
        "says which offset continues it. With pattern (a case-insensitive regex) it returns only the matching lines "
        "with their numbers, so you can find a part and then read around it."),
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "the path from \"Full output: PATH\""},
        "offset": {"type": "integer", "description": "first line to read, 1-based (default 1)"},
        "limit": {"type": "integer", "description": "number of lines to read (default 200)"},
        "pattern": {"type": "string", "description": "only lines matching this regex (case-insensitive)"}},
        "required": ["path"]}}}

GREP_LINE_CHARS = 500  # a matching line is cut to this many characters, as pi's grep does


def cut_head(text, max_lines, max_chars):
    """pi's truncateHead: the first lines that fit both limits, never a partial line (a first line that is longer
    than max_chars by itself is cut, so something shows). -> (head, shown_lines, total_lines)."""
    lines = text.split("\n")
    out, size = [], 0
    for ln in lines[:max_lines]:
        if size + len(ln) + 1 > max_chars:
            if not out:
                out.append(ln[:max_chars])
            break
        out.append(ln)
        size += len(ln) + 1
    return "\n".join(out), len(out), len(lines)


class FileStore:
    """Per chat and session: <root>/<chat>/s<session>/<n>-<tool>.txt."""

    def __init__(self, root, max_lines=200, max_chars=4000, wrap=1000, keep_days=30, log=print):
        self.root, self.max_lines, self.max_chars, self.wrap = root, max_lines, max_chars, wrap
        self.keep_days, self.log = keep_days, log
        self.lock, self.n = threading.Lock(), 0

    def chat_dir(self, chat_id):
        return os.path.join(self.root, str(chat_id))

    def session_dir(self, chat_id, sid):
        return os.path.join(self.chat_dir(chat_id), f"s{sid}")

    def fit(self, chat_id, sid, tool, text):
        """The text as the model gets it: unchanged when it fits the limits, else the head and the file note."""
        lines = text.count("\n") + 1
        if lines <= self.max_lines and len(text) <= self.max_chars:
            return text
        path = self.save(chat_id, sid, tool, text)
        body = self.read_text(path)  # what read_file will number (long lines wrapped)
        head, shown, total = cut_head(body, self.max_lines, self.max_chars)
        return (f"{head}\n\n[Showing lines 1-{shown} of {total} ({len(text)} characters). Full output: {path} - "
                f"read_file(path, offset={shown + 1}) continues, read_file(path, pattern=...) searches it.]")

    def save(self, chat_id, sid, tool, text):
        with self.lock:
            self.n += 1
            n = self.n
        d = self.session_dir(chat_id, sid)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{time.strftime('%Y%m%d-%H%M%S')}-{n}-{re.sub(r'[^a-z0-9_]', '', tool.lower())}.txt")
        # very long lines (minified pages) are wrapped so that line paging works on them too
        wrapped = "\n".join(ln[i:i + self.wrap] if ln else ln for ln in text.split("\n")
                            for i in range(0, max(len(ln), 1), self.wrap))
        with open(path, "w", encoding="utf-8") as f:
            f.write(wrapped)
        return path

    @staticmethod
    def read_text(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()

    def resolve(self, chat_id, path):
        """A path inside this chat's folder (absolute, or relative to it), else None."""
        base = os.path.realpath(self.chat_dir(chat_id))
        p = os.path.realpath(path if os.path.isabs(path) else os.path.join(base, path))
        return p if p.startswith(base + os.sep) and os.path.isfile(p) else None

    def read(self, chat_id, args):
        """The read_file tool."""
        path = self.resolve(chat_id, str(args.get("path") or ""))
        if not path:
            return (f"error: no saved output at {args.get('path')!r}; read_file only reads the files named in "
                    "\"Full output: PATH\" in this chat")
        lines = self.read_text(path).split("\n")
        total = len(lines)
        try:
            limit = max(1, int(args.get("limit") or 200))
            offset = max(1, int(args.get("offset") or 1))
        except (TypeError, ValueError):
            return "error: offset and limit must be whole numbers"
        if args.get("pattern"):
            try:
                rx = re.compile(str(args["pattern"]), re.I)
            except re.error as err:
                return f"error: bad pattern ({err})"
            hits = [(i, ln) for i, ln in enumerate(lines, 1) if i >= offset and rx.search(ln)]
            if not hits:
                return f"No line of {path} ({total} lines) matches {args['pattern']!r}."
            out = [f"{i}: {ln[:GREP_LINE_CHARS]}{' [truncated]' if len(ln) > GREP_LINE_CHARS else ''}"
                   for i, ln in hits[:limit]]
            body, shown, _ = cut_head("\n".join(out), self.max_lines, self.max_chars)
            more = len(hits) - shown
            return (f"{len(hits)} matching lines in {path} ({total} lines):\n{body}"
                    + (f"\n\n[{more} more matches: narrow the pattern, or use offset past line "
                       f"{hits[shown - 1][0]}.]" if more > 0 else ""))
        if offset > total:
            return f"error: offset {offset} is past the end ({total} lines)"
        sel = lines[offset - 1:offset - 1 + limit]
        numbered = "\n".join(f"{offset + i}: {ln}" for i, ln in enumerate(sel))
        body, shown, _ = cut_head(numbered, self.max_lines, self.max_chars)
        end = offset + shown - 1
        note = f"\n\n[Showing lines {offset}-{end} of {total}. Use offset={end + 1} to continue.]" if end < total else ""
        return f"{path}:\n{body}{note}"

    def delete_session(self, chat_id, sid):
        shutil.rmtree(os.path.join(self.chat_dir(chat_id), f"s{sid}"), ignore_errors=True)

    def sweep(self):
        """Delete saved outputs older than keep_days."""
        cutoff, n = time.time() - self.keep_days * 86400, 0
        for dirpath, _dirs, files in os.walk(self.root):
            for f in files:
                p = os.path.join(dirpath, f)
                try:
                    if os.path.getmtime(p) < cutoff:
                        os.remove(p)
                        n += 1
                except OSError:
                    pass
        if n:
            self.log(f"removed {n} saved outputs older than {self.keep_days} days")


# ---------------------------------------------------------------------------------------------------- reminders

REMINDER_DEF = {"type": "function", "function": {
    "name": "reminder",
    "description": (
        "Set, list or cancel reminders and scheduled tasks in this chat. "
        "action=add needs text and a time: in_minutes (from now) or at ('HH:MM' or 'YYYY-MM-DD HH:MM', local time). "
        "repeat makes it recurring: hourly, daily, weekdays, weekly, monthly, or a 5-field cron expression "
        "(minute hour day month weekday, e.g. '30 8 * * 1-5'); a cron expression needs no time. "
        "task=true: when it fires, you carry out text as an instruction (e.g. 'search today's AI news and summarise "
        "it') and send the result; otherwise text is sent as a reminder. "
        "action=list shows them with their ids; action=cancel needs id."),
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["add", "list", "cancel"]},
        "text": {"type": "string", "description": "what to remind about, or the instruction to carry out"},
        "in_minutes": {"type": "number", "description": "fire this many minutes from now"},
        "at": {"type": "string", "description": "'HH:MM' or 'YYYY-MM-DD HH:MM', local time"},
        "repeat": {"type": "string", "description": "hourly | daily | weekdays | weekly | monthly | cron expression"},
        "task": {"type": "boolean", "description": "carry out text as an instruction when it fires"},
        "id": {"type": "integer", "description": "reminder id, for cancel"}},
        "required": ["action"]}}}

REMINDER_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, text TEXT NOT NULL,
    due REAL NOT NULL, cron TEXT, task INTEGER DEFAULT 0, created REAL, fired INTEGER DEFAULT 0, active INTEGER DEFAULT 1);
CREATE INDEX IF NOT EXISTS rem_due ON reminders(active, due);
"""


class Reminders:
    """Reminder rows in the gateway's Store; fire(chat_id, row) is called by the scheduler thread when one is due."""

    def __init__(self, store, fire, min_repeat_min=5, max_per_chat=50, log=print):
        self.store, self.fire, self.log = store, fire, log
        self.min_repeat, self.max_per_chat = min_repeat_min, max_per_chat
        with store.lock:
            store.db.executescript(REMINDER_SCHEMA)
        self.wake = threading.Event()

    # -- the tool
    def tool(self, chat_id, args, now=None):
        now = now or time.time()
        action = (args.get("action") or "").lower()
        if action == "list":
            rows = self.active(chat_id)
            if not rows:
                return "No reminders."
            return "\n".join(self.describe(r, now) for r in rows)
        if action == "cancel":
            rid = args.get("id")
            if rid is None:
                return "error: cancel needs id (action=list shows the ids)"
            ok = self.cancel(chat_id, int(rid))
            return f"Cancelled reminder #{rid}." if ok else f"error: no active reminder #{rid} in this chat"
        if action != "add":
            return "error: action must be add, list or cancel"
        text = (args.get("text") or "").strip()
        if not text:
            return "error: add needs text"
        try:
            due, cron = self.schedule(args, now)
        except ValueError as err:
            return f"error: {err}"
        if len(self.active(chat_id)) >= self.max_per_chat:
            return f"error: this chat already has {self.max_per_chat} reminders; cancel some first"
        rid = self.add(chat_id, text, due, cron, bool(args.get("task")), now)
        r = self.store.one("SELECT * FROM reminders WHERE id=?", rid)
        return "Scheduled " + self.describe(r, now)

    def schedule(self, args, now):
        """-> (first due timestamp, cron expression or None)."""
        rep = (args.get("repeat") or "").strip().lower()
        rep = "" if rep in ("none", "no", "once", "never") else rep
        at, mins = args.get("at"), args.get("in_minutes")
        if mins not in (None, ""):
            mins = float(mins)
            if mins < 0:
                raise ValueError("in_minutes must be positive")
            first = now + mins * 60
        elif at:
            first = parse_at(str(at), now)
            if first <= now:
                raise ValueError(f"{at} is in the past")
        else:
            first = None
        if not rep:
            if first is None:
                raise ValueError("add needs in_minutes or at (or a repeat cron expression)")
            return first, None
        if rep in _ALIASES:
            if first is None:
                raise ValueError(f"repeat={rep} needs a first time (at or in_minutes)")
            d = dt.datetime.fromtimestamp(first)
            cron = _ALIASES[rep].format(m=d.minute, h=d.hour, dom=d.day, dow=(d.weekday() + 1) % 7)
        else:
            cron = rep
            cron_parse(cron)  # raises ValueError with a readable reason
        # the first firing is a cron match: at the given time if it matches, else the next match after it
        first = cron_next(cron, now) if first is None else cron_next(cron, first - 60)
        t, gap = cron_next(cron, now), float("inf")
        for _ in range(8):  # smallest gap between the next occurrences ('0,1 9 * * *' is 1 min apart once a day)
            n = cron_next(cron, t)
            gap, t = min(gap, (n - t) / 60), n
        if gap < self.min_repeat:
            raise ValueError(f"repeats every {gap:.0f} min; the minimum is {self.min_repeat} min")
        return first, cron

    # -- storage
    def add(self, chat_id, text, due, cron, task, now=None):
        with self.store.lock:
            rid = self.store.db.execute(
                "INSERT INTO reminders(chat_id, text, due, cron, task, created) VALUES (?,?,?,?,?,?)",
                (str(chat_id), text, due, cron, int(task), now or time.time())).lastrowid
        self.wake.set()
        return rid

    def active(self, chat_id):
        return self.store.q("SELECT * FROM reminders WHERE chat_id=? AND active=1 ORDER BY due", str(chat_id))

    def cancel(self, chat_id, rid):
        n = self.store.q("SELECT 1 FROM reminders WHERE id=? AND chat_id=? AND active=1", rid, str(chat_id))
        self.store.q("UPDATE reminders SET active=0 WHERE id=? AND chat_id=?", rid, str(chat_id))
        return bool(n)

    def snooze(self, chat_id, rid, minutes):
        """A one-off copy of reminder `rid` (fired or not) due in `minutes`; -> its due time, or None."""
        r = self.store.one("SELECT text, task FROM reminders WHERE id=? AND chat_id=?", rid, str(chat_id))
        if not r:
            return None
        due = time.time() + minutes * 60
        self.add(chat_id, r[0], due, None, bool(r[1]))
        return due

    @staticmethod
    def describe(r, now=None):
        rid, _chat, text, due, cron, task = r[:6]
        kind = "task" if task else "reminder"
        rep = f", repeats ({cron})" if cron else ""
        return f"#{rid} {kind} {fmt_time(due, now)}{rep}: {text}"

    # -- scheduler
    def run(self):
        """Scheduler loop (own thread): fires due rows, then sleeps until the next one or until woken by an add."""
        while True:
            now = time.time()
            for r in self.store.q("SELECT * FROM reminders WHERE active=1 AND due<=? ORDER BY due", now):
                rid, chat_id, text, due, cron = r[:5]
                if cron:
                    try:
                        nxt = cron_next(cron, max(now, due))
                    except ValueError:
                        nxt = None
                    self.store.q("UPDATE reminders SET due=?, fired=fired+1, active=? WHERE id=?",
                                 nxt or due, 1 if nxt else 0, rid)
                else:
                    self.store.q("UPDATE reminders SET fired=fired+1, active=0 WHERE id=?", rid)
                try:
                    self.fire(int(chat_id) if chat_id.lstrip("-").isdigit() else chat_id, r, late=now - due > 120)
                except Exception as err:
                    self.log(f"reminder #{rid} failed: {err}")
            nxt = self.store.one("SELECT MIN(due) FROM reminders WHERE active=1")[0]
            self.wake.wait(max(0.05, min(60.0, (nxt - time.time()) if nxt else 60.0)))
            self.wake.clear()
