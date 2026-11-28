"""Observational memory: sessions in sqlite, old messages compressed into a dated observation log.

Same idea as Mastra's Observational Memory, kept small:
  * the model sees   [system prompt + <observations>] + the not-yet-observed messages, verbatim;
  * when the unobserved messages pass OBSERVE_AT tokens, an Observer call turns the oldest of them
    (all but the last KEEP_TAIL) into dated, prioritised observation lines that are appended to the log,
    and those messages leave the context window (they stay in the database for /resume and history);
  * when the log passes REFLECT_AT tokens, a Reflector call condenses it (merge, drop stale low-priority lines).
The system prefix only changes when observations do, so the server's prompt cache keeps hitting between turns.

Scope: "session" (default) keeps observations per session (/new starts with an empty memory);
"chat" shares one observation log across all sessions of a chat (the bot remembers across /new).
Independent of Telegram and of the engine: it needs only a callable `complete(messages) -> str`.

Tool use: an agent turn is stored as user -> assistant (tool_calls in `extra`) -> tool results -> ... -> assistant
(the answer). A call and its results always stay together: the Observer only cuts after a final answer, and results
of earlier turns are clipped in the context (the current turn's are sent whole).
"""
import json
import re
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (chat_id TEXT PRIMARY KEY, session_id INTEGER, settings TEXT DEFAULT '{}');
CREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, title TEXT DEFAULT '',
    created REAL, updated REAL, observed_upto INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, role TEXT NOT NULL,
    content TEXT NOT NULL, ts REAL, image TEXT, extra TEXT);
CREATE TABLE IF NOT EXISTS observations (key TEXT PRIMARY KEY, text TEXT DEFAULT '', updated REAL,
    observe_calls INTEGER DEFAULT 0, reflect_calls INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS msg_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS sess_chat ON sessions(chat_id, updated);
"""

OBSERVER_PROMPT = """You are the memory observer of a chat assistant. Old messages are about to be removed from the assistant's context; \
your notes are all it will remember of them.

Write observations about the conversation below: facts about the user (name, preferences, plans, constraints, \
things they own or care about), decisions made, questions asked and the answers given, and anything left unfinished.
Rules:
- One observation per line: "- <priority> <HH:MM> <observation>". Priority is 🔴 (user facts, preferences, goals, \
commitments), 🟡 (useful context, answers given) or 🟢 (minor details).
- Group lines under a "Date: YYYY-MM-DD" header, using the message timestamps.
- Be specific: keep names, numbers, dates, places, code identifiers and links exactly. Attribute correctly \
("User said", "Assistant suggested").
- Do not repeat anything already in the existing observations.
- Last, one line "Current task: ..." describing what the user is working on right now, if anything.
Output only the observation lines, no preamble. Example of the format:

Date: 2025-03-14
- 🔴 09:12 User's name is Alex; works as a nurse in Leeds, night shifts.
- 🔴 09:13 User is vegetarian and allergic to peanuts.
- 🟡 09:15 User asked for a 3-day meal plan; assistant gave one built on lentils, tofu and eggs.
- 🟢 09:16 User found the tofu recipe too bland.
Current task: planning meals around night shifts."""

REFLECTOR_PROMPT = """You maintain the long-term memory of a chat assistant. Rewrite the observation log below into a \
shorter one with the same format ("Date: YYYY-MM-DD" headers, lines "- <priority> <HH:MM> <observation>").
- Merge duplicates and lines that say the same thing; when facts changed, keep only the newest version.
- Keep every 🔴 fact. Shorten 🟡 lines. Drop 🟢 lines that no longer matter.
- Keep names, numbers, dates and identifiers exactly. Keep the final "Current task:" line if it is still relevant.
- Aim for at most {target} words.
Output only the rewritten log, no preamble."""

MEMORY_HEADER = """The following observations are your memory of earlier parts of this conversation (older messages \
were condensed into them). Use them naturally as things you remember; do not mention the observation system.
<observations>
{obs}
</observations>"""


def est_tokens(text):
    """~4 chars per token; good enough for thresholds."""
    return (len(text) + 3) // 4


def _clean(text):
    """Strip think blocks / fences a small model may wrap its output in."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:  # thinking disabled, but the model drafted anyway: keep the final version
        text = text.rsplit("</think>", 1)[1]
    # keep only the log format (drops preambles and trailing "Note: ..." chatter)
    keep = [ln.rstrip() for ln in text.splitlines() if re.match(r"\s*(- |Date:|Current task:)", ln)]
    out = []
    for ln in keep:  # drop empty date headers
        if ln.startswith("Date:") and out and out[-1].startswith("Date:"):
            out[-1] = ln
        else:
            out.append(ln)
    if out and out[-1].startswith("Date:"):
        out.pop()
    return "\n".join(out)


def _render(role, content, image, extra):
    """One stored message as the Observer reads it (tool traffic shortened)."""
    if role == "tool":
        return f"Tool result ({extra.get('name', 'tool')}): {content[:600]}{'…' if len(content) > 600 else ''}"
    if extra.get("tool_calls"):
        calls = ", ".join(f"{c['function']['name']}({c['function']['arguments'][:200]})" for c in extra["tool_calls"])
        return f"Assistant called {calls}" + (f" and said: {content}" if content else "")
    return f"{'User' if role == 'user' else 'Assistant'}: {content}{' [sent an image]' if image else ''}"


def _plausible(text):
    return sum(1 for ln in text.splitlines() if ln.lstrip().startswith("- ")) >= 1


class Store:
    """sqlite persistence for chats, sessions, messages and observation logs (thread-safe)."""

    def __init__(self, path):
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        if "extra" not in [r[1] for r in self.db.execute("PRAGMA table_info(messages)")]:  # databases from before tools
            self.db.execute("ALTER TABLE messages ADD COLUMN extra TEXT")
        self.lock = threading.RLock()

    def q(self, sql, *args):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def one(self, sql, *args):
        r = self.q(sql, *args)
        return r[0] if r else None

    # chats / settings
    def chat(self, chat_id):
        chat_id = str(chat_id)
        r = self.one("SELECT session_id, settings FROM chats WHERE chat_id=?", chat_id)
        if r is None:
            self.q("INSERT INTO chats(chat_id) VALUES (?)", chat_id)
            r = (None, "{}")
        sid = r[0] if r[0] is not None and self.one("SELECT 1 FROM sessions WHERE id=?", r[0]) else self.new_session(chat_id)
        return sid, json.loads(r[1] or "{}")

    def set_setting(self, chat_id, key, value):
        _, s = self.chat(chat_id)
        if value is None:
            s.pop(key, None)
        else:
            s[key] = value
        self.q("UPDATE chats SET settings=? WHERE chat_id=?", json.dumps(s), str(chat_id))

    # sessions
    def new_session(self, chat_id):
        now = time.time()
        with self.lock:
            cur = self.db.execute("INSERT INTO sessions(chat_id, created, updated) VALUES (?,?,?)", (str(chat_id), now, now))
            sid = cur.lastrowid
            self.db.execute("INSERT OR IGNORE INTO chats(chat_id) VALUES (?)", (str(chat_id),))
            self.db.execute("UPDATE chats SET session_id=? WHERE chat_id=?", (sid, str(chat_id)))
        return sid

    def switch(self, chat_id, sid):
        if not self.one("SELECT 1 FROM sessions WHERE id=? AND chat_id=?", sid, str(chat_id)):
            return False
        self.q("UPDATE chats SET session_id=? WHERE chat_id=?", sid, str(chat_id))
        return True

    def sessions(self, chat_id, limit=10):
        """Most recent first: (id, title, updated, n_messages)."""
        return self.q("SELECT s.id, s.title, s.updated, (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) "
                      "FROM sessions s WHERE chat_id=? ORDER BY s.updated DESC LIMIT ?", str(chat_id), limit)

    def delete_session_messages(self, sid):
        self.q("DELETE FROM messages WHERE session_id=?", sid)
        self.q("UPDATE sessions SET observed_upto=0, title='' WHERE id=?", sid)

    # messages
    def add(self, sid, role, content, image=None, ts=None, extra=None):
        """extra: {"tool_calls": [...]} on an assistant message that called tools, {"tool_call_id", "name"} on a
        tool result."""
        ts = ts or time.time()
        with self.lock:
            mid = self.db.execute("INSERT INTO messages(session_id, role, content, ts, image, extra) VALUES (?,?,?,?,?,?)",
                                  (sid, role, content, ts, image, json.dumps(extra) if extra else None)).lastrowid
            self.db.execute("UPDATE sessions SET updated=? WHERE id=?", (ts, sid))
            if role == "user":
                self.db.execute("UPDATE sessions SET title=? WHERE id=? AND title=''", (content.strip()[:60], sid))
        return mid

    def messages(self, sid, after=0):
        """(id, role, content, ts, image, extra) with id > after; extra is a dict ({} when none)."""
        return [r[:5] + (json.loads(r[5]) if r[5] else {},) for r in
                self.q("SELECT id, role, content, ts, image, extra FROM messages WHERE session_id=? AND id>? ORDER BY id",
                       sid, after)]

    def observed_upto(self, sid):
        r = self.one("SELECT observed_upto FROM sessions WHERE id=?", sid)
        return r[0] if r else 0

    def drop_from(self, sid, mid):
        """Delete messages with id >= mid (undo / retry)."""
        self.q("DELETE FROM messages WHERE session_id=? AND id>=?", sid, mid)

    # observation logs
    def obs(self, key):
        r = self.one("SELECT text, observe_calls, reflect_calls FROM observations WHERE key=?", key)
        return r if r else ("", 0, 0)

    def set_obs(self, key, text, observed=0, reflected=0):
        self.q("INSERT INTO observations(key, text, updated) VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET "
               "text=excluded.text, updated=excluded.updated", key, text, time.time())
        self.q("UPDATE observations SET observe_calls=observe_calls+?, reflect_calls=reflect_calls+? WHERE key=?",
               observed, reflected, key)


class ObservationalMemory:
    def __init__(self, store, complete, scope="session", observe_at=6000, reflect_at=3000, keep_tail=4, log=print,
                 old_tool_chars=2000):
        """complete(messages: list[dict]) -> str  (one LLM call, any backend).
        old_tool_chars: tool results of earlier turns are clipped to this many characters in the context."""
        assert scope in ("session", "chat")
        self.store, self.complete, self.scope = store, complete, scope
        self.observe_at, self.reflect_at, self.keep_tail, self.log = observe_at, reflect_at, keep_tail, log
        self.old_tool_chars = old_tool_chars

    def key(self, chat_id, sid):
        return f"chat:{chat_id}" if self.scope == "chat" else f"session:{sid}"

    def context(self, chat_id, sid, system):
        """Messages for the next model call: system (+ observations) followed by the unobserved messages.
        Images are attached only to the newest user message (later turns see the text, not the pixels)."""
        obs = self.store.obs(self.key(chat_id, sid))[0]
        sys_text = system + ("\n\n" + MEMORY_HEADER.format(obs=obs) if obs else "")
        rows = self.store.messages(sid, self.store.observed_upto(sid))
        while rows and rows[0][1] != "user":  # never start on a tool result or a call cut from its turn
            rows = rows[1:]
        msgs = [{"role": "system", "content": sys_text}]
        last_user = max((r[0] for r in rows if r[1] == "user"), default=None)
        for mid, role, content, _ts, image, extra in rows:
            if image and mid == last_user:
                msgs.append({"role": role, "content": [{"type": "image_url", "image_url": {"url": image}},
                                                         {"type": "text", "text": content}]})
            elif role == "tool":
                if mid < (last_user or 0) and len(content) > self.old_tool_chars:
                    content = content[:self.old_tool_chars] + f"\n[... clipped; {len(content)} chars in all]"
                msgs.append({"role": "tool", "tool_call_id": extra.get("tool_call_id", ""), "content": content})
            elif extra.get("tool_calls"):
                msgs.append({"role": "assistant", "content": content, "tool_calls": extra["tool_calls"]})
            else:
                msgs.append({"role": role, "content": content + (" [image]" if image else "")})
        return msgs

    def stats(self, chat_id, sid):
        upto = self.store.observed_upto(sid)
        rows = self.store.messages(sid, upto)
        obs, n_obs, n_ref = self.store.obs(self.key(chat_id, sid))
        total = self.store.one("SELECT COUNT(*) FROM messages WHERE session_id=?", sid)[0]
        return {"messages": total, "in_context": len(rows), "observed": total - len(rows),
                "context_tokens": sum(est_tokens(r[2]) for r in rows), "observation_tokens": est_tokens(obs),
                "observe_calls": n_obs, "reflect_calls": n_ref, "scope": self.scope}

    def maybe_compress(self, chat_id, sid, force=False):
        """Run the Observer and/or Reflector if thresholds are crossed (or force). Returns a short report."""
        report = []
        upto = self.store.observed_upto(sid)
        rows = self.store.messages(sid, upto)
        if force or sum(est_tokens(r[2]) for r in rows) > self.observe_at:
            batch = rows[:len(rows) - self.keep_tail] if len(rows) > self.keep_tail else (rows if force else [])
            # never split a turn: end the batch on a final answer (an assistant message that called no tools)
            while batch and (batch[-1][1] != "assistant" or batch[-1][5].get("tool_calls")):
                batch = batch[:-1]
            if batch:
                n = self._observe(chat_id, sid, batch)
                if n:
                    report.append(f"observed {len(batch)} messages -> {n} lines")
        obs = self.store.obs(self.key(chat_id, sid))[0]
        if obs and (est_tokens(obs) > self.reflect_at or (force and est_tokens(obs) > self.reflect_at // 2)):
            before = est_tokens(obs)
            if self._reflect(chat_id, sid, obs):
                report.append(f"reflected {before} -> {est_tokens(self.store.obs(self.key(chat_id, sid))[0])} tokens")
        return report

    def _observe(self, chat_id, sid, batch):
        key = self.key(chat_id, sid)
        prev = self.store.obs(key)[0]
        convo = "\n\n".join(f"[{time.strftime('%Y-%m-%d %H:%M', time.localtime(ts))}] {_render(role, content, image, extra)}"
                            for _id, role, content, ts, image, extra in batch)
        user = (f"Existing observations:\n{prev or '(none)'}\n\n" if prev else "") + f"Conversation to observe:\n{convo}"
        for _ in range(2):
            out = _clean(self.complete([{"role": "system", "content": OBSERVER_PROMPT}, {"role": "user", "content": user}]))
            if _plausible(out):
                break
        else:
            self.log(f"[memory] observer output rejected for session {sid}: {out[:200]!r}")
            return 0
        # a fresh "Current task" line replaces the previous one
        if re.search(r"(?m)^Current task:", out):
            prev = re.sub(r"(?m)^Current task:.*\n?", "", prev).rstrip()
        dates = re.findall(r"(?m)^Date:.*$", prev)
        if dates and out.startswith(dates[-1].strip() + "\n"):  # same day: continue under the existing header
            out = out.split("\n", 1)[1]
        self.store.set_obs(key, (prev + "\n" + out).strip() if prev else out, observed=1)
        self.store.q("UPDATE sessions SET observed_upto=? WHERE id=?", batch[-1][0], sid)
        return sum(1 for ln in out.splitlines() if ln.lstrip().startswith("- "))

    def _reflect(self, chat_id, sid, obs):
        target = max(100, self.reflect_at * 3 // 8)  # words ~ half the threshold in tokens
        out = _clean(self.complete([{"role": "system", "content": REFLECTOR_PROMPT.format(target=target)},
                                    {"role": "user", "content": obs}]))
        if not _plausible(out) or est_tokens(out) >= est_tokens(obs):
            self.log(f"[memory] reflector output rejected ({est_tokens(out)} vs {est_tokens(obs)} tokens)")
            return False
        self.store.set_obs(self.key(chat_id, sid), out, reflected=1)
        return True

    def forget(self, chat_id, sid):
        self.store.set_obs(self.key(chat_id, sid), "")
