"""Auto-compaction of one reply's context, after pi's (pi-coding-agent core/compaction, MIT, Earendil Works).

pi compacts when   context tokens > context window - reserve tokens,   checked before every model call of a run and
before a new prompt, and once more after a provider reports a context overflow (compact, then retry). Context tokens
are the last response's real usage plus a chars/4 estimate of what came after it.

What gets compacted, in order (the gateway calls these):
  1. history before this reply: the Observer turns it into observations (memory.py), keeping the last messages;
  2. the reply itself, when it alone is too big (pi's split turn): everything but the most recent `keep_tokens` of
     its tool rounds is summarized with pi's turn-prefix prompt into one checkpoint message. The cut is never at a
     tool result (a call stays with its results), and the files the earlier rounds saved are listed after the
     summary, so the model can still read_file them;
  3. if the summary call fails: the earlier rounds' results are replaced by one-line stubs (their file paths kept).
"""
import json
import re

SUMMARIZATION_SYSTEM = ("You are a context summarization assistant. Read a conversation between a user and an AI "
                        "assistant and write a structured summary in the exact format asked for. Do NOT continue the "
                        "conversation and do NOT answer questions in it: output only the summary.")

TURN_PREFIX_PROMPT = """The messages above are the earlier part of the assistant's current reply: the user's request \
and the tool calls made so far. Later tool calls are kept separately and do not need to be reconstructed.

Write a concise checkpoint so the work can continue:

## Original Request
[What the user asked for]

## Progress So Far
- [What was searched, read or done, and what was found: keep names, numbers, dates, URLs and file paths exactly]

## Context Needed to Continue
- [Facts from these messages that are still needed to finish the answer]

Only summarize what is explicitly present above. Do not answer the request yourself."""

OVERFLOW = re.compile(r"context (length|window|size)|maximum context|too many tokens|too long|exceed|n_ctx|"
                      r"prompt is too|input is too", re.I)
FILE_RX = re.compile(r"Full output: (\S+?)(?: - |\]|\s|$)")
TOOL_CHARS = 2000  # tool results are cut to this when serialized for the summarizer, as pi does


def est_message(m):
    """chars/4 tokens of one chat message (an image counts ~1200 tokens, as pi estimates)."""
    c = m.get("content")
    chars = 0
    if isinstance(c, str):
        chars += len(c)
    elif isinstance(c, list):
        for part in c:
            chars += len(part.get("text", "")) if part.get("type") == "text" else 4800
    if m.get("tool_calls"):
        chars += len(json.dumps(m["tool_calls"]))
    return (chars + 3) // 4 + 4


def est_tokens(msgs):
    return sum(est_message(m) for m in msgs)


def serialize(msgs):
    """pi's serializeConversation: plain labelled text, so the summarizer reads it instead of continuing it."""
    out = []
    for m in msgs:
        role, c = m.get("role"), m.get("content")
        text = c if isinstance(c, str) else " ".join(p.get("text", "[image]") for p in (c or []) if isinstance(p, dict))
        if role == "user":
            out.append(f"[User]: {text}")
        elif role == "assistant":
            if text:
                out.append(f"[Assistant]: {text}")
            if m.get("tool_calls"):
                calls = "; ".join(f"{t['function']['name']}({t['function']['arguments']})" for t in m["tool_calls"])
                out.append(f"[Assistant tool calls]: {calls}")
        elif role == "tool":
            cut = len(text) - TOOL_CHARS
            out.append(f"[Tool result]: {text[:TOOL_CHARS]}" + (f" [... {cut} more characters]" if cut > 0 else ""))
    return "\n\n".join(out)


def cut_index(msgs, start, keep_tokens):
    """Walking back from the end, the first message index that keeps ~keep_tokens; it is an assistant message
    (never a tool result), and at least one round stays. Returns start when nothing can be cut."""
    acc, cut = 0, len(msgs)
    for i in range(len(msgs) - 1, start - 1, -1):
        acc += est_message(msgs[i])
        if msgs[i].get("role") == "assistant":
            cut = i
            if acc >= keep_tokens:
                break
    return cut if cut > start else start


def files_in(msgs):
    return list(dict.fromkeys(p for m in msgs if m.get("role") == "tool"
                              for p in FILE_RX.findall(m.get("content") or "")))


def compact_turn(msgs, start, keep_tokens, complete, log=print):
    """msgs[:start] is the context before this reply's tool rounds (system, history, the user's message); msgs[start:]
    the rounds. Returns (new msgs, how) or (msgs, None) when there is nothing to compact."""
    cut = cut_index(msgs, start, keep_tokens)
    prefix = msgs[start:cut]
    if not prefix:
        return msgs, None
    request = next((m for m in reversed(msgs[:start]) if m.get("role") == "user"), None)
    files = files_in(prefix)
    listing = ("\n<saved-outputs>\n" + "\n".join(files) + "\n</saved-outputs>") if files else ""
    try:
        summary = complete([{"role": "system", "content": SUMMARIZATION_SYSTEM},
                            {"role": "user", "content": "<conversation>\n" + serialize(([request] if request else []) + prefix)
                             + "\n</conversation>\n\n" + TURN_PREFIX_PROMPT}]).strip()
        summary = re.sub(r"<think>.*?</think>\s*", "", summary, flags=re.S).strip()
        if len(summary) < 20:
            raise ValueError(f"summary too short: {summary!r}")
        how = "summary"
    except Exception as err:  # keep going without a summary: one line per earlier result
        log(f"[compaction] turn summary failed ({err}); stubbing {len(prefix)} messages")
        summary = "\n".join(_stub(m) for m in prefix if _stub(m))
        how = "stubs"
    note = {"role": "user", "content": f"[Checkpoint: the earlier part of this reply ({len(prefix)} messages) was "
                                       f"compacted.]\n{summary}{listing}"}
    return msgs[:start] + [note] + msgs[cut:], how


def _stub(m):
    if m.get("role") == "assistant" and m.get("tool_calls"):
        return "- called " + ", ".join(f"{t['function']['name']}({t['function']['arguments'][:150]})" for t in m["tool_calls"])
    if m.get("role") == "tool":
        c = m.get("content") or ""
        f = FILE_RX.findall(c)
        return f"  -> {len(c)} chars" + (f", full output {f[0]}" if f else f": {c[:200]}")
    return ""
