"""Markdown -> Telegram MarkdownV2, and splitting at Telegram's 4096 UTF-16 unit limit.

format_md2() is adapted from hermes-agent's TelegramAdapter.format_message
(plugins/platforms/telegram/adapter.py, MIT License, Copyright (c) 2025 Nous Research):
code is stashed behind placeholders first, markdown constructs become MarkdownV2, everything else is escaped.
"""
import re

LIMIT = 4096
_ESC = re.compile(r'([_*\[\]()~`>#\+\-=|{}.!\\])')
_TABLE = re.compile(r'(?m)^(?:[ \t]*\|?.*\|.*\n[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)+\|?[ \t]*(?:\n.*\|.*)*)')


def utf16_len(s):
    return len(s.encode("utf-16-le")) // 2


def esc(text):
    return _ESC.sub(r'\\\1', text)


def format_md2(content):
    if not content:
        return content
    ph = {}

    def stash(v):
        k = f"\x00PH{len(ph)}\x00"
        ph[k] = v
        return k

    def wrap(o, c):
        return lambda m: stash(f"{o}{esc(m.group(1))}{c}")

    # MarkdownV2 has no tables: show them monospaced
    text = _TABLE.sub(lambda m: "```\n" + m.group(0).strip("\n") + "\n```", content)

    def fenced(m):
        raw = m.group(0)
        open_end = raw.index('\n') + 1 if '\n' in raw[3:] else 3
        body = raw[open_end:][:-3].replace('\\', '\\\\').replace('`', '\\`')
        return stash(raw[:open_end] + body + '```')

    text = re.sub(r'(```(?:[^\n]*\n)?[\s\S]*?```)', fenced, text)
    text = re.sub(r'(`[^`\n]+`)', lambda m: stash(m.group(0).replace('\\', '\\\\')), text)

    def link(m):
        url = m.group(2).replace('\\', '\\\\').replace(')', '\\)')
        return stash(f'[{esc(m.group(1))}]({url})')

    text = re.sub(r'\[([^\]]+)\]\(([^()]*(?:\([^()]*\)[^()]*)*)\)', link, text)
    text = re.sub(r'^#{1,6}\s+(.+)$',
                  lambda m: stash(f"*{esc(re.sub(r'[*][*](.+?)[*][*]', r'\1', m.group(1).strip()))}*"), text, flags=re.M)
    text = re.sub(r'\*\*(.+?)\*\*', wrap('*', '*'), text)
    text = re.sub(r'(?<![\w*])\*([^*\n]+)\*(?![\w*])', wrap('_', '_'), text)
    text = re.sub(r'~~(.+?)~~', wrap('~', '~'), text)
    text = re.sub(r'^(>{1,3}) (.+)$', lambda m: stash(f'{m.group(1)} {esc(m.group(2))}'), text, flags=re.M)
    text = esc(text)
    for k in reversed(list(ph)):
        text = text.replace(k, ph[k])
    return text


def _fence_open_after(text, open_lang):
    """(inside_fence, lang) after walking `text` starting in state open_lang (None = outside)."""
    lang = open_lang
    for m in re.finditer(r'(?m)^[ \t]*```([^\n`]*)$', text):
        lang = None if lang is not None else m.group(1).strip()
    return lang


def split(content, limit=3900):
    """Split raw markdown into pieces of at most `limit` UTF-16 units (headroom left for MarkdownV2 escapes),
    on newlines/spaces, closing and reopening code fences across pieces."""
    out, rest, lang = [], content, None
    while rest:
        prefix = f"```{lang}\n" if lang is not None else ""
        if utf16_len(prefix + rest) <= limit:
            out.append(prefix + rest + ("\n```" if _fence_open_after(rest, lang) is not None else ""))
            break
        budget = limit - utf16_len(prefix) - 8
        n = min(len(rest), budget)
        while n > 1 and utf16_len(rest[:n]) > budget:
            n -= max(1, (utf16_len(rest[:n]) - budget) // 2)
        cut = rest.rfind("\n", 0, n)
        if cut < n // 2:
            cut = rest.rfind(" ", 0, n)
        if cut < 1:
            cut = n
        body, rest = rest[:cut], rest[cut:].lstrip("\n ")
        lang = _fence_open_after(body, lang)
        out.append(prefix + body + ("\n```" if lang is not None else ""))
    return out
