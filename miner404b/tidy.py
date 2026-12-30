from __future__ import annotations

import re
from difflib import SequenceMatcher

EDIT = re.compile(r"^[ \t]*<{4,9}[ \t]*LINES?[ \t]*:?[ \t]*(\d+)(?:[ \t]*(?:-|\u2013|\u2014|:|to|\.\.)[ \t]*(\d+))?[^\n]*\n(.*?)^[ \t]*={4,9}[^\n]*\n(.*?)^[ \t]*>{4,9}[^\n]*$", re.S | re.M | re.I)
NUMBER = re.compile(r"^ *\d+\|")
SILENT = re.compile(r"/\*.*?\*/|//[^\n]*|'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"|`(?:[^`\\]|\\.)*`", re.S)
NEAR, LIKE = 8, 0.75


def _quote(text: str) -> str:
    text = NUMBER.sub("", text.strip()).strip()
    while len(text) > 1 and text[0] == text[-1] and text[0] in "`\"'":
        text = NUMBER.sub("", text[1:-1].strip()).strip()
    return re.sub(r"\s*(?:\.\.\.|\u2026)$", "", text)


def _find(lines: list[str], number: int, quote: str) -> int | None:
    around = [i for step in range(NEAR + 1) for i in dict.fromkeys((number - 1 - step, number - 1 + step)) if 0 <= i < len(lines)]
    if not quote:
        return number - 1 if 0 < number <= len(lines) else None
    for i in around:
        if lines[i].strip().startswith(quote):
            return i
    value, at = max(((SequenceMatcher(None, quote, lines[i].strip()[: len(quote) + 2], autojunk=False).ratio() - 0.01 * abs(i - number + 1), i) for i in around), default=(0.0, None))
    return at if value >= LIKE else None


def _open(text: str) -> tuple[int, int, int]:
    text = SILENT.sub("", text)
    return tuple(text.count(a) - text.count(b) for a, b in ("()", "[]", "{}"))


def edits(raw: str, reply: str) -> tuple[list[tuple[int, int, list[str]]], int]:
    lines, out, count = raw.split("\n"), [], 0
    for first, last, quoted, new in EDIT.findall(reply or ""):
        count += 1
        quotes = [_quote(q) for q in quoted.split("\n") if q.strip() and not q.strip().startswith("```")]
        a, b = int(first), int(last or first)
        start = _find(lines, a, quotes[0] if quotes else "")
        if start is None or b < a:
            continue
        if b == a:
            stop = start
        else:
            stop = _find(lines, b, quotes[-1]) if len(quotes) > 1 else None
            if stop is None or stop < start:
                stop = start + b - a
        if not start <= stop < len(lines):
            continue
        fresh = [line for line in new.split("\n")[:-1] if not re.match(r"^\s*```\w*\s*$", line)]
        filled = [line for line in fresh if line.strip()]
        if filled and all(NUMBER.match(line) for line in filled):
            fresh = [NUMBER.sub("", line, count=1) for line in fresh]
        out.append((start + 1, stop + 1, fresh if filled else []))
    return out, count


def tidied(raw: str, reply: str) -> tuple[str, int]:
    lines = raw.split("\n")
    found, count = edits(raw, reply)
    if not count:
        return reply, 0
    change = [tuple(n - o for n, o in zip(_open("\n".join(new)), _open("\n".join(lines[a - 1:b])))) for a, b, new in found]
    if any(sum(c[i] for c in change) for i in range(3)):
        found = [edit for edit, c in zip(found, change) if not any(c)]
    begin = lambda n: lines[n - 1].strip()[:30]
    blocks = []
    for a, b, new in found:
        while b > a and not begin(b):
            b -= 1
        quotes = begin(a) if a == b else f"{begin(a)}\n{begin(b)}"
        blocks.append(f"<<<<<<< LINES {a}" + (f"-{b}" if b != a else "") + f"\n{quotes}\n=======\n" + "".join(f"{line}\n" for line in new) + ">>>>>>> REPLACE")
    return "\n".join(blocks), count - len(blocks)
