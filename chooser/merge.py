from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def places(patch: Any, code: str, reply: str) -> dict[int, tuple[int, int]]:
    lines, out = code.split("\n"), {}
    for number, (first, last, quoted, _) in enumerate(patch._RANGE.findall(reply or "")):
        quotes = quoted.rstrip("\n").split("\n")
        start = patch._locate(lines, int(first), quotes[0])
        stop = start if not last or last == first else patch._locate(lines, int(last), quotes[-1]) if len(quotes) > 1 else None
        if start is not None and stop is not None and stop >= start and not any(start <= b and a <= stop for a, b in out.values()):
            out[number] = start, stop
    return out


def chosen(patch: Any, reply: str, keep: Iterable[int]) -> str:
    keep = set(keep)
    return "\n".join(found.group(0) for number, found in enumerate(patch._RANGE.finditer(reply or "")) if number in keep) + "\n"


def together(patch: Any, code: str, better: str, other: str) -> str | None:
    mine, theirs = places(patch, code, better), places(patch, code, other)
    out = {k for k, (a, b) in theirs.items() if any(a <= d and c <= b for c, d in mine.values())}
    if out:
        out |= patch.same_part(code, other, out)
    rest = [k for k in theirs if k not in out]
    if not mine or not rest:
        return None
    return chosen(patch, better, mine) + chosen(patch, other, rest)
