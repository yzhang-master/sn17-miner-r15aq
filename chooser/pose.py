from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

NEAR = 3.0
LEANS = 5.0
_WRITE = (r"\s*\.\s*(?:(?P<part>rotation|quaternion)\s*\.\s*(?P<what>[A-Za-z_]\w*)|(?P<call>rotate[XYZ]|rotateOn\w+|setRotationFrom\w+|applyQuaternion|applyMatrix4|lookAt)(?=\s*\())")
_READS = frozenset("clone equals toArray length lengthSq dot angleTo".split())


def _about(axis: int, angle: float) -> np.ndarray:
    c, s, m = math.cos(angle), math.sin(angle), np.eye(3)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    m[a, a], m[a, b], m[b, a], m[b, b] = c, -s, s, c
    return m


def _turned(euler: list[float]) -> np.ndarray:
    return _about(0, euler[0]) @ _about(1, euler[1]) @ _about(2, euler[2])


def _level(text: Any, stretch: Any, held: Any) -> tuple[np.ndarray, tuple[str, ...]]:
    writes = sorted(((match.start(), match, func) for func, name, _ in held.names for match in text.uses(func, name, _WRITE)), key=lambda x: x[0])
    euler, after, unread, seen = [0.0, 0.0, 0.0], np.eye(3), [], set()
    for at, match, func in writes:
        if at in seen:
            continue
        seen.add(at)
        part, what, call = match["part"], match["what"], match["call"]
        free = text.innermost(at) is func and not text.in_loop(func, at)

        def number(span: tuple[int, int]) -> float | None:
            kind, value = text.key(func, *span, held.calls)
            return float(value) if kind == "n" else None

        if part == "rotation" and what in ("x", "y", "z"):
            assign = stretch._ASSIGN.match(text.code, match.end())
            if assign is None:
                continue
            start, axis = text.next(assign.end()), "xyz".index(what)
            end = text.expression_end(start)
            value = number(text.trim(start, end)) if free and np.array_equal(after, np.eye(3)) else None
            sign = {"=": None, "+=": 1.0, "-=": -1.0}.get(assign.group(1), 0.0)
            if value is not None and sign != 0.0:
                euler[axis] = value if sign is None else euler[axis] + sign * value
            else:
                unread.append(re.sub(r"\s+", "", text.text[match.start():end]).split(".", 1)[-1])
            continue
        if part and what in _READS or part and what == "order":
            continue
        opened = text.next(match.end())
        args = text.args(opened) if opened < len(text.code) and text.code[opened] == "(" else None
        if args is None:
            continue
        values = [number(span) for span in args[:3]] if free else [None]
        if part == "rotation" and what == "set" and len(args) in (3, 4) and None not in values and np.array_equal(after, np.eye(3)):
            euler = [float(value) for value in values]
        elif call in ("rotateX", "rotateY", "rotateZ") and len(args) == 1 and None not in values:
            after = after @ _about("XYZ".index(call[-1]), values[0])
        else:
            close = text.pairs.get(opened, opened)
            unread.append(re.sub(r"\s+", "", text.text[match.start():close + 1]).split(".", 1)[-1])
    return _turned(euler) @ after, tuple(unread)


def _levels(stretch: Any, module: str) -> list[tuple[np.ndarray, tuple[str, ...]]] | None:
    try:
        text = stretch._Module(module)
        main = text.main()
        if main is None:
            return None
        out, held = [], text.gather(main, text.returns(main))
        for level in range(stretch._LEVELS + 1):
            out.append(_level(text, stretch, held))
            kids = text.children(held)
            if not kids or len(kids) > 1 or held.meshes or level == stretch._LEVELS:
                break
            func, start, end = kids[0]
            held = text.gather(func, [(start, end)], held.calls)
        return out
    except Exception:
        return None


def turn(stretch: Any, module: str) -> tuple[np.ndarray, tuple[str, ...]] | None:
    levels = _levels(stretch, module)
    if levels is None:
        return None
    whole = np.eye(3)
    for one, _ in levels:
        whole = whole @ one
    return whole, tuple(write for _, more in levels for write in more)


def inner_lean(stretch: Any, module: str) -> float:
    whole = np.eye(3)
    for one, _ in (_levels(stretch, module) or [])[1:]:
        whole = whole @ one
    return (math.degrees(math.atan2(whole[2, 1], whole[1, 1])) + 45.0) % 90.0 - 45.0


def apart(a: tuple[np.ndarray, tuple[str, ...]], b: tuple[np.ndarray, tuple[str, ...]]) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(a[0].T @ b[0])) - 1) / 2))))


def between(stretch: Any, one: str, other: str) -> tuple[float, float] | None:
    a, b = turn(stretch, one), turn(stretch, other)
    if a is None or b is None or a[1] != b[1]:
        return None
    r = b[0] @ a[0].T
    return math.degrees(math.atan2(r[0, 2] - r[2, 0], r[0, 0] + r[2, 2])), math.degrees(math.acos(max(-1.0, min(1.0, float(r[1, 1])))))


def same(stretch: Any, one: str, other: str) -> bool:
    a, b = turn(stretch, one), turn(stretch, other)
    if a is None or b is None:
        return a is b
    return a[1] == b[1] and apart(a, b) < NEAR
