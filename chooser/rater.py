from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

FOLDER = Path(__file__).resolve().parent
NETS = ("first", "second", "third")
PATCH, PHOTO, VIEW, INNER = 14, 518, 512, 504
RGB_MEAN, RGB_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
EMPTY = -10.0
ROWS = 512
WAITS = (10, 30)

Cells = tuple[np.ndarray, np.ndarray]


def pixels(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        if image.mode in ("RGBA", "LA", "P"):
            over = image.convert("RGBA")
            ground = Image.new("RGBA", over.size, (255, 255, 255, 255))
            ground.alpha_composite(over)
            return np.asarray(ground.convert("RGB"))
        return np.asarray(image.convert("RGB"))


def _patches(px: np.ndarray) -> np.ndarray:
    n = len(px) // PATCH
    return np.moveaxis(px[: n * PATCH, : n * PATCH].reshape(n, PATCH, n, PATCH, 3), (0, 2, 4, 1, 3), (0, 1, 2, 3, 4)).reshape(n * n, 3, PATCH * PATCH)


def photo_cells(data: bytes) -> Cells:
    px, n = np.asarray(Image.fromarray(pixels(data)).resize((PHOTO, PHOTO), Image.Resampling.BICUBIC)), PHOTO // PATCH
    every = _patches(px)
    frame = np.sort(np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]]).astype(np.int64), axis=0)
    ground = frame[(len(frame) - 1) // 2]
    far = (np.abs(every.astype(np.int64) - ground[None, :, None]).max(axis=(1, 2)) > 14).reshape(n, n)
    wide = np.pad(far, 1)
    near = np.logical_or.reduce([wide[1 + dy: n + 1 + dy, 1 + dx: n + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    keep = np.flatnonzero(near) if 0.05 < near.mean() < 0.97 else np.arange(n * n)
    return every[keep], keep


def view_cells(px: np.ndarray) -> Cells:
    edge = (VIEW - INNER) // 2
    if len(px) != VIEW:
        px = np.asarray(Image.fromarray(px).resize((VIEW, VIEW), Image.Resampling.BOX))
    every = _patches(px[edge: edge + INNER, edge: edge + INNER])
    keep = np.flatnonzero(every.min(axis=(1, 2)) < 250)
    return every[keep], keep


def _gelu(x: np.ndarray) -> np.ndarray:
    for start in range(0, len(x), 32):
        part = x[start:start + 32]
        part /= 1 + np.exp(np.minimum(-2 * math.sqrt(2 / math.pi) * (part + 0.044715 * part * part * part), 80))
    return x


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    out, turned, scale = np.empty_like(q), k.transpose(0, 2, 1), 1 / math.sqrt(q.shape[-1])
    for head in range(len(q)):
        for start in range(0, q.shape[1], ROWS):
            s = q[head, start:start + ROWS] @ turned[head]
            s *= scale
            s -= s.max(axis=-1, keepdims=True)
            np.exp(s, out=s)
            s /= s.sum(axis=-1, keepdims=True)
            out[head, start:start + ROWS] = s @ v[head]
    return out


def _looks(cells: np.ndarray, kind: type) -> np.ndarray:
    x = cells.astype(kind) / 255
    mean = x.mean(axis=-1)
    return np.concatenate([mean, 2 * np.sqrt(np.maximum((x * x).mean(axis=-1) - mean * mean, 0) + 1e-5)], axis=1)


def _waves(keep: np.ndarray, side: int) -> np.ndarray:
    turn = np.stack([(keep // side + 0.5) / side, (keep % side + 0.5) / side], axis=1)[:, :, None] * (np.pi * 2.0 ** np.arange(8) / 2)
    return np.concatenate([np.sin(turn), np.cos(turn)], axis=2).reshape(len(keep), 32)


def _split(x: np.ndarray, parts: int) -> np.ndarray:
    return np.ascontiguousarray(x.reshape(len(x), parts, 8, -1).transpose(1, 2, 0, 3))


def _joined(x: np.ndarray) -> np.ndarray:
    return x.transpose(1, 0, 2).reshape(x.shape[1], -1)


class Net:
    def __init__(self, folder: Path) -> None:
        plan = json.loads((folder / "picker.json").read_text())
        self.read = plan.get("reader", 0)
        if (plan["frame"], plan["side"], plan["photo"], plan["patch"]) != (VIEW, INNER, PHOTO, PATCH) or not (np.allclose(plan["mean"], RGB_MEAN) and np.allclose(plan["std"], RGB_STD)):
            raise ValueError("weights of another network")
        self.heads, self.depth, self.stored = plan["heads"], plan["depth"], {}
        for part in plan["parts"]:
            with np.load(folder / part, allow_pickle=False) as pack:
                self.stored.update({name: pack[name] for name in pack.files})
        self.gain, self.warm, self.kind = math.exp(float(self.stored["gain"])), math.exp(float(self.stored["match.warm"])), np.float32

    def exact(self) -> Net:
        other = copy.copy(self)
        other.kind = np.float64
        return other

    def _w(self, name: str) -> np.ndarray:
        return self.stored[name].astype(self.kind)

    def _line(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self._w(name + ".weight").T + self._w(name + ".bias")

    def _norm(self, x: np.ndarray, name: str, eps: float) -> np.ndarray:
        y = x - x.mean(axis=-1, keepdims=True)
        y /= np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + eps)
        return y * self._w(name + ".weight") + self._w(name + ".bias")

    def _begin(self, cells: np.ndarray, where: np.ndarray, extra: np.ndarray) -> np.ndarray:
        x = ((cells.astype(self.kind) / 255 - RGB_MEAN.astype(self.kind)[None, :, None]) / RGB_STD.astype(self.kind)[None, :, None]).reshape(len(cells), 3 * PATCH * PATCH)
        return np.concatenate([np.concatenate([self._w("cls")[0] + self._w("pos")[0, :1] + extra, self._w("reg")[0]]), self._line(x, "patch") + where])

    def _layer(self, x: np.ndarray, i: int, views: list[slice], photo: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        name, n = f"blocks.{i}", len(x)
        q, k, v = (np.ascontiguousarray(a) for a in self._line(self._norm(x, f"{name}.norm1", 1e-6), f"{name}.qkv").reshape(n, 3, self.heads, -1).transpose(1, 2, 0, 3))
        seen = np.empty_like(q)
        for view in views:
            seen[:, view] = _attention(q[:, view], k[:, view], v[:, view])
        if photo is not None:
            seen += self._w(f"{name}.gate")[:, None, None] * _attention(q, *photo)
        x = x + self._w(f"{name}.g1") * self._line(seen.transpose(1, 0, 2).reshape(n, -1), f"{name}.proj")
        return x + self._w(f"{name}.g2") * self._line(_gelu(self._line(self._norm(x, f"{name}.norm2", 1e-6), f"{name}.fc1")), f"{name}.fc2"), (k, v)

    def photo(self, shown: Cells) -> dict:
        cells, keep = shown
        x, kept = self._begin(cells, self._w("pos")[0, 1:][keep], self._w("photo")[0, 0]), []
        for i in range(self.depth):
            x, pair = self._layer(x, i, [slice(0, len(x))])
            kept.append(pair)
        x = self._norm(x, "norm", 1e-6)
        return {"layers": kept, "told": self._told(x[5:], keep), "whole": x[0], "tokens": x[5:], "looks": _looks(cells, self.kind), "key": _unit(self._line(x[5:], "match.key")), "value": self._line(x[5:], "match.value")}

    def _told(self, tokens: np.ndarray, keep: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        if not self.read:
            return []
        x = self._line(tokens, "reader.photo") + self._line(_waves(keep, PHOTO // PATCH).astype(self.kind), "reader.place")
        return [tuple(_split(self._line(self._norm(x, f"reader.layers.{i}.np", 1e-6), f"reader.layers.{i}.told"), 2)) for i in range(self.read)]

    def _reader(self, tokens: np.ndarray, keep: np.ndarray, angle: int, told: Sequence[tuple[np.ndarray, np.ndarray]]) -> float:
        x = self._line(tokens, "reader.view") + self._line(_waves(keep, INNER // PATCH).astype(self.kind), "reader.place") + self._w("reader.kind")[angle]
        x = np.concatenate([self._w("reader.read")[0], x])
        for i, (k, v) in enumerate(told):
            name = f"reader.layers.{i}"
            x = x + self._line(_joined(_attention(*_split(self._line(self._norm(x, f"{name}.n1", 1e-6), f"{name}.own"), 3))), f"{name}.p1")
            x = x + self._line(_joined(_attention(_split(self._line(self._norm(x, f"{name}.n2", 1e-6), f"{name}.ask"), 1)[0], k, v)), f"{name}.p2")
            x = x + self._line(_gelu(self._line(self._norm(x, f"{name}.n3", 1e-6), f"{name}.fc1")), f"{name}.fc2")
        return float(self._line(self._norm(x[:2], "reader.norm", 1e-6).reshape(1, -1), "reader.tell")[0, 0])

    def _head(self, x: np.ndarray, name: str, last: str) -> np.ndarray:
        return self._line(_gelu(self._line(self._norm(x, f"{name}.0", 1e-5), f"{name}.1")), f"{name}.{last}")

    def _differs(self, near: np.ndarray, own: np.ndarray, other: np.ndarray, own_look: np.ndarray, other_look: np.ndarray, best: np.ndarray, name: str, weigh: str, tokens: np.ndarray) -> float:
        a = _softmax(near)
        look = own_look - a @ other_look
        colour, spread = np.abs(look[:, :3]).sum(axis=1, keepdims=True), np.abs(look[:, 3:]).sum(axis=1, keepdims=True)
        each = self._head(np.concatenate([np.abs(own - a @ other), look, colour, spread, best[:, None]], axis=1), name, "3")[:, 0]
        return float((each * _softmax(self._line(tokens, weigh)[:, 0])).sum())

    def _view(self, x: np.ndarray, cells: np.ndarray, keep: np.ndarray, angle: int, photo: dict) -> float:
        t = x[5:]
        alone = float(self._head(np.concatenate([x[0], _softmax(self._line(t, "look")[:, 0]) @ t])[None], "head", "4")[0, 0])
        near = _unit(self._line(t, "match.key")) @ photo["key"].T
        value, look = self._line(t, "match.value"), _looks(cells, self.kind)
        more = self._differs(near * self.warm, value, photo["value"], look, photo["looks"], near.max(axis=1), "match.seen", "match.weigh_seen", t)
        less = self._differs(near.T * self.warm, photo["value"], value, photo["looks"], look, near.max(axis=0), "match.miss", "match.weigh_miss", photo["tokens"])
        both = float(self._head((_unit(x[0]) * _unit(photo["whole"]) * math.sqrt(len(x[0])))[None], "twin", "3")[0, 0])
        return alone + more + less + both + (self._reader(t, keep, angle, photo["told"]) if self.read else 0.0)

    def rate(self, photo: dict, views: Sequence[Cells]) -> float:
        shown, numbers = [(a, cells, keep) for a, (cells, keep) in enumerate(views) if len(keep)], [EMPTY] * len(views)
        if shown:
            begun = [self._begin(cells, self._w("places")[keep], self._w("angle")[a]) for a, cells, keep in shown]
            ends = np.cumsum([0] + [len(b) for b in begun])
            parts, x = [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])], np.concatenate(begun)
            for i in range(self.depth):
                x, _ = self._layer(x, i, parts, photo["layers"][i])
            x = self._norm(x, "norm", 1e-6)
            for part, (a, cells, keep) in zip(parts, shown):
                numbers[a] = self._view(x[part], cells, keep, a, photo)
        return self.gain * sum(numbers) / 4


_TURNS, _LOADING, _NETS = threading.BoundedSemaphore(4), threading.Lock(), {}


def net(name: str = NETS[0]) -> Net:
    with _LOADING:
        if name not in _NETS:
            _NETS[name] = Net(FOLDER / name)
        return _NETS[name]


_SEEN: dict[tuple[str, bool, bytes], tuple[int, dict]] = {}
_SEEN_MOST, _KEEPING = 850_000_000, threading.Lock()


def seen(photo: bytes, name: str = NETS[0], exact: bool = False) -> dict:
    key = name, exact, hashlib.sha256(photo).digest()
    with _KEEPING:
        if key in _SEEN:
            _SEEN[key] = _SEEN.pop(key)
            return _SEEN[key][1]
    made, size = (net(name).exact() if exact else net(name)).photo(photo_cells(photo)), 0
    for part in (*(one for pair in (*made["layers"], *made["told"]) for one in pair), *(one for part, one in made.items() if part not in ("layers", "told"))):
        part.flags.writeable = False
        size += part.nbytes
    with _KEEPING:
        _SEEN[key] = size, made
        while len(_SEEN) > 1 and sum(size for size, _ in _SEEN.values()) > _SEEN_MOST:
            del _SEEN[next(iter(_SEEN))]
    return made


def rated(photo: bytes, objects: Sequence[Sequence[Cells]], name: str = NETS[0], exact: bool = False) -> list[float]:
    for wait in (*WAITS, None):
        try:
            with _TURNS:
                shown = seen(photo, name, exact)
                asked = net(name).exact() if exact else net(name)
                return [asked.rate(shown, views) for views in objects]
        except MemoryError:
            with _KEEPING:
                _SEEN.clear()
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")
