from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image
from witness_client import RenderUnavailable

from . import rater

NEAR = 0.0005
BARS = (0.0, 0.02, 0.1, 0.25)


def unsure(numbers: Sequence[float], bars: Sequence[float] = BARS) -> list[int]:
    found: set[int] = set()
    for i, one in enumerate(numbers):
        for k in range(i):
            if any(abs(abs(one - numbers[k]) - bar) < NEAR for bar in bars):
                found |= {i, k}
    return sorted(found)


def shown(module: Any) -> list[rater.Cells]:
    views = []
    for shot in module.shots:
        with Image.open(io.BytesIO(shot)) as view:
            views.append(rater.view_cells(np.asarray(view.convert("RGB"))))
    return views


class Ratings:

    def __init__(self, photo: bytes, nets: Sequence[str] = rater.NETS) -> None:
        self.photo, self.nets, self.numbers = photo, tuple(nets), {}
        self.work = 0
        self.exact: set[tuple[str, bytes]] = set()

    @property
    def doubled(self) -> int:
        return len(self.exact)

    def told(self, versions: Sequence[Sequence[rater.Cells]], nets: Sequence[str], bars: Sequence[float]) -> list[float]:
        keys = [hashlib.sha256(b"".join(part.tobytes() for view in version for part in view)).digest() for version in versions]
        cells = dict(zip(keys, versions, strict=True))
        for net in nets:
            new = {key: version for key, version in cells.items() if (net, key) not in self.numbers}
            if new:
                self.work += sum(len(keep) for version in new.values() for _, keep in version)
                self.numbers.update(zip(((net, key) for key in new), rater.rated(self.photo, list(new.values()), net), strict=True))
        order = list(cells)
        close = [order[k] for k in unsure([self.mean_of(nets, key) for key in order], bars)]
        for net in nets:
            again = [key for key in close if (net, key) not in self.exact]
            if again:
                self.numbers.update(zip(((net, key) for key in again), rater.rated(self.photo, [cells[key] for key in again], net, exact=True), strict=True))
                self.exact |= {(net, key) for key in again}
        return [self.mean_of(nets, key) for key in keys]

    def mean_of(self, nets: Sequence[str], key: bytes) -> float:
        return sum(self.numbers[net, key] for net in nets) / len(nets)

    def one(self, versions: Sequence[Sequence[rater.Cells]], net: str = "") -> list[float]:
        return self.told(versions, (net or self.nets[0],), BARS[:1])

    def mean(self, versions: Sequence[Sequence[rater.Cells]]) -> list[float]:
        return self.told(versions, self.nets, BARS)

    def best(self, modules: Sequence[Any]) -> Any:
        if len(modules) < 2:
            return modules[0] if modules else None
        try:
            numbers = self.one([shown(module) for module in modules])
        except (MemoryError, OSError) as error:
            raise RenderUnavailable("no memory for the comparer") from error
        return modules[max(range(len(modules)), key=lambda k: (numbers[k], -k))]

    def lead(self, before: Any, after: Any) -> float:
        try:
            old, new = self.mean([shown(before), shown(after)])
        except (MemoryError, OSError) as error:
            raise RenderUnavailable("no memory for the comparer") from error
        return new - old
