from __future__ import annotations

import importlib
import io
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from openai import APIConnectionError, APIStatusError
from PIL import Image
from witness_client import RenderRejected, RenderUnavailable, WitnessError

from . import merge, pose, rater, words
from .ratings import Ratings

LOST = (APIConnectionError, WitnessError, RenderUnavailable, httpx.TransportError, OSError, MemoryError)
NO_LOGIN = 401
ENDED = "Unusable provider response"
MODEL, EFFORT, CAP = "gpt-6-luna", "xhigh", 22_000
FIRST_ID = 2601
WORDINGS = tuple(wording for turn in range(6) for wording, number in ((words.PLAIN, 6), (words.STRICT, 5), (words.MATERIALS, 5)) if number > turn)
NETS = ("first", "second", "third")
BEST, LEAD = 4, 0.1
JOINS, JOIN_LEAD = 7, 0.02
WORK = 60_000
POINTED, TRIES = 2, 6
START = "\n\nfunction __drawCalls404(root) {\n"
LIBRARY = Path(__file__).with_name("factory.js").read_text(encoding="utf-8").strip() + "\n\n"


def ready() -> None:
    for name in NETS:
        rater.net(name)


def best(pipeline: Any, source: str | None) -> str | None:
    if not source:
        return source
    try:
        for _ in range(2):
            pipeline.renderer.give_ups = 0
            closing = Closing(pipeline, source)
            if not pipeline.renderer.give_ups:
                break
        else:
            return source
        closing.fill()
        return closing.closest()
    except (*LOST, sys.modules[type(pipeline).__module__].CallFailed):
        raise
    except Exception as error:
        if "start new thread" in str(error):
            raise
        return source


def apart(p: Any, file: str) -> tuple[str, str, str]:
    library = p.FACTORY_JS if file.startswith(p.FACTORY_JS) else ""
    body = file[len(library):]
    at = body.rfind(START)
    if at < 0 or not library and "function factory404(" in body:
        raise ValueError("no finished file of this build")
    module, closing = body[:at].replace("function __asset404(", "export default function generate(", 1), body[at + 1:]
    if library + p.normalize(module, closing) != file:
        raise ValueError("put together again it is another file")
    return library, module, closing


def further(glance: dict[int, float], means: dict[int, float], best: int) -> list[int]:
    seen = sorted((k for k in means if k != best and means[k] > means[0]), key=lambda k: (-means[k], k))
    return seen + sorted((k for k in glance if k not in means and glance[k] > glance[0]), key=lambda k: (-glance[k], k))


@dataclass
class Version:
    name: str
    file: str
    cells: list[rater.Cells]
    edits: str = ""


class Closing:

    def __init__(self, pipeline: Any, source: str) -> None:
        self.pipeline, self.p = pipeline, sys.modules[type(pipeline).__module__]
        self.library, self.module, self.closing = apart(self.p, source)
        self.patch, self.tidy, self.stretch = (importlib.import_module(f"{self.p.__package__}.{name}") for name in ("patch", "tidy", "stretch"))
        self.waiting = 0
        self.ratings = Ratings(pipeline.image)
        self.allowed = {name: not test(self.module) for name, test in self.tests().items()}
        self.versions = [self.drawn("finished", source)]
        left = WORK // max(1, sum(len(keep) for _, keep in self.versions[0].cells)) - len(NETS)
        self.most = 1 + next((count for count in range(len(WORDINGS), 0, -1) if count + (len(NETS) - 1) * min(count, BEST) <= left), 0)


    @property
    def worn(self) -> bool:
        return self.pipeline.renderer.give_ups > 1

    def file(self, module: str) -> str:
        return (self.library and LIBRARY) + self.p.normalize(module, self.closing)

    def tests(self) -> dict[str, Any]:
        return {"stretched": self.p._flagged, "heavy": self.heavy}

    def heavy(self, module: str) -> bool:
        work = self.p.texcost.texture_work(module)
        if work is not None and work.ms >= self.p.texcost.LIMIT_MS:
            return True
        cost = self.p.geocost.geometry_work(module) if hasattr(self.p, "geocost") else None
        return cost is not None and cost.ms >= self.p.geocost.LIMIT_MS

    def new(self, module: str | None) -> str | None:
        if self.worn or not module or not self.p._EXPORT.search(module) or module == self.module or not pose.same(self.stretch, self.module, module):
            return None
        file = self.file(module)
        if any(version.file == file for version in self.versions) or any(self.allowed[name] and test(module) for name, test in self.tests().items()):
            return None
        return file

    def drawn(self, name: str, file: str, edits: str = "") -> Version:
        with Image.open(io.BytesIO(self.pipeline.renderer.render(file, self.p.FRONT_JUDGE))) as sheet:
            px = np.asarray(sheet.convert("RGB"))
        h, w = px.shape[0] // 2, px.shape[1] // 2
        return Version(name, file, [rater.view_cells(px[y:y + h, x:x + w]) for y in (0, h) for x in (0, w)], edits)


    def painted(self) -> bool:
        p, pipeline, renderer, file = self.p, self.pipeline, self.pipeline.renderer, self.versions[0].file
        if not pipeline.background or renderer.over(p.CHAIN_ROOM + 6):
            return True
        lost = renderer.give_ups
        for _ in range(2):
            renderer.give_ups = lost
            try:
                sheet = renderer.render(file, options := replace(p.FRONT_JUDGE, bg_color=pipeline.background))
            except RenderRejected:
                return True
            if renderer.give_ups == lost:
                renderer.keep(file, options, sheet)
                return True
        return False

    def rules(self) -> str:
        chain, own = self.pipeline, self.p.prompts
        text = chain.instructions
        if self.p.switches.PASS_RULES:
            pose_, theirs = own._JUDGING_CHAIN, words.JUDGING
            if chain.slant_routed:
                pose_, theirs = (part.replace(own._SLANT_ANCHOR, slant + own._SLANT_ANCHOR, 1) for part, slant in ((pose_, own._SLANT), (theirs, words.SLANT)))
            edge = own.FO_NEW in text
            text = text.replace(own.FO_NEW, own.FO_OLD, 1).replace(pose_, theirs, 1).replace(own._GUIDANCE_CHAIN, words.GUIDANCE, 1)
            if edge:
                text = text.replace(words.FO_OLD, own.FO_NEW, 1)
            for old, new in words.FINER if self.library else ():
                text = text.replace(old, new, 1)
        return text if not self.library else text.replace(words.NEVER_DROP + "\n", words.NEVER_DROP + words.LETTERS + "\n" + words.LETTERING_NOTES, 1)

    def calls(self) -> list[Any]:
        chain, p = self.pipeline, self.p
        if self.worn or not self.painted():
            return []
        module = chain.render_module("finished", self.versions[0].file, self.module)
        if self.worn or not isinstance(module, p.Candidate):
            return []
        chain.instructions = self.rules()
        one = chain.rewrite_call(0, p.SOL, "high", module, "", "", True, True)
        *before, _ = one.content
        calls = []
        for number, wording in enumerate(WORDINGS[:self.most - 1], FIRST_ID):
            text = {"type": "input_text", "text": words.EDIT.format(source=self.patch.numbered(module.raw), focus=wording)}
            call = replace(one, request_id=number, model=MODEL, effort=EFFORT, content=[*before, text], hard=True, max_output_tokens=CAP, reserve_output=CAP)
            call.oc_kind = "patch"
            calls.append(call)
        return calls

    def affordable(self, calls: list[Any]) -> list[Any]:
        budget, costs = self.pipeline.budget, [self.pipeline.worst(call) for call in calls]
        while costs and not (budget.allows(costs) and not self.pipeline.renderer.over(len(costs))):
            costs.pop()
        return calls[:len(costs)]

    def replies(self, pool: ThreadPoolExecutor, calls: list[Any]) -> list[str]:
        budget, texts, lost = self.pipeline.budget, [], None
        for call in calls:
            call.estimate = self.pipeline.worst(call)
        held = [budget.reserve(call.estimate) for call in calls]
        futures = [pool.submit(self.pipeline._dispatch, call) if there else None for call, there in zip(calls, held, strict=True)]
        for future in futures:
            try:
                reply = None if future is None else future.result()
                texts.append("" if reply is None else reply.output_text)
            except Exception as error:
                texts.append("")
                answer = error.__cause__
                refused = isinstance(error, self.p.CallFailed) and (answer is None or isinstance(answer, APIStatusError) and answer.status_code != NO_LOGIN)
                if not refused and not (isinstance(error, APIConnectionError) and ENDED in str(error)):
                    lost = lost or error
        if lost:
            raise lost
        budget.credits, budget._reserved_credits = round(budget.credits, 3), 0.0
        return texts

    def fill(self) -> None:
        self.pipeline.budget.open(self.p.money.LINE)
        left = self.calls() if self.most > 1 else []
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            while calls := self.affordable(left):
                left, self.waiting = left[len(calls):], len(calls)
                for call, reply in zip(calls, self.replies(pool, calls), strict=True):
                    self.waiting -= 1
                    version = self.child(str(call.request_id), reply)
                    if version:
                        self.versions.append(version)


    def child(self, name: str, reply: str) -> Version | None:
        p, patch = self.p, self.patch
        got = patch.apply_lines(self.module, reply, p.extract_source)
        if got.skipped or not got.applied and not got.full:
            other = self.tidy.tidied(self.module, reply)[0]
            better = patch.apply_lines(self.module, other, p.extract_source)
            if better.applied > got.applied:
                got, reply = better, other
        file = self.new(got.code and p.fix_module(got.code))
        if file is None:
            return None
        try:
            return self.drawn(name, file, "" if got.full else self.held(reply))
        except RenderRejected as refused:
            keep = None if got.full else self.rescued(reply, refused.detail_json)
        file = self.new(self.edited(reply, keep)) if keep else None
        try:
            return self.drawn(name, file, self.held(reply, keep)) if file else None
        except RenderRejected:
            return None

    def held(self, reply: str, keep: Iterable[int] | None = None) -> str:
        return merge.chosen(self.patch, reply, merge.places(self.patch, self.module, reply) if keep is None else keep)

    def edited(self, reply: str, keep: Iterable[int]) -> str:
        code = self.patch.apply_lines(self.module, reply, self.p.extract_source, set(keep)).code
        return self.p.fix_module(code) if code and self.p._EXPORT.search(code) else ""

    def refusal(self, module: str) -> str:
        if not module or self.pipeline.renderer.over(self.waiting + 1):
            return "none"
        try:
            self.pipeline.renderer.render(self.file(module), replace(self.p.FRONT_JUDGE, thetas=(0.0,), phis=(0.0,), img_size=256))
            return ""
        except RenderRejected as refused:
            return refused.detail_json

    def rescued(self, reply: str, error: str) -> list[int] | None:
        patch = self.patch
        total, tries = patch.finished_lines(reply), 0
        if total < 2 or "RENDER_TIMEOUT:" in error or "RENDER_CAP" in error:
            return None
        keep = list(range(total))
        for _ in range(POINTED):
            bad = patch.suspects(self.module, reply, keep, self.file(self.edited(reply, keep)), error)
            if not bad or len(bad) >= len(keep):
                break
            keep, tries = [i for i in keep if i not in bad], tries + 1
            error = self.refusal(self.edited(reply, keep))
            if not error:
                break
        if error:
            keep = []

            def grow(chunk: list[int]) -> None:
                nonlocal keep, tries
                if tries >= TRIES:
                    return
                tries += 1
                if not self.refusal(self.edited(reply, keep + chunk)):
                    keep = keep + chunk
                elif len(chunk) > 1:
                    half = len(chunk) // 2
                    grow(chunk[:half])
                    grow(chunk[half:])

            grow(list(range(total // 2)))
            grow(list(range(total // 2, total)))
        wide = patch.same_part(self.module, reply, set(range(total)) - set(keep))
        whole = [i for i in range(total) if i not in wide]
        return (whole if len(whole) < len(keep) else keep) if keep and whole else None


    def merged(self, name: str, better: Version, other: Version) -> Version | None:
        both = merge.together(self.patch, self.module, better.edits, other.edits)
        code = both and self.patch.apply_lines(self.module, both, self.p.extract_source).code
        file = self.new(code and self.p.fix_module(code))
        return self.drawn(name, file, self.held(both)) if file else None

    def joined(self, best: Version, others: Iterable[Version]) -> tuple[Version, float]:
        ratings, tries = self.ratings, JOINS
        mean, size = ratings.mean([best.cells])[0], len(NETS) * sum(len(keep) for _, keep in best.cells)
        for other in others:
            if not tries or not best.edits or self.pipeline.renderer.over(0) or ratings.work + size > WORK:
                break
            if not other.edits:
                continue
            name = f"{best.name}+{other.name}"
            try:
                version = self.merged(name, best, other)
            except RenderRejected:
                tries -= 1
                continue
            except LOST:
                raise
            except Exception as error:
                if "start new thread" in str(error):
                    raise
                continue
            if version is None:
                continue
            tries -= 1
            self.versions.append(version)
            mean, number = ratings.mean([best.cells, version.cells])
            self.pipeline.compared[name] = *ratings.one([version.cells]), number
            if number >= mean + JOIN_LEAD:
                best, mean = version, number
        return best, mean


    def closest(self) -> str:
        first, *others = self.versions
        if not others:
            return first.file
        glance = dict(zip(range(len(self.versions)), self.ratings.one([version.cells for version in self.versions]), strict=True))
        ahead = sorted((k for k in glance if glance[k] > glance[0]), key=lambda k: (-glance[k], k))[:BEST]
        means = dict(zip((0, *ahead), self.ratings.mean([self.versions[k].cells for k in (0, *ahead)]), strict=True))
        best = max(means, key=lambda k: (means[k], -k))
        self.pipeline.compared = {self.versions[k].name: (glance[k], means.get(k)) for k in glance}
        if means[best] <= means[0]:
            return first.file
        version, _ = self.joined(self.versions[best], [self.versions[k] for k in further(glance, means, best)])
        base, mean = self.ratings.mean([first.cells, version.cells])
        return version.file if mean > base + LEAD else first.file
