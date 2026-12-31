"""The fitted model: about 1.6 MB of small numbers, no titles."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import numpy as np

from .words import clean, numbers, seen_number, words

SURE, LIST, LOOK = "likely", "choose from the list", "a person should look"


@dataclass(frozen=True)
class Match:
    title: str
    verdict: str
    best: list[tuple[str, str, float]]  # code, occupation, chance
    unknown: list[str]  # words that were in none of the training titles


class Model:
    def __init__(self, raw):
        packed = raw["pieces"]
        four = np.stack([packed & 15, packed >> 4], -1).reshape(len(packed), -1).astype(np.int8) - 8
        self.pieces = four * raw["piece_scale"].astype(np.float32)[:, None]
        self.jobs = raw["jobs"].astype(np.float32) * float(raw["job_scale"])
        self.bias, self.heat = raw["bias"].astype(np.float32), float(raw["heat"])
        self.sure, self.look = float(raw["sure"]), float(raw["look"])
        self.seen = np.unpackbits(raw["seen"]).astype(bool)

    def scores(self, titles: list[str]) -> np.ndarray:
        out = np.empty((len(titles), len(self.jobs)), np.float32)
        for i, t in enumerate(titles):
            n = numbers(t)
            out[i] = self.jobs @ (self.pieces[n].sum(0) / np.sqrt(len(n))) + self.bias if n else self.bias
        return out

    def chances(self, titles: list[str]) -> np.ndarray:
        s = self.scores(titles) * self.heat
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)


def occupations() -> list[tuple[str, str]]:
    text = (files("jobcode") / "occupations.csv").read_text(encoding="utf-8")
    return [(r["code"], r["name"]) for r in csv.DictReader(io.StringIO(text))]


@cache
def load() -> tuple[Model, list[tuple[str, str]]]:
    with (files("jobcode") / "model.npz").open("rb") as f, np.load(f, allow_pickle=False) as raw:
        return Model(raw), occupations()


def find(titles: list[str], top: int = 5) -> list[Match]:
    model, jobs = load()
    known = lambda w: bool(model.seen[seen_number(w)])
    out, short = [], [clean(t, known) for t in titles]
    for title, text, p in zip(titles, short, model.chances(short)):
        order = np.argsort(-p, kind="stable")
        parts = words(text)
        unknown = [w for w in dict.fromkeys(parts) if not known(w)]
        if not parts or len(unknown) == len(set(parts)) or p[order[:5]].sum() < model.look:
            verdict = LOOK
        else:
            verdict = SURE if p[order[0]] >= model.sure and not unknown else LIST
        out.append(Match(title, verdict, [(*jobs[i], float(p[i])) for i in order[:top]] if parts else [], unknown))
    return out
