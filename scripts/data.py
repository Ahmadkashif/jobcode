"""Read the downloaded O*NET 31.1 files and split the titles. Used only for training and scoring."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from jobcode.words import words

DATA = Path(__file__).resolve().parents[1] / "data"


def rows(name):
    with open(DATA / f"{name}.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def jobs():
    return [(r["O*NET-SOC Code"], r["Title"], r["Description"]) for r in rows("occupation_data")]


def titles():
    """Each title and all the codes that it is listed under."""
    out = defaultdict(set)
    for r in rows("job_titles"):
        out[r["Job Title"]].add(r["O*NET-SOC Code"])
    return dict(out)


def part(title):
    """train, tune or test. Titles with the same words, in any order, go to the same part."""
    x = hashlib.sha256(" ".join(sorted(set(words(title)))).encode()).digest()[0] / 256
    return "train" if x < 0.7 else "tune" if x < 0.85 else "test"
