"""jobcode: find the official US occupation that a job title most likely means."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .model import LIST, LOOK, SURE, Match, find


def listed(path: Path) -> dict[str, list[str]]:
    """The downloaded official list: title in small letters, and its codes."""
    out: dict[str, list[str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["O*NET-SOC Code"] not in (codes := out.setdefault(r["Job Title"].lower().strip(), [])):
                codes.append(r["O*NET-SOC Code"])
    return out


def show(m: Match, official: dict[str, list[str]]) -> str:
    lines = [f"{m.title or '(empty)'}: {m.verdict}"]
    lines += [f"  {p:4.0%}  {code}  {name}" for code, name, p in m.best]
    if m.unknown:
        lines.append(f"  words it has never seen: {', '.join(m.unknown)}")
    if codes := official.get(m.title.lower().strip()):
        lines.append(f"  the official list has this exact title under: {', '.join(codes)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="jobcode", description=__doc__)
    sub = p.add_subparsers(dest="do", required=True)
    f = sub.add_parser("find", help="look up one or more titles")
    f.add_argument("titles", nargs="+")
    f.add_argument("--json", action="store_true")
    t = sub.add_parser("table", help="add codes to every row of a .csv file")
    t.add_argument("file", type=Path)
    t.add_argument("--column", default="title", help="the column with the job titles. Default: title")
    t.add_argument("--out", type=Path, required=True, help="where to write the new table")
    for x in (f, t):
        x.add_argument("--list", type=Path, help="data/job_titles.csv from scripts/get_data.sh, to show exact official titles too. Not needed")
    d = sub.add_parser("demo", help="look up nine titles and write demo/index.html")
    d.add_argument("--out", type=Path, default=Path("demo/index.html"))
    a = p.parse_args(argv)
    if a.do == "demo":
        from .demo import run
        return run(a.out)
    try:
        official = listed(a.list) if a.list else {}
        if a.do == "find":
            found = find(a.titles)
            if a.json:
                print(json.dumps([{"title": m.title, "verdict": m.verdict, "jobs": [{"code": c, "name": n, "chance": round(q, 4)} for c, n, q in m.best], "unknown_words": m.unknown, "listed": official.get(m.title.lower().strip(), [])} for m in found], indent=1))
            else:
                print("\n\n".join(show(m, official) for m in found))
            return 0
        if a.out.resolve() == a.file.resolve():
            raise ValueError("--out must be another file than the input")
        with open(a.file, newline="", encoding="utf-8-sig") as src:
            reader = csv.DictReader(src)
            heads = list(reader.fieldnames or [])
            if a.column not in heads:
                raise ValueError(f"{a.file} has no column {a.column}. It has: {', '.join(heads) or 'nothing'}")
            data = list(reader)
        found = find([r[a.column] or "" for r in data])
        new = ["job_verdict", *(f"job_{k}_{i}" for i in range(1, 6) for k in ("code", "name", "chance")), *(["job_listed"] if official else [])]
        with open(a.out, "w", newline="", encoding="utf-8") as dst:
            w = csv.writer(dst, lineterminator="\n")
            w.writerow([*heads, *new])
            for r, m in zip(data, found):
                best = [x for c, n, q in m.best for x in (c, n, f"{q:.3f}")] or [""] * 15
                w.writerow([*(r[h] for h in heads), m.verdict, *best, *([" ".join(official.get(m.title.lower().strip(), []))] if official else [])])
        print(f"{len(found)} titles: " + ", ".join(f"{sum(m.verdict == v for m in found)} {v}" for v in (SURE, LIST, LOOK)) + f". Wrote {a.out}")
        return 0
    except (OSError, ValueError, KeyError) as problem:
        print(f"jobcode: {problem}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
