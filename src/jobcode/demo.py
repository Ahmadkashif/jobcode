"""The demo: look up nine titles and write one page that runs the whole model offline."""
from __future__ import annotations

import base64
import gzip
import html
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from .cli import show
from .model import find, load, occupations
from .words import LONG, TERMS

# Titles picked by hand to show good and bad answers. "Growth Hacker" is also in the official list. The word after each is the author's own judgement of the first answer.
SHOW = (("Night Shift Forklift Driver", "right"), ("Sr. Full Stack Dev (Remote)", "right"), ("Accounts Payable Rockstar", "right"), ("Bilingual Front Desk Superstar", "right"), ("Dog Walking Guru", "right"), ("Barista Extraordinaire", "second"),
        ("Growth Hacker", "list"), ("Brand Evangelist", "wrong"), ("Code Ninja", "wrong"))
NOTE = {"right": "Right, in my view.", "second": "The better answer, Baristas, is second.", "wrong": "Wrong, but it asks for a person.", "list": "Wrong for a marketing job, but the official list really says this."}


def packed() -> bytes:
    """The model as one row of bytes for the page. Order: pieces, their scales, jobs, bias, seen words."""
    with (files("jobcode") / "model.npz").open("rb") as f, np.load(f, allow_pickle=False) as raw:
        return raw["pieces"].tobytes() + raw["piece_scale"].astype("<f4").tobytes() + (raw["jobs"].astype("<f4") * float(raw["job_scale"])).astype("<f4").tobytes() + raw["bias"].astype("<f4").tobytes() + raw["seen"].tobytes()


def run(out: Path) -> int:
    found = find([t for t, _ in SHOW])
    print("Nine titles, picked to show good and bad answers:\n")
    print("\n\n".join(show(m, {}) for m in found))
    r = json.loads((files("jobcode") / "results.json").read_text())
    ours, methods, whole = r["methods"]["jobcode"], r["methods"], r["as_the_tool_runs"]
    print(f"\n{r['test_titles']:,} official titles kept aside: the right job is in the top five for {whole['top5']:.1%}, and first for {whole['first']:.1%}.")
    best = methods["50 most similar titles vote"]
    print(f"The best simple method, a vote of the 50 most similar titles: {best['top5']:.1%} and {best['first']:.1%}.")
    e = html.escape
    badges = ""
    for (title, mark), m in zip(SHOW, found):
        note = NOTE[mark]
        code, name, p = m.best[0]
        badges += f'<li class="{mark}"><p class="hello">Hello, my job is</p><p class="made">{e(title)}</p><div><p class="code">{code}</p><p>{e(name)}</p><p class="said">{e(m.verdict[0].upper() + m.verdict[1:])}. <b>{note}</b></p></div></li>'
    names = {"official description, shared words": "Match words with the official job descriptions", "copy the most similar title, by words": "Copy the most similar known title, by words", "copy the most similar title, by parts of words": "Copy the most similar known title, by parts of words",
             "50 most similar titles vote": "Let the 50 most similar known titles vote", "jobcode": "jobcode"}
    rows = "".join(f"<tr{' class=ours' if k == 'jobcode' else ''}><th scope=row>{n}</th><td>{methods[k]['top5']:.1%}</td><td>{methods[k]['first']:.1%}</td></tr>" for k, n in names.items())
    verdicts = "".join(f"<tr><th scope=row>{e(k[0].upper() + k[1:])}</th><td>{v['titles'] / r['test_titles']:.0%}</td><td>{v['top5']:.0%}</td><td>{v['first']:.0%}</td></tr>" for k, v in r["verdicts"].items())
    model, _ = load()
    setup = {"heat": model.heat, "sure": model.sure, "look": model.look, "size": model.jobs.shape[1], "jobs": occupations(), "long": LONG, "terms": TERMS}
    page = (files("jobcode") / "page.html").read_text(encoding="utf-8")
    fill = {"BADGES": badges, "ROWS": rows, "VERDICTS": verdicts, "TESTS": f"{r['test_titles']:,}", "TOP5": f"{ours['top5']:.0%}", "SETUP": json.dumps(setup).replace("</", "<\\/"), "MODEL": base64.b64encode(gzip.compress(packed(), 9, mtime=0)).decode()}
    for k, v in fill.items():
        page = page.replace("{{" + k + "}}", v)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"\nWrote {out}")
    return 0
