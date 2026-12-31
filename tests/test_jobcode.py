import base64
import csv
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jobcode.cli import main
from jobcode.demo import packed
from jobcode.model import LIST, LOOK, SURE, find, load, occupations
from jobcode.words import clean, pieces, stem, words

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "src/jobcode"
RESULTS = json.loads((PACK / "results.json").read_text())
LIST_FILE = ROOT / "data/job_titles.csv"
sys.path.insert(0, str(ROOT / "scripts"))


# 1. Five codes with chances, and a verdict

@pytest.mark.parametrize("title,code", [("Night Shift Forklift Driver", "53-7051.00"), ("registered nurse", "29-1141.00"), ("SENIOR PLUMBER", "47-2152.00"), ("School Bus Driver, part time", "53-3051.00"), ("Sr. Full Stack Dev (Remote)", "15-1252.00")])
def test_everyday_titles(title, code):
    (m,) = find([title])
    assert m.best[0][0] == code and len(m.best) == 5
    chances = [p for _, _, p in m.best]
    assert chances == sorted(chances, reverse=True) and 0 < sum(chances) <= 1.0001


@pytest.mark.parametrize("title", ["Zorblax Quuxer", "", "???", "Associate", "Code Ninja", "\u6771\u4eac"])
def test_says_when_a_person_should_look(title):
    assert find([title])[0].verdict == LOOK


def test_an_unknown_word_is_named_and_never_likely():
    (m,) = find(["Plumber Quuxer"])
    assert m.unknown == ["quuxer"] and m.verdict != SURE


def test_other_titles_in_the_same_call_change_nothing():
    alone, together = find(["Baker"])[0], find(["Welder", "Baker", ""])[1]
    assert [b[0] for b in alone.best] == [b[0] for b in together.best] and alone.best[0][2] == pytest.approx(together.best[0][2], abs=1e-5)


# 2. Messy titles

def test_words_and_pieces():
    assert words("Nurses\u2019 Aides, Caf\u00e9") == ["nurse", "aide", "cafe"]
    assert stem("duties") == "duty" and stem("glass") == "glass" and stem("gas") == "gas"
    assert "bfork lift" in pieces("Fork Lift (FL)") and "elift" in pieces("Fork Lift (FL)")


def test_tidying():
    never, always = (lambda w: False), (lambda w: True)
    assert clean("Sr. Dev (Remote)", never).split() == ["senior.", "developer"]
    assert clean("Cook - Part Time", always) == "Cook" and clean("Clerk II", always) == "Clerk"
    assert clean("Remote Sensing Technician", always) == "Remote Sensing Technician"
    assert clean("Tech", always) == "Tech"  # a word that the model knows is left alone
    assert clean("(Remote)", always) == "(Remote)"


# 3. The command line

def test_table(tmp_path, capsys):
    src, out = tmp_path / "a.csv", tmp_path / "b.csv"
    src.write_text("id,job\n1,Baker\n2,\n3,\"Welder, night shift\"\n")
    assert main(["table", str(src), "--column", "job", "--out", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert [r["id"] for r in rows] == ["1", "2", "3"] and rows[0]["job_code_1"] == "51-3011.00" and rows[1]["job_code_1"] == "" and rows[2]["job_code_1"] == "51-4121.00"
    assert main(["table", str(src), "--out", str(out)]) == 2 and main(["table", str(src), "--column", "job", "--out", str(src)]) == 2


def test_find(tmp_path, capsys):
    assert main(["find", "Baker", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["jobs"][0]["name"] == "Bakers"
    f = tmp_path / "list.csv"
    f.write_text("O*NET-SOC Code,Title,Job Title,Short Title,Source(s)\n11-1111.00,x,Test Baker,,\n22-2222.00,y,Test Baker,,\n")
    main(["find", "test baker", "--list", str(f)])
    assert "11-1111.00, 22-2222.00" in capsys.readouterr().out


# 4. The score

def test_score_belongs_to_this_model_and_beats_the_simple_methods():
    assert RESULTS["model_sha256"] == hashlib.sha256((PACK / "model.npz").read_bytes()).hexdigest()
    simple = [r for k, r in RESULTS["methods"].items() if k != "jobcode"]
    assert all(RESULTS["methods"]["jobcode"][k] > r[k] for r in simple for k in ("first", "top5"))
    v = RESULTS["verdicts"]
    assert v[SURE]["first"] > v[LIST]["first"] > v[LOOK]["first"]
    assert sum(x["titles"] for x in v.values()) == RESULTS["test_titles"]


@pytest.mark.skipif(not LIST_FILE.exists(), reason="needs scripts/get_data.sh")
def test_score_again_with_the_downloaded_list():
    from data import part, titles
    test = {t: c for t, c in titles().items() if part(t) == "test"}
    hit = np.array([[c in a for c, _, _ in m.best] for m, a in zip(find(list(test)), test.values())])
    assert hit.any(1).mean() == pytest.approx(RESULTS["as_the_tool_runs"]["top5"], abs=1e-3)


# 5. No title list in the repo

def test_no_title_list_is_shipped():
    assert len(occupations()) == 1016
    with np.load(PACK / "model.npz", allow_pickle=False) as raw:
        assert all(raw[k].dtype.kind in "iuf" for k in raw.files)
    assert "/data/" in (ROOT / ".gitignore").read_text().split()
    assert not [p for p in PACK.iterdir() if p.is_file() and p.suffix not in {".py", ".html"} and p.name not in {"model.npz", "occupations.csv", "results.json"}]
    leak = RESULTS["leak"]
    assert leak["share_of_list_found"] < 0.05


# 6. The page

def test_demo_page(tmp_path):
    assert main(["demo", "--out", str(tmp_path / "i.html")]) == 0
    page = (tmp_path / "i.html").read_text(encoding="utf-8")
    assert "{{" not in page.split("<script>")[0] and "USDOL/ETA has not approved" in page
    assert not re.search(r"src=[\"']?http|<link|@import|fetch\(", page)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_page_script_agrees_with_python(tmp_path):
    page = (ROOT / "demo/index.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", page, re.S)[1]
    assert gzip.decompress(base64.b64decode(re.search(r'MODEL="([^"]+)"', script)[1])) == packed()
    (tmp_path / "page.cjs").write_text(script, encoding="utf-8")
    (tmp_path / "m.bin").write_bytes(packed())
    cases = ["Night Shift Forklift Driver", "Sr. Full Stack Dev (Remote)", "Code Ninja", "Caf\u00e9 Manager's Asst - Part Time", "CEO (Chief Executive Officer)", "Clerk II", "Welder/Fitter, night shift", "", "Zorblax", "Constructor", "Teacher [Remote, Contract]", "X-Ray Tech", "Growth Hacker"]
    (tmp_path / "run.cjs").write_text("const{open,find}=require('./page.cjs'),fs=require('fs');const m=open(new Uint8Array(fs.readFileSync(process.argv[2])));console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(t=>find(m,t))))")
    r = json.loads(subprocess.run(["node", tmp_path / "run.cjs", tmp_path / "m.bin"], input=json.dumps(cases), capture_output=True, text=True, check=True).stdout)
    for title, js, py in zip(cases, r, find(cases)):
        assert (js["verdict"], js["unknown"], [b[0] for b in js["best"]]) == (py.verdict, py.unknown, [b[0] for b in py.best]), title
        assert [b[2] for b in js["best"]] == pytest.approx([b[2] for b in py.best], abs=1e-3)


def test_model_reads_every_part():
    model, jobs = load()
    assert model.jobs.shape == (len(jobs), 96) and model.pieces.shape == (32768, 96)
