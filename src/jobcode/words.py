"""Turn a title into numbered pieces: words, pairs of words, and parts of words.

Only the number of each piece is kept. The page in demo/ does the same in JavaScript.
"""
from __future__ import annotations

import re
import unicodedata
import zlib

BITS = 15  # pieces share 32,768 numbers
SEEN = 1 << 20


def plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()


def stem(w: str) -> str:
    if len(w) > 3 and not w.endswith("ss"):
        for end, new in (("ies", "y"), ("sses", "ss"), ("s", "")):
            if w.endswith(end):
                return w[: -len(end)] + new
    return w


def words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", plain(text).replace("'", "").replace("\u2019", ""))]


def pieces(text: str) -> list[str]:
    all_words = words(text)
    main = words(re.sub(r"\(.*?\)", " ", text)) or all_words
    out = ["w" + w for w in all_words] + [f"b{a} {b}" for a, b in zip(main, main[1:])]
    if main:
        out += ["e" + main[-1], "s" + main[0]]
    for w in all_words:
        p = f"<{w}>"
        out += ["c" + p[i:i + n] for n in (3, 4, 5) for i in range(len(p) - n + 1)]
    return out


def numbers(text: str) -> list[int]:
    return [zlib.crc32(p.encode()) % (1 << BITS) for p in pieces(text)]


def seen_number(word: str) -> int:
    return zlib.crc32(("w" + word).encode()) % SEEN


# Common in job adverts, missing from the official list. Used only for words that the model has never seen.
LONG = {"sr": "senior", "snr": "senior", "jr": "junior", "dev": "developer", "devs": "developer", "mgr": "manager", "mngr": "manager", "eng": "engineer", "engr": "engineer", "asst": "assistant", "assoc": "associate", "admin": "administrator",
        "coord": "coordinator", "tech": "technician", "supv": "supervisor", "svp": "senior vice president", "evp": "executive vice president", "avp": "assistant vice president", "acct": "accounting", "mktg": "marketing", "mfg": "manufacturing",
        "maint": "maintenance", "ops": "operations", "sw": "software", "swe": "software engineer", "sde": "software engineer", "sdr": "sales representative", "bdr": "sales representative", "fullstack": "full stack", "frontend": "front end", "backend": "back end"}
TERMS = r"(?:fully |100% )?(?:remote|hybrid|on-?site|work from home|wfh|part[- ]time|full[- ]time|temporary|temp|seasonal|contract|permanent|urgent|m/f/d|m/w/d|f/m/x|(?:day|night|evening|weekend) shifts?)"


def clean(title: str, seen) -> str:
    """Drop work terms such as "(Remote)" and level numbers from the ends, and write out short words the model has never seen."""
    out = re.sub(rf"[\(\[]\s*{TERMS}(?:\s*[,/]\s*{TERMS})*\s*[\)\]]", " ", title, flags=re.I)
    out = re.sub(rf"(?:\s*[-,|/\u2013]\s*{TERMS})+\s*$", "", out, flags=re.I)
    out = re.sub(r"\s+(?:i{1,3}|iv|v|[1-5])\s*$", "", out, flags=re.I)
    out = re.sub(r"[A-Za-z]+", lambda m: LONG.get(m[0].lower(), m[0]) if not seen(stem(m[0].lower())) else m[0], out)
    return out if words(out) else title
