"""Score the shipped model on the test part, next to simple methods, and try to get titles back out of it. Saves src/jobcode/results.json.

Run scripts/get_data.sh first. About three minutes. `--try` scores on the tune part instead and saves nothing.
"""
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from data import jobs, part, titles

from jobcode.model import LIST, LOOK, SURE, find, load
from jobcode.words import clean, seen_number, words

ROOT = Path(__file__).resolve().parents[1]
practice = "--try" in sys.argv
known_all, JOBS = titles(), jobs()
CODES = [c for c, _, _ in JOBS]
INDEX = {c: i for i, c in enumerate(CODES)}
known = {t: c for t, c in known_all.items() if part(t) != "test"}
test = {t: c for t, c in known_all.items() if part(t) == ("tune" if practice else "test")}
if practice:
    known = {t: c for t, c in known.items() if part(t) == "train"}
names, answers = list(test), list(test.values())
rng = np.random.default_rng(95)


def rate(order) -> dict:
    hit = np.array([[CODES[i] in a for i in o[:5]] for o, a in zip(order, answers)])
    one = np.array([CODES[o[0]] == sorted(a)[int(r * len(a))] for o, a, r in zip(order, answers, rng.random(len(answers)))])
    group = np.array([CODES[o[0]][:2] in {c[:2] for c in a} for o, a in zip(order, answers)])
    return {"first": hit[:, 0].mean(), "top3": hit[:, :3].any(1).mean(), "top5": hit.any(1).mean(), "first_one_listed_job": one.mean(), "first_broad_group": group.mean()}




def match(train_texts, pieces):
    """How alike each test title and each known text are: weighted shared pieces, from 0 to 1."""
    a = [Counter(pieces(t)) for t in train_texts]
    vocab = {w: i for i, w in enumerate(sorted({w for c in a for w in c}))}
    df = np.zeros(len(vocab))
    for c in a:
        for w in c:
            df[vocab[w]] += 1
    idf = np.log((1 + len(a)) / (1 + df)) + 1

    def matrix(counts):
        r, c, v = [], [], []
        for i, row in enumerate(counts):
            got = [(vocab[w], (1 + np.log(n)) * idf[vocab[w]]) for w, n in row.items() if w in vocab]
            size = np.sqrt(sum(x * x for _, x in got)) or 1
            for j, x in got:
                r.append(i); c.append(j); v.append(x / size)
        return sp.csr_matrix((v, (r, c)), shape=(len(counts), len(vocab)))
    return (matrix([Counter(pieces(t)) for t in names]) @ matrix(a).T).tocsr()


def ranked(alike, vote=None):
    """vote=None: jobs in the order of the most similar titles. Otherwise the 50 nearest titles vote."""
    owners, out = [[INDEX[c] for c in sorted(cs)] for cs in known.values()], []
    for i in range(alike.shape[0]):
        row = alike.getrow(i)
        near = np.argsort(-row.data, kind="stable")[:50]
        votes: dict[int, float] = defaultdict(float)
        for rank, j in enumerate(near):
            for job in owners[row.indices[j]]:
                if vote is None:
                    votes.setdefault(job, 100 - rank)
                else:
                    votes[job] += row.data[j] ** vote
        got = sorted(votes, key=lambda k: -votes[k])[:5]
        out.append(got + [k for k in range(5) if k not in got][: 5 - len(got)])
    return out


def parts(t):
    return [f"<{w}>"[i:i + n] for w in words(t) for n in (2, 3, 4, 5) for i in range(len(w) + 3 - n)]


results = {}
by_words, by_parts = match(list(known), words), match(list(known), parts)
results["official description, shared words"] = rate(np.argsort(-match([f"{n} {n} {d}" for _, n, d in JOBS], words).toarray(), 1, kind="stable")[:, :5])
results["copy the most similar title, by words"] = rate(ranked(by_words))
results["copy the most similar title, by parts of words"] = rate(ranked(by_parts))
results["50 most similar titles vote"] = rate(ranked(by_parts, 3))
model, _ = load()
scores = model.scores(names)
order = np.argsort(-scores, 1, kind="stable")[:, :5]
results["jobcode"] = rate(order)
for k, r in results.items():
    print(f"{k:48}", {a: round(float(b), 3) for a, b in r.items()})

found = find(names)
hit = np.array([[code in a for code, _, _ in f.best] for f, a in zip(found, answers)])
changed = sum(clean(t, lambda w: bool(model.seen[seen_number(w)])) != t for t in names)
whole = {"first": float(hit[:, 0].mean()), "top5": float(hit.any(1).mean()), "titles_changed_by_tidying": changed}
print("with tidying, as the tool runs:", whole)
verdicts = {}
for v in (SURE, LIST, LOOK):
    m = np.array([f.verdict == v for f in found])
    verdicts[v] = {"titles": int(m.sum()), "first": float(hit[m, 0].mean()), "top5": float(hit[m].any(1).mean())}
print(verdicts)
top = np.array([sum(p for _, _, p in f.best) for f in found])
calibration = [{"said": float(top[g].mean()), "was": float(hit[g].any(1).mean())} for g in np.array_split(np.argsort(top), 10)]
print("top five, said and was:", [(round(c["said"], 2), round(c["was"], 2)) for c in calibration])

twins = defaultdict(list)
for t in known_all:
    twins[" ".join(sorted(set(words(t))))].append(t)
pairs = [bool(known_all[a] & known_all[b]) for g in twins.values() for a, b in itertools.combinations(g, 2)]
ceiling = {"titles": len(known_all), "several_jobs": sum(len(c) > 1 for c in known_all.values()) / len(known_all), "best_when_one_listed_job_counts_all": sum(1 / len(c) for c in known_all.values()) / len(known_all),
           "best_when_one_listed_job_counts_test": sum(1 / len(c) for c in answers) / len(answers), "same_word_pairs": len(pairs), "same_word_pairs_sharing_a_job": sum(pairs) / len(pairs)}
print(ceiling)

# Can the list be read back out of the weights? A generous attack: the attacker is GIVEN every word in the list, sorted by the
# alphabet, and builds two-word titles. For each job they keep the words that point to it, pair them, and rank the pairs by score.
# Without the model, the same words are paired at random.
vocab = sorted({w for t in known_all for w in words(t) if not w.isdigit()})
listed = {" ".join(words(t)) for t in known}
two = {t for t in listed if len(t.split()) == 2}
single = model.scores(vocab)
guesses: dict[str, float] = {}
for j in range(len(CODES)):
    best = [vocab[i] for i in np.argsort(-single[:, j])[:25]]
    combos = [f"{a} {b}" for a in best for b in best if a != b]
    s = model.scores(combos)
    s = s[:, j] - np.logaddexp.reduce(s, 1)
    for i in np.argsort(-s)[:50]:
        guesses[combos[i]] = max(guesses.get(combos[i], -99), float(s[i]))
hits = [g in listed for g in sorted(guesses, key=lambda g: -guesses[g])]
pick = rng.integers(0, len(vocab), (len(guesses), 2))
blind = len({f"{vocab[a]} {vocab[b]}" for a, b in pick} & listed)
# And can it tell a listed title that it was fitted on from one it never saw?
sample = [t for t in known if len(known[t])]
sample = [sample[i] for i in rng.choice(len(sample), len(names), replace=False)]
a, b = (np.sort(model.chances(x).max(1)) for x in (sample, names))
auc = float(np.searchsorted(b, a).mean() / len(b))
leak = {"words_given": len(vocab), "listed_titles": len(listed), "listed_two_word_titles": len(two), "guesses": len(guesses), "right": sum(hits), "right_in_the_first_1000": sum(hits[:1000]), "right_without_the_model": blind, "share_of_list_found": sum(hits) / len(listed), "telling_seen_from_unseen_auc": auc}
print(leak)
if not practice:
    shipped = hashlib.sha256((ROOT / "src/jobcode/model.npz").read_bytes()).hexdigest()
    (ROOT / "src/jobcode/results.json").write_text(json.dumps({"model_sha256": shipped, "known_titles": len(known), "test_titles": len(test), "methods": results, "as_the_tool_runs": whole, "verdicts": verdicts, "calibration": calibration, "ceiling": ceiling, "leak": leak}, indent=1, default=float) + "\n")
