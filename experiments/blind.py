"""Replay frozen Luna output without making model requests."""

import json
import random
from functools import lru_cache
from pathlib import Path

from encoder import encode, np


def lines(name):
    return [
        s.split("|") for s in Path(name).read_text(encoding="utf-8-sig").splitlines()
    ]


old = json.loads(Path("traits-results.json").read_text(encoding="utf8"))
mem = old["memory"]
main = lines("traits.txt")
extra = lines("transfer.txt")
cases = [("transfer", i, r[8]) for i, r in enumerate(main)] + [
    ("new", i, r[0]) for i, r in enumerate(extra)
]
random.Random(518).shuffle(cases)
answers = lines("luna-blind.txt")
assert len(answers) == len(cases) == 32


@lru_cache(None)
def vec(q):
    return encode([q])[0]


X = np.stack([vec(t) for _, _, t in mem])


def retrieve(qs):
    score = np.zeros(len(mem))
    for q in qs:
        top = np.argsort(-(X @ vec(q)), kind="stable")[:20]
        score[top] += 1 / (10 + np.arange(1, len(top) + 1))
    return np.argsort(-score, kind="stable")[:6].tolist()


def grade(i, hits):
    def marks(n):
        return set(mem[j][1] for j in hits[:n] if mem[j][0] == i) & set("+-")

    return [
        int(bool(marks(1))),
        int(bool(marks(3))),
        int(len(marks(3)) == 2),
        int(bool(marks(6))),
        int(len(marks(6)) == 2),
        int(mem[hits[0]][1] in "TE"),
    ]


result = []
for n, ((part, i, q), (serial, *terms)) in enumerate(zip(cases, answers), 1):
    assert int(serial) == n and len(terms) == 4 and all(0 < len(t) <= 14 for t in terms)
    prior = {
        r["method"]: r["six"]["ids"]
        for r in old["cases"]
        if r["case"] == part and r["i"] == i
    }
    hits = {
        "plain": retrieve([q]),
        "blind": retrieve(terms),
        "blind_q": retrieve([q] + terms),
        "guided": prior["combined"],
    }
    assert hits["plain"] == prior["plain"]
    result.append(
        dict(
            n=n,
            part=part,
            i=i,
            question=q,
            phrases=terms,
            hits=hits,
            metrics={m: grade(i, h) for m, h in hits.items()},
        )
    )
summary = {}
for group, rs in [
    ("all", result),
    ("behavior", [r for r in result if r["i"] < 12]),
    ("other", [r for r in result if r["i"] >= 12]),
] + [(p, [r for r in result if r["part"] == p]) for p in ("transfer", "new")]:
    summary[group] = {
        k: np.sum([r["metrics"][k] for r in rs], axis=0).tolist() for k in hits
    }
    print(group, summary[group])
for method in hits:
    print(
        method,
        "both variants any@3",
        sum(
            all(r["metrics"][method][1] for r in result if r["i"] == i)
            for i in range(16)
        ),
    )
for r in result:
    print(
        r["n"],
        r["metrics"]["blind_q"][:3],
        "/".join(mem[j][2] for j in r["hits"]["blind_q"][:3]),
    )
Path("luna-results.json").write_text(
    json.dumps(
        dict(
            order=[
                "first",
                "any3",
                "both3",
                "any6",
                "both6",
                "exception_or_other_first",
            ],
            summary=summary,
            results=result,
        ),
        ensure_ascii=False,
        indent=1,
    ),
    encoding="utf8",
)
# Same five query budget, but the four phrases belong to a different topic.
controls = []
for shift in range(1, 32):
    subset = []
    for j, r in enumerate(result):
        wrong = result[(j + shift) % 32]
        if r["i"] == wrong["i"]:
            continue
        subset.append(grade(r["i"], retrieve([r["question"]] + wrong["phrases"])))
    controls.extend(subset)
print("controls", len(controls), np.mean(controls, 0) * 32)
print(
    "paired first and any3",
    [
        (
            sum(r["metrics"]["plain"][k] < r["metrics"]["blind_q"][k] for r in result),
            sum(r["metrics"]["plain"][k] > r["metrics"]["blind_q"][k] for r in result),
        )
        for k in [0, 1]
    ],
)
for j in [12, 18]:
    r = result[j - 1]
    print(j, [mem[i][2] for i in r["hits"]["blind_q"]])
    for t in r["phrases"]:
        print(t, mem[retrieve([t])[0]][2])
Path("luna-control.json").write_text(
    json.dumps(dict(n=len(controls), per32=(np.mean(controls, 0) * 32).tolist())),
    encoding="utf8",
)
