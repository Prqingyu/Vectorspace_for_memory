"""One synthetic person, no domain labels available to the encoder."""

import json
from functools import lru_cache
from pathlib import Path

from encoder import encode, np


@lru_cache(None)
def vec(s):
    assert len(s) <= 24, s
    return encode([s])[0]


rows = [
    s.split("|")
    for s in Path("traits.txt").read_text(encoding="utf-8-sig").splitlines()
]
assert all(len(x) == 11 for x in rows)
memory = [(i, k, s) for i, r in enumerate(rows) for k, s in zip("++--TE", r[1:7])]
memory += [
    (-1, "N", s)
    for s in "开场时间改到三点 设备说明书在桌上 昨天的故障已处理 照片保存在相册里 参访车辆停在校门口 生日蛋糕还没取 演示文稿已经提交 耳机充电线断了 项目周五开会 礼堂可以坐两百人 合作协议明天签字 论文有四个章节 算法程序运行成功 谜题有三个关卡 手机刚升级 手表电池没电了 翻译器支持英文 旅行箱放在门口 这家店有新产品 报告日期写错了 地图比例尺太小 新来的同事叫小陈 硬盘容量还够 昨晚下雨了 课堂教室临时更换 网页今天无法打开 历史档案编号有误 这次投票只有五人 小组名单已经更新 午餐有三道菜 设计图发到群里了 下课后去图书馆".split()
]
rng = np.random.default_rng(720)
rng.shuffle(memory)
X = np.stack([vec(s) for _, _, s in memory])


def search(qs, n):
    # Reciprocal rank fusion, no answer order, no label-based filter.
    score = np.zeros(len(memory))
    for q in qs:
        ids = np.argsort(-(X @ vec(q)), kind="stable")[:20]
        score[ids] += 1 / (10 + np.arange(1, len(ids) + 1))
    return np.argsort(-score, kind="stable")[:n]


def assess(i, ids):
    first = memory[ids[0]]
    relevant = {memory[j][1] for j in ids if memory[j][0] == i}
    return dict(
        first=int(first[0] == i and first[1] in "+-"),
        both=int("+" in relevant and "-" in relevant),
        pos=int("+" in relevant),
        neg=int("-" in relevant),
        noise=int(any(memory[j][1] in "TE" for j in ids)),
        wrong_first=int(first[1] in "TE"),
        ids=[int(j) for j in ids],
    )


res = []
for i, r in enumerate(rows):
    choices = sorted(r[9:])
    # The distractor is a nearby concept from another aspect, not marked as such to the searcher.
    new, a, b, c = (
        Path("transfer.txt").read_text(encoding="utf-8-sig").splitlines()[i].split("|")
    )
    for case, q in zip(("explicit", "transfer", "new"), [*r[7:9], new]):
        if case == "new":
            choices = sorted([a, b])
        distractor = c if case == "new" else rows[(i + 1) % len(rows)][9]
        queries = {
            "plain": [q],
            "stance": [q + "，我喜欢什么", q + "，我反感什么"],
            "options": [v + s for s in choices for v in ["我喜欢", "我讨厌"]],
            "combined": [q] + [v + s for s in choices for v in ["我喜欢", "我讨厌"]],
            "extra": [q]
            + [
                v + s
                for s in sorted(choices + [distractor])
                for v in ["我喜欢", "我讨厌"]
            ],
        }
        for method, qs in queries.items():
            if case == "explicit" and method == "options":
                continue
            sel = search(qs, 6)
            res.append(
                dict(
                    i=i,
                    case=case,
                    method=method,
                    three=assess(i, sel[:3]),
                    six=assess(i, sel),
                )
            )
# Leave one statement out. A genuine geometric test requiring no candidate names.
Y = X @ X.T
np.fill_diagonal(Y, -np.inf)
targets = [j for j, (i, k, s) in enumerate(memory) if k in "+-"]
order = Y[targets].argsort(axis=1)[:, ::-1][:, :5]


def local(m):
    return np.array(
        [
            sum(
                any(
                    m[h][0] == m[j][0]
                    and m[h][1] in "+-"
                    and (not opposite or m[h][1] != m[j][1])
                    for h in nn[:n]
                )
                for nn, j in zip(order, targets)
            )
            for n, opposite in [(1, False), (5, False), (5, True)]
        ]
    )


real = local(memory)
null = []
for _ in range(300):
    fake = memory.copy()
    for tag in "+-":
        ids = [j for j in targets if memory[j][1] == tag]
        for j, h in zip(ids, rng.permutation(ids)):
            fake[j] = memory[h]
    null.append(local(fake))


def summarize(rs):
    return {
        sz: {
            k: sum(x[sz][k] for x in rs)
            for k in ["first", "pos", "neg", "both", "noise", "wrong_first"]
        }
        for sz in ["three", "six"]
    }


summary = {}
for case in ["explicit", "transfer", "new"]:
    for method in ["plain", "stance", "options", "combined", "extra"]:
        items = [x for x in res if x["case"] == case and x["method"] == method]
        if not items:
            continue
        for g, sub in [("all", items), ("behavior", items[:12]), ("other", items[12:])]:
            summary[case + "/" + method + "/" + g] = summarize(sub)
        a = summary[case + "/" + method + "/all"]
        print(
            case,
            method,
            a["three"],
            a["six"]["both"],
            summary[case + "/" + method + "/behavior"]["three"]["both"],
        )
print(
    max(len(s) for _, _, s in memory),
    len(memory),
    real,
    np.mean(null, 0),
    np.percentile(null, 95, axis=0),
)
Path("traits-results.json").write_text(
    json.dumps(
        dict(
            memory=memory,
            summary=summary,
            real=real.tolist(),
            null=np.mean(null, 0).tolist(),
            null95=np.percentile(null, 95, axis=0).tolist(),
            cases=res,
        ),
        ensure_ascii=False,
        indent=1,
    ),
    encoding="utf8",
)
