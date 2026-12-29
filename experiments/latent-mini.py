"""Only short text vectors enter each profile. Generator and evaluator know the latent choices."""

import json
from functools import lru_cache
from itertools import product

from encoder import encode, np


@lru_cache(None)
def v(t):
    assert len(t) <= 20
    return encode([t])[0]


def unit(x):
    return x / np.linalg.norm(x)


def profile(strings, method):
    x = np.stack([v(t) for t in strings])
    if method == "mean":
        return unit(x.mean(0))
    if method == "neutral":
        return unit((x - background).mean(0))
    return unit((x - population).mean(0))


# A deliberately small, balanced set of artificial preference histories.
train = [
    [
        ("机箱选白色", "机箱选黑色"),
        ("网页用浅色背景", "网页用深色背景"),
        ("客厅刷成米白", "客厅刷成炭黑"),
        ("键盘换成雪白的", "键盘换成墨黑的"),
    ],
    [
        ("周报只写重点", "周报写清全部经过"),
        ("回答尽量简短", "回答尽量详尽"),
        ("通知浓缩成一句", "通知把细节补全"),
        ("论文摘要再精简", "论文摘要再展开"),
    ],
    [
        ("会议放在早上", "会议放在晚上"),
        ("清晨去跑步", "夜里去跑步"),
        ("早餐后看书", "晚餐后看书"),
        ("上午出发旅游", "傍晚出发旅游"),
    ],
]
test = [
    [
        ("耳机要白色", "耳机要黑色"),
        ("书架选浅色", "书架选深色"),
        ("背包选象牙色", "背包选乌木色"),
        ("表盘用亮底", "表盘用暗底"),
    ],
    [
        ("简历内容简短些", "简历内容详尽些"),
        ("教程只讲重点", "教程讲清全部细节"),
        ("导览词越短越好", "导览词越详细越好"),
        ("菜谱概括做法", "菜谱逐步解释做法"),
    ],
    [
        ("早上去拍照", "晚上去拍照"),
        ("上午约牙医", "傍晚约牙医"),
        ("日出时散步", "日落时散步"),
        ("天亮就练琴", "入夜再练琴"),
    ],
]
people = list(product(range(2), repeat=3))
background = np.mean(
    [
        v(t + "的安排")
        for t in "机箱 网页 客厅 键盘 周报 回答 通知 论文摘要 会议 跑步 看书 旅游".split()
    ],
    0,
)
out = {}
for mode in ["chosen", "rejected"]:
    histories = []
    for user in people:
        lines = [
            (
                "我选：" + pair[user[k]]
                if mode == "chosen"
                else "我不接受：" + pair[1 - user[k]]
            )
            for k, block in enumerate(train)
            for pair in block
        ]
        histories.append(sorted(lines))
    population = np.mean([v(t) for h in histories for t in h], 0)
    out[mode] = {}
    for m in ["mean", "neutral", "population"]:
        P = np.stack([profile(h, m) for h in histories])
        counts = []
        for k, block in enumerate(test):
            counts.append(
                [
                    int(
                        np.sum(
                            ((P @ v(a)) < (P @ v(b)))
                            == np.array([u[k] for u in people])
                        )
                    )
                    for a, b in block
                ]
            )
        out[mode][m] = counts
        print(mode, m, counts, np.sum(counts))
print("maxchars", max(map(len, sum(histories, []))))
print("example")
for mode, d in out.items():
    print(mode, np.sum(np.array(d["population"])[:, 2:]))
with open("latent-mini.json", "w") as f:
    json.dump(out, f, indent=2)
