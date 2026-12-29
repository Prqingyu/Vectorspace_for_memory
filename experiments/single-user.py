"""One fictional user. Encoder finds evidence, downstream reads the original stance."""

import json
from functools import lru_cache
from pathlib import Path

from encoder import encode, np


@lru_cache(None)
def vec(s):
    assert len(s) <= 18
    return encode([s])[0]


# Labels are evaluation data only. Each query has three options including an unmentioned alternative.
cases = [
    ("颜色", "白色", "黑色", "绿色", "机箱 外壳 桌板 键盘", "耳机 背包 书架 手表"),
    ("材质", "木质", "塑料", "金属", "茶几 书桌 托盘 座椅", "收纳盒 相框 笔架 置物架"),
    ("口味", "微酸", "重辣", "清淡", "面条 拌菜 汤底 火锅", "米粉 凉皮 饺子 酱汁"),
    ("时段", "上午", "深夜", "下午", "开会 跑步 看书 练琴", "拍照 上课 散步 体检"),
    (
        "配图",
        "实拍图",
        "卡通图",
        "线稿",
        "海报 课件 画册 网页",
        "导览牌 展板 封面 宣传册",
    ),
    ("字体", "宋体", "楷体", "仿宋", "报告 论文 讲义 简历", "邀请函 说明书 摘要 通知"),
]
memory = []
tests = []
for k, (axis, good, bad, other, old, new) in enumerate(cases):
    for obj, word, verb, sign in zip(
        old.split(),
        [good, bad, good, bad],
        ["喜欢", "讨厌", "偏爱", "不喜欢"],
        [1, -1, 1, -1],
    ):
        memory.append((obj + "：我" + verb + word, k, sign))
    for o in new.split():
        tests.append((o, axis, k, [good, bad, other]))
# Distractors include mentions of the same words without personal preference.
for s in [
    "黑色墨水快没了",
    "白色车停在楼下",
    "塑料要分类回收",
    "木质地板刚维修",
    "重辣是招牌菜",
    "上午店铺开门",
    "深夜公交停运",
    "卡通图加载失败",
    "宋体缺少字形",
    "楷体文件已下载",
    "耳机需要充电",
    "背包拉链坏了",
    "说明书版本更新",
    "书架需要组装",
    "游戏菜单要简洁",
    "希望地图字号大一点",
]:
    memory.append((s, -1, 0))
rng = np.random.default_rng(51)
rng.shuffle(memory)
X = np.stack([vec(s) for s, _, _ in memory])


def search(q):
    return np.argsort(-(X @ vec(q)), kind="stable")


def combine(qs, n):
    lists = [search(q) for q in qs]
    return [int(i) for i in dict.fromkeys(np.stack(lists, 1).flatten())][:n]


def decide(hits, options):
    # Only parse four explicit synthetic stance forms. No mapping from a dislike to its opposite.
    plus = set()
    minus = set()
    for i in hits:
        s = memory[i][0]
        for verb in ["喜欢", "偏爱", "讨厌", "不喜欢"]:
            if "：我" + verb not in s:
                continue
            word = s.split("：我" + verb)[1]
            if word in options:
                (plus if verb in ("喜欢", "偏爱") else minus).add(word)
    safe = plus - minus
    return next(iter(safe)) if len(safe) == 1 else None


rows = []
for obj, axis, k, opts in tests:
    options = sorted(opts)
    q = obj + "的" + axis + "怎么选"
    qs = {
        "plain": [q],
        "stance": [axis + "方面我喜欢什么", axis + "方面我讨厌什么"],
        "option": [axis + "：" + w for w in options],
        "option_stance": [v + w for w in options for v in ["我喜欢", "我讨厌"]],
    }
    for n in [3, 6]:
        for name, phrases in qs.items():
            hit = combine(phrases, n)
            ev = {memory[i][2] for i in hit if memory[i][1] == k}
            result = decide(hit, options)
            rows.append(
                dict(
                    query=q,
                    method=name,
                    limit=n,
                    positive=1 in ev,
                    negative=-1 in ev,
                    both=len(ev) == 2,
                    result=result,
                    correct=result == opts[0],
                    bad=result == opts[1],
                    evidence=[memory[i][0] for i in hit],
                )
            )
for n in (3, 6):
    for name in qs:
        sub = [r for r in rows if r["method"] == name and r["limit"] == n]
        print(
            n,
            name,
            [
                sum(r[key] for r in sub)
                for key in ["positive", "negative", "both", "correct", "bad"]
            ],
            sub[0]["evidence"],
        )
Path("single-user.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8"
)
# No preferred option available. Count vetoes of an externally supplied bad default.
stress = []
for axis, good, bad, other, old, new in cases:
    opts = sorted([bad, other])
    for name, qs2 in [
        ("stance", [axis + "方面我喜欢什么", axis + "方面我讨厌什么"]),
        ("option", [axis + "：" + w for w in opts]),
        ("option_stance", [v + w for w in opts for v in ["我喜欢", "我讨厌"]]),
    ]:
        hit = combine(qs2, 3)
        veto = any(
            memory[i][0].endswith(("：我讨厌" + bad, "：我不喜欢" + bad)) for i in hit
        )
        stress.append(
            dict(
                axis=axis,
                method=name,
                default=bad,
                veto=veto,
                preferred=decide(hit, opts),
            )
        )
        assert decide(hit, opts) is None
print(
    {
        m: sum(r["veto"] for r in stress if r["method"] == m)
        for m in ["stance", "option", "option_stance"]
    }
)
Path("veto.json").write_text(
    json.dumps(stress, ensure_ascii=False, indent=1), encoding="utf8"
)
