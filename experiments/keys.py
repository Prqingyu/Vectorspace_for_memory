"""Synthetic key/value experiment. No session loader. All encoder calls <=16 chars."""

import itertools
import json
from functools import lru_cache
from pathlib import Path

from encoder import model, np, tok


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@lru_cache(None)
def e(s):
    assert len(s) <= 16, s
    t = tok.encode(s)
    v = model.run(
        None,
        {
            "input_ids": np.array([t.ids]),
            "attention_mask": np.array([t.attention_mask]),
            "token_type_ids": np.array([t.type_ids]),
        },
    )[0][0, 0].astype(float)
    return unit(v)


# First alias for development, second for evaluation.
topics = [
    s.split()
    for s in """海报 宣传海报 招贴画
地图 地图页面 地理图件
周报 每周汇报 一周总结
幻灯片 演示文稿 课堂投影片
控制台 操控台 操作面板
说明书 产品说明 使用手册
展板 展示板 展览看板
仪表盘 仪表面板 数据看板
实验报告 实验小结 实验记录
项目计划 项目方案 工作规划
日历 日历视图 月历
任务清单 待办列表 事项列表
气象图 天气地图 天气分布图
告警弹窗 报警窗口 异常提示框
备份日志 备份记录 数据备份历史
监控大屏 监控屏 状态墙
论文摘要 学术摘要 文章提要
软件设置 设置页面 应用偏好页
课程表 上课时间表 课表
统计图 数据图表 统计图表""".splitlines()
]
anchors = [
    [
        "字号加大",
        "字号减小",
        "扩大文字",
        "缩小文字",
        "增大字体",
        "减小字体",
        "字要更大",
        "字要更小",
    ],
    [
        "详细说明",
        "简略说明",
        "增加细节",
        "减少细节",
        "丰富内容",
        "精简内容",
        "多写一些",
        "少写一些",
    ],
]
pairs = np.array([[e(s) for s in group] for group in anchors]).reshape(2, 4, 2, -1)
d = unit((pairs[:, :, 0] - pairs[:, :, 1]).mean(1))
b = np.linalg.qr(d.T)[0].T
b *= np.sign((b * d).sum(1))[:, None]
center = pairs.mean((1, 2))
codes = list(itertools.product([1, -1], repeat=2))
rows = [(i, c) for i in range(len(topics)) for c in codes]
tags = np.array([c for _, c in rows])
# Independent synthetic payload. Unique detail is never part of any embedding.
rng = np.random.default_rng(382)
pointers = rng.permutation(np.arange(1000, 1000 + len(rows)))
values = {
    int(pointers[j]): dict(
        topic=topics[i][0],
        font_pt=18 + i % 3 if a > 0 else 10 + i % 3,
        sections=6 + i % 4 if z > 0 else 1 + i % 2,
        reference="样稿" + str(j + 101),
    )
    for j, (i, (a, z)) in enumerate(rows)
}


def request(i, c, alias, mode):
    a, z = c
    s = topics[i][alias]
    if mode == "canonical":
        return s, "大字" if a > 0 else "小字", "详版" if z > 0 else "简版"
    if mode in ("complaint", "flip"):
        return s, "字太小" if a > 0 else "字太大", "过于简单" if z > 0 else "太啰嗦"
    if i % 2:
        return s, "放大字" if a > 0 else "缩小字", "补细节" if z > 0 else "只留要点"
    return s, "大一号" if a > 0 else "小一号", "写具体些" if z > 0 else "写短一些"


def arr(ss):
    return np.stack([e(s) for s in ss])


def residual(x):
    return unit(x - (x @ b.T) @ b)


def quant(x):
    return unit(np.rint(x / np.max(abs(x), axis=1, keepdims=True) * 127))


def write(x, sign, eps):
    return unit(residual(x) + eps * sign @ b)


T = arr([topics[i][0] for i, c in rows])
F = arr(["，".join(request(i, c, 0, "canonical")) for i, c in rows])


def scores(alias, mode):
    q = [request(i, c, alias, mode) for i, c in rows]
    t = arr([s[0] for s in q])
    v = arr(["，".join(s) for s in q])
    inferred = np.sign(
        np.stack(
            [((arr([s[j + 1] for s in q]) - center[j]) @ d[j]) for j in range(2)], 1
        )
    )
    if mode == "flip":
        inferred = -inferred
    # One full key versus topic vector + two signs. Only the 'known' rows receive intended signs.
    yield "whole", v @ F.T
    yield "topic", t @ T.T
    for kind, sign in [("inferred", inferred), ("known", tags)]:
        for eps in [0.01, 0.2, 0.6]:
            x, y = write(t, sign, eps), write(T, tags, eps)
            yield f"embedded_{kind}_{eps}", x @ y.T
            yield f"int8_{kind}_{eps}", quant(x) @ quant(y).T
        yield "separate_" + kind, t @ T.T + 0.10 * (sign @ tags.T)


def run(scores, mask):
    s = np.where(mask, scores, -np.inf)
    j = np.argmax(s, axis=1)
    mx = s.max(1)
    tied = (abs(s - mx[:, None]) < 1e-9).sum(1)
    ok = (j == np.arange(len(rows))) & (tied == 1)
    return (
        dict(
            unique=int(ok.sum()),
            topic=int((j // 4 == np.arange(len(rows)) // 4).sum()),
            ties=int((tied > 1).sum()),
        ),
        j,
        mx,
        ok,
    )


allmask = np.ones(len(rows), bool)
# In each topic one missing combination. Assess absence rejection on a new set of aliases.
sparse = np.array([j % 4 != j // 4 % 4 for j in range(len(rows))])
out = {"tests": {}, "sparse": {}, "examples": []}
for alias, mode, title in [
    (0, "direct", "same"),
    (2, "direct", "alias"),
    (2, "complaint", "complaint"),
    (2, "flip", "explicit_complaint_flag"),
]:
    out["tests"][title] = {}
    for method, score in scores(alias, mode):
        z, j, mx, ok = run(score, allmask)
        out["tests"][title][method] = z
        if title == "alias" and method in (
            "whole",
            "embedded_inferred_0.2",
            "separate_known",
        ):
            for q in range(0, len(rows), 4):
                key = int(pointers[j[q]])
                out["examples"].append(
                    [
                        method,
                        "，".join(request(*rows[q], alias, mode)),
                        topics[q // 4][0],
                        key,
                        values[key],
                        bool(ok[q]),
                    ]
                )
for (method, dev), (other, test) in zip(scores(1, "direct"), scores(2, "direct")):
    assert method == other
    _, _, m, ok = run(dev, sparse)

    def quality(th):
        return ((ok & (m >= th))[sparse].mean() + (m[~sparse] < th).mean()) / 2

    th = max(list(np.unique(m)) + [max(m) + 0.001], key=quality)
    _, j, m, ok = run(test, sparse)
    out["sparse"][method] = [
        round(float(th), 5),
        int(ok.sum()),
        int((ok & (m >= th)).sum()),
        int((m[~sparse] < th).sum()),
        int((j[~sparse] // 4 != np.arange(80)[~sparse] // 4).sum()),
    ]
# Identical semantic key with distinct payloads can only locate the shared bucket.
assert len(set(pointers)) == 80
out["topic_only"] = {}
for eps in [0.01, 0.2, 0.6]:
    q = arr([s[2] for s in topics])
    scores0 = residual(q) @ write(T, tags, eps).T
    out["topic_only"][eps] = [
        int((scores0.argmax(1) // 4 == np.arange(20)).sum()),
        int((np.ptp(scores0.reshape(20, 20, 4), axis=-1) < 1e-9).all()),
    ]
# Route to a neighbourhood without access to target identity. Each anchor encodes one phrase.
centers = unit(arr([r[0] for r in topics]) + arr([r[1] for r in topics]))
out["route"] = {}
examples = []
for mode in ["direct", "complaint", "canonical"]:
    q = [request(i, c, 2, mode) for i, c in rows]
    v = arr([s[0] for s in q])
    signs = np.sign(
        np.stack(
            [((arr([s[j + 1] for s in q]) - center[j]) @ d[j]) for j in range(2)], 1
        )
    )
    # canonical is idealized intent normalization before embedding (same sign inference).
    for label, L in [("one", T[::4]), ("two", centers)]:
        sim = v @ L.T
        nearest = sim.argmax(1)
        for mask, name in [(allmask, "full"), (sparse, "missing")]:
            results = []
            for j, t in enumerate(nearest):
                fit = np.where(
                    mask & (np.arange(len(rows)) // 4 == t) & (tags == signs[j]).all(1)
                )[0]
                k = int(fit[0]) if len(fit) == 1 else None
                results.append(k)
                if label == "two":
                    best = np.argsort(-sim[j])[:3]
                    examples.append(
                        dict(
                            mode=mode,
                            bank=name,
                            query="，".join(q[j]),
                            gold=topics[j // 4][0],
                            present=bool(mask[j]),
                            correct=(j == k if mask[j] else k is None),
                            candidates=[
                                [topics[i][0], round(float(sim[j, i]), 4)] for i in best
                            ],
                            pointer=int(pointers[k]) if k is not None else None,
                        )
                    )
            out["route"][mode + "_" + label + "_" + name] = dict(
                topic=int(sum(nearest == np.arange(80) // 4)),
                correct=sum(j == k for j, k in enumerate(results)),
                wrong=sum(k is not None and k != j for j, k in enumerate(results)),
                empty=results.count(None),
                reject_missing=sum(
                    not mask[j] and k is None for j, k in enumerate(results)
                ),
            )
out["routes"] = examples
out["payloads"] = values
print(out["route"])
Path("key-results.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8"
)
for m in out["sparse"]:
    print(
        m,
        [(r[m]["unique"], r[m]["topic"]) for r in out["tests"].values()],
        out["sparse"][m],
    )
print(out["topic_only"])

Path("key-map.html").write_text(
    Path("key-template.html")
    .read_text(encoding="utf8")
    .replace(
        "PLACEHOLDER",
        json.dumps(dict(routes=examples, payloads=values), ensure_ascii=False),
    ),
    encoding="utf8",
)
