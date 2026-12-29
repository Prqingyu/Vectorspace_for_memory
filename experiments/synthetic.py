import json
from pathlib import Path

from encoder import model, np, tok


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def vec(s):
    assert len(s) <= 16
    t = tok.encode(s)
    return model.run(
        None,
        {
            "input_ids": np.array([t.ids]),
            "attention_mask": np.array([t.attention_mask]),
            "token_type_ids": np.array([t.type_ids]),
        },
    )[0][0, 0].astype(float)


a = [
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
objects = ["海报", "地图", "周报", "幻灯片", "控制台", "说明书", "展板", "仪表盘"]
v = np.array([[vec(s) for s in row] for row in a]).reshape(2, 4, 2, -1)
pos, neg = v.mean(1).transpose(1, 0, 2)
D = unit(pos - neg)
mid = (pos + neg) / 2
B = np.linalg.qr(D.T)[0].T
B *= np.sign((B * D).sum(1))[:, None]
forms = [
    [
        ["把字放大", "字体调大一点", "增加字号", "文字大一号"],
        ["把字缩小", "字体调小一点", "降低字号", "文字小一号"],
        ["再补些内容", "写得更具体", "把过程写全", "给出更多细节"],
        ["删掉赘述", "写得更短", "只留要点", "省略次要信息"],
    ],
    [
        ["字小得看不清", "文字过小", "字体太小了", "字号偏小"],
        ["字大得占地方", "文字过大", "字体太大了", "字号偏大"],
        ["讲得太笼统", "解释太少了", "内容过于简略", "细节不够"],
        ["写得太啰嗦", "解释太多了", "篇幅过长", "细节太多"],
    ],
    [["放大字号"], ["缩小字号"], ["补充细节"], ["删减细节"]],
]
rows = []
emb = []
for stage, F in enumerate(forms):
    for j, o in enumerate(objects):
        for c, f in enumerate(F):
            s = o + "，" + f[j % len(f)]
            rows.append([stage, j, c, s])
            emb.append(vec(s))
X = np.stack(emb)
K = np.array([r[2] // 2 for r in rows])
P = np.array([1 - 2 * (r[2] % 2) for r in rows])
Z = np.stack([(X - m) @ d for m, d in zip(mid, D)], axis=1)
for r, z in zip(rows, Z):
    r.extend(z.round(5).tolist())
res = {}
for name, func in [
    ("cos", lambda x, p: unit(x) @ unit(p)),
    ("dot", lambda x, p: x @ p),
    ("L2", lambda x, p: -np.linalg.norm(x - p, axis=1)),
    ("L1", lambda x, p: -abs(x - p).sum(1)),
]:
    s = np.stack([func(X, p) - func(X, n) for p, n in zip(pos, neg)], 1)
    signed = s[np.arange(len(K)), K] * P
    res[name] = [
        [
            (u > 0).sum().item(),
            int(np.sum((h[:, 0] > h[:, 1]) + (h[:, 2] > h[:, 3]).astype(int))),
        ]
        for u, t in zip(signed.reshape(3, -1), s[np.arange(len(K)), K].reshape(3, -1))
        for h in [t.reshape(-1, 4)]
    ]
# Controlled writing and reading of two independent polarity bits on the same 32 bases.
x = unit(X[:32])
base = unit(x - (x @ B.T) @ B)
bits = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
code = {}
for eps in [0.002, 0.01, 0.04]:
    y = unit(base[:, None, :] + eps * (bits @ B))

    def score(z):
        return int(np.sum(np.all(np.sign(z @ B.T) == bits, axis=-1)))

    def quant(n):
        return np.round(y / np.max(abs(y), axis=-1, keepdims=True) * n)

    code[eps] = [
        score(y),
        score(quant(127)),
        score(quant(7)),
        float(np.mean((y[:, 0] * y[:, 3]).sum(-1))),
        float(np.mean((y * x[:, None, :]).sum(-1))),
    ]
out = dict(
    metrics=res,
    code=code,
    points=rows,
    axis_dot=float(D[0] @ D[1]),
    maxlen=max(len(r[3]) for r in rows),
)
print(res, code, out["axis_dot"], out["maxlen"])
Path("synthetic.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8"
)

Path("map.html").write_text(
    Path("map-template.html")
    .read_text(encoding="utf8")
    .replace("DATAHERE", json.dumps(out, ensure_ascii=False)),
    encoding="utf8",
)
