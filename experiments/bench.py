"""Synthetic project identifiers and version pointers."""

import json
import sys
import time

from encoder import encode, np, ort, tok

fields = "项目负责人 交付文件格式 界面主色 备份频率 代码仓库地址 默认字体 汇报时长 数据来源 测试环境 联系方式 版本编号 审核人员 工作语言 部署地点 预算上限 日志保留期限".split()
paraphrases = [
    "谁牵头",
    "成果要存成什么类型",
    "页面用什么颜色",
    "多久做一次副本",
    "源码放在哪里",
    "文字用哪种字形",
    "演讲有几分钟",
    "原始资料从哪来",
    "在哪套系统上跑用例",
    "怎么联系团队",
    "现在是第几版",
    "最后谁把关",
    "平时说哪种话",
    "服务装在哪里",
    "最多能花多少钱",
    "运行记录多久才删",
]
S, F, V = 128, len(fields), 3
names = ["项目Q%03d" % i for i in range(S)]
keys = [s + " " + f for s in names for f in fields]
rng = np.random.default_rng(42)
scopes = rng.integers(S, size=512)
labels = np.tile(np.arange(F), 32)
truth = scopes * F + labels
queries = [names[s] + " " + paraphrases[f] for s, f in zip(scopes, labels)]
ground_scope = scopes
scopes = np.array([int(q.split()[0][3:]) for q in queries])
assert np.array_equal(scopes, ground_scope)


def represent(text):
    if "--digits" not in sys.argv:
        return text
    return "项目 Q " + " ".join(text[3:6]) + " " + text[7:]


keys = list(map(represent, keys))
queries = list(map(represent, queries))
X = encode(keys)
Q = encode(queries)
shared = encode(fields)
plain = encode([q.rsplit(maxsplit=1)[1] for q in queries])
# Opaque event IDs. Replay identical shuffled updates for both layouts.
events = np.concatenate([rng.permutation(S * F) for _ in range(V)]).astype("i4")
head = np.full(S * F, -1, "i4")
for i, k in enumerate(events):
    head[k] = i
assert np.array_equal(events[head], np.arange(S * F)) and head.min() >= (V - 1) * S * F
packed = np.packbits(X >= 0, axis=1)
bits = np.packbits(Q >= 0, axis=1)


def quantize(x):
    return np.rint(x * 127 / np.abs(x).max(axis=1, keepdims=True)).astype("i1")


A, B = quantize(X), quantize(Q)
norm = np.linalg.norm(A.astype("f"), axis=1)


def gram(x):
    return set(zip(x, x[1:]))


def inverted(keywords, texts):
    vocab = {g: j for j, g in enumerate(sorted(set().union(*map(gram, keywords))))}
    posts = [[] for g in vocab]
    for i, k in enumerate(keywords):
        for g in gram(k):
            posts[vocab[g]].append(i)
    ptr = np.cumsum([0] + list(map(len, posts)), dtype="i4")
    ids = np.array(sum(posts, []), dtype="i4")
    query = [[vocab[g] for g in gram(q) if g in vocab] for q in texts]

    def score(i):
        a = np.zeros(len(keywords), "i4")
        for j in query[i]:
            a[ids[ptr[j] : ptr[j + 1]]] += 1
        return a

    return score, ptr.nbytes + ids.nbytes + 8 * len(vocab)


inv, size = inverted(keys, queries)


def scoped(i):
    lo = scopes[i] * F
    return X[lo : lo + F] @ Q[i]


def top(a):
    return np.argsort(-a, kind="stable")[:3]


def rank(a):
    j = np.argpartition(-a, 2)[:3]
    return j[np.argsort(-a[j])]


def hamming(i):
    return -np.bitwise_count(packed ^ bits[i]).sum(1, dtype="i4")


def rerank(i):
    j = np.argpartition(-hamming(i), 31)[:32]
    return j[top(X[j] @ Q[i])]


results = {
    "distinct_ids": len({tuple(tok.encode(represent(s)).ids) for s in names}),
    "example": tok.encode(represent(names[0])).tokens,
}


def test(name, nbytes, lookup):
    for i in range(30):
        lookup(i)
    rows = []
    us = []
    for i in range(len(Q)):
        t = time.perf_counter_ns()
        j = lookup(i)
        _ = head[j]  # Include the version pointer lookup in the timing.
        us.append((time.perf_counter_ns() - t) / 1000)
        rows.append(j)
    r = np.array(rows)
    results[name] = dict(
        bytes=int(nbytes + head.nbytes),
        top1=int(sum(r[:, 0] == truth)),
        top3=int((r == truth[:, None]).any(1).sum()),
        us=np.percentile(us, [50, 95]).round(2).tolist(),
    )
    return r


flat = test("flat", X.nbytes, lambda i: rank(X @ Q[i]))
test("inverted", size, lambda i: top(inv(i)))
test("int8", A.nbytes + norm.nbytes, lambda i: rank((A.astype("i4") @ B[i]) / norm))
test("sign", packed.nbytes, lambda i: top(hamming(i)))
test("sign+rerank", packed.nbytes + X.nbytes, rerank)
local = test("scoped", X.nbytes, lambda i: scopes[i] * F + top(scoped(i)))
fact = test(
    "factorized", shared.nbytes, lambda i: scopes[i] * F + top(shared @ plain[i])
)
C, D = quantize(shared), quantize(plain)
cnorm = np.linalg.norm(C.astype("f"), axis=1)
test(
    "factor8",
    C.nbytes + cnorm.nbytes,
    lambda i: scopes[i] * F + top((C.astype("i4") @ D[i]) / cnorm),
)
# Stable tie break in append-only search selects oldest identical key.
first = np.argsort(events[: S * F])
assert (events[first] == np.arange(S * F)).all() and (first != head).all()
results["versions"] = {
    "append_bytes": V * X.nbytes,
    "head_bytes": X.nbytes + head.nbytes,
    "stale_first": int((first[truth] != head[truth]).sum()),
    "stale_head": int((head[truth] < (V - 1) * S * F).sum()),
}
results["factor_errors"] = {
    paraphrases[f]: fields[int(fact[f, 0] % F)] for f in range(F) if fact[f, 0] % F != f
}


def section(i):
    return slice(scopes[i] * F, (scopes[i] + 1) * F)


def local8(i):
    sl = section(i)
    return scopes[i] * F + top((A[sl].astype("i4") @ B[i]) / norm[sl])


def local1(i):
    d = np.bitwise_count(packed[section(i)] ^ bits[i]).sum(1, dtype="i4")
    return scopes[i] * F + top(-d)


test("scoped8", A.nbytes + norm.nbytes, local8)
test("scoped1", packed.nbytes, local1)
exact = encode([keys[k] for k in truth])
results["control"] = {
    "exact_top1": int(sum(np.argmax(X @ q) == k for q, k in zip(exact, truth))),
    "flat_scope_ok": int(sum(flat[:, 0] // F == scopes)),
    "flat_field_ok": int(sum(flat[:, 0] % F == labels)),
}


def replay():
    current = np.full(S * F, -1, "i4")
    t = time.perf_counter_ns()
    for i, k in enumerate(events):
        current[k] = i
    elapsed = time.perf_counter_ns() - t
    assert np.array_equal(current, head)
    return elapsed / len(events)


results["ns_per_head_write"] = round(float(np.median([replay() for _ in range(21)])), 1)
results["runtime"] = [np.__version__, ort.__version__]
print(json.dumps(results, ensure_ascii=False, indent=2))
