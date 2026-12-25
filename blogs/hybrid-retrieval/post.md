# RAG 04：混合检索（Hybrid Retrieval）

## 1. 为什么要同时查两路？

假设我们要查企业知识库里的一次事故：

```text
Who responded to the PEXI gateway incident on Apr 19, 2027?
```

回答它需要两段证据：一段确认是哪一次 `PEXI` 事故，另一段给出处理人。前者的正文重复了服务名和日期，后者可能只写了 `Handlers`，没有出现 `PEXI`，也没用问题里的 `responded`。

- **BM25** 容易找到服务名、日期和错误码，但可能漏掉措辞不同的处理人段落。
- **Dense** 可以把 `responded` 和 `Handlers` 联系起来，但可能把语义相似的另一次事故也搜上来。

混合检索先让两路各自返回候选，再合成一个列表。它解决的是**候选来源的互补**，不保证最后的每一条都正确。

以下五篇沿用 PEXI 这个教学场景。小语料、排名和工具响应会在各篇明确标注：可用它们验证算法行为，不能把它们当成完整数据集的性能结论。

## 2. RRF 的数学原理

### 2.1 为什么不直接加分？

假设同一个 chunk 在两路得到 `13.2` 和 `0.82`。前者是 BM25 的加权词项得分，后者是余弦相似度，都不是概率。直接相加，哪一路数值范围大，哪一路自然更占优势。即使换一套同样合理的分数尺度，结果也可能变化。

一种做法是用验证集校准分数，然后加权相加。更简单的起点是**只看名次，不看原始分数**：一路排第 1 就贡献一份第 1 名的票，不管它原来是 `13.2` 还是 `0.82`。这就是 Reciprocal Rank Fusion（RRF，倒数排名融合）。

### 2.2 公式和参数

\[
\operatorname{RRF}(d)=\sum_{i:\,d\in L_i}\frac{1}{c+r_i(d)}
\]

| 符号 | 含义 |
|---|---|
| \(L_i\) | 第 \(i\) 路已经排好序的候选列表 |
| \(d\) | 待融合的候选，这里用 chunk ID 标识 |
| \(r_i(d)\) | 候选在该路的名次，从 1 开始；未出现则这一项不计 |
| \(c\) | 平滑常数，常以 60 作为起点，不是返回条数 |
| \(M\)、\(K\) | 各路拿多少候选来融合，以及融合后最终保留多少条 |

当 \(c=60\) 时，第 1 名贡献 \(1/61\)，第 3 名贡献 \(1/63\)，两者很接近。\(c\) 越小，单路靠前的位置越值钱；\(c\) 越大，同一个结果被几路同时找到就越重要，路内第几名的差距相对变小。**两路都没召回的候选不会凭空出现在融合结果里。**

### 2.3 手算一次 Top-3

给上面的查询准备五个教学 chunk：

| ID | 内容 | 是必要证据吗？ |
|---|---|---|
| A | 事故摘要：`PEXI gateway, Apr 19 · INC-0419`，把服务和日期对到工单号 | 是 |
| B | 处理人登记：`INC-0419 · Handlers: Lin and Gao` | 是 |
| C | PEXI 的另一次网关升级 | 否 |
| D | 通用网关值班说明，提到了响应人员 | 否 |
| E | 另一个服务的处理人名单 | 否 |

假设单路的候选是 `BM25=[A, C, D]`、`Dense=[B, E, D]`。这里固定列表，只看融合这一步，不模拟实际 Embedding 服务。

| chunk | BM25 名次 | Dense 名次 | RRF 分数（约） |
|---|---:|---:|---:|
| A | 1 | — | 0.016393 |
| B | — | 1 | 0.016393 |
| C | 2 | — | 0.016129 |
| D | 3 | 3 | 0.031746 |
| E | — | 2 | 0.016129 |

`D` 是两路共同犯的错，但两份票仍然让它排到最前。并列时按 ID 排，得到 `[D, A, B, C, E]`。看看第 03 课的 Recall@K：

| 方式 | Top-3 | Recall@1 | Recall@3 |
|---|---|---:|---:|
| BM25 | A、C、D | 0.5 | 0.5 |
| Dense | B、E、D | 0.5 | 0.5 |
| RRF | D、A、B | 0.0 | 1.0 |

**找得更全，不等于第一条更好。** 如果业务只展示首条，不能拿 Recall@3 的提升替它下结论。反过来，如果两段证据都必须进上下文，单看首条也会漏掉混合检索的收益。

## 3. 代码解析

```text
离线：同一批文档 → 同一规则切块 → 稀疏索引和稠密索引
在线：同一问题 → 两路各取 Top-M → 按 chunk ID 合并票数 → Top-K
```

### 3.1 合并时以什么为键？

用稳定的 `id`，不要用文本字符串，也不要直接用 `source_file`。前者会把不同文件中的同一句话误合，后者会合掉同一文档里的不同证据段落。按文档做评测时，可以在融合**之后**把 chunk 映射到文档并去重。

同一路误返回重复 ID 时，代码只让第一次出现投票；不同路命中同一个 ID 则累加。若要返回融合分数，给它单独取名（例如 `rrf_score`），不要覆盖原始 `_score`。原始分数和各路名次适合保留在调试日志里。

### 3.2 最小实验：只用 Python 标准库

下面的代码块可以独立运行。假设两路的 chunk ID 已对齐；实验不联网，也不用 API key。

```python
from collections import defaultdict


def rrf(rankings, c=60):
    if c < 0:
        raise ValueError("c 必须非负")
    scores = defaultdict(float)
    for hits in rankings:
        seen = set()
        for hit in hits:
            chunk_id = hit["id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            rank = len(seen)
            scores[chunk_id] += 1 / (c + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))


def recall(ids, gold, k):
    return len(set(ids[:k]) & gold) / len(gold)


bm25 = [dict(id="A", _score=13.2), dict(id="C", _score=11.8), dict(id="D", _score=9.8)]
dense = [dict(id="B", _score=0.82), dict(id="E", _score=0.79), dict(id="D", _score=0.76)]
gold = {"A", "B"}
fused = rrf([bm25, dense])
assert fused == ["D", "A", "B", "C", "E"]
assert rrf([bm25, []]) == ["A", "C", "D"]
assert rrf([[bm25[0], *bm25]]) == ["A", "C", "D"]
for name, ids in [("BM25", [x["id"] for x in bm25]),
                  ("Dense", [x["id"] for x in dense]), ("RRF", fused)]:
    print(name, ",".join(ids[:3]), recall(ids, gold, 1), recall(ids, gold, 3))
```

```text
BM25 A,C,D 0.5 0.5
Dense B,E,D 0.5 0.5
RRF D,A,B 0.0 1.0
```

如果把两路都截在第 2 名再融合，`D` 就不会投票，Top-3 变成 `A、B、C`。这**不是**选小 `M` 就一定好：如果必要证据原本在第 3 名，同样的截断也会丢掉它。`M` 和最终 `K` 应独立测量。

### 3.3 接到 EntLORE 的哪一层？

- `src/baselines/bm25.py` 的 `BM25Index.retrieve(question, top_k=M)` 返回含 `id`、`source_file` 和 `_score` 的 chunk。
- `src/baselines/rag.py` 的 `VectorIndex.retrieve(question, top_k=M)` 返回相同形状的记录，`_score` 是归一化向量的点积。
- 两个 baseline 构建时都用 `rag.py` 里的 `_chunk_doc`。要合并 ID，仍须确认语料快照、切块配置和 ID 生成规则一致。两个索引目录都有 `chunks.jsonl`，不代表它们就是同一批块。

示例函数返回的是 ID 列表。接入时，把两路 `retrieve` 的结果传给 `rrf`，用查找表把前 `K` 个 ID 还原成 chunk 即可，不必调用两个 baseline 各自的 `answer()`。Dense 路需要已构建的向量索引，并用与索引配对的模型为查询生成向量；前面的离线实验不依赖这一步。

## 4. 优缺点与适用场景

**适合**：同一个库既有专名和编号，又有大量自然语言改写；两路在同一评测集上确实能捞到对方遗漏的证据。RRF 对原始分数的量纲不敏感，容易作为第一版方案。

**代价和边界**：要维护两套检索数据，在线多一步向量化和合并。强路的高置信度优势可能被名次制抹平，共同噪声也可能被抬高。若某一路无结果，可以保留另一路；若某一路服务超时，要把降级记录下来，别与正常双路混在一起评测。

**怎么判断有用**：固定问题、语料、切块、最终 `K` 和 gold evidence 口径，比较单路与融合的证据覆盖、首条位置和检索耗时；再按专名题、语义改写题分开看。优先检查两件事：必要证据在不在两路候选并集里，以及在并集里却没进入最终 Top-K 的是哪些。

## References

1. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114).
