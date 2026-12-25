# RAG 05：查询处理（Query Processing）

## 1. 明明有证据，为什么原问题没搜到？

继续用 PEXI。现在用户一次问了两件事，还给出了工单号：

```text
What caused the PEXI gateway incident INC-0419, and who were the responders?
```

事故正文写的是 `Cause: bad gateway config`，值班记录写的是 `INC-0419 · Handlers: Lin and Gao`。问的是同一件事，**用户措辞、索引里的词和证据组织方式却不完全一样**。把整句原样交给检索器，事故正文可能被找到；值班记录过短，且不含 `PEXI` 和 `responders`，不一定排得进 Top-K。

第 04 课让同一个查询走两种检索器；这一课固定检索器，改的是**送进去查什么**。输出仍是证据候选，不是让模型提前猜答案。

## 2. 四种操作分别做什么？

先把原问题分成**不能改的约束**和**可以改的表达**。

| 保留下来的约束 | 例子 |
|---|---|
| 实体与编号 | `PEXI`、`INC-0419` |
| 时间和范围 | 如果原问题给出 `Apr 19`，不要默默替成另一天 |
| 要找的事实 | 事故原因、处理人，两项都要覆盖 |
| 可调整的词 | `responders` 可以补 `handlers`，但不能补一串猜测的姓名 |

### 2.1 意图识别（Intent Recognition）：先决定找什么

意图识别可以返回结构化信息，例如 `entity=PEXI`、`incident_id=INC-0419`、`targets=[cause, responders]`。这样系统可以为“事故定位”和“人员名单”选到合适的语料或字段。如果日期究竟指事故发生日还是报告发布日期并不明确，就不要据此硬过滤。

它和改写的区别是：**意图是路由和约束，改写是检索字符串。** 意图不必由 LLM 做，工单号等格式明确的锚点可以先规则提取；复杂的指代才需要更多上下文。

### 2.2 改写（Rewrite）：换一种说法，还是查同一件事

```text
原句：What caused the PEXI gateway incident INC-0419, and who were the responders?
改写：PEXI gateway INC-0419 cause responders
```

问候语、对话回指或不参与检索的字句可以去掉。注意：这里没有把 `INC-0419` 改成“最近的事故”，也没有替用户决定根因。对于词法检索，保留精确锚点通常比把整句写得顺畅更重要。

### 2.3 扩展（Expansion）：保留原词，再补检索词

```text
PEXI gateway INC-0419 cause responders handlers
```

扩展常用企业术语表、别名和同义词。它能解决 `responders` 和 `handlers` 的词汇缺口，但不是越多越好。补 `on-call`、`staff`、`owner` 把通用值班制度带上来，并不说明找到了事故的处理人。

另一个做法是将原查询和扩展查询分别检索，再融合候选。这样原始路径保留了，风险变成额外调用和融合截断。本课为了单独观察词的影响，扩展只做成**一个**查询。

### 2.4 分解（Decomposition）：把多件事拆成多次查找

```text
原问题：同时找原因和处理人
子查询 1：PEXI INC-0419 cause
子查询 2：INC-0419 responders handlers
```

改写和扩展还是希望同一个结果列表装下两类证据；分解给每个目标单独分配候选预算。这两个子查询的编号都来自原问题，因此可以提前发出。如果编号必须先从事故原文读出来，再去搜交接班记录，那就是第 06 课的**根据观察补搜**，不是事先分好两条查询。

## 3. 代码解析：固定一个检索器做消融

### 3.1 输入、候选和指标

下面是合成小语料。`A` 确认当前事故并提供原因，`B` 提供处理人，`C` 和 `D` 都是干扰项。为了可以手算，本实验用**查询词与 chunk 词集合的交集大小**作分数，不把这个打分叫 BM25。

\[
s(q,d)=\left\lvert T(q)\cap T(d)\right\rvert
\]

例如子查询 2 的词集合是 `{inc-0419, responders, handlers}`。`B` 命中 `inc-0419` 和 `handlers`，得 2 分；`A` 只命中编号，得 1 分。`C` 即使有 `responders`，也是另一天的事故，也只得 1 分。检索分数是找候选用的，不替代日期和编号核对。

最终最多保留两个 chunk。单查询取前两条，双子查询各取第一条再去重。这样两种方案的最终条数上限相同，但后者有两次搜索调用，**不是同样的检索成本**。

### 3.2 最小实验：五个条件，只换查询策略

```python
import re

chunks = {
    "A": "pexi gateway incident inc-0419 april 19 2027 cause config timeout",
    "B": "inc-0419 handlers lin gao",
    "C": "pexi gateway incident inc-0418 april 18 2027 responders",
    "D": "incident responders handbook",
}
original = "What caused the PEXI gateway incident INC-0419, and who were the responders?"
rewrite = "PEXI gateway INC-0419 cause responders"
variants = {
    "original": [original],
    "rewrite": [rewrite],
    "expand": [rewrite + " handlers"],
    "decompose": ["PEXI INC-0419 cause", "INC-0419 responders handlers"],
    "drift": ["INC-0418 responders"],
}


def terms(text):
    return set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()))


def search(query, k):
    q = terms(query)
    scores = {key: len(q & terms(doc)) for key, doc in chunks.items()}
    ranked = sorted(scores, key=lambda key: (-scores[key], key))
    return [key for key in ranked if scores[key] > 0][:k]


gold = {"A", "B"}
results = {}
for name, queries in variants.items():
    quota = 2 if len(queries) == 1 else 1
    hits = list(dict.fromkeys(key for q in queries for key in search(q, quota)))
    score = len(gold & set(hits)) / len(gold)
    results[name] = hits
    print(f"{name}: {','.join(hits)} recall={score:.2f}")

assert results["original"] == ["A", "C"]
assert results["decompose"] == ["A", "B"]
assert not gold.intersection(results["drift"])
```

```text
original: A,C recall=0.50
rewrite: A,C recall=0.50
expand: A,C recall=0.50
decompose: A,B recall=1.00
drift: C,D recall=0.00
```

### 3.3 为什么加了同义词，结果没变？

扩展让 `B` 从 1 分变成 2 分，却仍排在 `A`（4）和 `C`（3）后面。这里漏召回不只是“搜不到这个词”，还有**两种证据竞争同一个候选预算**的问题。分解让两条子查询分别找原因与名单，才把 `B` 拉到了前两条。

`drift` 刻意把编号改成 `INC-0418`，用来演示查询漂移：看起来更具体，却把系统引向另一件事。实际改写可以比对旧、新查询中的 ID 和日期；不一致时保留原查询或回退，不让改写覆盖明确事实。

### 3.4 在 EntLORE 里怎么对照？

仓库的 `BM25Index.retrieve` 和 `VectorIndex.retrieve` 都直接接收查询字符串；`src/baselines/rag.py` 的默认单轮 baseline 本身不做改写。要对照真实检索，只在它们外面换查询：固定索引、问题、最终 K 和证据标注。第 03 课的 `learning/experiments/eval_bm25_metrics.py` 提供文档级和 chunk 级的标签与指标逻辑。

下面是一次**仓库索引上的实际对照**。沿用第 03 课 `s7so-l1-0001` 的两个 gold chunk，以缩短后的题面 `Who responded to the PEXI incident on Apr 19, 2027?` 作基准，再只给查询末尾加一个 `Handlers`。用 `BM25Index("eval_export/bm25_index_self")` 分别执行 `retrieve(query, top_k=10)`：

| 查询 | 事故概述 `2e8b5a658c9b` | 处理人段落 `b88907bb46ce` | 证据 Recall@10 |
|---|---|---|---:|
| 基准题面 | 第 1 名 | 未进 Top-10 | 0.5 |
| 基准题面 + `Handlers` | 第 1 名 | 未进 Top-10 | 0.5 |

一个词的补充没有把缺失段落送进 Top-10。正确文档已经被召回，这时检查该文档的其他段落，可能比继续堆同义词更直接。这个结论只针对该题和该索引，不是对同义词扩展的整体评价。

实际评测要保留**原问题 → 发出的查询 → 每路命中 ID → 最终证据集合**。否则看到 Recall 上升时，不知道是改了词、加了查询次数，还是单纯拿了更多候选。若比较多次查询，还应报告调用量或相同预算下的结果。

## 4. 优缺点与适用场景

- **先用原查询检索**：专名、工单号、固定字段已齐全时，原始路径常常已够用。别为了显得更智能而改写。
- **优先试扩展**：同一个字段在 query 和语料中用了不同术语，并且别名可核实。短查询被泛词淹没时，最该做的是删掉噪声，而不是加更多词。
- **优先试分解**：问题含有多个独立事实，或每个目标对应不同文档。子问题之间有依赖时，要在检索结果里核实中间锚点，再发下一轮。
- **失败诊断**：先判断是“查询丢锚点”“检索器匹配不上”还是“候选被截掉”。三种错误需要的改动不同。

## References

1. Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Relevance Feedback and Query Expansion](https://nlp.stanford.edu/IR-book/html/htmledition/relevance-feedback-and-query-expansion-1.html).
2. Ma, X., Gong, Y., He, P., Zhao, H., & Duan, N. (2023). [Query Rewriting for Retrieval-Augmented Large Language Models](https://arxiv.org/abs/2305.14283).
