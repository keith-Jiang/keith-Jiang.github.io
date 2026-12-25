# RAG 08：GraphRAG（图检索）

## 1. 查一个事故，和查一批事故的规律，是同一种检索吗？

考虑两个企业知识库问题：

```text
局部：PEXI 网关使用了哪个配置？这个配置和超时有什么关系？
全局：这批网关事故里，有哪些反复出现的故障主题？
```

第一个问题有明确入口 `PEXI`，重点是在相关实体之间**找到路径，并回到原文**。第二个问题没有一个唯一实体，单纯取最像“网关事故”的几个 chunk，可能拿到同一次事故的多段复盘，遗漏另一个服务里出现的相似问题。

GraphRAG 在切块之上增加两种可检索的东西：**带来源的实体关系**、**由图的社区组织起来的摘要**。前者适合从实体出发找邻居和证据，后者适合先扫主题再回到原文核实。它不替代原文，也不意味着所有请求都应该做图遍历。

## 2. 离线：从原文到图与社区报告

### 2.1 保留边和原文之间的对应

假设教学语料有下面几个文本单元：

| 单元 | 原文要点 | 可抽取的关系 |
|---|---|---|
| p1 | PEXI 网关使用 `GATEWAY-V2` | `PEXI` 使用 `GATEWAY-V2` |
| p2 | `GATEWAY-V2` 的版本不匹配导致超时 | `GATEWAY-V2` 版本不匹配导致 `TIMEOUT` |
| n1 | NAVA 网关使用 `ROUTE-V7` | `NAVA` 使用 `ROUTE-V7` |
| n2 | `ROUTE-V7` 的陈旧规则导致网关错误 | `ROUTE-V7` 规则陈旧导致 `GATEWAY-ERROR` |
| b1 | 元数据备份因为磁盘满而失败 | `BACKUP` 受 `DISK-FULL` 影响 |

关键不是把关系画出来，而是每条边都知道来自哪里。`PEXI → GATEWAY-V2 → TIMEOUT` 给出了追踪线索；如果第二条边没有对应的 `p2`，就不能仅凭图断定超时根因。相同实体在不同文档里可能有别名，同名也不一定指同一实体；合并前应对齐 ID、类型和时间范围。

### 2.2 社区报告不是一张图的邻接表

```text
原始文档 → 切块 → 抽取实体、关系与来源 → 对齐实体并构图
         → 社区检测 → 社区报告 → 建实体索引 + 社区报告索引
```

社区是一组联系相对紧密的节点。层次化聚类可以给出粗粒度和细粒度的分组，摘要把组内的实体与关系转换成可检索的主题。一个报告覆盖的证据可以跨多个 chunk；反过来，报告通常不会保留所有日期、人名或条件。**报告给方向，不应替代原始证据，也不能只凭报告条数计算事故次数。** 不同层级的社区可能覆盖同一事件。

## 3. 在线：Local 和 Global 的输入输出

| 方式 | 从哪里开始 | 返回什么 | 要注意什么 |
|---|---|---|---|
| Local Search | 名称或描述匹配到的实体 | 实体、关系邻居和相关原文线索 | 入口实体错了，沿它找多少步都可能跑偏 |
| Global Search | 问题涉及的主题和社区报告 | 跨社区的要点、可能相关的报告 | 取少数报告不是穷举，摘要也可能漏掉反例 |

Local 的“局部”指围绕特定实体组织证据，不是只看一段文字。Global 的“全局”指面向语料级问题，不承诺看完每篇原文。Microsoft GraphRAG 的经典 Global Search 在选定社区层级上分批处理报告，用 map 阶段提取并给要点评分，再由 reduce 汇总；**EntLORE 的同名工具是对社区报告做向量 Top-K**，不是完整运行官方的 map-reduce。读实验结果时要区分这两个口径。

## 4. 代码解析：一个图，两种检索单位

### 4.1 最小实验：固定图与摘要

下面的边和报告都是手工固定的教学输入。`local_search` 用节点邻接展开，`global_search` 用标签交集近似报告检索。代码不调用 LLM，也不把标签匹配说成 GraphRAG 的正式打分函数。

```python
edges = [
    ("PEXI", "GATEWAY-V2", "uses", "p1"),
    ("GATEWAY-V2", "TIMEOUT", "version mismatch caused", "p2"),
    ("NAVA", "ROUTE-V7", "uses", "n1"),
    ("ROUTE-V7", "GATEWAY-ERROR", "stale rules caused", "n2"),
    ("BACKUP", "DISK-FULL", "blocked by", "b1"),
]
reports = {
    "C-PEXI": {"tags": {"gateway", "config", "timeout"}, "units": {"p1", "p2"}},
    "C-NAVA": {"tags": {"gateway", "config", "routing"}, "units": {"n1", "n2"}},
    "C-BACKUP": {"tags": {"backup", "disk"}, "units": {"b1"}},
}


def local_search(seed, depth):
    frontier, visited, units = {seed}, {seed}, set()
    for _ in range(depth):
        neighbors = set()
        for src, dst, _, unit in edges:
            if src in frontier or dst in frontier:
                units.add(unit)
                neighbors.update([src, dst])
        frontier = neighbors - visited
        if not frontier:
            break
        visited |= frontier
    return sorted(units)


def global_search(tags, k):
    scores = {name: len(tags & r["tags"]) for name, r in reports.items()}
    return sorted((name for name in scores if scores[name]),
                  key=lambda name: (-scores[name], name))[:k]


one_hop = local_search("PEXI", depth=1)
two_hops = local_search("PEXI", depth=2)
first = global_search({"gateway", "config"}, k=1)
both = global_search({"gateway", "config"}, k=2)
print("local depth=1:", ",".join(one_hop))
print("local depth=2:", ",".join(two_hops))
print("global k=1:", ",".join(first))
print("global k=2:", ",".join(both))
print("sources to verify:", ",".join(sorted({u for name in both for u in reports[name]["units"]})))

assert one_hop == ["p1"] and two_hops == ["p1", "p2"]
assert first == ["C-NAVA"] and both == ["C-NAVA", "C-PEXI"]
assert local_search("UNKNOWN", depth=2) == []
```

```text
local depth=1: p1
local depth=2: p1,p2
global k=1: C-NAVA
global k=2: C-NAVA,C-PEXI
sources to verify: n1,n2,p1,p2
```

- **局部例子**：第一跳知道用了哪个配置，却还不知道它为何导致超时。第二跳沿 `GATEWAY-V2` 找到 `p2`。遍历允许从边的两端找邻居，但不能把它理解成反方向的因果；真实系统要保留边的语义和出处。
- **全局例子**：两个网关报告都命中 `gateway` 和 `config`，并列时按 ID 排，`k=1` 没看见 PEXI。`k=2` 才提议检查两个服务的相关单元。即使都召回了，仍然要读 `p2` 和 `n2`，区分“版本不匹配”和“路由规则陈旧”，不能用同一个标签抹掉差别。

### 4.2 对照 EntLORE 源码

`src/baselines/graphrag.py` 的 `prepare` 负责切 text units、抽取实体和关系、用层次化 Leiden 形成社区、生成社区报告，并持久化以下索引和记录：

| 产物 | 检索时做什么？ |
|---|---|
| `entities_index/` | 从查询找到候选实体，不需要用户恰好写对节点名 |
| `relationships.jsonl` | 加载为邻接关系，提供邻居与关系描述 |
| `text_units.jsonl` | 根据 `source_ids` 找回片段和 `source_file` |
| `communities.jsonl` / `reports_index/` | 对齐实体、社区与报告，支持主题查询 |

在线的 `_local_search_tool` 返回实体、本地邻居、所属社区和部分原文片段，不会像上面的示例一样自动做任意深度遍历；`_global_search_tool` 向量查社区报告、返回摘要与要点。`get_page` 能读来源页，但**社区报告并不会自动递交其全部原文**。从报告发现线索后，可以用 local 结果或引用定位到来源，再核实原文。

## 5. 优缺点与适用场景

- **值得试**：单靠 chunk 相似度经常混淆同名实体、找不到跨文档路径；或者需要组织跨多条记录的主题。先把可用的实体和关系定义清楚，并保留从图回到原文的链路。
- **不一定值得**：查一个错误码或某份配置表里的固定字段。BM25、Dense 或混合检索已能稳定找到直接证据时，额外抽取和社区摘要会增加索引成本，未必有收益。
- **最常见的误判**：把社区报告的表述当原文、把边权当成事实可信度、把少数社区当作语料全量。边抽错、实体归并错或社区切分不合适，都可能让结果“看起来很有结构”却漏证据。
- **怎么评**：局部题看起始实体是否命中、完整证据链是否齐全；全局题看必要主题是否覆盖、每个要点能否回到原文，并同时记录构建成本和在线预算。和第 07 课一样，找到目录、节点或摘要只是中间结果。

## References

1. Edge, D., et al. (2024). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130).
2. Microsoft GraphRAG. [Query Engine Overview](https://microsoft.github.io/graphrag/query/overview/).
3. Microsoft GraphRAG. [Global Search](https://microsoft.github.io/graphrag/query/global_search/).
