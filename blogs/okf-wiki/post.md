# RAG 07：OKF / LLM Wiki 知识导航

## 1. 已经找到事故页，为什么还要从头搜索？

在第 06 课，我们从 PEXI 复盘里读到了 `INC-0419`，再按编号去搜值班记录。现在换一种组织方式：复盘页直接给出一条链接，指向 `Handoff INC-0419`。

```text
事故复盘 → Handoff INC-0419 → 值班记录里的 Handlers
```

这里第二步不需要猜同义词，也不需要在全库里重新算相似度。**搜索解决初始入口，链接缩小下一步去哪找。** 目录则是另一种入口：问题只有“查一下网关事故”，用户没给足关键词时，可以先浏览事故目录再下钻。

OKF（Open Knowledge Format）是把知识表示为一组可读、可链接的 Markdown 页面的一种开放格式。这里说的 LLM Wiki 是广义的工作方式：把知识组织成模型和人都能导航的页面。OKF 是可以用来组织这种 Wiki 的格式，两者不是同一个产品或算法。

## 2. 一个知识包里有什么？

下面是教学例子。`index.md` 是目录页，其他文件对应概念。按 v0.1 的规范，概念文档的 YAML frontmatter 要有 `type`；`title`、`description` 和 `resource` 并不是都必填。`index.md` 是可选的目录约定，不是一个额外的概念。

```text
bundle/
├── index.md
├── incident/
│   ├── index.md
│   └── pexi-0419.md
└── report/
    ├── index.md
    ├── handoff-0418.md
    └── handoff-0419.md
```

`incident/pexi-0419.md` 可以这样写。注意 `## Related` 是本课借用 EntLORE 的组织约定，不是所有 OKF 页的必填章节。

```markdown
---
type: Incident
title: PEXI incident
resource: corpus://faults/pexi-0419.md
---

# Overview
PEXI gateway timed out on Apr 19. See Handoff INC-0419.

## Related
- [Handoff INC-0419](/report/handoff-0419.md)

# Citations
1. [Incident record](corpus://faults/pexi-0419.md)
```

| 信息 | 作用 | 不能据此推断什么？ |
|---|---|---|
| 目录页 `index.md` | 给出本层入口和简短描述 | 目录提到了某报告，不代表读到了报告证据 |
| 概念页及其元数据 | 给出标题、类型、来源和可读正文 | 元数据说这是事故，不代表正文包含所问字段 |
| `Related` / `Cited by` | 给出正向线索及反向引用入口 | “有关联”不等于证明某个人参与了事故 |
| `resource` / `Citations` | 让人找到原始资料复核 | 路径存在不代表摘要或链接正确 |

**链接是候选线索，不是证据。** 打开 `handoff-0419.md` 后仍要检查日期、编号和名单；如果链接指向 `handoff-0418.md`，就应该回到目录或搜索兜底。

## 3. 代码解析：从三个文档生成一个小知识包

### 3.1 离线编译与在线导航

```text
离线：文档 → 概念 ID + frontmatter + 正文 → 概念页 / 链接 / 目录
在线：浏览目录或搜索 → 读入口页 → 沿链接找下一页 → 读原文并核对来源
```

下面在内存中生成 Markdown，方便复制运行。链接规则故意简单：如果一页正文提到另一页的完整标题，就写成 `Related`。这不是完整 OKF 生成器，也没有调用 LLM 摘要；实验只看目录和链接改变了哪些访问路径。

```python
from collections import defaultdict
import json
import re

raw = {
    "incident/pexi-0419.md": ("Incident", "PEXI incident", "PEXI Apr 19. See Handoff INC-0419."),
    "report/handoff-0419.md": ("Report", "Handoff INC-0419", "Handlers: Lin and Gao."),
    "report/handoff-0418.md": ("Report", "Handoff INC-0418", "Handlers: Bao."),
}


def compile_bundle(docs):
    bundle, entries = {}, defaultdict(list)
    for path, (kind, title, body) in docs.items():
        targets = [(other, t) for other, (_, t, _) in docs.items()
                   if other != path and t in body]
        links = [f"- [{t}](/{other})" for other, t in targets]
        fm = f"---\ntype: {kind}\ntitle: {json.dumps(title)}\n---"
        bundle[path] = "\n".join([fm, "", "# Overview", body, "", "## Related", *links])
        entries[path.split("/")[0]].append(f"- [{title}](/{path})")
    for folder, links in sorted(entries.items()):
        bundle[f"{folder}/index.md"] = "\n".join([f"# {folder}", *links])
    bundle["index.md"] = "\n".join(["# Index", *[
        f"- [{folder}](/{folder}/index.md)" for folder in sorted(entries)
    ]])
    return bundle


def destinations(text):
    return re.findall(r"\]\(/([^\n)]+\.md)\)", text)


bundle = compile_bundle(raw)
retro = "incident/pexi-0419.md"
right = "report/handoff-0419.md"
wrong = "report/handoff-0418.md"
# 固定初始搜索返回；只对照如何使用第二次读页机会。
search_hits = [retro, wrong]
related = destinations(bundle[retro].partition("\n## Related\n")[2])
flat_reads = search_hits[:2]
wiki_reads = [retro, *related[:1]]
gold = {retro, right}

print("目录:", ", ".join(destinations(bundle["index.md"])))
print("链接:", ", ".join(related))
for mode, paths in [("flat", flat_reads), ("wiki", wiki_reads)]:
    opened = [path for path in paths if path in bundle]
    print(f"{mode}: {len(gold & set(opened))}/2 evidence; {len(opened)} page reads")

assert destinations(bundle["index.md"]) == ["incident/index.md", "report/index.md"]
assert related == [right]
assert gold == set(wiki_reads)
```

```text
目录: incident/index.md, report/index.md
链接: report/handoff-0419.md
flat: 1/2 evidence; 2 page reads
wiki: 2/2 evidence; 2 page reads
```

在这个例子里，`flat` 把第二次打开用在标题相似、编号却不同的页；`wiki` 先看链接，再打开正确的一页。两者读页次数一样，Wiki 另外有一次列链接的操作。删掉复盘里的 `Handoff INC-0419`，规则就不再生成这条边，收益消失。真实的扁平方案也可以补搜；若要公平比较，应给两组一样的总时限或工具预算。

### 3.2 EntLORE 的实现多了哪几步？

1. `src/baselines/okf.py` 的 `OKFBaseline.prepare` 用标题、描述、类型和标签编排概念，调用 OKF 的 `OKFDocument`、`concept_id_to_path` 和 `regenerate_indexes` 生成包。它保留来源正文，并用 `okf_manifest.json` 的 `src_to_cid` 对齐原始路径和概念 ID。
2. `_link` 用标题在正文中匹配，保留 `Related` 正向关系并生成 `Cited by` 反向入口。标题同名、写了别名或只有相关性没有引用时，都可能造成误连或漏连。
3. `src/baselines/toolkits.py` 中，`get_index(path)` 读该目录的 `index.md`，`follow_links(path)` 解析约定章节列出邻居，`get_page(path)` 才读正文。`search` 仍有一个用同样切块流程构建的概念页向量索引，所以没有好目录或链接时，还能回到语义检索。

这个 baseline 同时改变了知识的组织和可用工具。想只测链接的贡献，可以**用同一个已编译知识包、同一个搜索索引**，比较关闭和打开导航工具后的读页路径，而不是直接拿两个构建完全不同的索引做因果归因。

## 4. 优缺点与适用场景

- **适合**：事故、服务、政策等知识有稳定的页面边界和可维护的链接。命中入口后可以更有针对性地查下一份证据，链接和出处也可以人工检查。
- **缺点**：建目录、补标题和链接有维护成本。错链和循环链接消耗调用预算，目录太宽也会挤占上下文。正文略去关键细节时，导航到正确页面仍然不够。
- **怎么评**：固定问题与索引，观察首个正确入口、读到的证据段落、断链率和到达证据所需的步数。看到了 `Related` 不是命中，只有打开目标并核对相关正文才算。
- **和下一课的关系**：这里的节点主要是一页知识，边主要是文档之间的链接。GraphRAG 可以在一个段落里抽出多个实体和关系，还会用图上的社区形成摘要；它不只是给 Markdown 多放几条链接。

## References

1. Google Cloud. [Open Knowledge Format v0.1 Specification](https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/d44368c15e38/okf/SPEC.md).
2. Google Cloud. [Open Knowledge Format repository](https://github.com/GoogleCloudPlatform/open-knowledge-format).
