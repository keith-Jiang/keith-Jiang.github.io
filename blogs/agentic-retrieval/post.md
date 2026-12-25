# RAG 06：多轮检索（Agentic Retrieval）

## 1. 下一条查询为什么没法一开始就写好？

还是查 PEXI 事故，但这次用户只给了服务名和日期：

```text
Who responded to the PEXI incident on Apr 19, 2027?
```

第一次搜索找到了事故复盘，里面没有处理人，却写着 `Incident ID: INC-0419`。人读到这里通常会改搜 `INC-0419 handlers`，因为值班记录可能按编号而不是按服务归档。

第 05 课的分解在看到结果**之前**就能写完子查询；这一课的第二个查询依赖第一轮读出来的编号。**不是多发几次同一个请求，而是用前一轮的证据决定下一步。** 反过来，如果第一段原文已经给出日期、编号和处理人，就没必要再搜。

## 2. 一次多轮检索有哪些状态？

```text
原问题 → 需要核对的事实
          ↓
        搜索：取标题、片段、路径
          ↓
        读页：核实事实和下一步线索
          ↓
        更新状态：已验证什么？还缺什么？还剩多少预算？
          ├── 证据够了 → 返回证据与来源
          ├── 有新线索且有预算 → 继续搜或读
          └── 没进展/预算用完 → 保留已有证据，标记缺口
```

三个状态尤其有用：

| 状态 | PEXI 示例 | 为什么要记录？ |
|---|---|---|
| 已验证的证据 | 已读到 `A`，确认 PEXI、日期和 `INC-0419` 的对应 | 后续的检索锚点有出处，而不是模型猜的 |
| 尚未核实的线索 | 搜索结果里有 `B`，片段看起来像值班名单 | 命中路径不等于读到名单，更不等于编号一致 |
| 已用预算与已访问对象 | 搜过两种 query、读过 `A`、总共用了三次工具 | 避免重复调用，知道什么时候该停 |

工具各有职责：`search(query)` 找入口，`get_page(path)` 找证据。两者不能互相替代，搜索片段有时太短，全文也可能被长度上限截断。需要能区分没有返回、返回但无关、相关片段没有被读到。

## 3. 代码解析

### 3.1 回放一个两轮案例

教学语料只有三页：`A` 是事故复盘，`B` 是交接班名单，`D` 是通用值班规则。我们固定搜索返回，分别运行“只能搜一次”和“读到编号后可再搜”两种策略。这样不把 LLM 的随机性混进机制演示。

| 调用 | 多轮动作 | 读到或得到什么？ |
|---:|---|---|
| 1 | `search("PEXI Apr 19 responders")` | 返回 `A` 和 `D`，还没有处理人证据 |
| 2 | `get_page("A")` | 确认编号 `INC-0419`，现在可以更精确地搜 |
| 3 | `search("INC-0419 handlers")` | 返回 `B`，名单仍未核实 |
| 4 | `get_page("B")` | 编号一致，读到 `Handlers: Lin and Gao` |

下面的示例把正文中可核实的字段直接写成字典，**不是**让系统读 gold 标签；`A`、`B` 为本例的必要证据，只在最后计算覆盖率。实际系统从工具返回的正文抽取这些字段，并保留引用。

```python
search_hits = {
    "PEXI Apr 19 responders": ["A", "D"],
    "INC-0419 handlers": ["B"],
}
pages = {
    "A": {"service": "PEXI", "date": "2027-04-19", "id": "INC-0419"},
    "B": {"id": "INC-0419", "handlers": ["Lin", "Gao"]},
    "D": {"policy": "Follow the on-call handbook."},
}


def retrieve(allow_followup, budget):
    trace, evidence = [], set()
    incident_id = None

    def call(name, arg):
        if len(trace) >= budget:
            return None
        trace.append((name, arg))
        data = search_hits if name == "search" else pages
        return data.get(arg)

    for path in call("search", "PEXI Apr 19 responders") or []:
        page = call("get_page", path)
        if page and page.get("service") == "PEXI" and page.get("date") == "2027-04-19":
            evidence.add(path)
            incident_id = page["id"]
            if allow_followup:
                break

    if allow_followup and incident_id:
        for path in call("search", f"{incident_id} handlers") or []:
            page = call("get_page", path)
            if page and page.get("id") == incident_id and page.get("handlers"):
                evidence.add(path)
                break

    return evidence, trace


gold = {"A", "B"}
for name, followup, budget in [("single", False, 4), ("multi", True, 4), ("limited", True, 3)]:
    found, trace = retrieve(followup, budget)
    print(f"{name}: {len(trace)} calls, {len(found & gold)}/2 evidence")

assert retrieve(False, 4)[0] == {"A"}
assert retrieve(True, 4)[0] == gold
assert retrieve(True, 3)[0] == {"A"}
```

```text
single: 3 calls, 1/2 evidence
multi: 4 calls, 2/2 evidence
limited: 3 calls, 1/2 evidence
```

第三个条件很关键：在三次调用后模型已“看见” `B`，但没有预算打开它，不能把 `B` 算作已读证据。单轮和多轮用了相同的**调用上限**，不代表实际调用次数一样。不要从这个刻意构造的小例子推断多轮总能提升覆盖。

### 3.2 EntLORE 的工具循环怎么走？

1. `src/baselines/agentic_rag.py` 给 `run_loop_answer` 装配 `search`、`get_page`，并复用单轮 RAG 的 `VectorIndex`。差异在访问方式，不是换了一种向量相似度。
2. `src/baselines/toolkits.py` 中，`search_tool` 返回路径、分数、段落标题及片段；`get_page_tool` 按路径读页，默认有字符上限。搜索命中的多段还可能指向同一页，读页时按路径去重能节省预算。
3. `src/baselines/loop.py` 的 `ToolLoop.run` 把工具结果送回模型，再进入下一轮。执行器会装入 `submit_answer`；本课只观察它**之前**的证据获取。实际代码也允许模型不发工具调用而直接返回，执行器并不保证它真的找齐了证据。
4. 迭代上限、累计 token 与总耗时是不同的预算。一轮模型响应可以含多个工具调用，`iteration` 数不能直接当工具调用数。日志记录工具名、参数、轮次以及普通工具结果的字符数；仅有 `result_chars`，不足以证明返回正文包含哪段证据。

读一条真实运行日志时，先按 `iteration` 把 `search` 和 `get_page` 串起来，再用路径与原文核对。判断一次续搜是否有效，不能只数多了几次调用，要看**新查询是否使用了前一轮才出现的线索，以及读到了哪一项新增证据**。上面的表是可独立回放的教学轨迹，不是模型线上日志。

### 3.3 先读已命中的页，还是先补搜？

第 05 课用仓库的 BM25 索引找到了 PEXI 事故概述，但没直接命中 `Handlers` 段。打开命中结果的 `source_file`（语料里的 `faults/kb_doc_2027-06-04_na_b50d28a9.md`），可以在正文读到 `Time`、`System` 和 `Handlers`。这个实际样本与上面的双文档教学语料不同：**缺的是同页的另一个段落，一次读页就够，不需要再搜。** 先判断证据缺在当前页还是别处，才能决定下一次工具调用。

## 4. 优缺点与适用场景

- **适合**：先定位人、事件、服务或版本，再顺着编号找不在同一篇文档的证据。第一次检索得到的是线索，不是答案所在段落。
- **不一定适合**：明确的单跳字段查询，或延迟约束很紧的查询。进一步搜索若不能带来新证据，只会延长等待。
- **常见失败**：一直改写同一条 query、反复打开同一页、跟错同名实体、把搜索片段当作全文。保存已访问路径和规范化查询，同一失败不要无限重试；编号、日期等绑定条件要在读页时核实。
- **怎么评**：同一索引、同一批题，比较固定单轮和有预算的多轮，报告证据覆盖、搜索和读页次数、耗时与提前停止原因。尤其要区分“没有证据”和“超预算还没读到”。

## References

1. Yao, S., et al. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629).
