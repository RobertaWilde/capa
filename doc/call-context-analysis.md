# Call-context modeling and conclusion confidence

## 问题

基于入口点的可达性分析只知道“从入口能走到哪些函数”，不知道每个函数在**哪一次调用上下文**里被执行：

- 同一个函数可能被多个调用点以不同参数调用，参数可能来自常量、入口参数转发、另一个调用的返回值，也可能无法解析；
- 函数返回值可能被返回给调用者、作为另一个调用的参数、写入全局/局部变量，或者被丢弃；
- 递归和调用环让路径无法无限展开；
- 间接调用目标无法解析、枚举到的函数没有任何调用点时，调用上下文整体缺失。

只给入口会把这些差异抹平，于是“能从入口走到”被当成“结论可靠”，报告过于乐观。

本特性在 capa 中新增独立的调用上下文分析子系统（纯 Python 标准库，不依赖任何后端），在规则匹配**之前**装配

**「函数 - 上下文 - 结论 - 置信度」表**（`capa/analysis/call_context.py` 的 `ContextTable`，列常量
`ContextTable.COLUMNS = ("function", "context", "conclusion", "confidence")`），并给出上下文缺失时的显式降级。

全部为新增文件，不修改既有 capa 代码：

- `capa/analysis/call_context.py`：数据模型、装配算法、置信度与结论判定、表格序列化、提取器适配；
- `capa/analysis/__init__.py`：公开接口导出；
- `tests/test_call_context.py`：四个边界逐条覆盖 + 性能门槛测试；
- `scripts/show_call_context_table.py`：演示图、中文表格、证据行与边界自检；
- `scripts/bench_call_context.py`：1 万函数装配性能基准。

## 表结构

每一行是一个 `ContextRow`，对应“某个函数的一个具体调用上下文”：

| 列 | 字段 | 内容 |
| --- | --- | --- |
| function | `row.function` / `row.function_label` | 函数标识（地址整数或符号名）与显示名 |
| context | `row.context` (`CallContext`) | `ctx-000000` 形式的上下文 ID、来源状态、深度、调用者、调用点、参数来源、返回值流向、是否在环上、证据原因 |
| conclusion | `row.conclusion` (`Conclusion`) | `reachable` / `conditional` / `unreachable` / `unknown` 与主因 |
| confidence | `row.confidence` (`Confidence`) | `[0,1]` 分数、`high/medium/low/none` 档位、扣分因子、是否降级 |

行号 `R000001` 与上下文 ID `ctx-000000` 都按装配顺序稳定分配。同一个函数有多个调用上下文时，
`table.rows_for(function_id)` 返回多行，上下文 ID、来源、结论与置信度可以各不相同。

## 数据模型

- `ParameterSource(kind, origin)`：参数来源。`SourceKind` 取值
  `entry_parameter`（入口参数）、`caller_parameter`（转发调用者参数）、`constant`（常量）、
  `call_result`（某次调用的返回值）、`global`、`local`、`unknown`（无法解析）。
  紧凑标签形如 `constant:const:42`、`entry_parameter:entry:config_main:config`、
  `call_result:call:produce-call`、`unknown:unknown:worker-unknown:p0`。
- `ReturnFlow(kind, target)`：返回值流向。`FlowKind` 取值
  `returned`、`forwarded_argument`（流向另一个调用点的参数，标签 `forwarded_argument(consume-call)`）、
  `stored_local` / `stored_global`（`stored_local(value)`）、`ignored`、`unknown`。
- `CallContextGraph(functions, edges, entries, sinks)`：后端无关输入。
  `FunctionNode(id, name, parameters, is_sink)` 声明函数与形参名（空元组即“入口无参数”）；
  `CallEdge(caller, callee, site, arguments, return_flows, target_hint)` 描述一个调用点，
  `callee=None` 表示无法解析的间接调用。
- `ContextStatus`：`root`（入口上下文）、`derived`（由已解析调用边派生）、`missing`（上下文缺失）。
- `VerdictStatus`：上下文感知结论。

## 装配算法（分析前执行，线性、无递归）

`assemble_context_table(graph)`（别名 `build_context_table`）在一次遍历中完成：

1. 归一化图：函数表、边列表、入口集合、sink 集合；自动补齐边端点的最小函数节点。
2. 建立调用邻接表；从入口做迭代 BFS，得到每个函数的最短深度与 BFS 父节点。
3. 迭代三色 DFS 检测环：标记属于环的函数与回边，环上上下文 `cyclic=True`。
4. 反向 BFS 计算“能否到达分析目标 sink”：遍历调用边，并把标注中的数据流链接
   （`forwarded_argument(<site>)` 与 `call_result:call:<site>`）还原成
   “产出函数 → 消费函数”的数据流边，一起传播。未提供任何 sink 时，退化为“是否从入口可达”。
5. 逐类生成行，每个上下文恰好一行：
   - 每个入口一个 `root` 行（入口形参映射为 `entry_parameter` 来源；无形参则来源列表为空）；
   - 每条调用边一个 `derived` 行；未解析目标生成 `missing` 行；边未显式给出的形参绑定
     补 `unknown` 来源，避免把缺失信息当成已知；
   - 既不是入口、也不是任何已解析调用目标的函数（孤儿函数）生成一个 `missing` 行。
6. 按统一策略计算置信度与结论，构造 `ContextTable`，记录装配耗时。

每个调用边只产生一行，不沿调用路径展开，因此同一函数的多上下文不会导致路径指数爆炸；
环由 visited/颜色状态终止，1 万函数规模下为 `O(V + E + 数据流链接)`。

表格默认 `phase="assembled"`；下游分析消费后调用 `table.mark_analyzed()` 置为 `"analyzed"`。

## 置信度与降级

| 情形 | 分数规则 | 档位 | 结论 |
| --- | --- | --- | --- |
| 完整 root/derived 上下文 | 基线 `0.95` | high | 连通且分数 ≥ 0.6 → `reachable` |
| 位于环上 | 基线减 `0.20` → `0.75` | medium | 强制 `conditional` |
| 每个未解析参数来源 / 返回流向 | 每个槽位减 `0.50` | 随扣分下降 | 连通但分数 < 0.6 → `conditional` |
| 结构上到不了 sink（上下文完整） | 保留上下文质量分（通常 `0.95`） | high | `unreachable`（高置信的结构性排除） |
| 上下文缺失（未解析调用 / 孤儿函数） | 固定 `0.20` | low，`degraded=True` | `unknown`，置信度上限 `0.20` |

档位阈值：`≥0.90 high`、`≥0.60 medium`、`≥0.10 low`、更低 `none`。

对同一个函数的多个上下文，`evaluate_function_context(table, fid)` 取**最弱上下文**的置信度与
最悲观结论作为聚合结果；`is_context_trustworthy(table, fid)` 供 capa 规则匹配后决定是否接受/降级该函数的能力命中。

## 边界覆盖（`tests/test_call_context.py`）

- 入口无参数：`test_entry_without_parameters_gets_empty_sources_and_high_confidence`
  （另含 `test_entry_with_parameters_records_entry_parameter_sources`）。
- 上下文循环：`test_context_cycle_is_finite_flagged_and_conditional`（a-b-c-a 三环 + 自环，
  6 个环上下文全部 `conditional/0.75`）与 `test_self_loop_cycle_does_not_expand_into_infinite_contexts`。
- 上下文缺失：`test_unresolved_call_target_becomes_missing_unknown_row`、
  `test_orphan_function_without_any_call_context_is_degraded`、`test_every_missing_row_is_capped_at_low_confidence`。
- 同一函数多上下文：`test_same_function_has_distinct_contexts_sources_and_confidence`
  （`worker` 三行：常量 `0.95`、入口参数转发 `0.95`、全未知 `0.00`/`conditional`），
  以及 `test_entry_that_is_also_called_has_root_and_derived_contexts`。
- 来源/流向传播与 sink 判定：`test_parameter_sources_and_return_flows_are_modeled_across_calls`、
  `test_sink_connectivity_separates_reachable_from_structurally_unreachable`。
- 表结构与“分析前装配”顺序：`test_table_declares_function_context_conclusion_confidence_columns`、
  `test_table_is_assembled_before_rule_analysis`。
- 序列化：`test_table_markdown_json_csv_and_summary_are_consistent`。
- 提取器适配：`test_graph_from_extractor_adapts_duck_typed_call_edges`、
  `test_graph_from_extractor_without_call_edges_degrades_conservatively`。
- 性能门槛：`test_assembly_of_10000_functions_stays_within_800_ms`。

## 性能

门槛：1 万个函数的上下文装配不超过 800 ms。在本容器（并行任务负载下）实测：

- pytest 性能用例单次装配 10,000 函数 / 9,999 边：约 **71 ms**（断言阈值 800 ms）；
- `scripts/bench_call_context.py --runs 5`：min 约 **62 ms**、median 约 **65 ms**、max 约 **76 ms**；
  在更慢的解释器/高负载下单次也约 327 ms，仍低于门槛。

复现：

```bash
HOME=/home/dev python3 -m pytest tests/test_call_context.py -q
HOME=/home/dev python3 scripts/bench_call_context.py --functions 10000 --runs 5
HOME=/home/dev python3 scripts/show_call_context_table.py
```

> 说明：仓库的 `tests/conftest.py` 会导入完整 fixtures 与 capa 运行时依赖
> （`ahocorasick`、`networkx`、`vivisect` 等），请使用装有 capa 依赖的系统 Python
> （`HOME=/home/dev python3`，其用户站点包含全部依赖）运行 pytest；
> 两个脚本与核心模块仅依赖标准库，任意 Python 3.10+ 均可直接运行。

## 作为库使用

```python
from capa.analysis import (
    CallContextGraph, FunctionNode, CallEdge, ParameterSource, ReturnFlow,
    assemble_context_table, evaluate_function_context, is_context_trustworthy,
)

graph = CallContextGraph(
    functions=[FunctionNode(id=0x1000, name="main", parameters=("argc",)),
               FunctionNode(id=0x2000, name="worker", parameters=("p0",))],
    edges=[CallEdge(caller=0x1000, callee=0x2000, site="0x1010",
                    arguments=(ParameterSource.constant(42),),
                    return_flows=(ReturnFlow.returned(),))],
    entries=[0x1000],
    sinks=[0x3000],  # 可选：结论评估的目标函数/敏感 API
)
table = assemble_context_table(graph)          # 必须在规则匹配之前
print(table.to_markdown())                      # 中文表头: table.to_markdown(ContextTable.CHINESE_COLUMNS)
print(table.to_json())

evaluation = evaluate_function_context(table, 0x2000)
if not is_context_trustworthy(table, 0x2000):
    # 下游 capa 匹配到该函数的能力命中时，据此降级/标注，而不是直接采信。
    ...
```

## 与 capa 分析流程的衔接

推荐在 `capa.capabilities.static.find_static_capabilities` 遍历函数、调用规则匹配之前装配表格：

1. 用 `capa.analysis.graph_from_extractor(extractor)` 从 `StaticFeatureExtractor` 取函数节点；
   后端若提供鸭子类型的 `get_entry_points()` 与 `extract_call_edges(function_handle)`
   （边对象含 `callee/target`、`site/call_site`、`arguments/parameter_sources`、
   `return_flows/return_value_flows`），适配器会自动转换为 `CallContextGraph`。
   没有调用边数据的后端只产出函数节点，装配器会把无上下文函数保守降级为 `missing/unknown`，
   不影响既有规则与工作流。
2. `table = assemble_context_table(graph)`，在任何 `ruleset.match(...)` 之前完成。
3. 匹配产出 `Capabilities.matches` 后，对每个命中函数调用
   `evaluate_function_context(table, address)`：`unknown/conditional` 或最低置信度低于阈值的
   上下文，可在渲染/结果文档中附加置信度与降级原因，或在 `prune` 模式下裁剪
   `unreachable` 行对应的函数结论。

本特性与既有的基于调用图可达性的裁剪（`capa.analysis.reachability` 风格的「函数-可达性-调用边」
索引）互补：可达性回答“是否存在调用路径”，上下文表进一步回答“在哪个调用上下文里、参数从哪来、
返回值流向哪、结论有多可信、上下文缺失时如何降级”。

## 后端接入备注

参数来源与返回值流向的精确标注来自轻量过程内数据流/调用点分析；在后端尚未提供这些注解时，
装配器把缺失的形参绑定记为 `unknown` 并按策略扣分，这正是“上下文缺失降级”的一部分：
表格不会把没有证据的来源当作已知，也不会给出未经上下文校正的乐观结论。
