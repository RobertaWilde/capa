# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the call-context table (function - context - conclusion - confidence).

Covers the required boundary cases one by one:

* entry point with no parameters,
* cycles in the context/call graph,
* missing context (unresolved calls and orphan functions),
* one function appearing under multiple contexts,

plus parameter-source / return-flow propagation, confidence degradation,
table serialization, the extractor adapter, and the 10k-function / 800 ms
assembly budget.
"""

from __future__ import annotations

import sys
import json
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow running via the console pytest script
    sys.path.insert(0, str(REPO_ROOT))

from capa.analysis import (  # noqa: E402
    CallEdge,
    ReturnFlow,
    SourceKind,
    FunctionNode,
    ContextStatus,
    VerdictStatus,
    ConfidenceLevel,
    ParameterSource,
    CallContextGraph,
    confidence_level_for,
    graph_from_extractor,
    assemble_context_table,
    assemble_before_analysis,
)
from capa.analysis.call_context import ASSEMBLY_BUDGET_MS, ContextTable  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture graphs
# ---------------------------------------------------------------------------


def multi_context_graph() -> CallContextGraph:
    """``worker`` is invoked three times with different provenance."""
    return CallContextGraph(
        functions=[
            FunctionNode(id="driver", name="driver", parameters=("input",)),
            FunctionNode(id="worker", name="worker", parameters=("arg",)),
            FunctionNode(id="worker_sink", name="worker_sink"),
        ],
        edges=[
            CallEdge(
                caller="driver",
                callee="worker",
                site="call-constant",
                arguments=(ParameterSource.constant(42),),
                return_flows=(ReturnFlow.returned(),),
            ),
            CallEdge(
                caller="driver",
                callee="worker",
                site="call-entry-param",
                arguments=(ParameterSource.entry_parameter("driver", 0, "input"),),
                return_flows=(ReturnFlow.returned(),),
            ),
            CallEdge(
                caller="driver",
                callee="worker",
                site="call-unknown",
                arguments=(ParameterSource.unknown("unknown:worker-unknown:p0"),),
                return_flows=(ReturnFlow.unknown(),),
            ),
            CallEdge(
                caller="worker",
                callee="worker_sink",
                site="worker-to-sink",
                return_flows=(ReturnFlow.ignored(),),
            ),
        ],
        entries=["driver"],
        sinks=["worker_sink"],
        name="multi-context",
    )


def cycle_graph() -> CallContextGraph:
    """a -> b -> c -> a cycle, plus c -> d and a self-loop on ``loop``."""
    return CallContextGraph(
        functions=[
            FunctionNode(id="a", name="cyc_a"),
            FunctionNode(id="b", name="cyc_b"),
            FunctionNode(id="c", name="cyc_c"),
            FunctionNode(id="d", name="cycle_sink"),
            FunctionNode(id="loop", name="self_loop"),
        ],
        edges=[
            CallEdge(caller="a", callee="b", site="a-b"),
            CallEdge(caller="b", callee="c", site="b-c"),
            CallEdge(caller="c", callee="a", site="c-a"),
            CallEdge(caller="c", callee="d", site="c-d"),
            CallEdge(caller="loop", callee="loop", site="loop-self", return_flows=(ReturnFlow.ignored(),)),
        ],
        entries=["a", "loop"],
        sinks=["d"],
        name="cycles",
    )


def missing_context_graph() -> CallContextGraph:
    return CallContextGraph(
        functions=[
            FunctionNode(id="main", name="main"),
            FunctionNode(id="orphan", name="orphan", parameters=("buf",)),
            FunctionNode(id="lonely", name="lonely"),
        ],
        edges=[
            CallEdge(
                caller="main",
                callee=None,
                site="call-indirect-1",
                target_hint="ghost_api",
            ),
        ],
        entries=["main"],
        sinks=["ghost_api"],
        name="missing",
    )


def data_flow_graph() -> CallContextGraph:
    """Return-flow chains, one reaching a sink and one structurally dead."""
    return CallContextGraph(
        functions=[
            FunctionNode(id="root", name="root"),
            FunctionNode(id="produce", name="produce"),
            FunctionNode(id="consume", name="consume"),
            FunctionNode(id="dead_produce", name="dead_produce"),
            FunctionNode(id="dead_consume", name="dead_consume"),
            FunctionNode(id="sink_op", name="sink_op"),
        ],
        edges=[
            CallEdge(
                caller="root",
                callee="produce",
                site="produce-call",
                return_flows=(ReturnFlow.forwarded_argument("consume-call"),),
            ),
            CallEdge(
                caller="root",
                callee="consume",
                site="consume-call",
                arguments=(ParameterSource.call_result("produce-call"),),
                return_flows=(ReturnFlow.stored_local("value"),),
            ),
            CallEdge(
                caller="consume",
                callee="sink_op",
                site="consume-to-sink",
                return_flows=(ReturnFlow.ignored(),),
            ),
            CallEdge(
                caller="root",
                callee="dead_produce",
                site="dead-produce-call",
                return_flows=(ReturnFlow.forwarded_argument("dead-consume-call"),),
            ),
            CallEdge(
                caller="root",
                callee="dead_consume",
                site="dead-consume-call",
                arguments=(ParameterSource.call_result("dead-produce-call"),),
                return_flows=(ReturnFlow.stored_local("value"),),
            ),
        ],
        entries=["root"],
        sinks=["sink_op"],
        name="data-flow",
    )


# ---------------------------------------------------------------------------
# Structural contract: the four-column table assembled before analysis
# ---------------------------------------------------------------------------


def test_table_declares_function_context_conclusion_confidence_columns():
    table = assemble_context_table(multi_context_graph())

    assert ContextTable.COLUMNS == ("function", "context", "conclusion", "confidence")
    assert table.CHINESE_COLUMNS == ("函数", "上下文", "结论", "置信度")
    assert len(table) == len(table.rows)

    for row in table.rows:
        function, context, conclusion, confidence = row.column_values()
        assert isinstance(function, str) and function
        assert isinstance(context, str) and context.startswith("ctx-")
        assert conclusion in {status.value for status in VerdictStatus}
        assert isinstance(confidence, str)
        assert 0.0 <= row.confidence.score <= 1.0
        assert row.context.context_id == context
        assert row.conclusion.verdict.value == conclusion
        assert f"{row.confidence.score:.3f}" == confidence


def test_table_is_assembled_before_rule_analysis():
    stages: list[tuple[str, str]] = []
    graph = multi_context_graph()

    # The mandatory pre-analysis assembly step.
    table = assemble_before_analysis(graph)
    stages.append(("assemble-context-table", table.phase))
    assert table.phase == "assembled"
    assert len(table.rows) >= 4

    # A stub capa rule-matching phase consumes the table and its confidence.
    hits = {"worker": "example/rule"}
    decisions: dict[str, tuple[str, float, str]] = {}
    for function_id in hits:
        evaluation = table.evaluate_function(function_id)
        decision = "accept" if evaluation.trustworthy else "downgrade"
        decisions[function_id] = (decision, evaluation.min_confidence, evaluation.weakest_verdict.value)
    stages.append(("match-rules-with-context", decisions["worker"][0]))

    table.mark_analyzed()
    stages.append(("analysis-complete", table.phase))

    assert stages[0] == ("assemble-context-table", "assembled")
    assert stages[1][0] == "match-rules-with-context"
    assert decisions["worker"][0] == "downgrade"
    assert decisions["worker"][1] == 0.0
    assert decisions["worker"][2] == VerdictStatus.CONDITIONAL.value
    assert stages[-1] == ("analysis-complete", "analyzed")


# ---------------------------------------------------------------------------
# Boundary 1: entry point with no parameters
# ---------------------------------------------------------------------------


def test_entry_without_parameters_gets_empty_sources_and_high_confidence():
    graph = CallContextGraph(
        functions=[
            FunctionNode(id="start", name="start", parameters=()),
            FunctionNode(id="worker", name="worker"),
        ],
        edges=[
            CallEdge(caller="start", callee="worker", site="start-call-worker", return_flows=(ReturnFlow.ignored(),))
        ],
        entries=["start"],
    )

    table = assemble_context_table(graph)
    entry_rows = table.rows_for("start")
    assert len(entry_rows) == 1
    entry = entry_rows[0]

    assert entry.context.status is ContextStatus.ROOT
    assert entry.context.call_site == "<entry>"
    assert entry.context.parameter_sources == ()
    assert entry.context.unresolved_parameters == 0
    assert entry.confidence.score == 0.95
    assert entry.confidence.level is ConfidenceLevel.HIGH
    assert entry.conclusion.verdict is VerdictStatus.REACHABLE


def test_entry_with_parameters_records_entry_parameter_sources():
    graph = CallContextGraph(
        functions=[FunctionNode(id="config_main", name="config_main", parameters=("config", "argc"))],
        edges=[],
        entries=["config_main"],
    )

    table = assemble_context_table(graph)
    entry = table.rows_for("config_main")[0]
    assert entry.context.source_labels == (
        "entry_parameter:entry:config_main:config",
        "entry_parameter:entry:config_main:argc",
    )
    assert entry.confidence.score == 0.95


# ---------------------------------------------------------------------------
# Boundary 2: context cycles terminate and are marked / discounted
# ---------------------------------------------------------------------------


def test_context_cycle_is_finite_flagged_and_conditional():
    table = assemble_context_table(cycle_graph())

    # The assembly returned at all; every cycle row is explicitly marked.
    cyclic_rows = [row for row in table.rows if row.context.cyclic]
    # a's root row + the three edges closing the a-b-c-a cycle, plus the
    # self-loop entry ``loop`` root row and its self-call edge: 6 contexts.
    assert len(cyclic_rows) == 6
    for row in cyclic_rows:
        assert row.conclusion.verdict is VerdictStatus.CONDITIONAL
        assert row.confidence.score == 0.75
        assert row.confidence.level is ConfidenceLevel.MEDIUM
        assert "cyclic_context" in row.context.reasons

    # The sink reached from the cycle is a normal high-confidence row.
    sink_rows = table.rows_for("d")
    assert len(sink_rows) == 1
    assert sink_rows[0].context.cyclic is False
    assert sink_rows[0].conclusion.verdict is VerdictStatus.REACHABLE
    assert sink_rows[0].confidence.score == 0.95

    summary = table.summary()
    assert summary["cyclic_contexts"] == 6
    assert summary["within_budget"] is True


def test_self_loop_cycle_does_not_expand_into_infinite_contexts():
    graph = CallContextGraph(
        functions=[FunctionNode(id="rec", name="rec")],
        edges=[CallEdge(caller="rec", callee="rec", site="rec-rec")],
        entries=["rec"],
    )
    table = assemble_context_table(graph)
    # Root context plus the single self-call context; no path explosion.
    assert len(table.rows_for("rec")) == 2
    assert all(row.context.cyclic for row in table.rows_for("rec"))


# ---------------------------------------------------------------------------
# Boundary 3: missing context degrades to unknown / low confidence
# ---------------------------------------------------------------------------


def test_unresolved_call_target_becomes_missing_unknown_row():
    table = assemble_context_table(missing_context_graph())
    ghost_rows = [row for row in table.rows if row.function == "ghost_api"]
    assert len(ghost_rows) == 1
    row = ghost_rows[0]

    assert row.context.status is ContextStatus.MISSING
    assert row.conclusion.verdict is VerdictStatus.UNKNOWN
    assert row.confidence.score <= 0.20
    assert row.confidence.level is ConfidenceLevel.LOW
    assert row.confidence.degraded is True
    assert "context_missing" in row.context.reasons
    assert "unresolved_call_target" in row.context.reasons


def test_orphan_function_without_any_call_context_is_degraded():
    table = assemble_context_table(missing_context_graph())
    orphan_rows = table.rows_for("orphan")
    assert len(orphan_rows) == 1
    row = orphan_rows[0]

    assert row.context.status is ContextStatus.MISSING
    assert row.conclusion.verdict is VerdictStatus.UNKNOWN
    assert row.confidence.score == 0.20
    assert row.context.call_site == "<no-call-site>"
    assert len(row.context.parameter_sources) == 1
    assert row.context.parameter_sources[0].kind is SourceKind.UNKNOWN
    assert "missing:orphan" in row.context.parameter_sources[0].origin
    assert "context_missing" in row.context.reasons

    lonely = table.rows_for("lonely")[0]
    assert lonely.context.status is ContextStatus.MISSING
    assert lonely.context.parameter_sources == ()
    assert lonely.conclusion.verdict is VerdictStatus.UNKNOWN


def test_every_missing_row_is_capped_at_low_confidence():
    table = assemble_context_table(missing_context_graph())
    missing_rows = [row for row in table.rows if row.context.status is ContextStatus.MISSING]
    assert missing_rows
    for row in missing_rows:
        assert row.conclusion.verdict is VerdictStatus.UNKNOWN
        assert row.confidence.score <= 0.20
        assert row.confidence.level in (ConfidenceLevel.LOW, ConfidenceLevel.NONE)


# ---------------------------------------------------------------------------
# Boundary 4: the same function under multiple contexts
# ---------------------------------------------------------------------------


def test_same_function_has_distinct_contexts_sources_and_confidence():
    table = assemble_context_table(multi_context_graph())
    worker_rows = table.rows_for("worker")

    assert len(worker_rows) == 3
    assert len({row.context.context_id for row in worker_rows}) == 3

    labels = [row.context.source_labels[0] for row in worker_rows]
    assert labels == [
        "constant:const:42",
        "entry_parameter:entry:driver:input",
        "unknown:unknown:worker-unknown:p0",
    ]
    assert [row.confidence.score for row in worker_rows] == [0.95, 0.95, 0.0]
    assert [row.conclusion.verdict for row in worker_rows] == [
        VerdictStatus.REACHABLE,
        VerdictStatus.REACHABLE,
        VerdictStatus.CONDITIONAL,
    ]
    assert [row.context.return_flows[0].format() for row in worker_rows[:2]] == ["returned", "returned"]
    assert worker_rows[2].context.unresolved_parameters == 1
    assert worker_rows[2].context.unresolved_flows == 1

    evaluation = table.evaluate_function("worker")
    assert evaluation.context_count == 3
    assert evaluation.min_confidence == 0.0
    assert evaluation.weakest_verdict is VerdictStatus.CONDITIONAL
    assert evaluation.trustworthy is False


def test_entry_that_is_also_called_has_root_and_derived_contexts():
    graph = CallContextGraph(
        functions=[FunctionNode(id="recursive_main", name="main")],
        edges=[CallEdge(caller="recursive_main", callee="recursive_main", site="main-recurses")],
        entries=["recursive_main"],
    )
    table = assemble_context_table(graph)
    rows = table.rows_for("recursive_main")
    assert len(rows) == 2
    assert {row.context.status for row in rows} == {ContextStatus.ROOT, ContextStatus.DERIVED}


# ---------------------------------------------------------------------------
# Parameter source / return value flow modeling
# ---------------------------------------------------------------------------


def test_parameter_sources_and_return_flows_are_modeled_across_calls():
    table = assemble_context_table(data_flow_graph())

    produce = table.rows_for("produce")[0]
    consume = table.rows_for("consume")[0]

    assert produce.context.flow_labels == ("forwarded_argument(consume-call)",)
    assert consume.context.source_labels == ("call_result:call:produce-call",)
    assert consume.context.flow_labels == ("stored_local(value)",)

    # The cross-call provenance references the same call-site identifiers.
    assert produce.context.return_flows[0].target == "consume-call"
    assert consume.context.parameter_sources[0].origin == "call:produce-call"


def test_sink_connectivity_separates_reachable_from_structurally_unreachable():
    table = assemble_context_table(data_flow_graph())

    unreachable = {row.function for row in table.by_verdict(VerdictStatus.UNREACHABLE)}
    assert unreachable == {"dead_produce", "dead_consume"}

    for function_id in ("root", "produce", "consume", "sink_op"):
        rows = table.rows_for(function_id)
        assert rows and all(row.conclusion.verdict is not VerdictStatus.UNREACHABLE for row in rows)

    sink_row = table.rows_for("sink_op")[0]
    assert sink_row.context.reaches_sink is True
    assert sink_row.conclusion.verdict is VerdictStatus.REACHABLE

    # The produce -> consume data-flow link propagates sink connectivity even
    # though produce itself makes no outgoing call.
    produce_row = table.rows_for("produce")[0]
    assert produce_row.context.reaches_sink is True
    assert produce_row.conclusion.verdict is VerdictStatus.REACHABLE

    dead = table.rows_for("dead_consume")[0]
    assert dead.context.reaches_sink is False
    assert dead.conclusion.reason == "no_path_to_sink"
    assert dead.confidence.score == 0.95  # structural absence is high-confidence


def test_confidence_band_thresholds_are_stable():
    assert confidence_level_for(0.95) is ConfidenceLevel.HIGH
    assert confidence_level_for(0.90) is ConfidenceLevel.HIGH
    assert confidence_level_for(0.75) is ConfidenceLevel.MEDIUM
    assert confidence_level_for(0.60) is ConfidenceLevel.MEDIUM
    assert confidence_level_for(0.20) is ConfidenceLevel.LOW
    assert confidence_level_for(0.05) is ConfidenceLevel.NONE
    assert confidence_level_for(0.0) is ConfidenceLevel.NONE


# ---------------------------------------------------------------------------
# Table output formats
# ---------------------------------------------------------------------------


def test_table_markdown_json_csv_and_summary_are_consistent():
    table = assemble_context_table(multi_context_graph())

    markdown = table.to_markdown()
    assert "| function | context | conclusion | confidence |" in markdown
    assert "| --- | --- | --- | --- |" in markdown
    assert "worker" in markdown and "ctx-00000" in markdown

    chinese = table.to_markdown(headers=ContextTable.CHINESE_COLUMNS)
    assert "| 函数 | 上下文 | 结论 | 置信度 |" in chinese

    records = json.loads(table.to_json())
    assert len(records) == len(table.rows)
    assert {"row_id", "function", "context", "conclusion", "confidence"} <= records[0].keys()

    csv_text = table.to_csv()
    assert csv_text.splitlines()[0] == "row_id,function,context,conclusion,confidence"
    assert "worker" in csv_text

    summary = table.summary()
    assert summary["rows"] == len(table.rows)
    assert sum(summary["verdicts"].values()) == len(table.rows)
    assert sum(summary["bands"].values()) == len(table.rows)
    assert sum(summary["context_status"].values()) == len(table.rows)
    assert summary["assembly_ms"] >= 0.0

    evidence = "\n".join(table.evidence_lines())
    assert "reasons:" in evidence
    assert "constant:const:42" in evidence


# ---------------------------------------------------------------------------
# Extractor adapter (duck-typed call-edge provider)
# ---------------------------------------------------------------------------


class _FakeHandle:
    def __init__(self, address: int) -> None:
        self.address = address


class _FakeEdge:
    def __init__(self, callee, site, arguments=(), return_flows=()) -> None:
        self.callee = callee
        self.site = site
        self.arguments = arguments
        self.return_flows = return_flows


class _FakeExtractor:
    def __init__(self) -> None:
        self.handles = [_FakeHandle(0x1000), _FakeHandle(0x2000)]

    def get_functions(self):
        return iter(self.handles)

    def get_function_name(self, address) -> str:
        return {0x1000: "main", 0x2000: "worker"}[int(address)]

    def get_entry_points(self):
        return [0x1000]

    def extract_call_edges(self, function_handle):
        if int(function_handle.address) == 0x1000:
            return [
                _FakeEdge(0x2000, "0x1010", (ParameterSource.constant(1),), (ReturnFlow.ignored(),)),
                _FakeEdge(None, "0x1020"),
            ]
        return []


def test_graph_from_extractor_adapts_duck_typed_call_edges():
    graph = graph_from_extractor(_FakeExtractor())

    assert {node.id for node in graph.functions if isinstance(node, FunctionNode)} == {0x1000, 0x2000}
    assert graph.entries == [0x1000]
    assert len(graph.edges) == 2
    assert graph.edges[0].callee == 0x2000
    assert graph.edges[0].arguments[0].kind is SourceKind.CONSTANT

    table = assemble_context_table(graph)
    worker_rows = table.rows_for(0x2000)
    assert len(worker_rows) == 1
    assert worker_rows[0].context.parameter_sources[0].format() == "constant:const:1"

    missing = [row for row in table.rows if row.context.status is ContextStatus.MISSING]
    assert len(missing) == 1
    assert missing[0].conclusion.verdict is VerdictStatus.UNKNOWN


def test_graph_from_extractor_without_call_edges_degrades_conservatively():
    class _BareExtractor:
        def get_functions(self):
            return iter([_FakeHandle(0x401000)])

        def get_function_name(self, address) -> str:
            return "lonely_backend_function"

    graph = graph_from_extractor(_BareExtractor())
    table = assemble_context_table(graph)
    row = table.rows_for(0x401000)[0]
    assert row.context.status is ContextStatus.MISSING
    assert row.conclusion.verdict is VerdictStatus.UNKNOWN


# ---------------------------------------------------------------------------
# Performance gate: 10k functions assembly <= 800 ms
# ---------------------------------------------------------------------------


def test_assembly_of_10000_functions_stays_within_800_ms():
    function_count = 10_000
    nodes = [FunctionNode(id=f"f{index}", name=f"f{index}", parameters=("p0",)) for index in range(function_count)]
    edges = [
        CallEdge(
            caller=f"f{index}",
            callee=f"f{index + 1}",
            site=f"call-{index}",
            arguments=(ParameterSource.constant(index),),
            return_flows=(ReturnFlow.returned(),),
        )
        for index in range(function_count - 1)
    ]
    graph = CallContextGraph(functions=nodes, edges=edges, entries=["f0"], name="perf-chain")

    started = time.perf_counter()
    table = assemble_context_table(graph)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # One root context for f0 plus one context per call edge: 10k rows total.
    assert len(table) == function_count
    assert table.summary()["functions"] == function_count
    assert elapsed_ms <= ASSEMBLY_BUDGET_MS, (
        f"context assembly for {function_count} functions took {elapsed_ms:.1f} ms, "
        f"exceeding the {ASSEMBLY_BUDGET_MS:.0f} ms budget"
    )
    assert table.summary()["assembly_ms"] <= ASSEMBLY_BUDGET_MS
