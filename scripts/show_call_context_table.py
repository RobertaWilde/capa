#!/usr/bin/env python3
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

"""Demonstrate the function-context-conclusion-confidence table.

Builds a small synthetic call graph that covers every required boundary:

* an entry point with no parameters (``start``),
* a context cycle / recursion (``cyc_a`` self-loop, ``cyc_b`` self-loop),
* missing context (an unresolved indirect call ``ghost_api`` and an orphan
  function ``orphan`` with no call site),
* one function with multiple contexts (``worker`` called three ways),
* parameter-source and return-value-flow propagation
  (``produce`` return -> ``consume`` argument).

The script prints the assembled table, per-row evidence, the boundary
self-checks, and the summary.  It exits non-zero if any self-check fails.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from capa.analysis import (  # noqa: E402
    CallEdge,
    ReturnFlow,
    FunctionNode,
    ContextStatus,
    VerdictStatus,
    ParameterSource,
    CallContextGraph,
    assemble_context_table,
)
from capa.analysis.call_context import ContextTable  # noqa: E402


def build_demo_graph() -> CallContextGraph:
    """Construct the demonstration graph described in the module docstring."""
    return CallContextGraph(
        functions=[
            FunctionNode(id="start", name="start", parameters=()),
            FunctionNode(id="config_main", name="config_main", parameters=("config",)),
            FunctionNode(id="cyc_a", name="cyc_a"),
            FunctionNode(id="cyc_b", name="cyc_b"),
            FunctionNode(id="worker", name="worker", parameters=("p0",)),
            FunctionNode(id="produce", name="produce"),
            FunctionNode(id="consume", name="consume"),
            FunctionNode(id="worker_sink", name="worker_sink"),
            FunctionNode(id="cycle_sink", name="cycle_sink"),
            FunctionNode(id="orphan", name="orphan", parameters=("buf",)),
        ],
        edges=[
            # worker context 1: constant argument, return used by caller.
            CallEdge(
                caller="config_main",
                callee="worker",
                site="cfg-const",
                arguments=(ParameterSource.constant(42),),
                return_flows=(ReturnFlow.returned(),),
            ),
            # worker context 2: entry parameter forwarded from config_main.
            CallEdge(
                caller="config_main",
                callee="worker",
                site="cfg-entry",
                arguments=(ParameterSource.entry_parameter("config_main", 0, "config"),),
                return_flows=(ReturnFlow.returned(),),
            ),
            # worker context 3: unresolved argument source and return flow.
            CallEdge(
                caller="start",
                callee="worker",
                site="start-unknown",
                arguments=(ParameterSource.unknown("unknown:worker-unknown:p0"),),
                return_flows=(ReturnFlow.unknown(),),
            ),
            # worker reaches the modeled sink through a normal call.
            CallEdge(
                caller="worker",
                callee="worker_sink",
                site="worker-sink",
                return_flows=(ReturnFlow.ignored(),),
            ),
            # cyc_a participates in a self cycle and reaches cycle_sink.
            CallEdge(
                caller="cyc_a",
                callee="cyc_a",
                site="cyc-a-self",
                return_flows=(ReturnFlow.ignored(), ReturnFlow.ignored()),
            ),
            CallEdge(
                caller="cyc_a",
                callee="cycle_sink",
                site="cyc-a-to-sink",
                return_flows=(ReturnFlow.ignored(),),
            ),
            # cyc_b is itself a sink and a self-recursive context.
            CallEdge(
                caller="cyc_b",
                callee="cyc_b",
                site="cyc-b-self",
                return_flows=(ReturnFlow.ignored(),),
            ),
            # Data-flow chain: produce's return is forwarded into consume.
            # This chain has no path to a modeled sink, so both rows are
            # structurally unreachable with high confidence.
            CallEdge(
                caller="start",
                callee="produce",
                site="produce-call",
                return_flows=(ReturnFlow.forwarded_argument("consume-call"),),
            ),
            CallEdge(
                caller="start",
                callee="consume",
                site="consume-call",
                arguments=(ParameterSource.call_result("produce-call"),),
                return_flows=(ReturnFlow.stored_local("value"),),
            ),
            # Unresolved indirect call that may target the ghost_api sink.
            CallEdge(
                caller="start",
                callee=None,
                site="indirect-ghost",
                target_hint="ghost_api",
            ),
        ],
        entries=["start", "config_main"],
        sinks=["worker_sink", "cycle_sink", "ghost_api", "cyc_b"],
        name="call-context-demo",
    )


def run_boundary_self_checks(table: ContextTable) -> list[tuple[str, bool, str]]:
    """Return ``(name, passed, detail)`` for each required boundary case."""
    checks: list[tuple[str, bool, str]] = []

    # Boundary 1: entry with no parameters.
    start_rows = table.rows_for("start")
    start_root = next((row for row in start_rows if row.context.status is ContextStatus.ROOT), None)
    no_params = start_root is not None and start_root.context.parameter_sources == ()
    checks.append((
        "入口无参数: root 上下文参数来源为空且不报错",
        no_params,
        f"start root sources={start_root.context.source_labels if start_root else None}",
    ))

    # Boundary 2: context cycle terminates, is flagged, and is discounted.
    cyclic_rows = [row for row in table.rows if row.context.cyclic]
    cyclic_ok = (
        bool(cyclic_rows)
        and all(row.conclusion.verdict is VerdictStatus.CONDITIONAL for row in cyclic_rows)
        and all(row.confidence.score < 0.9 for row in cyclic_rows)
    )
    checks.append((
        "上下文循环: 有限装配、标记 cyclic、结论 conditional、置信度打折",
        cyclic_ok,
        f"cyclic rows={len(cyclic_rows)} scores={[row.confidence.score for row in cyclic_rows]}",
    ))

    # Boundary 3: missing context degrades to unknown with confidence <= 0.20.
    missing_rows = [row for row in table.rows if row.context.status is ContextStatus.MISSING]
    missing_ok = bool(missing_rows) and all(
        row.conclusion.verdict is VerdictStatus.UNKNOWN and row.confidence.score <= 0.20 for row in missing_rows
    )
    checks.append((
        "上下文缺失: 降级为 unknown 且置信度 <= 0.20",
        missing_ok,
        f"missing rows={[(row.function, row.confidence.score) for row in missing_rows]}",
    ))

    # Boundary 4: the same function has multiple contexts with distinct models.
    worker_rows = table.rows_for("worker")
    worker_ok = (
        len(worker_rows) == 3
        and len({row.context.context_id for row in worker_rows}) == 3
        and [row.confidence.score for row in worker_rows] == [0.95, 0.95, 0.0]
    )
    checks.append((
        "同一函数多上下文: worker 产生 3 行，来源/结论/置信度各异",
        worker_ok,
        (
            f"worker rows={len(worker_rows)} "
            f"sources={[row.context.source_labels[0] if row.context.source_labels else '-' for row in worker_rows]}"
        ),
    ))

    # Cross-cutting: return-value flow and parameter-source propagation.
    produce = table.rows_for("produce")[0]
    consume = table.rows_for("consume")[0]
    flow_ok = (
        produce.context.flow_labels == ("forwarded_argument(consume-call)",)
        and consume.context.source_labels == ("call_result:call:produce-call",)
        and consume.context.flow_labels == ("stored_local(value)",)
    )
    checks.append((
        "返回值流向: produce 返回值 -> consume 参数 (call_result)",
        flow_ok,
        f"produce flows={produce.context.flow_labels} consume sources={consume.context.source_labels}",
    ))

    return checks


def main() -> int:
    graph = build_demo_graph()
    table = assemble_context_table(graph)
    table.mark_analyzed()

    print("== 函数-上下文-结论-置信度 表（分析前已完成上下文装配） ==")
    print(table.to_markdown(headers=ContextTable.CHINESE_COLUMNS))
    print()
    print("== 每行证据 ==")
    for line in table.evidence_lines():
        print(line)
    print()

    checks = run_boundary_self_checks(table)
    print("== 边界自检 ==")
    all_passed = True
    for name, passed, detail in checks:
        all_passed = all_passed and passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        if not passed:
            print(f"    detail: {detail}")
    print()
    print("summary:", json.dumps(table.summary(), ensure_ascii=False))
    print(f"assembly: {table.assembly_ms:.3f} ms for {table.function_count} functions")

    if all_passed:
        print("\nAll boundary checks passed.")
        return 0
    print("\nBoundary self-checks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
