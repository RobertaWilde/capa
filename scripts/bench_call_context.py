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

"""Benchmark call-context table assembly at the 10k-function scale.

The performance contract is that assembling the
``function - context - conclusion - confidence`` table for 10,000 functions
takes no more than 800 ms.  The benchmark builds a linear call chain with
rich parameter-source / return-flow annotations (one context per edge plus
the entry root) and times :func:`assemble_context_table` over several runs.

Examples:

    python3 scripts/bench_call_context.py
    python3 scripts/bench_call_context.py --functions 10000 --runs 5 --limit-ms 800
"""

from __future__ import annotations

import sys
import time
import argparse
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from capa.analysis import (  # noqa: E402
    CallEdge,
    ReturnFlow,
    FunctionNode,
    ParameterSource,
    CallContextGraph,
    assemble_context_table,
)
from capa.analysis.call_context import ASSEMBLY_BUDGET_MS  # noqa: E402


def build_chain_graph(function_count: int) -> CallContextGraph:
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
    return CallContextGraph(functions=nodes, edges=edges, entries=["f0"], name=f"chain-{function_count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functions", type=int, default=10_000, help="number of functions (default: 10000)")
    parser.add_argument("--runs", type=int, default=5, help="number of timed assembly runs (default: 5)")
    parser.add_argument(
        "--limit-ms",
        type=float,
        default=ASSEMBLY_BUDGET_MS,
        help=f"assembly budget in milliseconds (default: {ASSEMBLY_BUDGET_MS:.0f})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    graph = build_chain_graph(args.functions)

    # One untimed warm-up so import/cache effects do not dominate the first
    # measured run; the timed region is exactly the assembly call.
    warmup = assemble_context_table(graph)
    assert len(warmup.rows) == args.functions

    timings_ms: list[float] = []
    row_counts: list[int] = []
    for _ in range(args.runs):
        started = time.perf_counter()
        table = assemble_context_table(graph)
        timings_ms.append((time.perf_counter() - started) * 1000.0)
        row_counts.append(len(table.rows))

    print(f"functions={args.functions} edges={args.functions - 1} runs={args.runs}")
    for index, elapsed in enumerate(timings_ms, start=1):
        print(f"  run {index}: {elapsed:8.2f} ms")
    print(
        f"min={min(timings_ms):.2f} ms  median={statistics.median(timings_ms):.2f} ms  "
        f"max={max(timings_ms):.2f} ms  rows={row_counts[0]}"
    )

    slowest = max(timings_ms)
    if slowest <= args.limit_ms:
        print(f"PASS: every run assembled within {args.limit_ms:.0f} ms (slowest {slowest:.2f} ms).")
        return 0
    print(f"FAIL: slowest assembly {slowest:.2f} ms exceeds the {args.limit_ms:.0f} ms budget.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
