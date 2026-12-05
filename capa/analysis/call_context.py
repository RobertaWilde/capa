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

"""Call-context modeling, conclusion confidence, and missing-context degradation.

Reachability analysis that only receives the program entry point treats every
call reachable from that entry as equally well understood.  That is optimistic:
a function can be reached through several call sites with different argument
provenance, its return value can flow into different sinks, recursion creates
cycles that cannot be unrolled, and some call contexts cannot be resolved at
all.

This module models each *call context* of a function (one entry root or one
call edge), records where its parameters come from and where its return value
flows, derives a context-aware conclusion with an explicit confidence, and
degrades to ``unknown`` / low confidence when the context is missing.

The central artifact is :class:`ContextTable`, the
``function - context - conclusion - confidence`` table.  It is assembled by
:func:`assemble_context_table` *before* capa runs rule matching, so downstream
analysis can temper or prune findings per context instead of trusting the
entry-only reachability result.

The implementation depends only on the Python standard library and works on a
backend-neutral :class:`CallContextGraph`, which keeps the 10k-function
assembly budget (800 ms) comfortable and makes the four required boundary
cases directly testable with synthetic graphs.
"""

from __future__ import annotations

import io
import csv
import json
import time
import logging
from enum import Enum
from typing import Any, Union, Mapping, Iterable, Optional, Protocol, Sequence
from collections import deque, defaultdict
from dataclasses import field, dataclass

logger = logging.getLogger(__name__)

# A function identity is either a numeric address or a symbolic name.
FuncId = Union[int, str]


# ---------------------------------------------------------------------------
# Confidence policy constants
# ---------------------------------------------------------------------------

#: Confidence assigned to a fully resolved root/derived context.
BASE_CONFIDENCE = 0.95
#: Confidence subtracted when the context sits on a recursion/cycle.
CYCLIC_PENALTY = 0.20
#: Confidence subtracted per unresolved parameter source or return flow.
UNRESOLVED_SLOT_PENALTY = 0.50
#: Fixed confidence for a context whose call context could not be assembled.
MISSING_CONTEXT_CONFIDENCE = 0.20

HIGH_CONFIDENCE_MIN = 0.90
MEDIUM_CONFIDENCE_MIN = 0.60
LOW_CONFIDENCE_MIN = 0.10

#: A connected context at or above this score yields ``reachable``; below it
#: the provenance is too weak and the conclusion becomes ``conditional``.
REACHABLE_MIN_CONFIDENCE = MEDIUM_CONFIDENCE_MIN

#: Performance contract for context assembly at the scale of 10k functions.
ASSEMBLY_BUDGET_MS = 800.0


class SourceKind(str, Enum):
    """Where a call argument's value originates."""

    ENTRY_PARAMETER = "entry_parameter"
    CALLER_PARAMETER = "caller_parameter"
    CONSTANT = "constant"
    CALL_RESULT = "call_result"
    GLOBAL = "global"
    LOCAL = "local"
    UNKNOWN = "unknown"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class FlowKind(str, Enum):
    """Where a called function's return value goes at the call site."""

    RETURNED = "returned"
    FORWARDED_ARGUMENT = "forwarded_argument"
    STORED_GLOBAL = "stored_global"
    STORED_LOCAL = "stored_local"
    IGNORED = "ignored"
    UNKNOWN = "unknown"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class ContextStatus(str, Enum):
    """How a context was assembled."""

    ROOT = "root"  # program/analysis entry point; no caller
    DERIVED = "derived"  # reached through a resolved call edge
    MISSING = "missing"  # unresolved call target or function without a call context

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class VerdictStatus(str, Enum):
    """The context-aware reachability conclusion stored in the table."""

    REACHABLE = "reachable"
    CONDITIONAL = "conditional"
    UNREACHABLE = "unreachable"
    UNKNOWN = "unknown"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class ConfidenceLevel(str, Enum):
    """Coarse confidence band derived from the numeric score."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


# Ordered from strongest to weakest; useful for conservative aggregation.
CONFIDENCE_LEVEL_ORDER: tuple[ConfidenceLevel, ...] = (
    ConfidenceLevel.HIGH,
    ConfidenceLevel.MEDIUM,
    ConfidenceLevel.LOW,
    ConfidenceLevel.NONE,
)


def confidence_level_for(score: float) -> ConfidenceLevel:
    """Map a ``[0, 1]`` score to a coarse band."""
    if score >= HIGH_CONFIDENCE_MIN:
        return ConfidenceLevel.HIGH
    if score >= MEDIUM_CONFIDENCE_MIN:
        return ConfidenceLevel.MEDIUM
    if score >= LOW_CONFIDENCE_MIN:
        return ConfidenceLevel.LOW
    return ConfidenceLevel.NONE


def clamp_confidence(score: float) -> float:
    return round(max(0.0, min(1.0, score)), 3)


# ---------------------------------------------------------------------------
# Source / flow annotations
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ParameterSource:
    """Provenance of one parameter binding at a call site.

    ``origin`` is a machine-readable provenance path such as ``const:42``,
    ``entry:main:p0``, or ``call:produce-call``.  :meth:`format` renders the
    compact ``kind:origin`` label used in table evidence.
    """

    kind: SourceKind
    origin: str = ""
    detail: str = ""

    @classmethod
    def constant(cls, value: Any) -> ParameterSource:
        return cls(SourceKind.CONSTANT, origin=f"const:{value}")

    @classmethod
    def entry_parameter(cls, function: FuncId, index: int, name: Optional[str] = None) -> ParameterSource:
        param_name = name or f"p{index}"
        return cls(SourceKind.ENTRY_PARAMETER, origin=f"entry:{function}:{param_name}")

    @classmethod
    def caller_parameter(cls, caller: FuncId, index: int, name: Optional[str] = None) -> ParameterSource:
        param_name = name or f"p{index}"
        return cls(SourceKind.CALLER_PARAMETER, origin=f"caller:{caller}:{param_name}")

    @classmethod
    def call_result(cls, call_site: str) -> ParameterSource:
        return cls(SourceKind.CALL_RESULT, origin=f"call:{call_site}")

    @classmethod
    def global_value(cls, name: str) -> ParameterSource:
        return cls(SourceKind.GLOBAL, origin=f"global:{name}")

    @classmethod
    def local_value(cls, name: str) -> ParameterSource:
        return cls(SourceKind.LOCAL, origin=f"local:{name}")

    @classmethod
    def unknown(cls, origin: str = "") -> ParameterSource:
        return cls(SourceKind.UNKNOWN, origin=origin or "unknown")

    def format(self) -> str:
        if self.origin:
            return f"{self.kind.value}:{self.origin}"
        return self.kind.value

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "origin": self.origin, "detail": self.detail}

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True, slots=True)
class ReturnFlow:
    """Where the callee's return value is consumed at a call site."""

    kind: FlowKind
    target: str = ""
    detail: str = ""

    @classmethod
    def returned(cls) -> ReturnFlow:
        return cls(FlowKind.RETURNED)

    @classmethod
    def ignored(cls) -> ReturnFlow:
        return cls(FlowKind.IGNORED)

    @classmethod
    def unknown(cls) -> ReturnFlow:
        return cls(FlowKind.UNKNOWN)

    @classmethod
    def forwarded_argument(cls, call_site: str) -> ReturnFlow:
        return cls(FlowKind.FORWARDED_ARGUMENT, target=call_site)

    @classmethod
    def stored_local(cls, name: str) -> ReturnFlow:
        return cls(FlowKind.STORED_LOCAL, target=name)

    @classmethod
    def stored_global(cls, name: str) -> ReturnFlow:
        return cls(FlowKind.STORED_GLOBAL, target=name)

    def format(self) -> str:
        if self.kind is FlowKind.FORWARDED_ARGUMENT and self.target:
            return f"forwarded_argument({self.target})"
        if self.kind is FlowKind.STORED_LOCAL and self.target:
            return f"stored_local({self.target})"
        if self.kind is FlowKind.STORED_GLOBAL and self.target:
            return f"stored_global({self.target})"
        if self.target and self.kind not in (FlowKind.RETURNED, FlowKind.IGNORED, FlowKind.UNKNOWN):
            return f"{self.kind.value}:{self.target}"
        return self.kind.value

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "target": self.target, "detail": self.detail}

    def __str__(self) -> str:
        return self.format()


# ---------------------------------------------------------------------------
# Backend-neutral graph input
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FunctionNode:
    """A function participating in the call-context graph."""

    id: FuncId
    name: str = ""
    #: Declared parameter names (``()`` means the entry/function takes no
    #: parameters, which is the required "entry without parameters" case).
    parameters: tuple[str, ...] = ()
    #: Marked when the function is an analysis target / sink (for example a
    #: security-sensitive API the reachability conclusion is evaluated against).
    is_sink: bool = False

    @property
    def display_name(self) -> str:
        return self.name or str(self.id)

    @property
    def parameter_count(self) -> int:
        return len(self.parameters)


@dataclass(frozen=True, slots=True)
class CallEdge:
    """One call site from ``caller`` to ``callee``.

    ``callee=None`` models an unresolved call target (indirect call whose
    destination could not be recovered); ``target_hint`` may carry the
    symbolic name the unresolved call is believed to target.
    """

    caller: FuncId
    callee: Optional[FuncId] = None
    site: str = ""
    arguments: tuple[ParameterSource, ...] = ()
    return_flows: tuple[ReturnFlow, ...] = ()
    target_hint: str = ""
    detail: str = ""


@dataclass
class CallContextGraph:
    """Backend-neutral call graph with optional context annotations.

    The graph is the single input to :func:`assemble_context_table`.  It can be
    built directly by tests/scripts or adapted from a capa extractor via
    :func:`graph_from_extractor`.
    """

    functions: Union[Sequence[FunctionNode], Mapping[FuncId, FunctionNode]] = ()
    edges: Sequence[CallEdge] = ()
    entries: Sequence[FuncId] = ()
    sinks: Sequence[FuncId] = ()
    name: str = ""


# ---------------------------------------------------------------------------
# Assembled table rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Confidence:
    """Numeric confidence plus the coarse band and the factors behind it."""

    score: float
    level: ConfidenceLevel
    factors: tuple[str, ...] = ()
    degraded: bool = False

    @classmethod
    def from_score(cls, score: float, factors: Iterable[str] = (), *, degraded: bool = False) -> Confidence:
        score = clamp_confidence(score)
        return cls(score=score, level=confidence_level_for(score), factors=tuple(factors), degraded=degraded)

    def format(self) -> str:
        return f"{self.score:.3f}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "level": self.level.value,
            "factors": list(self.factors),
            "degraded": self.degraded,
        }


@dataclass(frozen=True, slots=True)
class Conclusion:
    """The context-aware reachability conclusion for one table row."""

    verdict: VerdictStatus
    reason: str
    evidence: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return self.verdict.value

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict.value, "reason": self.reason, "evidence": list(self.evidence)}


@dataclass(frozen=True, slots=True)
class CallContext:
    """One concrete calling context of a function.

    A function with several call sites (or an entry that is also called) has
    one :class:`CallContext` per invocation shape; each becomes its own table
    row.
    """

    context_id: str
    function: FuncId
    function_name: str
    status: ContextStatus
    depth: int
    caller: Optional[FuncId]
    call_site: str
    parameter_sources: tuple[ParameterSource, ...]
    return_flows: tuple[ReturnFlow, ...]
    cyclic: bool
    reaches_sink: bool
    reasons: tuple[str, ...]
    path: tuple[FuncId, ...] = ()
    unresolved_parameters: int = 0
    unresolved_flows: int = 0

    @property
    def source_labels(self) -> tuple[str, ...]:
        return tuple(source.format() for source in self.parameter_sources)

    @property
    def flow_labels(self) -> tuple[str, ...]:
        return tuple(flow.format() for flow in self.return_flows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "function": self.function,
            "function_name": self.function_name,
            "status": self.status.value,
            "depth": self.depth,
            "caller": self.caller,
            "call_site": self.call_site,
            "parameter_sources": [source.to_dict() for source in self.parameter_sources],
            "return_flows": [flow.to_dict() for flow in self.return_flows],
            "cyclic": self.cyclic,
            "reaches_sink": self.reaches_sink,
            "reasons": list(self.reasons),
            "path": list(self.path),
            "unresolved_parameters": self.unresolved_parameters,
            "unresolved_flows": self.unresolved_flows,
        }


@dataclass(frozen=True, slots=True)
class ContextRow:
    """One row of the ``function - context - conclusion - confidence`` table."""

    row_id: str
    function: FuncId
    context: CallContext
    conclusion: Conclusion
    confidence: Confidence

    @property
    def function_label(self) -> str:
        return self.context.function_name or str(self.function)

    def column_values(self, *, numeric_confidence: bool = False) -> tuple[str, str, str, Union[str, float]]:
        confidence: Union[str, float] = self.confidence.score if numeric_confidence else self.confidence.format()
        return (
            self.function_label,
            self.context.context_id,
            self.conclusion.verdict.value,
            confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "function": self.function,
            "function_label": self.function_label,
            "context": self.context.to_dict(),
            "conclusion": self.conclusion.to_dict(),
            "confidence": self.confidence.to_dict(),
        }


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


class ContextTable:
    """The assembled ``function - context - conclusion - confidence`` table.

    The four canonical columns are declared in :attr:`COLUMNS`; the Chinese
    display headers used by the demo/report renderer are in
    :attr:`CHINESE_COLUMNS`.
    """

    COLUMNS: tuple[str, ...] = ("function", "context", "conclusion", "confidence")
    CHINESE_COLUMNS: tuple[str, ...] = ("函数", "上下文", "结论", "置信度")

    def __init__(
        self,
        rows: Sequence[ContextRow],
        *,
        assembly_ms: float,
        edge_count: int = 0,
        function_count: int = 0,
        phase: str = "assembled",
        graph_name: str = "",
        sinks_modeled: bool = False,
        parent: Optional[Mapping[FuncId, FuncId]] = None,
    ) -> None:
        self.rows: tuple[ContextRow, ...] = tuple(rows)
        self.assembly_ms = assembly_ms
        self.edge_count = edge_count
        self.function_count = function_count
        self.phase = phase
        self.graph_name = graph_name
        self.sinks_modeled = sinks_modeled
        self._parent: Mapping[FuncId, FuncId] = parent or {}
        self._rows_by_function: dict[FuncId, list[ContextRow]] = defaultdict(list)
        self._row_by_context: dict[str, ContextRow] = {}
        for row in self.rows:
            self._rows_by_function[row.function].append(row)
            self._row_by_context[row.context.context_id] = row

    def path_for(self, function: FuncId) -> tuple[FuncId, ...]:
        """Return the BFS entry-to-function call path for a function.

        Paths are walked lazily so assembly stays linear even on long chains;
        the walk is cycle-guarded by the visited set.
        """
        path: list[FuncId] = [function]
        seen: set[FuncId] = set()
        current = function
        while current in self._parent and current not in seen:
            seen.add(current)
            current = self._parent[current]
            path.append(current)
        path.reverse()
        return tuple(path)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterable[ContextRow]:
        return iter(self.rows)

    def __contains__(self, context_id: object) -> bool:
        return context_id in self._row_by_context

    def rows_for(self, function: FuncId) -> tuple[ContextRow, ...]:
        """All contexts/conclusions for one function (multiple contexts supported)."""
        return tuple(self._rows_by_function.get(function, ()))

    def row_for_context(self, context_id: str) -> Optional[ContextRow]:
        return self._row_by_context.get(context_id)

    def functions(self) -> tuple[FuncId, ...]:
        return tuple(self._rows_by_function.keys())

    def by_verdict(self, verdict: VerdictStatus | str) -> tuple[ContextRow, ...]:
        wanted = verdict.value if isinstance(verdict, VerdictStatus) else str(verdict)
        return tuple(row for row in self.rows if row.conclusion.verdict.value == wanted)

    def mark_analyzed(self) -> ContextTable:
        """Mark the table as consumed by the downstream analysis phase."""
        self.phase = "analyzed"
        return self

    def evaluate_function(self, function: FuncId) -> FunctionContextEvaluation:
        return evaluate_function_context(self, function)

    def summary(self) -> dict[str, Any]:
        verdicts: dict[str, int] = defaultdict(int)
        bands: dict[str, int] = defaultdict(int)
        statuses: dict[str, int] = defaultdict(int)
        cyclic = 0
        degraded = 0
        for row in self.rows:
            verdicts[row.conclusion.verdict.value] += 1
            bands[row.confidence.level.value] += 1
            statuses[row.context.status.value] += 1
            cyclic += int(row.context.cyclic)
            degraded += int(row.confidence.degraded)
        return {
            "graph": self.graph_name,
            "phase": self.phase,
            "rows": len(self.rows),
            "contexts": len(self.rows),
            "functions": len(self._rows_by_function),
            "function_nodes": self.function_count,
            "edges": self.edge_count,
            "sinks_modeled": self.sinks_modeled,
            "assembly_ms": round(self.assembly_ms, 3),
            "budget_ms": ASSEMBLY_BUDGET_MS,
            "within_budget": self.assembly_ms <= ASSEMBLY_BUDGET_MS,
            "verdicts": dict(sorted(verdicts.items())),
            "bands": {level.value: bands.get(level.value, 0) for level in ConfidenceLevel},
            "context_status": dict(sorted(statuses.items())),
            "cyclic_contexts": cyclic,
            "degraded_rows": degraded,
        }

    def to_records(self) -> list[dict[str, Any]]:
        return [row.to_dict() for row in self.rows]

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_records(), ensure_ascii=False, indent=indent, default=str)

    def to_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["row_id", *self.COLUMNS])
        for row in self.rows:
            function, context, conclusion, confidence = row.column_values()
            writer.writerow([row.row_id, function, context, conclusion, confidence])
        return buffer.getvalue()

    def to_markdown(self, headers: Optional[tuple[str, ...]] = None) -> str:
        """Render the four-column table as GitHub-flavoured Markdown."""
        columns = headers or self.COLUMNS
        lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
        for row in self.rows:
            _function, context_id, verdict, confidence = row.column_values()
            values = (row.function_label, context_id, verdict, confidence)
            lines.append("| " + " | ".join(str(value) for value in values) + " |")
        return "\n".join(lines)

    def evidence_lines(self) -> list[str]:
        """Human-readable per-row evidence with sources, flows, and reasons."""
        lines: list[str] = []
        for row in self.rows:
            ctx = row.context
            sources = ", ".join(ctx.source_labels) or "-"
            flows = ", ".join(ctx.flow_labels) or "-"
            status_tag = ctx.status.value
            lines.append(
                f"{row.row_id} {row.function_label:<12} {ctx.context_id} [{status_tag:<7}] "
                f"{row.conclusion.verdict.value:<11} conf={row.confidence.format()} "
                f"({row.confidence.level.value:<6}) sources=[{sources}] flows=[{flows}]"
            )
            if ctx.reasons:
                lines.append(f"    reasons: {'; '.join(ctx.reasons)}")
        return lines

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<ContextTable rows={len(self.rows)} assembly_ms={self.assembly_ms:.3f} phase={self.phase}>"


@dataclass(frozen=True, slots=True)
class FunctionContextEvaluation:
    """Conservative aggregation of all contexts of one function.

    Downstream capa matching should trust a function only to the level of its
    weakest assembled context, so the aggregate uses the minimum confidence
    and the corresponding (most pessimistic) conclusion.
    """

    function: FuncId
    context_count: int
    min_confidence: float
    weakest_level: ConfidenceLevel
    weakest_verdict: VerdictStatus
    degraded: bool
    rows: tuple[ContextRow, ...] = field(default=())

    @property
    def trustworthy(self) -> bool:
        return self.min_confidence >= REACHABLE_MIN_CONFIDENCE and self.weakest_verdict is not VerdictStatus.UNKNOWN


def evaluate_function_context(table: ContextTable, function: FuncId) -> FunctionContextEvaluation:
    rows = table.rows_for(function)
    if not rows:
        return FunctionContextEvaluation(
            function=function,
            context_count=0,
            min_confidence=0.0,
            weakest_level=ConfidenceLevel.NONE,
            weakest_verdict=VerdictStatus.UNKNOWN,
            degraded=True,
            rows=(),
        )
    weakest = min(rows, key=lambda row: (row.confidence.score, _verdict_pessimism(row.conclusion.verdict)))
    return FunctionContextEvaluation(
        function=function,
        context_count=len(rows),
        min_confidence=weakest.confidence.score,
        weakest_level=weakest.confidence.level,
        weakest_verdict=weakest.conclusion.verdict,
        degraded=any(row.confidence.degraded for row in rows),
        rows=rows,
    )


def _verdict_pessimism(verdict: VerdictStatus) -> int:
    return {
        VerdictStatus.REACHABLE: 0,
        VerdictStatus.CONDITIONAL: 1,
        VerdictStatus.UNREACHABLE: 2,
        VerdictStatus.UNKNOWN: 3,
    }[verdict]


# ---------------------------------------------------------------------------
# Graph normalization and cycle / reachability analysis
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _NormalizedGraph:
    functions: dict[FuncId, FunctionNode]
    edges: list[CallEdge]
    entries: list[FuncId]
    sinks: set[FuncId]
    name: str


def _normalize_graph(graph: CallContextGraph | Mapping[str, Any]) -> _NormalizedGraph:
    if isinstance(graph, Mapping):
        graph = CallContextGraph(**graph)
    if not isinstance(graph, CallContextGraph):
        raise TypeError(f"unsupported context graph input: {type(graph).__name__}")

    functions: dict[FuncId, FunctionNode] = {}
    raw_functions = graph.functions
    if isinstance(raw_functions, Mapping):
        for func_id, node in raw_functions.items():
            if isinstance(node, FunctionNode):
                functions[node.id] = node
            else:
                functions[func_id] = FunctionNode(id=func_id, name=str(getattr(node, "name", "") or func_id))
    else:
        for node in raw_functions:
            functions[node.id] = node

    edges = list(graph.edges)
    for edge in edges:
        _ensure_node(functions, edge.caller)
        if edge.callee is not None:
            _ensure_node(functions, edge.callee)

    entries: list[FuncId] = []
    for entry in graph.entries:
        _ensure_node(functions, entry)
        if entry not in entries:
            entries.append(entry)

    sinks = set(graph.sinks)
    for func_id, node in functions.items():
        if node.is_sink:
            sinks.add(func_id)

    return _NormalizedGraph(functions=functions, edges=edges, entries=entries, sinks=sinks, name=graph.name)


def _ensure_node(functions: dict[FuncId, FunctionNode], func_id: FuncId) -> None:
    if func_id not in functions:
        functions[func_id] = FunctionNode(id=func_id, name=str(func_id))


def _build_adjacency(functions: dict[FuncId, FunctionNode], edges: Sequence[CallEdge]) -> dict[FuncId, list[int]]:
    """Map each caller to the indices of its outgoing edges (stable order)."""
    out: dict[FuncId, list[int]] = defaultdict(list)
    for index, edge in enumerate(edges):
        out[edge.caller].append(index)
    # Make sure every known function has an entry in the adjacency map.
    for func_id in functions:
        out.setdefault(func_id, [])
    return out


def _entry_depths(
    entries: Sequence[FuncId], edges: Sequence[CallEdge], out: Mapping[FuncId, Sequence[int]]
) -> tuple[dict[FuncId, int], dict[FuncId, FuncId]]:
    """Iterative BFS depth from entries over resolved edges.

    Returns the shortest depth per reachable function and a BFS parent map used
    to build an evidence path.  Cycles are handled by the visited set, so the
    traversal is linear and never loops.
    """
    depth: dict[FuncId, int] = dict.fromkeys(entries, 0)
    parent: dict[FuncId, FuncId] = {}
    queue: deque[FuncId] = deque(entries)
    while queue:
        caller = queue.popleft()
        for edge_index in out.get(caller, ()):  # type: ignore[arg-type]
            callee = edges[edge_index].callee
            if callee is None or callee in depth:
                continue
            depth[callee] = depth[caller] + 1
            parent[callee] = caller
            queue.append(callee)
    return depth, parent


def _detect_cycles(
    functions: Mapping[FuncId, FunctionNode], edges: Sequence[CallEdge], out: Mapping[FuncId, Sequence[int]]
) -> tuple[set[FuncId], set[int]]:
    """Iterative DFS marking functions and edges that belong to a cycle.

    A back edge to a gray (active) node closes a cycle; every node on the
    active DFS stack between the target and the current frame is part of that
    cycle.  The algorithm is O(V + E) and recursion-free, which matters for
    the 10k-function budget.
    """
    color: dict[FuncId, int] = dict.fromkeys(functions, 0)  # 0 white, 1 gray, 2 black
    cycle_nodes: set[FuncId] = set()
    cycle_edges: set[int] = set()

    for root in functions:
        if color.get(root, 0) != 0:
            continue
        color[root] = 1
        # Each frame is [node, next outgoing-edge position].
        frames: list[list[Any]] = [[root, 0]]
        stack_position: dict[FuncId, int] = {root: 0}
        while frames:
            frame = frames[-1]
            node: FuncId = frame[0]
            edge_indices = out.get(node, ())  # type: ignore[arg-type]
            if frame[1] < len(edge_indices):
                edge_index = edge_indices[frame[1]]
                frame[1] += 1
                edge = edges[edge_index]
                callee = edge.callee
                if callee is None:
                    continue
                callee_color = color.get(callee, 0)
                if callee_color == 0:
                    color[callee] = 1
                    stack_position[callee] = len(frames)
                    frames.append([callee, 0])
                elif callee_color == 1 and callee in stack_position:
                    # Back edge closes a cycle over the active stack segment.
                    cycle_edges.add(edge_index)
                    start_pos = stack_position[callee]
                    for cycle_frame in frames[start_pos:]:
                        cycle_nodes.add(cycle_frame[0])
                    cycle_nodes.add(callee)
            else:
                color[node] = 2
                stack_position.pop(node, None)
                frames.pop()
    return cycle_nodes, cycle_edges


def _data_flow_links(edges: Sequence[CallEdge]) -> set[tuple[FuncId, FuncId]]:
    """Recover function-to-function data-flow links from context annotations.

    A return value forwarded as another call's argument
    (``forwarded_argument(<call-site>)``) and a parameter sourced from a
    call result (``call_result:call:<call-site>``) both connect the producing
    callee to the consuming callee.  These links let sink connectivity follow
    parameter-source / return-flow modeling instead of only call edges.
    """
    by_site: dict[str, CallEdge] = {edge.site: edge for edge in edges if edge.site}
    links: set[tuple[FuncId, FuncId]] = set()
    for edge in edges:
        if edge.callee is None:
            continue
        producer = edge.callee
        for flow in edge.return_flows:
            if flow.kind is FlowKind.FORWARDED_ARGUMENT and flow.target:
                target_edge = by_site.get(flow.target)
                if target_edge is not None and target_edge.callee is not None:
                    links.add((producer, target_edge.callee))
        for source in edge.arguments:
            if source.kind is SourceKind.CALL_RESULT and source.origin.startswith("call:"):
                source_site = source.origin[len("call:") :]
                source_edge = by_site.get(source_site)
                if source_edge is not None and source_edge.callee is not None:
                    links.add((source_edge.callee, edge.callee))
    return links


def _sink_reachability(sinks: Iterable[FuncId], edges: Sequence[CallEdge]) -> set[FuncId]:
    """Reverse BFS from sinks over call edges and modeled data-flow links.

    Every returned function can reach a sink either through a call it makes or
    through a return value / parameter flow into a call that does.
    """
    reverse: dict[FuncId, list[FuncId]] = defaultdict(list)
    for edge in edges:
        if edge.callee is not None:
            reverse[edge.callee].append(edge.caller)
    for producer, consumer in _data_flow_links(edges):
        reverse[consumer].append(producer)
    reachable: set[FuncId] = set(sinks)
    queue: deque[FuncId] = deque(sinks)
    while queue:
        target = queue.popleft()
        for predecessor in reverse.get(target, ()):
            if predecessor not in reachable:
                reachable.add(predecessor)
                queue.append(predecessor)
    return reachable


# ---------------------------------------------------------------------------
# Confidence / verdict derivation
# ---------------------------------------------------------------------------


def _score_context(
    *,
    status: ContextStatus,
    cyclic: bool,
    unresolved_parameters: int,
    unresolved_flows: int,
) -> Confidence:
    if status is ContextStatus.MISSING:
        factors = ["missing_context:fixed_degraded_confidence=0.20"]
        if unresolved_parameters:
            factors.append(f"parameter_source_unresolved:{unresolved_parameters}")
        if unresolved_flows:
            factors.append(f"return_flow_unresolved:{unresolved_flows}")
        return Confidence.from_score(MISSING_CONTEXT_CONFIDENCE, factors, degraded=True)

    score = BASE_CONFIDENCE
    factors = [f"base_context_confidence={BASE_CONFIDENCE:.2f}"]
    if cyclic:
        score -= CYCLIC_PENALTY
        factors.append(f"cyclic_context=-{CYCLIC_PENALTY:.2f}")
    if unresolved_parameters:
        penalty = UNRESOLVED_SLOT_PENALTY * unresolved_parameters
        score -= penalty
        factors.append(f"parameter_source_unresolved:x{unresolved_parameters}=-{penalty:.2f}")
    if unresolved_flows:
        penalty = UNRESOLVED_SLOT_PENALTY * unresolved_flows
        score -= penalty
        factors.append(f"return_flow_unresolved:x{unresolved_flows}=-{penalty:.2f}")
    degraded = cyclic or unresolved_parameters > 0 or unresolved_flows > 0
    return Confidence.from_score(score, factors, degraded=degraded)


def _decide_conclusion(
    *,
    status: ContextStatus,
    cyclic: bool,
    reaches_target: bool,
    sinks_modeled: bool,
    confidence: Confidence,
    reasons: Sequence[str],
) -> Conclusion:
    evidence = tuple(reasons)
    if status is ContextStatus.MISSING:
        return Conclusion(VerdictStatus.UNKNOWN, "context_missing", evidence)
    if cyclic:
        return Conclusion(VerdictStatus.CONDITIONAL, "cyclic_context", evidence)
    if not reaches_target:
        reason = "no_path_to_sink" if sinks_modeled else "no_entry_path"
        return Conclusion(VerdictStatus.UNREACHABLE, reason, evidence)
    if confidence.score >= REACHABLE_MIN_CONFIDENCE:
        reason = "reaches_sink" if sinks_modeled else "entry_reachable"
        return Conclusion(VerdictStatus.REACHABLE, reason, evidence)
    return Conclusion(VerdictStatus.CONDITIONAL, "low_confidence_context", evidence)


def _sources_for_edge(edge: CallEdge, node: FunctionNode) -> tuple[tuple[ParameterSource, ...], int]:
    """Align annotated arguments with declared parameters.

    Missing bindings for declared parameters are represented as unknown
    sources so that incomplete context is visible (and penalized) instead of
    silently treated as fully known.
    """
    sources = list(edge.arguments)
    declared = node.parameters
    slot_count = max(len(declared), len(sources))
    for index in range(len(sources), slot_count):
        param_name = declared[index] if index < len(declared) else f"p{index}"
        origin = f"unknown:{edge.site or edge.caller}:{node.id}:{param_name}"
        sources.append(ParameterSource.unknown(origin))
    unresolved = sum(1 for source in sources if source.kind is SourceKind.UNKNOWN)
    return tuple(sources), unresolved


def _unresolved_flows(flows: Sequence[ReturnFlow]) -> int:
    return sum(1 for flow in flows if flow.kind is FlowKind.UNKNOWN)


# ---------------------------------------------------------------------------
# Assembly entry point
# ---------------------------------------------------------------------------


def assemble_context_table(graph: CallContextGraph | Mapping[str, Any]) -> ContextTable:
    """Assemble the function-context-conclusion-confidence table.

    This is the mandatory pre-analysis step: it is fully iterative (no
    recursion over the call graph), visits every function/edge in linear time,
    handles cycles without looping, emits one row per context (so a function
    with multiple call contexts gets multiple rows), and degrades rows whose
    context is missing.

    Args:
        graph: a :class:`CallContextGraph`, or a mapping with its fields.

    Returns:
        the assembled :class:`ContextTable` with ``phase="assembled"``.
    """
    started = time.perf_counter()
    normalized = _normalize_graph(graph)
    functions = normalized.functions
    edges = normalized.edges
    entries = normalized.entries
    sinks = normalized.sinks
    sinks_modeled = bool(sinks)

    out = _build_adjacency(functions, edges)
    depths, parent = _entry_depths(entries, edges, out)
    cycle_nodes, cycle_edges = _detect_cycles(functions, edges, out)
    sink_reachable = _sink_reachability(sinks, edges) if sinks_modeled else set()

    entry_set = set(entries)
    incoming_resolved: set[FuncId] = set()
    for edge in edges:
        if edge.callee is not None:
            incoming_resolved.add(edge.callee)

    rows: list[ContextRow] = []
    context_sequence = 0
    row_sequence = 0

    def add_row(
        function_id: FuncId,
        *,
        status: ContextStatus,
        caller: Optional[FuncId],
        call_site: str,
        sources: Sequence[ParameterSource],
        flows: Sequence[ReturnFlow],
        cyclic: bool,
        reaches_target: bool,
        reasons: list[str],
        depth: int,
        path: tuple[FuncId, ...] = (),
        function_name: Optional[str] = None,
    ) -> None:
        nonlocal context_sequence, row_sequence
        context_id = f"ctx-{context_sequence:06d}"
        context_sequence += 1
        row_id = f"R{row_sequence + 1:06d}"
        row_sequence += 1

        unresolved_parameters = sum(1 for source in sources if source.kind is SourceKind.UNKNOWN)
        unresolved_flows = _unresolved_flows(flows)
        confidence = _score_context(
            status=status,
            cyclic=cyclic,
            unresolved_parameters=unresolved_parameters,
            unresolved_flows=unresolved_flows,
        )
        conclusion = _decide_conclusion(
            status=status,
            cyclic=cyclic,
            reaches_target=reaches_target,
            sinks_modeled=sinks_modeled,
            confidence=confidence,
            reasons=reasons,
        )
        node = functions.get(function_id)
        name = (
            function_name
            if function_name is not None
            else (node.display_name if node is not None else str(function_id))
        )
        context = CallContext(
            context_id=context_id,
            function=function_id,
            function_name=name,
            status=status,
            depth=depth,
            caller=caller,
            call_site=call_site,
            parameter_sources=tuple(sources),
            return_flows=tuple(flows),
            cyclic=cyclic,
            reaches_sink=reaches_target,
            reasons=tuple(reasons),
            path=path,
            unresolved_parameters=unresolved_parameters,
            unresolved_flows=unresolved_flows,
        )
        rows.append(
            ContextRow(
                row_id=row_id, function=function_id, context=context, conclusion=conclusion, confidence=confidence
            )
        )

    # 1) One root context per entry point.  An entry with zero declared
    #    parameters simply has an empty source list (boundary: entry no args).
    for entry_id in entries:
        node = functions[entry_id]
        sources = tuple(
            ParameterSource.entry_parameter(entry_id, index, param_name)
            for index, param_name in enumerate(node.parameters)
        )
        cyclic = entry_id in cycle_nodes
        reasons = ["entry_context"]
        if cyclic:
            reasons.append("cyclic_context")
        if sinks_modeled:
            reaches_target = entry_id in sink_reachable
        else:
            reaches_target = entry_id in depths
        if reaches_target:
            reasons.append("reaches_sink" if sinks_modeled else "entry_reachable")
        else:
            reasons.append("no_path_to_sink" if sinks_modeled else "no_entry_path")
        add_row(
            entry_id,
            status=ContextStatus.ROOT,
            caller=None,
            call_site="<entry>",
            sources=sources,
            flows=(),
            cyclic=cyclic,
            reaches_target=reaches_target,
            reasons=reasons,
            depth=0,
            path=(entry_id,),
        )

    # 2) One derived/missing context per call edge.  Keeping one row per edge
    #    is what gives a function with multiple call contexts multiple rows
    #    without exponential path expansion.
    for edge_index, edge in enumerate(edges):
        cyclic = edge_index in cycle_edges
        if edge.callee is None or edge.callee not in functions:
            hint = edge.target_hint or (str(edge.callee) if edge.callee is not None else "")
            function_id: FuncId = edge.target_hint or f"unresolved:{edge.site or edge.caller}"
            if hint and hint in functions:
                function_id = hint
            sources = tuple(edge.arguments)
            unresolved_parameters = sum(1 for source in sources if source.kind is SourceKind.UNKNOWN)
            reasons = ["context_missing", "unresolved_call_target"]
            if unresolved_parameters:
                reasons.append(f"parameter_source_unresolved:{unresolved_parameters}")
            if _unresolved_flows(edge.return_flows):
                reasons.append(f"return_flow_unresolved:{_unresolved_flows(edge.return_flows)}")
            sink_hint = bool(sinks_modeled and (function_id in sinks or hint in sinks))
            if sink_hint:
                reasons.append("reaches_sink")
            add_row(
                function_id,
                status=ContextStatus.MISSING,
                caller=edge.caller,
                call_site=edge.site or "<unresolved-call>",
                sources=sources,
                flows=edge.return_flows,
                cyclic=False,
                reaches_target=sink_hint,
                reasons=reasons,
                depth=-1,
                function_name=hint or str(function_id),
            )
            continue

        callee = edge.callee
        node = functions[callee]
        sources, _unresolved = _sources_for_edge(edge, node)
        cyclic = cyclic or callee in cycle_nodes
        depth = depths.get(callee, -1)

        reasons = ["derived_context"]
        if cyclic:
            reasons.append("cyclic_context")
        unresolved_parameters = sum(1 for source in sources if source.kind is SourceKind.UNKNOWN)
        unresolved_flows = _unresolved_flows(edge.return_flows)
        if unresolved_parameters:
            reasons.append(f"parameter_source_unresolved:{unresolved_parameters}")
        if unresolved_flows:
            reasons.append(f"return_flow_unresolved:{unresolved_flows}")

        if sinks_modeled:
            reaches_target = callee in sink_reachable
        else:
            reaches_target = callee in depths
        if reaches_target:
            reasons.append("reaches_sink" if sinks_modeled else "entry_reachable")
        else:
            reasons.append("no_path_to_sink" if sinks_modeled else "no_entry_path")

        add_row(
            callee,
            status=ContextStatus.DERIVED,
            caller=edge.caller,
            call_site=edge.site,
            sources=sources,
            flows=edge.return_flows,
            cyclic=cyclic,
            reaches_target=reaches_target,
            reasons=reasons,
            depth=depth,
        )

    # 3) Functions that are neither entries nor the target of any resolved
    #    call have no call context at all: degrade them to a missing context
    #    row instead of silently omitting them (which would look like a clean
    #    optimistic result).
    for func_id, node in functions.items():
        if func_id in entry_set or func_id in incoming_resolved:
            continue
        sources = tuple(
            ParameterSource.unknown(f"unknown:missing:{func_id}:{param_name or f'p{index}'}")
            for index, param_name in enumerate(node.parameters)
        )
        reasons = ["context_missing"]
        if sources:
            reasons.append(f"parameter_source_unresolved:{len(sources)}")
        reaches_target = bool(sinks_modeled and func_id in sinks)
        if reaches_target:
            reasons.append("reaches_sink")
        else:
            reasons.append("no_path_to_sink" if sinks_modeled else "no_entry_path")
        add_row(
            func_id,
            status=ContextStatus.MISSING,
            caller=None,
            call_site="<no-call-site>",
            sources=sources,
            flows=(),
            cyclic=func_id in cycle_nodes,
            reaches_target=reaches_target,
            reasons=reasons,
            depth=-1,
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    table = ContextTable(
        rows,
        assembly_ms=elapsed_ms,
        edge_count=len(edges),
        function_count=len(functions),
        phase="assembled",
        graph_name=normalized.name,
        sinks_modeled=sinks_modeled,
        parent=parent,
    )
    logger.debug(
        "assembled call-context table: %d functions, %d edges, %d rows in %.3f ms",
        len(functions),
        len(edges),
        len(rows),
        elapsed_ms,
    )
    if elapsed_ms > ASSEMBLY_BUDGET_MS:
        logger.warning(
            "call-context assembly took %.1f ms, above the %.0f ms budget",
            elapsed_ms,
            ASSEMBLY_BUDGET_MS,
        )
    return table


#: Descriptive alias for callers that prefer the ``build_*`` naming.
def build_context_table(graph: CallContextGraph | Mapping[str, Any]) -> ContextTable:
    """Alias for :func:`assemble_context_table`."""
    return assemble_context_table(graph)


# ---------------------------------------------------------------------------
# Adapter for capa feature extractors (duck-typed call-edge providers)
# ---------------------------------------------------------------------------


class CallContextProvider(Protocol):
    """Structural interface implemented by extractors that expose call edges.

    The core table builder is backend-neutral; extractors may optionally
    provide ``get_entry_points`` and ``extract_call_edges`` (the same shape
    used by capa's static backends when call-graph extraction is available).
    """

    def get_functions(self) -> Iterable[Any]: ...

    def get_function_name(self, address: Any) -> str: ...

    def get_entry_points(self) -> Iterable[Any]: ...

    def extract_call_edges(self, function_handle: Any) -> Iterable[Any]: ...


def _address_id(address: Any) -> FuncId:
    try:
        return int(address)
    except (TypeError, ValueError):
        return str(address)


def _coerce_source(value: Any) -> ParameterSource:
    if isinstance(value, ParameterSource):
        return value
    if isinstance(value, Mapping):
        kind = value.get("kind", SourceKind.UNKNOWN.value)
        return ParameterSource(
            SourceKind(kind) if not isinstance(kind, SourceKind) else kind, origin=str(value.get("origin", ""))
        )
    return ParameterSource.unknown(str(value))


def _coerce_flow(value: Any) -> ReturnFlow:
    if isinstance(value, ReturnFlow):
        return value
    if isinstance(value, Mapping):
        kind = value.get("kind", FlowKind.UNKNOWN.value)
        return ReturnFlow(
            FlowKind(kind) if not isinstance(kind, FlowKind) else kind, target=str(value.get("target", ""))
        )
    return ReturnFlow.unknown()


def _edge_from_provider(raw_edge: Any, caller_id: FuncId) -> CallEdge:
    def attr(name: str) -> Any:
        return getattr(raw_edge, name, None)

    callee = attr("callee")
    if callee is None:
        callee = attr("target")
    callee_id = _address_id(callee) if callee is not None else None
    site = attr("site") or attr("call_site") or attr("address") or ""
    raw_arguments = attr("arguments") or attr("parameter_sources") or ()
    raw_flows = attr("return_flows") or attr("return_value_flows") or ()
    return CallEdge(
        caller=caller_id,
        callee=callee_id,
        site=str(site),
        arguments=tuple(_coerce_source(item) for item in raw_arguments),
        return_flows=tuple(_coerce_flow(item) for item in raw_flows),
        target_hint=str(attr("target_hint") or ""),
        detail=str(attr("detail") or ""),
    )


def graph_from_extractor(extractor: Any) -> CallContextGraph:
    """Build a :class:`CallContextGraph` from a capa :class:`StaticFeatureExtractor`.

    The adapter uses only the base extractor function enumeration plus optional
    duck-typed ``get_entry_points`` / ``extract_call_edges`` methods.  Backends
    without call-edge data yield a graph of function nodes only; the assembler
    then marks every function without a call context as missing/degraded,
    which is the intended conservative behavior.
    """
    functions: list[FunctionNode] = []
    for function_handle in extractor.get_functions():
        func_id = _address_id(getattr(function_handle, "address", function_handle))
        name = ""
        try:
            name = extractor.get_function_name(function_handle.address) or ""
        except Exception:  # noqa: BLE001 - naming is best-effort in the adapter
            name = ""
        functions.append(FunctionNode(id=func_id, name=name))

    entries: list[FuncId] = []
    get_entry_points = getattr(extractor, "get_entry_points", None)
    if callable(get_entry_points):
        try:
            for address in get_entry_points():
                entries.append(_address_id(address))
        except Exception:  # noqa: BLE001 - entry discovery is optional
            logger.debug("extractor entry-point discovery failed", exc_info=True)

    edges: list[CallEdge] = []
    extract_call_edges = getattr(extractor, "extract_call_edges", None)
    if callable(extract_call_edges):
        for function_handle in extractor.get_functions():
            caller_id = _address_id(getattr(function_handle, "address", function_handle))
            try:
                for raw_edge in extract_call_edges(function_handle):
                    edges.append(_edge_from_provider(raw_edge, caller_id))
            except Exception:  # noqa: BLE001 - one bad edge must not abort assembly
                logger.debug("call-edge extraction failed for %s", caller_id, exc_info=True)

    return CallContextGraph(functions=functions, edges=edges, entries=entries)


# ---------------------------------------------------------------------------
# Pipeline convenience: assemble first, then let analysis consume the table
# ---------------------------------------------------------------------------


def assemble_before_analysis(graph: CallContextGraph | Mapping[str, Any]) -> ContextTable:
    """Assemble the table and keep it in the pre-analysis ``assembled`` phase."""
    return assemble_context_table(graph)


def context_confidence_for_function(table: ContextTable, function: FuncId) -> float:
    """Conservative per-function confidence: the weakest context score."""
    evaluation = evaluate_function_context(table, function)
    return evaluation.min_confidence


def is_context_trustworthy(
    table: ContextTable, function: FuncId, *, min_confidence: float = REACHABLE_MIN_CONFIDENCE
) -> bool:
    """Whether a function's contexts are strong enough to trust a capability hit.

    Capa rule matching can call this after :func:`assemble_context_table` and
    down-rank or annotate matches for functions whose weakest context is
    conditional/unknown or below the confidence threshold.
    """
    evaluation = evaluate_function_context(table, function)
    return evaluation.context_count > 0 and evaluation.min_confidence >= min_confidence
