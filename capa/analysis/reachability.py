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

"""
Call-graph reachability index and propagation for capa.

Rule matching in capa walks every function recognized by the extractor.
Some of those functions are dead code: they are never referenced by any
call path starting at an entry point (program entry point, exported
function, ...).  Features extracted from such functions can produce
capability matches for behavior that the sample never invokes.

This module introduces the structural index required before matching:

    CallGraphIndex
        function address  ->  FunctionNode(reachability state, outgoing CallEdges)
        CallEdge          ->  source function -> target function
                             (or an unresolved indirect call with target=None)

A single iterative worklist propagation (:meth:`CallGraphIndex.propagate`)
computes reachability from the entry roots.  Nodes are marked when they
are enqueued, so recursion (``f -> f``) and arbitrary propagation cycles
(``a -> b -> c -> a``) terminate in O(V + E) time.

The core is backend-agnostic: it keys on plain integer addresses and
explicit edges.  Extractors (vivisect, IDA, Ghidra, ...) and tests can
populate the index directly; :mod:`capa.analysis.callgraph` bridges a
:class:`capa.features.extractors.base_extractor.StaticFeatureExtractor`
to this index.
"""

from __future__ import annotations

import time
import logging
from enum import Enum
from typing import TYPE_CHECKING, Any, Union, Iterable, Optional, Sequence, cast
from collections import deque
from dataclasses import field, dataclass

if TYPE_CHECKING:
    from capa.features.address import Address

logger = logging.getLogger(__name__)

# An address accepted by the index.  capa addresses such as
# ``AbsoluteVirtualAddress`` are ``int`` subclasses; plain ints are also
# accepted (and normalized) so the core stays usable in unit tests and
# with synthetic graphs.
AddressLike = Union[int, "Address"]


def _addr(value: AddressLike) -> int:
    """normalize a capa address or plain int to a hashable integer key."""
    if isinstance(value, int):
        return value
    # non-int capa addresses (process/thread/call) never occur in static
    # graphs; int-subclass addresses such as AbsoluteVirtualAddress hit the
    # isinstance branch above.
    return int(cast(Any, value))


class ReachabilityStatus(str, Enum):
    """the reachability state of a function node after propagation."""

    REACHABLE = "reachable"
    UNREACHABLE = "unreachable"


class CallEdgeKind(str, Enum):
    """how a call edge was resolved."""

    DIRECT = "direct"
    # the call target was not a statically known immediate/PC-relative target
    # (e.g. ``call eax``, ``call [edx+4]``) or was resolved through a
    # register/pointer analysis to a concrete target.
    INDIRECT = "indirect"


# Convenience alias matching the wording of the task specification.
EdgeKind = CallEdgeKind


class ReachabilityReason(str, Enum):
    """why a function is reachable (or why it was not reached)."""

    ENTRY = "entry"
    CALL = "call"
    NONE = "none"


class ReachabilityMode(str, Enum):
    """how the matching pipeline uses reachability results."""

    # skip rule matching inside functions proven unreachable.
    PRUNE = "prune"
    # still match every function, but record and report reachability.
    ANNOTATE = "annotate"
    # do not build or apply reachability analysis (legacy behavior).
    OFF = "off"


@dataclass(frozen=True)
class CallEdge:
    """
    A single call edge in the function call graph.

    Attributes:
        source: address of the caller function.
        target: address of the callee function, or ``None`` for an indirect
            call whose target could not be resolved statically.
        kind: whether the edge is a direct or indirect call.
        call_site: address of the call instruction, when known.
        detail: optional human-readable detail (e.g. ``call eax`` or an
            import name) used in pruning rationale.
    """

    source: int
    target: Optional[int]
    kind: CallEdgeKind = CallEdgeKind.DIRECT
    call_site: Optional[int] = None
    detail: Optional[str] = None

    def __init__(
        self,
        source: AddressLike,
        target: Optional[AddressLike] = None,
        kind: Union[CallEdgeKind, str, None] = None,
        call_site: Optional[AddressLike] = None,
        detail: Optional[str] = None,
    ):
        object.__setattr__(self, "source", _addr(source))
        object.__setattr__(self, "target", None if target is None else _addr(target))
        if kind is None:
            kind = CallEdgeKind.INDIRECT if self.target is None else CallEdgeKind.DIRECT
        elif not isinstance(kind, CallEdgeKind):
            kind = CallEdgeKind(kind)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "call_site", None if call_site is None else _addr(call_site))
        object.__setattr__(self, "detail", detail)

    @property
    def resolved(self) -> bool:
        """True if the edge points at a concrete target function."""
        return self.target is not None

    @property
    def is_indirect(self) -> bool:
        return self.kind is CallEdgeKind.INDIRECT

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "kind": self.kind.value,
            "call_site": self.call_site,
            "detail": self.detail,
        }

    @classmethod
    def from_data(cls, data: Union[CallEdge, dict, Sequence]) -> CallEdge:
        if isinstance(data, CallEdge):
            return data
        if isinstance(data, dict):
            return cls(**data)
        # tuple/list form: (source, target) or (source, target, kind, ...)
        return cls(*data)


@dataclass
class ReachabilityEvidence:
    """
    The propagation outcome for one function.

    Attributes:
        status: reachable or unreachable.
        reason: entry root or reached via a call edge.
        root: the entry root from which the function was reached.
        via_edge: the edge used to reach the function (for ``reason=CALL``).
        depth: call-depth from the nearest entry root (roots have depth 0).
        parent: predecessor function on the BFS tree.
    """

    status: ReachabilityStatus = ReachabilityStatus.UNREACHABLE
    reason: ReachabilityReason = ReachabilityReason.NONE
    root: Optional[int] = None
    via_edge: Optional[CallEdge] = None
    depth: int = 0
    parent: Optional[int] = None

    @property
    def reachable(self) -> bool:
        return self.status is ReachabilityStatus.REACHABLE

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "reason": self.reason.value,
            "root": self.root,
            "via_edge": self.via_edge.to_dict() if self.via_edge is not None else None,
            "depth": self.depth,
            "parent": self.parent,
        }


@dataclass
class FunctionNode:
    """
    A function in the index: its identity, its outgoing call edges, and
    the reachability state assigned by propagation.

    ``enumerated`` is True for functions explicitly reported by the
    extractor's ``get_functions()``; nodes only known as call targets
    (e.g. import thunks) are False and are not candidates for pruning.
    """

    address: int
    name: Optional[str] = None
    is_entry: bool = False
    enumerated: bool = True
    edges: list[CallEdge] = field(default_factory=list)
    status: ReachabilityStatus = ReachabilityStatus.UNREACHABLE
    evidence: Optional[ReachabilityEvidence] = None

    @property
    def reachable(self) -> bool:
        return self.status is ReachabilityStatus.REACHABLE

    @property
    def outgoing_edge_count(self) -> int:
        return len(self.edges)

    def reset(self) -> None:
        self.status = ReachabilityStatus.UNREACHABLE
        self.evidence = None


@dataclass(frozen=True)
class PruningRationale:
    """
    The basis for pruning (or retaining) one function.

    This is the human/machine-readable "裁剪依据" emitted in reports.
    """

    address: int
    name: Optional[str]
    reachable: bool
    basis: str
    reason: str
    depth: int = 0
    path: tuple[int, ...] = ()

    def to_dict(self) -> dict:
        return {
            "address": self.address,
            "name": self.name,
            "reachable": self.reachable,
            "basis": self.basis,
            "reason": self.reason,
            "depth": self.depth,
            "path": list(self.path),
        }


@dataclass(frozen=True)
class ReachabilityConfig:
    """Configuration for reachability-aware matching."""

    mode: ReachabilityMode = ReachabilityMode.PRUNE

    @classmethod
    def parse(cls, value: Optional[Union[str, ReachabilityMode, ReachabilityConfig]]) -> ReachabilityConfig:
        if value is None or isinstance(value, ReachabilityConfig):
            return value if value is not None else cls()
        if isinstance(value, ReachabilityMode):
            return cls(mode=value)
        return cls(mode=ReachabilityMode(value))

    @property
    def prune(self) -> bool:
        return self.mode is ReachabilityMode.PRUNE

    @property
    def enabled(self) -> bool:
        return self.mode is not ReachabilityMode.OFF


class ReachabilityReport:
    """
    The immutable outcome of one :meth:`CallGraphIndex.propagate` pass.

    Provides sets for O(1) reachability checks during matching plus the
    evidence and rationale needed for report output.
    """

    def __init__(
        self,
        index: CallGraphIndex,
        roots: Sequence[int],
        *,
        elapsed_ms: float,
        propagation_passes: int = 1,
        visited_order: Sequence[int] = (),
    ):
        self.index = index
        self.roots: tuple[int, ...] = tuple(roots)
        self.elapsed_ms = elapsed_ms
        self.propagation_passes = propagation_passes
        self.visited_order: tuple[int, ...] = tuple(visited_order)
        # the matching mode under which this report was produced
        # ("prune" or "annotate"); the propagation itself is mode-independent.
        self.mode: str = ReachabilityMode.PRUNE.value

        self.reachable: frozenset[int] = frozenset(addr for addr, node in index.nodes.items() if node.reachable)
        self.unreachable: frozenset[int] = frozenset(addr for addr, node in index.nodes.items() if not node.reachable)

        # functions actually enumerated by the extractor that propagation
        # proved unreachable; these are the pruning candidates.
        self.pruned: frozenset[int] = frozenset(
            addr for addr, node in index.nodes.items() if node.enumerated and not node.reachable
        )

        self.indirect_edges: tuple[CallEdge, ...] = tuple(
            edge for edge in index.edges if edge.kind is CallEdgeKind.INDIRECT
        )
        self.unresolved_indirect_edges: tuple[CallEdge, ...] = tuple(
            edge for edge in self.indirect_edges if edge.target is None
        )

    # -- queries -----------------------------------------------------------

    def is_reachable(self, address: AddressLike) -> bool:
        return _addr(address) in self.reachable

    def is_unreachable(self, address: AddressLike) -> bool:
        return _addr(address) in self.unreachable

    @property
    def reachable_functions(self) -> tuple[FunctionNode, ...]:
        """the reachable function nodes, sorted by address."""
        return tuple(node for node in self.index.functions if node.reachable)

    @property
    def unreachable_functions(self) -> tuple[FunctionNode, ...]:
        """all unreachable function nodes (including edge-only placeholders)."""
        return tuple(node for node in self.index.functions if not node.reachable)

    @property
    def pruned_functions(self) -> tuple[FunctionNode, ...]:
        """enumerated functions proven unreachable: the pruning candidates."""
        return tuple(node for node in self.index.functions if node.enumerated and not node.reachable)

    def status_of(self, address: AddressLike) -> ReachabilityStatus:
        addr = _addr(address)
        node = self.index.get_function(addr)
        if node is None:
            # unknown endpoints are conservatively treated as reachable:
            # the index only contains graph nodes, and callers should not
            # prune addresses they never indexed.
            return ReachabilityStatus.REACHABLE
        return node.status

    def evidence_of(self, address: AddressLike) -> Optional[ReachabilityEvidence]:
        node = self.index.get_function(_addr(address))
        return node.evidence if node is not None else None

    def path_for(self, address: AddressLike) -> tuple[int, ...]:
        """reconstruct the BFS tree path from the entry root to ``address``."""
        addr = _addr(address)
        path: list[int] = []
        seen: set[int] = set()
        cur: Optional[int] = addr
        while cur is not None and cur not in seen:
            seen.add(cur)
            path.append(cur)
            node = self.index.get_function(cur)
            if node is None or node.evidence is None:
                break
            if node.evidence.reason is ReachabilityReason.ENTRY:
                break
            cur = node.evidence.parent
        path.reverse()
        return tuple(path)

    # -- rationale ---------------------------------------------------------

    def explain(self, address: AddressLike) -> str:
        """return a human-readable pruning/reachability basis for one function."""
        addr = _addr(address)
        node = self.index.get_function(addr)
        if node is None:
            return f"0x{addr:x}: not present in the call graph index; treated as reachable"

        if node.reachable:
            evidence = node.evidence
            assert evidence is not None
            if evidence.reason is ReachabilityReason.ENTRY:
                kind = "entry root" if node.is_entry else "propagation root"
                return f"0x{addr:x} ({node.name or 'unnamed'}): reachable as a {kind}"
            path = " -> ".join(f"0x{step:x}" for step in self.path_for(addr))
            via = evidence.via_edge
            site = f" at call site 0x{via.call_site:x}" if via is not None and via.call_site is not None else ""
            return (
                f"0x{addr:x} ({node.name or 'unnamed'}): reachable via "
                f"{evidence.reason.value} edge{site}; call path: {path}"
            )

        return self._pruning_basis(node)

    def _pruning_basis(self, node: FunctionNode) -> str:
        n_roots = len(self.roots)
        n_edges = len(self.index.edges)
        if n_roots == 0:
            basis = (
                f"0x{node.address:x} ({node.name or 'unnamed'}): no entry roots were "
                f"provided; reachability propagation could not seed the graph"
            )
        else:
            basis = (
                f"0x{node.address:x} ({node.name or 'unnamed'}): no call path from any of "
                f"the {n_roots} entry root(s) reaches this function across the "
                f"{n_edges} indexed call edge(s)"
            )
        if node.outgoing_edge_count:
            basis += f"; it defines {node.outgoing_edge_count} outgoing edge(s) but is itself unreferenced"
        return basis

    def rationale(self, *, only_pruned: bool = True) -> list[PruningRationale]:
        """
        return the pruning basis for every pruned (or every indexed) function.

        The list is sorted by address for deterministic output.
        """
        entries: list[PruningRationale] = []
        for node in sorted(self.index.nodes.values(), key=lambda n: n.address):
            if only_pruned and node.reachable:
                continue
            if only_pruned and not node.enumerated:
                continue
            evidence = node.evidence
            if node.reachable and evidence is not None:
                reason = evidence.reason.value
                depth = evidence.depth
                path = self.path_for(node.address)
                basis = self.explain(node.address)
            else:
                reason = ReachabilityReason.NONE.value
                depth = 0
                path = ()
                basis = self._pruning_basis(node)
            entries.append(
                PruningRationale(
                    address=node.address,
                    name=node.name,
                    reachable=node.reachable,
                    basis=basis,
                    reason=reason,
                    depth=depth,
                    path=path,
                )
            )
        return entries

    def summary(self) -> dict:
        return {
            "function_count": len(self.index.nodes),
            "enumerated_function_count": sum(1 for n in self.index.nodes.values() if n.enumerated),
            "entry_count": len(self.roots),
            "reachable_count": len(self.reachable),
            "unreachable_count": len(self.unreachable),
            "pruned_count": len(self.pruned),
            "edge_count": len(self.index.edges),
            "direct_edge_count": sum(1 for e in self.index.edges if e.kind is CallEdgeKind.DIRECT),
            "indirect_edge_count": len(self.indirect_edges),
            "unresolved_indirect_edge_count": len(self.unresolved_indirect_edges),
            "analysis_time_ms": round(self.elapsed_ms, 3),
            "propagation_passes": self.propagation_passes,
        }

    def to_dict(self, *, include_functions: bool = True, include_edges: bool = True) -> dict:
        data: dict = {"summary": self.summary(), "roots": list(self.roots)}
        if include_edges:
            data["edges"] = [
                edge.to_dict()
                for edge in sorted(self.index.edges, key=lambda e: (e.source, e.call_site or 0, e.target or 0))
            ]
        if include_functions:
            functions = []
            for node in sorted(self.index.nodes.values(), key=lambda n: n.address):
                functions.append({
                    "address": node.address,
                    "name": node.name,
                    "is_entry": node.is_entry,
                    "enumerated": node.enumerated,
                    "reachable": node.reachable,
                    "outgoing_edge_count": node.outgoing_edge_count,
                    "evidence": node.evidence.to_dict() if node.evidence is not None else None,
                })
            data["functions"] = functions
        data["pruned"] = [entry.to_dict() for entry in self.rationale(only_pruned=True)]
        return data

    def __repr__(self) -> str:
        return (
            f"ReachabilityReport(functions={len(self.index.nodes)}, "
            f"reachable={len(self.reachable)}, pruned={len(self.pruned)}, "
            f"edges={len(self.index.edges)}, elapsed={self.elapsed_ms:.3f}ms)"
        )


# Backwards/naming alias for callers that expect the "Result" terminology.
ReachabilityResult = ReachabilityReport  # type: ignore[assignment]


class CallGraphIndex:
    """
    The ``function - reachability - call edge`` index.

    Build the index by registering functions and call edges, then run
    exactly one :meth:`propagate` pass before rule matching.  The index
    keeps the mutable per-node propagation state, while the returned
    :class:`ReachabilityReport` is the stable query/view object used by
    the matching loop and renderers.
    """

    def __init__(self):
        self._nodes: dict[int, FunctionNode] = {}
        self._outgoing: dict[int, list[CallEdge]] = {}
        self._edges: list[CallEdge] = []
        # explicitly registered entry roots, in registration order, de-duplicated.
        self._entries: list[int] = []
        self._entry_set: set[int] = set()

    # -- construction ------------------------------------------------------

    def add_function(
        self,
        address: AddressLike,
        name: Optional[str] = None,
        *,
        is_entry: bool = False,
        enumerated: bool = True,
    ) -> FunctionNode:
        """register (or return the existing node for) a function."""
        addr = _addr(address)
        node = self._nodes.get(addr)
        if node is None:
            node = FunctionNode(address=addr, name=name, is_entry=is_entry, enumerated=enumerated)
            self._nodes[addr] = node
            self._outgoing[addr] = []
        else:
            if name is not None:
                node.name = name
            if is_entry:
                node.is_entry = True
            # an explicitly added function upgrades an edge-only placeholder.
            node.enumerated = node.enumerated or enumerated
        if is_entry and addr not in self._entry_set:
            self._entry_set.add(addr)
            self._entries.append(addr)
        return node

    def add_entry(self, address: AddressLike, name: Optional[str] = None) -> FunctionNode:
        """register an entry root (program entry point, export, ...)."""
        return self.add_function(address, name=name, is_entry=True)

    def add_call_edge(
        self,
        source: Union[AddressLike, CallEdge],
        target: Optional[AddressLike] = None,
        kind: Union[CallEdgeKind, str, None] = None,
        *,
        call_site: Optional[AddressLike] = None,
        detail: Optional[str] = None,
    ) -> CallEdge:
        """
        register a call edge ``source -> target``.

        Endpoints are registered as nodes automatically so graphs can be
        assembled from edges alone.  A ``target=None`` edge represents an
        unresolved indirect call and is preserved in the index but does
        not propagate to a concrete callee.

        A pre-built :class:`CallEdge` may be passed as the first argument.
        """
        edge: CallEdge
        if isinstance(source, CallEdge):
            edge = source
        else:
            edge = CallEdge(source, target, kind=kind, call_site=call_site, detail=detail)
        source_node = self.add_function(edge.source)
        source_node.edges.append(edge)
        self._outgoing[edge.source].append(edge)
        self._edges.append(edge)
        if edge.target is not None:
            # edge-only placeholder; do not override an explicit function node.
            self.add_function(edge.target, enumerated=False)
        return edge

    # common short aliases
    add_edge = add_call_edge
    add_call = add_call_edge

    # -- accessors ---------------------------------------------------------

    @property
    def nodes(self) -> dict[int, FunctionNode]:
        return self._nodes

    @property
    def edges(self) -> tuple[CallEdge, ...]:
        return tuple(self._edges)

    @property
    def entries(self) -> tuple[int, ...]:
        return tuple(self._entries)

    @property
    def functions(self) -> tuple[FunctionNode, ...]:
        return tuple(sorted(self._nodes.values(), key=lambda n: n.address))

    def addresses(self) -> tuple[int, ...]:
        return tuple(sorted(self._nodes.keys()))

    def get_function(self, address: AddressLike) -> Optional[FunctionNode]:
        return self._nodes.get(_addr(address))

    def __contains__(self, address: object) -> bool:
        try:
            return _addr(address) in self._nodes  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

    def __len__(self) -> int:
        return len(self._nodes)

    def edges_from(self, address: AddressLike) -> tuple[CallEdge, ...]:
        return tuple(self._outgoing.get(_addr(address), ()))

    outgoing_edges = edges_from

    def has_call_data(self) -> bool:
        """True if the index contains at least one call edge."""
        return bool(self._edges)

    # -- propagation -------------------------------------------------------

    def propagate(
        self,
        roots: Optional[Iterable[AddressLike]] = None,
    ) -> ReachabilityReport:
        """
        run the single reachability propagation pass.

        This is a iterative worklist BFS.  Every reachable node is marked
        before it is enqueued and enqueued at most once, which makes the
        pass linear in the number of nodes and edges and safe for
        recursion and cycles.

        Args:
            roots: explicit entry roots.  When omitted, the nodes registered
                via :meth:`add_entry` (``is_entry=True``) are used.  An
                empty/missing root address is still seeded as a reachable
                node (the "empty entry function" case).

        Returns:
            the :class:`ReachabilityReport` describing the result.
        """
        started = time.perf_counter()

        if roots is None:
            root_addrs = list(self._entries)
        else:
            root_addrs = list(dict.fromkeys(_addr(root) for root in roots))

        # reset previous propagation state so the index is reusable in tests.
        for node in self._nodes.values():
            node.reset()

        queue: deque[int] = deque()
        visited_order: list[int] = []

        for root in root_addrs:
            seed_node = self._nodes.get(root)
            if seed_node is None:
                # an entry function with no registered body/edges: register it
                # as a node so it is recorded as reachable.
                seed_node = self.add_entry(root)
            if seed_node.reachable:
                continue
            seed_node.status = ReachabilityStatus.REACHABLE
            seed_node.evidence = ReachabilityEvidence(
                status=ReachabilityStatus.REACHABLE,
                reason=ReachabilityReason.ENTRY,
                root=root,
                depth=0,
                parent=None,
            )
            queue.append(root)

        while queue:
            current = queue.popleft()
            visited_order.append(current)
            current_node = self._nodes[current]
            current_evidence = current_node.evidence
            assert current_evidence is not None
            evidence_root = current_evidence.root
            depth = current_evidence.depth

            for edge in self._outgoing.get(current, ()):
                target = edge.target
                if target is None:
                    # unresolved indirect call: preserve the edge in the index
                    # and report, but there is no concrete node to traverse.
                    logger.debug(
                        "reachability: unresolved indirect call at 0x%x from 0x%x",
                        edge.call_site or current,
                        current,
                    )
                    continue

                target_node = self._nodes.get(target)
                if target_node is None:
                    # defensive: add_call_edge already registers endpoints.
                    target_node = self.add_function(target, enumerated=False)

                if target_node.reachable:
                    # already visited: covers self-recursion and cycles.
                    continue

                target_node.status = ReachabilityStatus.REACHABLE
                target_node.evidence = ReachabilityEvidence(
                    status=ReachabilityStatus.REACHABLE,
                    reason=ReachabilityReason.CALL,
                    root=evidence_root,
                    via_edge=edge,
                    depth=depth + 1,
                    parent=current,
                )
                queue.append(target)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        report = ReachabilityReport(
            self,
            roots=root_addrs,
            elapsed_ms=elapsed_ms,
            propagation_passes=1,
            visited_order=visited_order,
        )
        logger.debug(
            "reachability propagation: %d functions, %d edges, %d roots, %d reachable, %d pruned in %.3f ms",
            len(self._nodes),
            len(self._edges),
            len(root_addrs),
            len(report.reachable),
            len(report.pruned),
            elapsed_ms,
        )
        return report

    # vocabulary alias for callers that prefer analyzer.analyze(...)
    analyze = propagate

    # -- serialization -----------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "entries": list(self._entries),
            "functions": [
                {
                    "address": node.address,
                    "name": node.name,
                    "is_entry": node.is_entry,
                    "enumerated": node.enumerated,
                    "edges": [edge.to_dict() for edge in node.edges],
                }
                for node in sorted(self._nodes.values(), key=lambda n: n.address)
            ],
        }


# The task specification refers to the index as the call graph index;
# provide the most common alternative class name.
CallGraph = CallGraphIndex

# Alternative naming for the same index/analyzer.  ``analyze`` is an alias
# for the single propagation pass so callers can use either vocabulary.
ReachabilityIndex = CallGraphIndex
ReachabilityAnalyzer = CallGraphIndex
CallGraphReachability = CallGraphIndex


def build_call_graph_index(
    functions: Optional[Iterable[AddressLike | tuple[AddressLike, Optional[str]]]] = None,
    edges: Optional[Iterable[Union[CallEdge, dict, Sequence]]] = None,
    roots: Optional[Iterable[AddressLike]] = None,
) -> CallGraphIndex:
    """
    convenience builder for synthetic/unit-test graphs.

    Args:
        functions: addresses, or ``(address, name)`` pairs.
        edges: :class:`CallEdge` instances, dicts, or ``(source, target)`` tuples.
        roots: optional entry roots; if omitted, functions registered via
            ``functions`` are not marked as entries (use
            :meth:`CallGraphIndex.add_entry` or pass ``roots``).
    """
    index = CallGraphIndex()
    for item in functions or ():
        if isinstance(item, tuple):
            address, name = item[0], item[1] if len(item) > 1 else None
            index.add_function(address, name=name)
        else:
            index.add_function(item)
    for edge in edges or ():
        if isinstance(edge, CallEdge):
            index.add_call_edge(edge)
        elif isinstance(edge, dict):
            index.add_call_edge(**edge)
        else:
            index.add_call_edge(*edge)
    for root in roots or ():
        index.add_entry(root)
    return index


def compute_reachability(
    functions: Optional[Iterable[AddressLike | tuple[AddressLike, Optional[str]]]] = None,
    edges: Optional[Iterable[Union[CallEdge, dict, Sequence]]] = None,
    roots: Optional[Iterable[AddressLike]] = None,
) -> ReachabilityReport:
    """
    build an index from plain data and run one propagation pass.

    This is the simplest entry point for tests and scripts:

    >>> report = compute_reachability(
    ...     functions=[0x1000, 0x2000, 0x3000],
    ...     edges=[(0x1000, 0x2000)],
    ...     roots=[0x1000],
    ... )
    >>> sorted(report.reachable)
    [4096, 8192]
    >>> sorted(report.pruned)
    [12288]
    """
    index = build_call_graph_index(functions=functions, edges=edges, roots=roots)
    return index.propagate(roots=roots)


def propagate_reachability(index: CallGraphIndex, roots: Optional[Iterable[AddressLike]] = None) -> ReachabilityReport:
    """functional wrapper around :meth:`CallGraphIndex.propagate`."""
    return index.propagate(roots=roots)


# alternative verb for the one-shot build + propagate entry point.
analyze_reachability = compute_reachability
