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
Static analysis helpers that run before rule matching.

The :mod:`capa.analysis.reachability` module provides the
``function -> reachability -> call edges`` index and the single
reachability propagation pass used to prune functions that cannot be
reached from any entry point.
"""

from capa.analysis.reachability import (
    CallEdge,
    CallGraph,
    AddressLike,
    CallEdgeKind,
    FunctionNode,
    CallGraphIndex,
    PruningRationale,
    ReachabilityMode,
    ReachabilityIndex,
    ReachabilityConfig,
    ReachabilityReason,
    ReachabilityReport,
    ReachabilityResult,
    ReachabilityStatus,
    ReachabilityAnalyzer,
    ReachabilityEvidence,
    CallGraphReachability,
    analyze_reachability,
    compute_reachability,
    build_call_graph_index,
    propagate_reachability,
)

__all__ = [
    "AddressLike",
    "CallEdge",
    "CallEdgeKind",
    "CallGraphIndex",
    "CallGraph",
    "CallGraphReachability",
    "ReachabilityAnalyzer",
    "ReachabilityIndex",
    "ReachabilityConfig",
    "ReachabilityEvidence",
    "ReachabilityMode",
    "ReachabilityReason",
    "ReachabilityReport",
    "ReachabilityResult",
    "ReachabilityStatus",
    "FunctionNode",
    "PruningRationale",
    "build_call_graph_index",
    "compute_reachability",
    "propagate_reachability",
    "analyze_reachability",
]
