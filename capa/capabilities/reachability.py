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
Reachability-aware capability matching helpers.

The canonical implementation lives in :mod:`capa.analysis.reachability`
(the ``function - reachability - call edge`` index and the single
propagation pass) and :mod:`capa.analysis.callgraph` (the extractor
bridge).  This module re-exports that public API under the
``capa.capabilities`` namespace for convenience.
"""

from capa.analysis.callgraph import (
    build_index_from_handles,
    build_index_from_extractor,
    analyze_extractor_reachability,
)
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
    "CallGraph",
    "CallGraphIndex",
    "CallGraphReachability",
    "ReachabilityConfig",
    "ReachabilityEvidence",
    "ReachabilityMode",
    "ReachabilityReason",
    "ReachabilityReport",
    "ReachabilityResult",
    "ReachabilityStatus",
    "ReachabilityAnalyzer",
    "ReachabilityIndex",
    "FunctionNode",
    "PruningRationale",
    "build_call_graph_index",
    "compute_reachability",
    "propagate_reachability",
    "analyze_reachability",
    "analyze_extractor_reachability",
    "build_index_from_extractor",
    "build_index_from_handles",
]
