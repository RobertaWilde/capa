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

"""Call-context modeling for capa reachability analysis.

The package assembles the ``function - context - conclusion - confidence``
table *before* rule matching.  See :mod:`capa.analysis.call_context` for the
data model and the iterative, cycle-safe assembly algorithm.
"""

from capa.analysis.call_context import (
    BASE_CONFIDENCE,
    CONFIDENCE_LEVEL_ORDER,
    CallEdge,
    FlowKind,
    Conclusion,
    Confidence,
    ContextRow,
    ReturnFlow,
    SourceKind,
    CallContext,
    ContextTable,
    FunctionNode,
    ContextStatus,
    VerdictStatus,
    ConfidenceLevel,
    ParameterSource,
    CallContextGraph,
    FunctionContextEvaluation,
    build_context_table,
    confidence_level_for,
    graph_from_extractor,
    assemble_context_table,
    is_context_trustworthy,
    assemble_before_analysis,
    evaluate_function_context,
    context_confidence_for_function,
)

__all__ = [
    "BASE_CONFIDENCE",
    "CONFIDENCE_LEVEL_ORDER",
    "CallContext",
    "CallContextGraph",
    "CallEdge",
    "Confidence",
    "ConfidenceLevel",
    "Conclusion",
    "ContextRow",
    "ContextStatus",
    "ContextTable",
    "FlowKind",
    "FunctionContextEvaluation",
    "FunctionNode",
    "ParameterSource",
    "ReturnFlow",
    "SourceKind",
    "VerdictStatus",
    "assemble_context_table",
    "assemble_before_analysis",
    "build_context_table",
    "confidence_level_for",
    "context_confidence_for_function",
    "evaluate_function_context",
    "graph_from_extractor",
    "is_context_trustworthy",
]
