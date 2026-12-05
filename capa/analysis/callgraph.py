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
Bridge between static feature extractors and the reachability index.

Extractors expose call-graph data through two optional methods on
:class:`capa.features.extractors.base_extractor.StaticFeatureExtractor`:

* ``get_entry_points()`` -> entry root addresses (program entry point,
  exported functions, ...), and
* ``extract_call_edges(function_handle)`` -> :class:`CallEdge` instances
  for the calls made by one function.

Backends that do not implement these (or return no edges) yield an index
without call data; the matching pipeline then falls back to analyzing every
function, preserving the legacy behavior and full rule compatibility.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Sequence, cast

from capa.analysis.reachability import (
    CallEdge,
    CallGraphIndex,
    ReachabilityReport,
)

if TYPE_CHECKING:
    from capa.features.extractors.base_extractor import FunctionHandle, StaticFeatureExtractor

logger = logging.getLogger(__name__)


def _address_int(address: object) -> int:
    if isinstance(address, int):
        return address
    return int(cast(Any, address))


def build_index_from_handles(
    extractor: StaticFeatureExtractor,
    functions: list[FunctionHandle],
    *,
    extra_roots: Optional[Sequence[object]] = None,
) -> CallGraphIndex:
    """
    build the ``function - reachability - call edge`` index from an extractor.

    All the given function handles (typically the materialized result of
    ``extractor.get_functions()``) are registered
    first, so the index's function set matches the functions that rule
    matching would otherwise walk.  Call edges are then collected per
    function via the extractor's optional ``extract_call_edges`` hook.

    Args:
        extra_roots: additional addresses treated as entry roots.  This is
            used by ``--restrict-to-functions`` so that explicitly selected
            functions are never pruned.
    """
    index = CallGraphIndex()

    for function_handle in functions:
        name: Optional[str] = None
        try:
            name = extractor.get_function_name(function_handle.address)
        except Exception:  # noqa: BLE001 - name lookup is best-effort
            name = None
        if not name:
            display_name = getattr(extractor, "get_function_display_name", None)
            if callable(display_name):
                try:
                    name = display_name(function_handle.address)
                except Exception:  # noqa: BLE001 - name lookup is best-effort
                    name = None
        index.add_function(function_handle.address, name=name)

    roots: list[int] = []
    seen_roots: set[int] = set()

    def add_root(address: object) -> None:
        addr = _address_int(address)
        if addr not in seen_roots:
            seen_roots.add(addr)
            roots.append(addr)
            index.add_entry(addr)

    # backend-provided roots (program entry point, exports, ...).
    get_entry_points = getattr(extractor, "get_entry_points", None)
    if callable(get_entry_points):
        try:
            for address in get_entry_points():
                add_root(address)
        except Exception:  # noqa: BLE001 - entry discovery must not break matching
            logger.debug("extractor %s failed to provide entry points", type(extractor).__name__, exc_info=True)

    # explicit roots, e.g. functions selected via --restrict-to-functions.
    for address in extra_roots or ():
        add_root(address)

    # roots installed by FunctionFilter (direct library/test usage and the
    # CLI --restrict-to-functions path): the filtered functions are the
    # caller's explicit analysis scope.
    filtered_roots = getattr(extractor, "_reachability_roots", None)
    for address in filtered_roots or ():
        add_root(address)

    extract_call_edges = getattr(extractor, "extract_call_edges", None)
    if callable(extract_call_edges):
        for function_handle in functions:
            try:
                edges = list(extract_call_edges(function_handle))
            except Exception:  # noqa: BLE001 - one bad function must not abort analysis
                logger.debug(
                    "call edge extraction failed for function 0x%x",
                    _address_int(function_handle.address),
                    exc_info=True,
                )
                continue
            for edge in edges:
                if isinstance(edge, CallEdge):
                    index.add_call_edge(
                        edge.source,
                        edge.target,
                        kind=edge.kind,
                        call_site=edge.call_site,
                        detail=edge.detail,
                    )
                else:
                    # tolerate plain (source, target) tuples from custom extractors.
                    index.add_call_edge(*edge)

    logger.debug(
        "built call graph index from %s: %d functions, %d edges, %d roots",
        type(extractor).__name__,
        len(index),
        len(index.edges),
        len(index.entries),
    )
    return index


def build_index_from_extractor(
    extractor: StaticFeatureExtractor,
    *,
    extra_roots: Optional[Sequence[object]] = None,
) -> CallGraphIndex:
    """
    materialize ``extractor.get_functions()`` and build the index.

    Prefer :func:`build_index_from_handles` when the caller already holds
    the function handles (the matching pipeline does), to avoid walking
    the extractor's functions twice.
    """
    return build_index_from_handles(extractor, list(extractor.get_functions()), extra_roots=extra_roots)


def analyze_extractor_reachability(
    extractor: StaticFeatureExtractor,
    *,
    extra_roots: Optional[Sequence[object]] = None,
) -> Optional[ReachabilityReport]:
    """
    build the index and run the single reachability propagation pass.

    Returns ``None`` when the extractor does not provide any call edges,
    so callers can fall back to legacy all-functions matching instead of
    pruning based on an empty graph.
    """
    index = build_index_from_extractor(extractor, extra_roots=extra_roots)
    if not index.has_call_data():
        logger.info(
            "call graph unavailable for %s; reachability pruning disabled (analyzing all %d functions)",
            type(extractor).__name__,
            len(index),
        )
        return None
    return index.propagate()
