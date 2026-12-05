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

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import pytest

import capa.rules
import capa.loader
import capa.render.json
import capa.capabilities.common
import capa.render.result_document as rdoc
from capa.features.common import String, Feature
from capa.features.address import Address, AbsoluteVirtualAddress
from capa.analysis.reachability import (
    CallEdge,
    CallEdgeKind,
    CallGraphIndex,
    ReachabilityMode,
    ReachabilityConfig,
    ReachabilityReason,
    ReachabilityStatus,
    compute_reachability,
    build_call_graph_index,
)
from capa.features.extractors.null import (
    FunctionFeatures,
    NullStaticFeatureExtractor,
)
from capa.features.extractors.base_extractor import SampleHashes, FunctionFilter

# ---------------------------------------------------------------------------
# core index structure: function - reachability - call edge
# ---------------------------------------------------------------------------


def test_call_graph_index_holds_functions_reachability_and_edges():
    index = CallGraphIndex()
    node = index.add_function(0x1000, name="entry")
    index.add_entry(0x2000, name="exported")
    edge = index.add_call_edge(0x1000, 0x3000, call_site=0x1010)

    assert node.address == 0x1000
    entry_node = index.get_function(0x1000)
    assert entry_node is not None
    assert entry_node.name == "entry"
    assert 0x2000 in index and 0x9999 not in index
    assert edge in index.edges
    assert index.edges_from(0x1000) == (edge,)
    assert index.get_function(0x3000) is not None  # endpoint auto-registered
    assert index.entries == (0x2000,)

    report = index.propagate(roots=[0x2000])
    assert report.propagation_passes == 1
    assert report.status_of(0x2000) is ReachabilityStatus.REACHABLE
    root_evidence = report.evidence_of(0x2000)
    assert root_evidence is not None
    assert root_evidence.reason is ReachabilityReason.ENTRY
    assert report.status_of(0x1000) is ReachabilityStatus.UNREACHABLE


def test_compute_reachability_accepts_plain_tuples():
    report = compute_reachability(
        functions=[0x1000, (0x2000, "live"), 0x3000],
        edges=[(0x1000, 0x2000)],
        roots=[0x1000],
    )
    assert report.reachable == frozenset({0x1000, 0x2000})
    assert report.pruned == frozenset({0x3000})
    live_node = report.index.get_function(0x2000)
    assert live_node is not None
    assert live_node.name == "live"


# ---------------------------------------------------------------------------
# boundary 1: empty entry function (root with no body / no edges)
# ---------------------------------------------------------------------------


def test_empty_entry_function_is_still_reachable():
    # the entry exists as a function but has no calls at all.
    report = compute_reachability(
        functions=[0x1000, 0x2000, 0x3000],
        edges=[(0x2000, 0x3000)],
        roots=[0x1000],
    )
    assert report.is_reachable(0x1000)
    entry_evidence = report.evidence_of(0x1000)
    assert entry_evidence is not None
    assert entry_evidence.reason is ReachabilityReason.ENTRY
    assert entry_evidence.depth == 0
    # the unrelated call chain is dead because its root is not an entry.
    assert report.is_unreachable(0x2000)
    assert report.is_unreachable(0x3000)
    assert report.pruned == frozenset({0x2000, 0x3000})


def test_entry_address_without_registered_function_is_seeded():
    # entry point reported by the extractor but absent from get_functions()
    # (e.g. a bare entry stub): propagation must not drop the root.
    index = CallGraphIndex()
    index.add_function(0x2000)
    index.add_call_edge(0x4000, 0x2000)

    report = index.propagate(roots=[0x4000])
    assert report.is_reachable(0x4000)
    assert report.is_reachable(0x2000)
    missing_entry_evidence = report.evidence_of(0x4000)
    assert missing_entry_evidence is not None
    assert missing_entry_evidence.reason is ReachabilityReason.ENTRY


# ---------------------------------------------------------------------------
# boundary 2: indirect calls
# ---------------------------------------------------------------------------


def test_unresolved_indirect_call_is_indexed_but_not_traversed():
    index = CallGraphIndex()
    index.add_entry(0x1000, name="caller")
    index.add_function(0x2000, name="possible_target")
    edge = index.add_call_edge(
        0x1000,
        None,
        kind=CallEdgeKind.INDIRECT,
        call_site=0x1010,
        detail="call eax",
    )

    report = index.propagate()

    assert edge.is_indirect and not edge.resolved
    assert edge in report.unresolved_indirect_edges
    assert report.summary()["indirect_edge_count"] == 1
    assert report.summary()["unresolved_indirect_edge_count"] == 1
    # the caller is reachable; the unknown target set cannot be expanded,
    # so the concrete unrelated function stays prunable.
    assert report.is_reachable(0x1000)
    assert report.is_unreachable(0x2000)
    assert report.pruned == frozenset({0x2000})

    # the index and rationale remain JSON serializable for report output.
    payload = report.to_dict()
    encoded = json.dumps(payload)
    assert "call eax" in encoded
    assert payload["summary"]["propagation_passes"] == 1


def test_resolved_indirect_call_propagates_to_target():
    index = CallGraphIndex()
    index.add_entry(0x1000)
    index.add_call_edge(
        CallEdge(0x1000, 0x2000, kind="indirect", call_site=0x1010, detail="mov eax, sub_2000; call eax")
    )
    report = index.propagate()
    assert report.is_reachable(0x2000)
    evidence = report.evidence_of(0x2000)
    assert evidence is not None
    assert evidence.reason is ReachabilityReason.CALL
    assert evidence.via_edge is not None
    assert evidence.via_edge.kind is CallEdgeKind.INDIRECT
    assert report.path_for(0x2000) == (0x1000, 0x2000)


def test_indirect_edge_constructor_infers_kind_from_target():
    direct = CallEdge(0x1, 0x2)
    indirect = CallEdge(0x1, None)
    assert direct.kind is CallEdgeKind.DIRECT
    assert indirect.kind is CallEdgeKind.INDIRECT
    assert CallEdge(0x1, 0x2, kind="indirect").kind is CallEdgeKind.INDIRECT


# ---------------------------------------------------------------------------
# boundary 3: recursion
# ---------------------------------------------------------------------------


def test_self_recursion_terminates_propagation():
    index = CallGraphIndex()
    index.add_entry(0x1000, name="recursive")
    index.add_call_edge(0x1000, 0x1000, call_site=0x1020)
    index.add_function(0x2000)

    report = index.propagate()
    assert report.is_reachable(0x1000)
    assert report.reachable == frozenset({0x1000})
    assert report.pruned == frozenset({0x2000})
    assert report.propagation_passes == 1


def test_mutual_recursion_terminates_propagation():
    index = CallGraphIndex()
    index.add_entry(0x1000)
    index.add_call_edge(0x1000, 0x2000)
    index.add_call_edge(0x2000, 0x1000)
    report = index.propagate()
    assert report.reachable == frozenset({0x1000, 0x2000})
    assert report.pruned == frozenset()


# ---------------------------------------------------------------------------
# boundary 4: cycles during propagation
# ---------------------------------------------------------------------------


def test_cycle_in_propagation_does_not_loop_forever():
    index = CallGraphIndex()
    index.add_entry(0x1)
    # a -> b -> c -> a, plus c -> d
    index.add_call_edge(0x1, 0x2)
    index.add_call_edge(0x2, 0x3)
    index.add_call_edge(0x3, 0x1)
    index.add_call_edge(0x3, 0x4)
    # disconnected component
    index.add_function(0x5)
    index.add_function(0x6)
    index.add_call_edge(0x5, 0x6)

    report = index.propagate()
    assert report.reachable == frozenset({0x1, 0x2, 0x3, 0x4})
    assert report.pruned == frozenset({0x5, 0x6})
    # each node visited exactly once on the BFS order path accounting.
    assert len(report.visited_order) == 4


def test_propagation_can_be_rerun_and_is_deterministic():
    index = build_call_graph_index(
        functions=[0x1, 0x2, 0x3],
        edges=[(0x1, 0x2), (0x2, 0x3), (0x3, 0x2)],
        roots=[0x1],
    )
    first = index.propagate()
    second = index.propagate()
    assert first.reachable == second.reachable == frozenset({0x1, 0x2, 0x3})
    assert first.path_for(0x3) == second.path_for(0x3) == (0x1, 0x2, 0x3)


# ---------------------------------------------------------------------------
# pruning rationale output
# ---------------------------------------------------------------------------


def test_rationale_describes_basis_for_each_pruned_function():
    report = compute_reachability(
        functions=[(0x1000, "entry"), (0x3000, "dead_code")],
        edges=[(0x1000, 0x2000)],
        roots=[0x1000],
    )

    rationale = report.rationale(only_pruned=True)
    assert len(rationale) == 1
    entry = rationale[0]
    assert entry.address == 0x3000
    assert entry.name == "dead_code"
    assert entry.reachable is False
    assert "entry root" in entry.basis
    assert "0x3000" in entry.basis
    assert entry.to_dict()["reason"] == "none"

    explained = report.explain(0x3000)
    assert "no call path" in explained

    full = report.rationale(only_pruned=False)
    by_addr = {item.address: item for item in full}
    assert by_addr[0x1000].reason == "entry"
    assert by_addr[0x2000].reason == "call"


def test_report_dict_matches_result_document_model():
    report = compute_reachability(
        functions=[0x1000, 0x2000, 0x3000],
        edges=[CallEdge(0x1000, 0x2000, kind=CallEdgeKind.DIRECT, call_site=0x1010)],
        roots=[0x1000],
    )
    analysis = rdoc.ReachabilityAnalysis.from_report(report)
    encoded = analysis.model_dump_json()
    decoded = json.loads(encoded)
    assert decoded["pruned_count"] == 1
    assert decoded["edges"][0]["source"]["value"] == 0x1000
    assert decoded["edges"][0]["target"]["value"] == 0x2000
    assert decoded["pruned_functions"][0]["address"]["value"] == 0x3000
    # the model itself validates back from the serialized form.
    rdoc.ReachabilityAnalysis.model_validate(decoded)


# ---------------------------------------------------------------------------
# performance gate: 10k functions reachability analysis <= 500 ms
# ---------------------------------------------------------------------------


def test_reachability_analysis_10k_functions_under_500ms():
    n_functions = 10_000
    base = 0x10000
    step = 0x100
    rng = random.Random(68138)

    index = CallGraphIndex()
    for i in range(n_functions):
        index.add_function(base + i * step, name=f"func_{i}")
    index.add_entry(base)

    # long chain so propagation visits every node.
    for i in range(n_functions - 1):
        index.add_call_edge(base + i * step, base + (i + 1) * step)

    # dense-ish random edges, including back edges (cycles).
    for _ in range(30_000):
        source = base + rng.randrange(n_functions) * step
        target = base + rng.randrange(n_functions) * step
        index.add_call_edge(source, target)

    report = index.propagate()

    assert len(index.nodes) == n_functions
    assert len(report.reachable) == n_functions
    assert report.elapsed_ms < 500.0, f"reachability took {report.elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# pipeline integration with a graph-aware extractor
# ---------------------------------------------------------------------------


MARKER_RULE = textwrap.dedent(
    """
    rule:
      meta:
        name: phantom marker capability
        authors: [test]
        scopes:
          static: function
          dynamic: process
      features:
        - string: phantom-marker
    """
)


def marker_function(addr: int, marker: bool = False) -> FunctionFeatures:
    features: list[tuple[Address, Feature]] = (
        [(AbsoluteVirtualAddress(addr), String("phantom-marker"))] if marker else []
    )
    return FunctionFeatures(features=features, basic_blocks={})


class GraphAwareNullExtractor(NullStaticFeatureExtractor):
    """Null extractor augmented with the optional call-graph hooks."""

    def __init__(self, functions, entries, edges_by_source):
        super().__init__(
            base_address=AbsoluteVirtualAddress(0x400000),
            sample_hashes=SampleHashes.from_bytes(b"reachability-test"),
            global_features=[],
            file_features=[],
            functions=functions,
        )
        self._graph_entries = list(entries)
        self._graph_edges = dict(edges_by_source)

    def get_entry_points(self):
        for address in self._graph_entries:
            yield AbsoluteVirtualAddress(address)

    def extract_call_edges(self, fh):
        yield from self._graph_edges.get(int(fh.address), [])


def build_marker_ruleset() -> capa.rules.RuleSet:
    return capa.rules.RuleSet([capa.rules.Rule.from_yaml(MARKER_RULE)])


def marker_locations(capabilities) -> set[int]:
    return {int(address) for address, _result in capabilities.matches["phantom marker capability"]}


def test_pipeline_prunes_unreachable_function_before_matching():
    extractor = GraphAwareNullExtractor(
        functions={
            AbsoluteVirtualAddress(0x1000): marker_function(0x1000),
            AbsoluteVirtualAddress(0x2000): marker_function(0x2000, marker=True),
            AbsoluteVirtualAddress(0x3000): marker_function(0x3000, marker=True),
        },
        entries=[0x1000],
        edges_by_source={
            0x1000: [CallEdge(0x1000, 0x2000, CallEdgeKind.DIRECT, call_site=0x1010)],
        },
    )

    capabilities = capa.capabilities.common.find_capabilities(build_marker_ruleset(), extractor, disable_progress=True)

    # the marker only exists in 0x2000 (reachable) and 0x3000 (dead):
    # pruning removes the dead function's match.
    assert marker_locations(capabilities) == {0x2000}
    assert capabilities.reachability is not None
    assert capabilities.reachability.pruned == frozenset({0x3000})
    assert capabilities.reachability.mode == "prune"


def test_pipeline_annotate_mode_matches_all_but_reports_reachability():
    extractor = GraphAwareNullExtractor(
        functions={
            AbsoluteVirtualAddress(0x1000): marker_function(0x1000),
            AbsoluteVirtualAddress(0x2000): marker_function(0x2000, marker=True),
            AbsoluteVirtualAddress(0x3000): marker_function(0x3000, marker=True),
        },
        entries=[0x1000],
        edges_by_source={0x1000: [CallEdge(0x1000, 0x2000)]},
    )

    capabilities = capa.capabilities.common.find_capabilities(
        build_marker_ruleset(),
        extractor,
        disable_progress=True,
        reachability=ReachabilityConfig(ReachabilityMode.ANNOTATE),
    )

    assert marker_locations(capabilities) == {0x2000, 0x3000}
    assert capabilities.reachability is not None
    assert capabilities.reachability.mode == "annotate"
    assert capabilities.reachability.pruned == frozenset({0x3000})


def test_pipeline_off_mode_restores_legacy_behavior():
    extractor = GraphAwareNullExtractor(
        functions={
            AbsoluteVirtualAddress(0x1000): marker_function(0x1000),
            AbsoluteVirtualAddress(0x2000): marker_function(0x2000, marker=True),
            AbsoluteVirtualAddress(0x3000): marker_function(0x3000, marker=True),
        },
        entries=[0x1000],
        edges_by_source={0x1000: [CallEdge(0x1000, 0x2000)]},
    )

    capabilities = capa.capabilities.common.find_capabilities(
        build_marker_ruleset(),
        extractor,
        disable_progress=True,
        reachability=ReachabilityConfig(ReachabilityMode.OFF),
    )

    assert marker_locations(capabilities) == {0x2000, 0x3000}
    assert capabilities.reachability is None


def test_extractor_without_call_graph_keeps_all_functions_compatible():
    # plain NullStaticFeatureExtractor: no call edges are provided, so capa
    # must behave exactly as before (match every function) and stay
    # compatible with existing rules/extractors.
    extractor = NullStaticFeatureExtractor(
        base_address=AbsoluteVirtualAddress(0x400000),
        sample_hashes=SampleHashes.from_bytes(b"legacy"),
        global_features=[],
        file_features=[],
        functions={
            AbsoluteVirtualAddress(0x2000): marker_function(0x2000, marker=True),
            AbsoluteVirtualAddress(0x3000): marker_function(0x3000, marker=True),
        },
    )

    capabilities = capa.capabilities.common.find_capabilities(build_marker_ruleset(), extractor, disable_progress=True)

    assert marker_locations(capabilities) == {0x2000, 0x3000}
    assert capabilities.reachability is None


def test_function_filter_selected_functions_remain_roots():
    # mirrors tests/test_capabilities.py::test_match_specific_functions:
    # FunctionFilter narrows the analyzed set; the explicitly selected
    # function must stay reachable even though edges into it were not
    # collected for the filtered scope.
    extractor = GraphAwareNullExtractor(
        functions={
            AbsoluteVirtualAddress(0x1000): marker_function(0x1000),
            AbsoluteVirtualAddress(0x2000): marker_function(0x2000, marker=True),
            AbsoluteVirtualAddress(0x3000): marker_function(0x3000, marker=True),
        },
        entries=[0x1000],
        edges_by_source={
            0x1000: [CallEdge(0x1000, 0x2000, CallEdgeKind.DIRECT, call_site=0x1010)],
            # outgoing edge from the filtered function itself so the index
            # has call data even though the entry->0x3000 path is absent.
            0x3000: [CallEdge(0x3000, 0x4000, CallEdgeKind.DIRECT, call_site=0x3010)],
        },
    )
    filtered = FunctionFilter(extractor, {0x3000})
    assert filtered._reachability_roots == frozenset({0x3000})

    capabilities = capa.capabilities.common.find_capabilities(build_marker_ruleset(), filtered, disable_progress=True)

    # the filtered (and otherwise unreachable) function is analyzed and matches.
    assert marker_locations(capabilities) == {0x3000}
    assert capabilities.reachability is not None
    assert capabilities.reachability.is_reachable(0x3000)
    assert capabilities.reachability.is_reachable(0x4000)


def test_reachability_section_renders_in_json_report(tmp_path: Path):
    extractor = GraphAwareNullExtractor(
        functions={
            AbsoluteVirtualAddress(0x1000): marker_function(0x1000),
            AbsoluteVirtualAddress(0x2000): marker_function(0x2000, marker=True),
            AbsoluteVirtualAddress(0x3000): marker_function(0x3000, marker=True),
        },
        entries=[0x1000],
        edges_by_source={
            0x1000: [CallEdge(0x1000, 0x2000, CallEdgeKind.DIRECT, call_site=0x1010)],
        },
    )
    ruleset = build_marker_ruleset()
    capabilities = capa.capabilities.common.find_capabilities(ruleset, extractor, disable_progress=True)

    metadata = capa.loader.collect_metadata(
        ["capa", "sample.exe"],
        tmp_path / "sample.exe",
        "auto",
        [Path("rules")],
        extractor,
        capabilities,
    )
    rendered = capa.render.json.render(metadata, ruleset, capabilities.matches)
    document = json.loads(rendered)

    reachability = document["meta"]["analysis"]["reachability"]
    assert reachability["mode"] == "prune"
    assert reachability["propagation_passes"] == 1
    assert reachability["pruned_count"] == 1
    assert reachability["pruned_functions"][0]["address"]["value"] == 0x3000
    assert reachability["pruned_functions"][0]["basis"]
    assert reachability["edges"][0]["source"]["value"] == 0x1000
    assert reachability["edges"][0]["target"]["value"] == 0x2000
    function_states = {f["address"]["value"]: f for f in reachability["functions"]}
    assert function_states[0x1000]["reachable"] is True
    assert function_states[0x2000]["reachable"] is True
    assert function_states[0x3000]["reachable"] is False

    # the emitted document must validate against the result document model.
    rdoc.ResultDocument.model_validate(document)


def test_cli_reachability_mode_argument_defaults_to_prune():
    import argparse

    import capa.main

    parser = argparse.ArgumentParser()
    capa.main.install_common_args(parser, {"input_file", "reachability"})

    args = parser.parse_args(["sample.exe"])
    assert args.reachability_mode == "prune"

    args = parser.parse_args(["sample.exe", "--reachability-mode", "annotate"])
    assert args.reachability_mode == "annotate"

    args = parser.parse_args(["sample.exe", "--reachability-mode", "off"])
    assert args.reachability_mode == "off"

    with pytest.raises(SystemExit):
        parser.parse_args(["sample.exe", "--reachability-mode", "bogus"])
