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
Call-edge extraction for the vivisect backend.

This turns vivisect's decoded instructions into the explicit
``CallEdge`` stream consumed by :mod:`capa.analysis.reachability`:

* direct PC-relative calls/jumps resolve to a concrete target and are
  recorded as ``direct`` edges;
* calls through the IAT, absolute memory operands, registers or
  register+displacement memory are recorded as ``indirect`` edges;
* register-indirect calls whose constant definition can be recovered by
  :mod:`capa.features.extractors.viv.indirect_calls` are resolved to a
  concrete target when that target is a known function.

Unresolved indirect edges are preserved (with ``target=None``) so the
reachability index retains the complete call structure and the pruning
rationale can report them.
"""

from __future__ import annotations

import logging
from typing import Iterator, Optional

import vivisect.const
import envi.archs.i386.disasm
import envi.archs.amd64.disasm

from capa.analysis.reachability import CallEdge, CallEdgeKind
from capa.features.extractors.viv.helpers import get_coderef_from
from capa.features.extractors.viv.indirect_calls import NotFoundError, resolve_indirect_call

logger = logging.getLogger(__name__)

# pull out oper classes for fast isinstance checks (x86 and x64 share the
# i386 operand hierarchy for register/memory forms).
i386RegOper = envi.archs.i386.disasm.i386RegOper
i386ImmMemOper = envi.archs.i386.disasm.i386ImmMemOper
i386PcRelOper = envi.archs.i386.disasm.i386PcRelOper
i386RegMemOper = envi.archs.i386.disasm.i386RegMemOper
i386SibOper = envi.archs.i386.disasm.i386SibOper
Amd64RipRelOper = envi.archs.amd64.disasm.Amd64RipRelOper

_MEMORY_INDIRECT_OPERS = (i386ImmMemOper, Amd64RipRelOper, i386RegMemOper, i386SibOper)


def get_entry_points(vw) -> Iterator[int]:
    """
    yield the high-confidence entry roots used to seed reachability.

    For PE (and other non-ELF formats) vivisect's ``EntryPoints`` VaSet is
    populated from the real header entry point(s), so we use it together
    with the export directory (DLL/EXE API surface).

    For ELF, vivisect's parser registers *every* ``STT_FUNC`` symbol from
    ``.symtab`` as an entry point (so its analysis pass creates functions
    for all symbols); using that set would mark every named function as a
    root and defeat pruning on unstripped binaries.  Instead we seed from
    the authoritative runtime roots:

      * the ELF entry point (exposed by viv as the synthetic ``__entry``
        export),
      * ``DT_INIT`` / ``DT_FINI``,
      * real dynamic-symbol function exports (shared-library API), and
      * the ``main`` function recovered by viv's ``__libc_start_main``
        analysis or the symbol table.
    """
    seen: set[int] = set()

    def add(va) -> Optional[int]:
        if va is None:
            return None
        addr = int(va)
        if addr in seen:
            return None
        seen.add(addr)
        return addr

    def emit(va) -> Iterator[int]:
        addr = add(va)
        if addr is not None:
            yield addr

    fmt = ""
    metadata = getattr(vw, "metadata", None)
    if isinstance(metadata, dict):
        fmt = str(metadata.get("Format", "")).lower()

    if fmt == "elf":
        for export in vw.getExports():
            # tuple shape: (va, etype, name, filename)
            addr, etype, name = int(export[0]), export[1], export[2]
            if name == "__entry" or etype == vivisect.const.EXP_FUNCTION:
                yield from emit(addr)

        for init_fini in _elf_init_fini(vw):
            yield from emit(init_fini)

        main_va = _find_main(vw)
        if main_va is not None:
            yield from emit(main_va)
        return

    # PE / Mach-O / shellcode-ish workspaces: the parser entry set is clean.
    for va in vw.getEntryPoints():
        yield from emit(va)
    for export in vw.getExports():
        if export[1] == vivisect.const.EXP_FUNCTION:
            yield from emit(int(export[0]))


def _elf_init_fini(vw) -> list[int]:
    """read DT_INIT/DT_FINI values from viv's cached ELF dynamics metadata."""
    roots: list[int] = []
    filemeta = getattr(vw, "filemeta", {})
    for meta in filemeta.values():
        if not isinstance(meta, dict):
            continue
        dynamics = meta.get("ELF_DYNAMICS")
        if not isinstance(dynamics, dict):
            continue
        for key in ("DT_INIT", "DT_FINI"):
            value = dynamics.get(key)
            if isinstance(value, int) and value:
                roots.append(value)
    return roots


def _find_main(vw) -> Optional[int]:
    """locate the program ``main`` recovered from symbols or libc_start_main."""
    for va, name in vw.getNames():
        if not name:
            continue
        # viv file-local names may be prefixed with the file stem, e.g.
        # ``sample.main``; the libc_start_main analysis renames it to ``main``.
        if name == "main" or name.endswith(".main") or name.endswith("!main"):
            try:
                if vw.getFunction(int(va)) is not None:
                    return int(va)
            except Exception:  # noqa: BLE001
                return int(va)
    return None


def _function_addresses(vw, cache: dict) -> frozenset[int]:
    """cached set of all function start addresses in the workspace."""
    key = "reachability_function_addresses"
    funcs = cache.get(key)
    if funcs is None:
        funcs = frozenset(int(va) for va in vw.getFunctions())
        cache[key] = funcs
    return funcs


def _imports(vw) -> dict[int, tuple[str, str]]:
    # reuse the cached import map maintained by the instruction feature extractor.
    from capa.features.extractors.viv.insn import get_imports

    return get_imports(vw)


def _direct_target(vw, insn) -> Optional[int]:
    """resolve the target of a PC-relative call/jump."""
    site = int(insn.va)
    # prefer vivisect's code xref, which accounts for its own analysis.
    target = get_coderef_from(vw, site)
    if target is not None:
        return int(target)
    oper = insn.opers[0]
    try:
        value = oper.getOperValue(insn)
    except Exception:  # noqa: BLE001 - operand decoding is backend-specific
        return None
    if isinstance(value, int):
        return value
    return None


def _edge_for_call(
    vw, source: int, insn, func_addrs: frozenset[int], imports: dict[int, tuple[str, str]]
) -> Optional[CallEdge]:
    """classify a single call/jmp instruction into a :class:`CallEdge`."""
    site = int(insn.va)
    is_tail_jump = insn.mnem == "jmp"
    jump_detail = "tail jmp" if is_tail_jump else None

    if not insn.opers:
        return CallEdge(source, None, CallEdgeKind.INDIRECT, call_site=site, detail="call without operand")

    oper = insn.opers[0]

    # direct PC-relative call/jmp: call rel32 / jmp rel32.
    if isinstance(oper, i386PcRelOper):
        target = _direct_target(vw, insn)
        if target is not None:
            detail = jump_detail
            return CallEdge(source, target, CallEdgeKind.DIRECT, call_site=site, detail=detail)
        return CallEdge(
            source,
            None,
            CallEdgeKind.INDIRECT,
            call_site=site,
            detail=jump_detail or "unresolved PC-relative call",
        )

    # call dword ptr [imm] (x86 IAT/global pointer) or call [rip+disp] (x64 IAT).
    if isinstance(oper, (i386ImmMemOper, Amd64RipRelOper)):
        try:
            slot = int(oper.getOperAddr(insn))
        except Exception:  # noqa: BLE001
            slot = None
        if slot is not None and slot in imports:
            dll, symbol = imports[slot]
            detail = f"import {dll}.{symbol}"
        else:
            detail = jump_detail or "memory-indirect call through absolute pointer"
        return CallEdge(source, None, CallEdgeKind.INDIRECT, call_site=site, detail=detail)

    # call eax / call rax: try to recover a constant target definition.
    if isinstance(oper, i386RegOper):
        try:
            _def_va, value = resolve_indirect_call(vw, site, insn=insn)
        except NotFoundError:
            value = None
        except Exception:  # noqa: BLE001 - the local data-flow scan is best-effort
            logger.debug("indirect call resolution failed at 0x%x", site, exc_info=True)
            value = None

        if value is not None:
            candidate = int(value)
            if candidate in imports:
                dll, symbol = imports[candidate]
                return CallEdge(
                    source,
                    None,
                    CallEdgeKind.INDIRECT,
                    call_site=site,
                    detail=f"import {dll}.{symbol} via register",
                )
            if candidate in func_addrs or vw.getFunction(candidate) is not None:
                return CallEdge(
                    source,
                    candidate,
                    CallEdgeKind.INDIRECT,
                    call_site=site,
                    detail=jump_detail or "resolved register-indirect call",
                )
        return CallEdge(
            source,
            None,
            CallEdgeKind.INDIRECT,
            call_site=site,
            detail=jump_detail or "register-indirect call",
        )

    # call dword ptr [eax+0x50] / call qword ptr [rsp+0x78] / ...
    if isinstance(oper, (i386RegMemOper, i386SibOper)):
        return CallEdge(
            source,
            None,
            CallEdgeKind.INDIRECT,
            call_site=site,
            detail=jump_detail or "memory-indirect call (register+displacement)",
        )

    # fallback: some operand forms still expose a concrete immediate value.
    try:
        value = oper.getOperValue(insn)
    except Exception:  # noqa: BLE001
        value = None
    if isinstance(value, int):
        target = int(value)
        if target in func_addrs or vw.getFunction(target) is not None:
            return CallEdge(source, target, CallEdgeKind.DIRECT, call_site=site, detail=jump_detail)
    return CallEdge(
        source,
        None,
        CallEdgeKind.INDIRECT,
        call_site=site,
        detail=jump_detail or "unresolved call operand",
    )


def extract_call_edges(vw, fh) -> Iterator[CallEdge]:
    """
    yield all call/jump edges originating in the function handle ``fh``.

    ``fh.inner`` is the ``viv_utils.Function`` already used by the feature
    extractor, so its decoded basic blocks/instructions are reused.
    """
    source = int(fh.address)
    function = fh.inner
    cache = fh.ctx.setdefault("cache", {}) if isinstance(fh.ctx, dict) else {}
    func_addrs = _function_addresses(vw, cache)
    imports = _imports(vw)

    basic_blocks = getattr(function, "basic_blocks", None)
    if not basic_blocks:
        return

    for basic_block in basic_blocks:
        for insn in basic_block.instructions:
            if insn.mnem not in ("call", "jmp"):
                continue
            edge = _edge_for_call(vw, source, insn, func_addrs, imports)
            if edge is not None:
                yield edge
