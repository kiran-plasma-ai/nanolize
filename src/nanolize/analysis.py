# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank evidence-backed simplification candidates without changing the target."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .repository import collect_snapshot, note_lines


def _cycles(snapshot):
    modules = {}
    for path in snapshot["analysis"]:
        name = path.removesuffix(".py").removesuffix(".pyi").replace("/", ".")
        if name.startswith("src."):
            name = name[4:]
        if name.endswith(".__init__"):
            name = name[:-9]
        modules[name] = path
    graph = {path: set() for path in modules.values()}
    for module, path in modules.items():
        context = module if Path(path).stem == "__init__" else module.rpartition(".")[0]
        for item in snapshot["analysis"][path]["imports"]:
            target = item["module"]
            if item["level"]:
                pieces = context.split(".") if context else []
                remove = item["level"] - 1
                if remove:
                    pieces = pieces[:-remove]
                target = ".".join(pieces + ([target] if target else []))
            # `from . import sibling` has no module string; resolve imported
            # module names too. Attribute imports simply have no extra match.
            targets = [target] + [
                ".".join(filter(None, [target, name]))
                for name in item.get("names", [])
                if name != "*"
            ]
            for imported in targets:
                while imported and imported not in modules:
                    imported = imported.rpartition(".")[0]
                if imported and imported in modules and modules[imported] != path:
                    graph[path].add(modules[imported])
    # Iterative SCC search avoids recursion errors on large import graphs.
    seen, order = set(), []
    for start in sorted(graph):
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(sorted(graph[start])))]
        while stack:
            node, edges = stack[-1]
            nxt = next(edges, None)
            if nxt is None:
                order.append(node)
                stack.pop()
            elif nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(sorted(graph[nxt]))))
    reverse = {node: set() for node in graph}
    for node, edges in graph.items():
        for edge in edges:
            reverse[edge].add(node)
    seen, groups = set(), []
    for start in reversed(order):
        if start in seen:
            continue
        group = []
        stack = [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            group.append(node)
            for nxt in reverse[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(group) > 1:
            groups.append(sorted(group))
    return groups, sum(map(len, graph.values()))


def coverage_limitations(suffixes, unmeasured=(), imports_read=(), rust_read=False, rust_files=()):
    """Limitations naming the source suffixes static analysis does not parse (Python and Rust are) and
    what was read only for imports. With ``rust_read`` (and ``rust_files`` the analyzed paths), Rust
    function bodies were analyzed too."""
    rust_sources = () if rust_read is True else (rust_read or ())
    rust_complete = bool(rust_read) and all(rel in rust_files for rel in rust_sources)
    unsupported = sorted(set(suffixes) - {".py", ".pyi"} - ({".rs"} if rust_complete else set()))
    notes = []
    if imports_read:
        notes.append("TypeScript and JavaScript source of a Node package (a package.json above it) is read for its "
                     "imports alone (static_evidence.imports, import_risks); no symbol, registration or entrypoint "
                     "of it is found: " + ", ".join(sorted(set(imports_read))))
    if unsupported:
        notes.append("Non-Python source is inventoried only; no semantic analysis: " + ", ".join(unsupported))
    if unmeasured:
        notes.append("Not inspected, measured or rewritten (kept unchanged): " + ", ".join(unmeasured))
    return notes


def inspect_repository(path: str | Path, scope: str = ".", limit: int = 20) -> dict:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    snapshot = collect_snapshot(path, scope)
    candidates = []
    duplicates = defaultdict(list)
    analyzed = [(rel, facts, "Python") for rel, facts in snapshot["analysis"].items()]
    analyzed += [(rel, facts, "Rust") for rel, facts in snapshot.get("rust_analysis", {}).items()]
    for rel, facts, _language in analyzed:
        if snapshot["files"][rel]["kind"] != "source":
            continue
        for fn in facts["functions"]:
            reasons = []
            if fn["lines"] >= 60:
                reasons.append(f"Function spans {fn['lines']} physical lines")
            if fn["branches"] >= 8:
                reasons.append(f"Contains {fn['branches']} branching decisions")
            if fn["nesting"] >= 4:
                reasons.append(f"Control-flow nesting reaches {fn['nesting']}")
            location = {
                "path": rel,
                "symbol": fn["name"],
                "line": fn["line"],
                "end_line": fn["end_line"],
            }
            if reasons:
                candidates.append(
                    {
                        "kind": "complex_function",
                        "locations": [location],
                        "facts": {
                            "lines": fn["lines"],
                            "branch_count": fn["branches"],
                            "nesting": fn["nesting"],
                        },
                        "reasons": reasons,
                        "review_hint": "Review responsibilities and redundant paths; preserve ordering, exceptions and lazy behavior.",
                        "_priority": fn["branches"] * 3 + fn["nesting"] * 5 + fn["lines"] / 20,
                    }
                )
            if fn["body_nodes"] >= 12:
                duplicates[fn["body_hash"]].append(location)
    for locations in duplicates.values():
        if len(locations) > 1:
            candidates.append(
                {
                    "kind": "duplicate_body",
                    "locations": locations[:10],
                    "facts": {"matching_bodies": len(locations), "shown": min(10, len(locations))},
                    "reasons": [
                        "Function bodies have matching Python ASTs or normalized Rust bodies after excluding comments"
                    ],
                    "review_hint": "Compare signatures, closures and call sites before sharing an implementation.",
                    "_priority": 20 + len(locations) * 5,
                }
            )
    cycles, edge_count = _cycles(snapshot)
    for group in cycles:
        candidates.append(
            {
                "kind": "import_cycle",
                "locations": [{"path": p} for p in group[:10]],
                "facts": {"module_count": len(group), "shown": min(10, len(group))},
                "reasons": ["Static Python imports form a strongly connected group"],
                "review_hint": "Check whether imports are conditional or type-only; preserve registration and import side effects.",
                "_priority": 15 + len(group) * 3,
            }
        )
    candidates.sort(key=lambda c: (-c["_priority"], str(c["locations"])))
    total = len(candidates)
    for item in candidates:
        item.pop("_priority")
    suffixes = Counter(
        Path(p).suffix.lower() or "(none)"
        for p, f in snapshot["files"].items()
        if f["kind"] == "source"
    )
    limitations = [
        "Static candidates require review; they do not establish safe deletion or semantic equivalence.",
        "Public Python definitions are an approximate API surface; dynamic exports, reflection and runtime side effects are not resolved.",
        "Exact duplicate bodies may be intentional. Source lines are not a readability score.",
        *coverage_limitations(suffixes, snapshot.get("unmeasured", ()),
                              rust_read=[rel for rel, f in snapshot["files"].items()
                                         if f["kind"] == "source" and rel.endswith(".rs")],
                              rust_files=snapshot.get("rust_analysis", {})),
    ]
    return {
        "schema_version": 1,
        "operation": "inspect",
        "root": snapshot["root"],
        "scope": snapshot["scope"],
        "git_head": snapshot["git_head"],
        "complete": snapshot["complete"],
        "metrics": snapshot["metrics"],
        "source_extensions": dict(sorted(suffixes.items())),
        "python_import_edges": edge_count,
        "candidates": candidates[:limit],
        "candidate_count": total,
        "candidates_truncated": total > limit,
        "warnings": snapshot["warnings"],
        # What the snapshot noted and did not stop for (repository.note_lines): a host reads it here, before any
        # review, where it was told only at the review's start (its receipt's inventory_notes).
        **({"notes": note_lines(snapshot)} if note_lines(snapshot) else {}),
        "limitations": limitations,
    }
