# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static Rust function facts for `inspect`, on the yardstick of python_analysis (stdlib only).

Comments and literals are blanked before control flow is counted, so an `if` in a string or a
brace in a format string never counts as a branch or nesting. Decision count matches
python_analysis's: each `if`, `while`, `for`, `let ... else`, each `match` arm (`=>`), each
`&&`/`||`, and each `?` early-return branch. Control-flow nesting counts `if`, `while`, `for`,
`loop`, `match`, and `unsafe` blocks, not struct literals or plain blocks. Duplicate-body hashes
keep string and numeric literals so functions differing only in constants do not collide.
"""
from __future__ import annotations

import bisect
import hashlib
import re

from .rust_contract import _IDENT, _lex, _matching_brace

_FN_RE = re.compile(r"\bfn\s+(" + _IDENT + r")\b")
_IMPL_RE = re.compile(r"\bimpl(?:\s*<[^>]*>)?\s+([^{;]+?)(?:\s+for\s+([^{;]+?))?\s*\{")
_BRANCH_RE = re.compile(
    r"\b(?:if|while|for)\b|=>|\?(?!\s*(?:Sized|Send|Sync|Copy|Clone|Drop|Default)\b)|\blet\b[^;{}]*\belse\b"
)
_BOOL_OP_RE = re.compile(r"&&|\|\|")
_CLOSURE_PREV_WORDS = frozenset(("return", "move", "async", "else", "in", "let", "mut", "yield"))
_NODE_RE = re.compile(r"[;{}]|\b(?:let|if|match|while|for|return|break|continue)\b")
_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_WS_RE = re.compile(r"\s+")
_NEST_TOKEN_RE = re.compile(r"[(){}]|\b(?:if|while|for|loop|match|unsafe|else)\b")
_LAST_WORD_RE = re.compile(r"([A-Za-z_]\w*)\W*$")


def _function_end(code: str, start: int) -> int | None:
    match = _FN_RE.match(code, start)
    if not match:
        return None
    open_paren = code.find("(", match.end())
    if open_paren == -1:
        return None
    depth, pos = 0, open_paren
    while pos < len(code):
        if code[pos] == "(":
            depth += 1
        elif code[pos] == ")":
            depth -= 1
            if depth == 0:
                pos += 1
                break
        pos += 1
    parens = brackets = 0
    while pos < len(code):
        ch = code[pos]
        if ch == "(":
            parens += 1
        elif ch == ")":
            parens = max(0, parens - 1)
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets = max(0, brackets - 1)
        elif parens == 0 and brackets == 0 and ch in "{;":
            return _matching_brace(code, pos) + 1 if ch == "{" else pos + 1
        pos += 1
    return len(code)


def _bool_branch_count(body_code: str, body_source: str) -> int:
    total = 0
    for match in _BOOL_OP_RE.finditer(body_code):
        before = body_code[:match.start()].rstrip()
        if match.group(0) == "||":
            if not before:
                continue
            if before[-1] in "(,={;[:>":
                if not body_source[:match.start()].rstrip().endswith(('"', "#", "'")):
                    continue
            else:
                word = _LAST_WORD_RE.search(before)
                if word and word.group(1) in _CLOSURE_PREV_WORDS:
                    continue
        total += 1
    return total


def _nesting_depth(body_code: str) -> int:
    depth = max_depth = parens = 0
    blocks: list[bool] = []
    pending: list[int] = []
    for match in _NEST_TOKEN_RE.finditer(body_code):
        token = match.group(0)
        if token == "(":
            parens += 1
        elif token == ")":
            parens -= 1
        elif token in ("if", "while", "for", "loop", "match", "unsafe"):
            pending.append(parens)
        elif token == "else":
            # `else if` is counted by its own `if`; a bare `else {` is a block of its own.
            if not re.match(r"\s*if\b", body_code[match.end():]):
                pending.append(parens)
        elif token == "{":
            is_control = bool(pending) and pending[-1] == parens
            if is_control:
                pending.pop()
            blocks.append(is_control)
            if is_control:
                depth += 1
                if depth > max_depth:
                    max_depth = depth
        elif token == "}" and blocks and blocks.pop():
            depth -= 1
    return max_depth


def _body_metrics(body_code: str, body_source: str):
    branches = len(_BRANCH_RE.findall(body_code)) + _bool_branch_count(body_code, body_source)
    nesting = _nesting_depth(body_code)
    nodes = len(_NODE_RE.findall(body_code))
    normalized = _WS_RE.sub(" ", _COMMENT_RE.sub(" ", body_source)).strip()
    return branches, nesting, nodes, hashlib.sha256(normalized.encode()).hexdigest()


def analyze_rust(text: str, filename: str) -> dict:
    code, _hidden, _cfgs = _lex(text)
    line_starts = [0]
    for match in re.finditer("\n", code):
        line_starts.append(match.end())

    def line_of(offset: int) -> int:
        return bisect.bisect_right(line_starts, offset)

    impls = [
        (m.start(), (m.group(2) or m.group(1)).strip(), _matching_brace(code, m.end() - 1))
        for m in _IMPL_RE.finditer(code)
    ]

    def owner_prefix(at: int) -> str:
        for start, name, end in impls:
            if start < at < end:
                return name.split("<")[0].strip() + "::"
        return ""

    functions = []
    pos = 0
    while pos < len(code):
        match = _FN_RE.search(code, pos)
        if not match:
            break
        end = _function_end(code, match.start())
        if end is None or end <= match.end():
            pos = match.end()
            continue
        open_brace = code.find("{", match.end(), end)
        if open_brace == -1 or open_brace >= end - 1:
            pos = end
            continue
        body_code = code[open_brace + 1:end - 1]
        body_source = text[open_brace + 1:end - 1]
        branches, nesting, nodes, body_hash = _body_metrics(body_code, body_source)
        start_line, end_line = line_of(match.start()), line_of(end - 1)
        functions.append({
            "name": owner_prefix(match.start()) + match.group(1),
            "line": start_line,
            "end_line": end_line,
            "lines": end_line - start_line + 1,
            "branches": branches,
            "nesting": nesting,
            "body_hash": body_hash,
            "body_statements": body_code.count(";"),
            "body_nodes": nodes,
        })
        pos = end
    return {"functions": functions}
