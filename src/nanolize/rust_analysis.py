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

import hashlib
import re

from .rust_contract import _IDENT, _lex, _matching_brace

_FN_RE = re.compile(r"\bfn\s+(" + _IDENT + r")\b")
_IMPL_RE = re.compile(r"\bimpl(?:\s*<[^>]*>)?\s+([^{;]+?)(?:\s+for\s+([^{;]+?))?\s*\{")
_BRANCH_RE = re.compile(r"\b(?:if|while|for)\b|=>|\?(?!\s*(?:Sized|Send|Sync|Copy|Clone|Drop|Default)\b)|\blet\b[^;{}]*\belse\b")
_BOOL_OP_RE = re.compile(r"&&|\|\|")
_CLOSURE_PREV_WORDS = frozenset(("return", "move", "async", "else", "in", "let", "mut", "yield"))
_NODE_RE = re.compile(r"[;{}]|\b(?:let|if|match|while|for|return|break|continue)\b")
_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_WS_RE = re.compile(r"\s+")


def _skip_fn(code, start):
    """If a function item starts at ``start`` (at `fn` or its qualifiers), return its end offset, else None."""
    match = _FN_RE.match(code, start)
    if not match:
        return None
    open_paren = code.find("(", match.end())
    if open_paren == -1:
        return None
    depth = 0
    pos = open_paren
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


def _count_bool_ops(body_code, body_source):
    """Count infix `&&` / `||` short-circuit branches, excluding zero-argument closures (`|| expr`,
    `move || expr`, `Some(|| expr)`, `let f = || ...`). A string literal blanked by `_lex` still
    counts as an operand when the raw text before the operator ends in a quote."""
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
                word = re.search(r"([A-Za-z_]\w*)\W*$", before)
                if word and word.group(1) in _CLOSURE_PREV_WORDS:
                    continue
        total += 1
    return total


def _facts(body_code, body_source):
    """(branches, max control-flow nesting, node count, normalized body hash)."""
    branches = len(_BRANCH_RE.findall(body_code)) + _count_bool_ops(body_code, body_source)
    nesting = max_nesting = parens = 0
    stack = []  # True for a control-flow block, False for any other brace block
    # Walk control keywords and braces: a control keyword arms the next `{` at the same paren depth.
    armed = []
    for match in re.finditer(r"[(){}]|\b(?:if|while|for|loop|match|unsafe|else)\b", body_code):
        token = match.group(0)
        if token in ("(", ")"):
            parens += 1 if token == "(" else -1
        elif token in ("if", "while", "for", "loop", "match", "unsafe"):
            armed.append((parens, True))
        elif token == "else":
            # `else if` arms on its own `if`; only a bare `else {` arms here.
            if not re.match(r"\s*if\b", body_code[match.end():]):
                armed.append((parens, True))
        elif token == "{":
            is_control = bool(armed) and armed[-1][0] == parens
            if is_control:
                armed.pop()
            stack.append(is_control)
            if is_control:
                nesting += 1
                max_nesting = max(max_nesting, nesting)
        elif token == "}":
            if stack and stack.pop():
                nesting -= 1
    nodes = len(_NODE_RE.findall(body_code))
    normalized = _WS_RE.sub(" ", _COMMENT_RE.sub(" ", body_source)).strip()
    return branches, max_nesting, nodes, hashlib.sha256(normalized.encode()).hexdigest()


def analyze_rust(text: str, filename: str) -> dict:
    code, _hidden, _cfgs = _lex(text)
    functions = []
    line_starts = [0]
    for match in re.finditer("\n", code):
        line_starts.append(match.end())

    def line_of(offset):
        lo, hi = 0, len(line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    # Collect impl headers so methods are named `Type::method`.
    impls = [(m.start(), m.group(2).strip() if m.group(2) else m.group(1).strip(), _matching_brace(code, m.end() - 1))
             for m in _IMPL_RE.finditer(code)]

    def owner_name(at):
        for start, name, end in impls:
            if start < at < end:
                short = name.split("<")[0].strip()
                return short + "::"
        return ""

    pos = 0
    while pos < len(code):
        match = _FN_RE.search(code, pos)
        if not match:
            break
        # Skip qualifiers' nested fns by checking whether this `fn` lies inside another fn body.
        end = _skip_fn(code, match.start())
        if end is None or end <= match.end():
            pos = match.end()
            continue
        open_brace = code.find("{", match.end(), end)
        if open_brace == -1 or open_brace >= end - 1:
            pos = end
            continue
        name = owner_name(match.start()) + match.group(1)
        body_code = code[open_brace + 1:end - 1]
        body_source = text[open_brace + 1:end - 1]
        branches, nesting, nodes, body_hash = _facts(body_code, body_source)
        start_line, end_line = line_of(match.start()), line_of(end - 1)
        functions.append({
            "name": name,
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
