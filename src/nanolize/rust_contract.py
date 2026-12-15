# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the users of a Rust crate rely on, as far as its own files show: a conversion's evidence.

graph_contract.propose reads this for Rust source as it reads Python's ``__all__`` and ES modules:

- a library crate's ``pub`` items reachable from its crate root (``[lib] path`` or ``src/lib.rs``)
  through ``pub mod`` and ``pub use`` (including grouped and glob re-exports). Items that are
  ``pub(crate)``, ``pub(super)``, private, or marked ``#[doc(hidden)]`` stay internal; an item under
  ``#[cfg(...)]`` is listed with its condition;
- the items that files outside the production source (``tests/``, ``examples/``, ``benches/``)
  import from the crate by name (``use <crate>::...``), and every ``pub`` item of the crate root's
  own exports when the crate is a library;
- a binary crate (``[[bin]]`` or ``src/main.rs``) whose binary a test runs through
  ``CARGO_BIN_EXE_<name>`` or ``Command::cargo_bin("<name>")`` keeps its command-line interface as
  a plain-word entry (subcommands, options, exit codes and output formats).

Nothing is run, and nothing is concluded from a file that could not be read: it is listed.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path, PurePosixPath

MAX_LISTED = 50
MAX_ENTRY = 240
_DEPTH = 16
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"

_CHAR_LITERAL_RE = re.compile(r"'(?:\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]{1,6}\}|.)|[^'\\\n])'")
_STRING_START_RE = re.compile(r'(?:br|rb|r|b)?(#*)"')
_HIDDEN_ATTR_RE = re.compile(r"#\s*!?\s*\[\s*doc\s*\(\s*hidden\s*\)\s*\]")
_CFG_ATTR_RE = re.compile(r"#\s*\[\s*cfg(?:_attr\s*\([^,]+,\s*)?\s*\(([^]]+)\)\s*\]")
_DECL_RE = re.compile(
    r"\b(pub(?:\([^)]*\))?\s+)?mod\s+(" + _IDENT + r")\s*([;{])"
    r"|\bpub\s+use\s+([^;]+);"
    r"|\bpub\s+(?:unsafe\s+|async\s+|const\s+)*(fn|struct|enum|trait|const|static|type)\s+(?:mut\s+)?(" + _IDENT + r")"
    r'|\b(?:unsafe\s+)?impl\b|\bmacro_rules!\s*' + _IDENT + r'|\bmacro\s+' + _IDENT
)
_PATH_ATTR_RE = re.compile(r"#\s*\[\s*path\s*=\s*\"([^\"]+)\"\s*\]")
_BIN_AUTO_RE = re.compile(r"src/bin/(?:(?P<stem>" + _IDENT + r")\.rs|(?P<dir>" + _IDENT + r")/main\.rs)\Z")
_USE_PATH_RE = re.compile(r"\buse\s+(" + _IDENT + r")::([^;]+);")
_TOKEN_RE = re.compile(r"::|[{}*,]|" + _IDENT)


def _merge_cfg(*parts: str | None) -> str | None:
    unique = list(dict.fromkeys(p for p in parts if p))
    return " && ".join(unique) or None


def _quoted_end(text: str, start: int) -> int:
    pos, n = start + 1, len(text)
    while pos < n and text[pos] != '"':
        pos += 2 if text[pos] == "\\" else 1
    return min(n, pos + 1)


def _lex(text):
    """Return (masked_code, doc_hidden_offsets, cfg_conditions) preserving length and newlines."""
    chars = list(text)
    n, pos = len(text), 0
    while pos < n:
        ch = text[pos]
        if text.startswith("//", pos):
            newline = text.find("\n", pos)
            end = n if newline == -1 else newline
        elif text.startswith("/*", pos):
            depth, end = 1, pos + 2
            while end < n and depth:
                if text.startswith("/*", end):
                    depth += 1
                    end += 2
                elif text.startswith("*/", end):
                    depth -= 1
                    end += 2
                else:
                    end += 1
        elif ch in "rb":
            raw = _STRING_START_RE.match(text, pos)
            if raw and raw.group(0).startswith(("r", "br", "rb")):
                closer = '"' + raw.group(1)
                found = text.find(closer, raw.end())
                end = n if found == -1 else found + len(closer)
            elif ch == "b" and pos + 1 < n and text[pos + 1] == '"':
                end = _quoted_end(text, pos + 1)
            else:
                pos += 1
                continue
        elif ch == '"':
            end = _quoted_end(text, pos)
        elif ch == "'":
            literal = _CHAR_LITERAL_RE.match(text, pos)
            if literal is None:
                pos += 1
                continue
            end = literal.end()
        else:
            pos += 1
            continue
        for index in range(pos, end):
            if chars[index] != "\n":
                chars[index] = " "
        pos = end
    code = "".join(chars)
    hidden = [m.start() for m in _HIDDEN_ATTR_RE.finditer(code)]
    # Slice the raw source so string values such as feature = "extra" keep their quotes.
    cfgs = [(m.start(), " ".join(text[m.start(1):m.end(1)].split()))
            for m in _CFG_ATTR_RE.finditer(code)]
    return code, hidden, cfgs


def _matching_brace(text, start):
    depth = 0
    for index in range(start, len(text)):
        ch = text[index]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return index
    return len(text)


def _use_leaves(body, prefix=()):
    """Expand a use tree into (module_parts, original_name, local_name, is_glob)."""
    tokens = _TOKEN_RE.findall(body)
    leaves = []

    def group(pos, path):
        while pos < len(tokens) and tokens[pos] != "}":
            if tokens[pos] == ",":
                pos += 1
                continue
            pos = path_item(pos, path)
            if pos < len(tokens) and tokens[pos] == ",":
                pos += 1
        return pos + 1 if pos < len(tokens) and tokens[pos] == "}" else pos

    def path_item(pos, path):
        parts = list(path)
        base_len = len(parts)
        while pos < len(tokens):
            tok = tokens[pos]
            if tok == "::":
                pos += 1
            elif tok == "{":
                return group(pos + 1, parts)
            elif tok in ("}", ","):
                break
            elif tok == "*":
                leaves.append((tuple(parts), None, None, True))
                return pos + 1
            elif pos + 1 < len(tokens) and tokens[pos + 1] == "as":
                alias = tokens[pos + 2]
                if tok == "self":
                    if parts:
                        leaves.append((tuple(parts[:-1]), parts[-1], alias, False))
                else:
                    leaves.append((tuple(parts), tok, alias, False))
                return pos + 3
            elif tok == "self":
                if parts:
                    leaves.append((tuple(parts[:-1]), parts[-1], parts[-1], False))
                return pos + 1
            else:
                parts.append(tok)
                pos += 1
        if len(parts) > base_len and parts[-1] != "self":
            leaves.append((tuple(parts[:-1]), parts[-1], parts[-1], False))
        return pos

    group(0, list(prefix))
    return leaves


def _item_wording(kind: str, name: str, signature: str) -> str:
    label = "function" if kind == "fn" else kind
    if kind in ("const", "static") and ":" in signature:
        ty = signature.split(":", 1)[1].split("=", 1)[0].strip()
        return f"Public {label} {{path}}::{name}: {ty}"
    if signature:
        sep = "" if signature.startswith(("<", "(")) else " "
        return f"Public {label} {{path}}::{name}{sep}{signature}"
    return f"Public {label} {{path}}::{name}"


class _RustCrate:
    def __init__(self, package_name: str, files: dict[str, str]):
        self.name = package_name
        self.ident = package_name.replace("-", "_")
        self.files = files
        self.lexed: dict[str, tuple[str, list[int], list[tuple[int, str]]]] = {}
        self.modules: dict[tuple[str, ...], str] = {}
        self.pub_mods: dict[tuple[tuple[str, ...], str], tuple[tuple[str, ...], str | None]] = {}
        self.reexports: list[tuple[tuple[str, ...], tuple[str, ...], str | None, str | None, bool, str | None]] = []
        self.items: dict[tuple[tuple[str, ...], str], tuple[str, str, str, str | None]] = {}
        self.reexport_files: dict[tuple[str, ...], set[str]] = {}
        self.bin_names: set[str] = set()

    def _read(self, path: str):
        if path not in self.lexed:
            self.lexed[path] = _lex(self.files[path])
        return self.lexed[path]

    def parse_module(self, path: str, module: tuple[str, ...], root: bool = False) -> None:
        code, hidden, cfgs = self._read(path)
        self.modules.setdefault(module, path)
        rel = PurePosixPath(path)
        base_dir = rel.parent if root or rel.name in ("lib.rs", "main.rs", "mod.rs") else rel.parent / rel.stem
        self._walk(code, hidden, cfgs, 0, module, base_dir, path)

    def _walk(self, code, hidden, cfgs, offset, module, base_dir, path):
        pos = 0
        while pos < len(code):
            match = _DECL_RE.search(code, pos)
            if match is None:
                break
            abs_start = offset + match.start()
            lookback = code[max(0, match.start() - 400):match.start()]
            boundary = max(lookback.rfind(";"), lookback.rfind("{"), lookback.rfind("}"))
            attr_floor = abs_start - (len(lookback) - boundary - 1)
            is_hidden = any(attr_floor <= at < abs_start for at in hidden)
            cfg = next((cond for at, cond in cfgs if attr_floor <= at < abs_start), None)

            mod_pub, mod_name, mod_tail = match.group(1), match.group(2), match.group(3)
            use_body = match.group(4)
            item_kind, item_name = match.group(5), match.group(6)

            if use_body is not None:
                if not is_hidden:
                    for target, orig, local, glob in _use_leaves(use_body):
                        self.reexports.append((module, target, orig, local, glob, cfg))
                pos = match.end()
            elif item_kind is not None:
                stop = match.end()
                while stop < len(code) and code[stop] not in "{;":
                    stop += 1
                if not is_hidden:
                    sig = " ".join(code[match.end():stop].split())[:MAX_ENTRY]
                    self.items[(module, item_name)] = (item_kind, _item_wording(item_kind, item_name, sig), path, cfg)
                pos = _matching_brace(code, stop) + 1 if stop < len(code) and code[stop] == "{" else stop + 1
            elif mod_name is not None:
                if mod_tail == ";":
                    if not is_hidden:
                        child = (*module, mod_name)
                        path_attr = _PATH_ATTR_RE.search(lookback[boundary + 1:])
                        if path_attr:
                            candidate = (base_dir / path_attr.group(1)).as_posix()
                            found = candidate if candidate in self.files else None
                        else:
                            direct = (base_dir / f"{mod_name}.rs").as_posix()
                            nested = (base_dir / mod_name / "mod.rs").as_posix()
                            found = direct if direct in self.files else (nested if nested in self.files else None)
                        if found is not None:
                            if mod_pub:
                                self.pub_mods[(module, mod_name)] = (child, cfg)
                            if found not in self.modules:
                                self.parse_module(found, child)
                    pos = match.end()
                else:
                    end = _matching_brace(code, match.end() - 1)
                    if not is_hidden:
                        if mod_pub:
                            self.pub_mods[(module, mod_name)] = ((*module, mod_name), cfg)
                        self._walk(code[match.end():end], hidden, cfgs, offset + match.end(),
                                   (*module, mod_name), base_dir / mod_name, path)
                    pos = end + 1
            elif code[match.end() - 1] == "{":
                pos = _matching_brace(code, match.end() - 1) + 1
            else:
                semi = code.find(";", match.end())
                brace = code.find("{", match.end())
                if semi != -1 and (brace == -1 or semi < brace):
                    pos = semi + 1
                elif brace != -1:
                    pos = _matching_brace(code, brace) + 1
                else:
                    break

    def module_at(self, owner: tuple[str, ...], target: tuple[str, ...], seen=frozenset()):
        if not target:
            return owner
        if target[0] in ("self", "crate", "super"):
            parts = list(owner)
            for part in target:
                if part == "crate":
                    parts = []
                elif part == "self":
                    continue
                elif part == "super":
                    if parts:
                        parts.pop()
                else:
                    parts.append(part)
            candidate = tuple(parts)
        else:
            candidate = (*owner, *target)
            if candidate not in self.modules:
                candidate = target
        if candidate in self.modules:
            return candidate
        if candidate in seen:
            return None
        for re_owner, re_target, re_orig, re_local, _glob, _cfg in self.reexports:
            if re_orig and candidate == (*re_owner, re_local):
                return self.module_at(re_owner, (*re_target, re_orig), seen | {candidate})
        return None

    def resolve(self, module: tuple[str, ...], name: str, depth: int = 0):
        if depth > _DEPTH:
            return None
        if (module, name) in self.items:
            return module, name, None
        for owner, target, orig, local, glob, use_cfg in self.reexports:
            if owner != module:
                continue
            if local == name:
                base = self.module_at(module, target) or ((*module, *target) if target else module)
                found = self.resolve(base, orig, depth + 1)
                if found is not None:
                    return found[0], found[1], _merge_cfg(use_cfg, found[2])
            elif glob and local is None:
                target_mod = self.module_at(module, target)
                if target_mod is not None:
                    found = self.resolve(target_mod, name, depth + 1)
                    if found is not None:
                        return found[0], found[1], _merge_cfg(use_cfg, found[2])
        return None

    def public_surface(self):
        """Map exported path tuples to (wording, defining_file, cfg) from the crate root."""
        visited, surface = set(), {}
        crate = self

        def visit(module, prefix, depth, inherited_cfg=None, via=frozenset()):
            if depth > _DEPTH or (module, prefix) in visited:
                return
            visited.add((module, prefix))
            base_path = crate.ident + ("::" + "::".join(prefix) if prefix else "")
            for name in sorted(n for (m, n) in crate.items if m == module):
                _kind, wording, path, cfg = crate.items[(module, name)]
                surface[(*prefix, name)] = (wording.format(path=base_path), path, _merge_cfg(inherited_cfg, cfg))
            for (owner, child), (_target, mod_cfg) in sorted(crate.pub_mods.items()):
                if owner == module:
                    visit((*module, child), (*prefix, child), depth + 1, _merge_cfg(inherited_cfg, mod_cfg), via)

            glob_sources = [self.module_at(module, target) for owner, target, _o, _l, glob, _c in self.reexports
                            if owner == module and glob]
            candidates = {local for owner, _t, _o, local, _g, _c in crate.reexports
                          if owner == module and local is not None}
            for (m, n) in crate.items:
                if m in glob_sources:
                    candidates.add(n)

            for name in sorted(candidates):
                resolved = crate.resolve(module, name)
                if resolved is None:
                    for owner, target, orig, local, _glob, use_cfg in crate.reexports:
                        if owner == module and local == name:
                            target_mod = crate.module_at(module, (*target, orig))
                            if (target_mod is not None and target_mod != module and target_mod not in via
                                    and (target_mod, orig) not in crate.items):
                                visit(target_mod, (*prefix, name), depth + 1,
                                      _merge_cfg(inherited_cfg, use_cfg), via | {target_mod})
                                break
                    continue
                def_mod, def_name, use_cfg = resolved
                _kind, wording, path, own_cfg = crate.items[(def_mod, def_name)]
                head, tail = wording.split("{path}::", 1)
                shown = tail if name == def_name else name + tail[len(def_name):]
                surface[(*prefix, name)] = (head + base_path + "::" + shown, path,
                                            _merge_cfg(inherited_cfg, use_cfg, own_cfg))
                barrel = crate.modules.get(module)
                if barrel is not None and barrel != path:
                    crate.reexport_files.setdefault((*prefix, name), set()).add(barrel)

        visit((), (), 0)
        return surface


def _read_manifest(root: Path, every):
    manifest_path = root / "Cargo.toml"
    if not manifest_path.is_file():
        return None
    try:
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    package = data.get("package") or {}
    name = package.get("name")
    if not isinstance(name, str) or not name:
        return None

    lib_table = data.get("lib")
    lib_path = None
    if isinstance(lib_table, dict) and isinstance(lib_table.get("path"), str):
        lib_path = lib_table["path"]
    elif isinstance(lib_table, dict) or (root / "src" / "lib.rs").is_file():
        lib_path = "src/lib.rs"

    bins, seen_bins = [], set()
    for entry in data.get("bin") or ():
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        bin_name = entry["name"]
        bin_path = entry.get("path") if isinstance(entry.get("path"), str) else None
        if bin_path is None:
            choices = [f"src/bin/{bin_name}.rs", f"src/bin/{bin_name}/main.rs"]
            if bin_name == name:
                choices.append("src/main.rs")
            bin_path = next((c for c in choices if (root / c).is_file()), choices[0])
        bins.append((bin_name, bin_path))
        seen_bins.add(bin_name)
    if not bins and (root / "src" / "main.rs").is_file():
        bins.append((name, "src/main.rs"))
        seen_bins.add(name)
    for rel in sorted(every):
        matched = _BIN_AUTO_RE.match(rel)
        if matched:
            bin_name = matched.group("stem") or matched.group("dir")
            if bin_name not in seen_bins:
                bins.append((bin_name, rel))
                seen_bins.add(bin_name)
    return {"name": name, "lib": lib_path, "bins": bins}


_CLI_WORDING = "Public binary {name} (command-line interface: subcommands, options, exit codes and output formats)"


def evidence(root, every, inventory, owner):
    """Extract proposed public-contract entries for the Rust crate rooted at ``root``."""
    root = Path(root)
    empty = {"entries": {}, "user_files": [], "files": 0, "users": 0, "names": 0, "programs": [],
             "entry_points": [], "entry_points_not_found": [], "private_names": [], "unresolved": [],
             "unwritten": [], "unfollowed": [], "unfollowed_capabilities": [], "unreadable": [],
             "covered_files": []}
    manifest = _read_manifest(root, every)
    if manifest is None:
        return {**empty, "unreadable": ["Cargo.toml"]}

    rust_files, unreadable = {}, []
    for name in sorted(inventory):
        if not name.endswith(".rs"):
            continue
        try:
            rust_files[name] = (root / name).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            unreadable.append(name)

    crate = _RustCrate(manifest["name"], rust_files)
    lib_read = manifest["lib"] is not None and manifest["lib"] in rust_files
    if lib_read:
        crate.parse_module(manifest["lib"], (), root=True)
    for bin_name, bin_path in manifest["bins"]:
        if bin_path in rust_files:
            crate.bin_names.add(bin_name)
    surface = crate.public_surface()

    entries, programs = {}, []

    def add_entry(cap, wording):
        if cap is not None:
            entries.setdefault(cap, []).append(wording)

    for bin_name, bin_path in manifest["bins"]:
        cap = owner.get(bin_path)
        if cap:
            add_entry(cap, _CLI_WORDING.format(name=bin_name))
            programs.append(bin_name)

    taken, users = set(), []
    for user in sorted(name for name in every if name not in inventory and name.endswith(".rs")):
        try:
            text = (root / user).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            unreadable.append(user)
            continue
        users.append(user)
        for matched in _USE_PATH_RE.finditer(text):
            if matched.group(1) != crate.ident:
                continue
            for target, orig, local, glob in _use_leaves(matched.group(2)):
                if local is not None:
                    taken.add((crate.module_at((), target) or target, orig))
                elif glob:
                    mod = crate.module_at((), target)
                    for path_key in surface:
                        if path_key[:-1] == mod:
                            taken.add((mod, path_key[-1]))
        for bin_name in crate.bin_names:
            if f"CARGO_BIN_EXE_{bin_name}" in text or f'cargo_bin("{bin_name}")' in text:
                cap = owner.get(manifest["lib"]) or next(iter(entries), None)
                if cap and not any(bin_name in e for e in entries.get(cap, [])):
                    add_entry(cap, _CLI_WORDING.format(name=bin_name))

    for path_key, (wording, path, cfg) in sorted(surface.items()):
        if cfg:
            wording += f" [cfg: {cfg}]"
        targets = {owner.get(path), *(owner.get(f) for f in crate.reexport_files.get(path_key, ()))}
        for cap in sorted(targets):
            add_entry(cap, wording)

    mod_aliases = {(owner_mod, local) for owner_mod, target, orig, local, _g, _c in crate.reexports
                   if local and crate.module_at(owner_mod, (*target, orig)) in crate.modules}
    unresolved = []
    for module, name in sorted(taken):
        if ((*module, name) in surface or (*module, name) in crate.modules
                or (module, name) in mod_aliases or crate.resolve(module, name) is not None):
            continue
        unresolved.append(f"{crate.ident}::{'::'.join((*module, name))}")

    covered = sorted(set(crate.modules.values()) | {bp for _bn, bp in manifest["bins"] if bp in rust_files})
    all_unresolved = sorted(set(unresolved))
    return {
        "entries": entries,
        "user_files": users,
        "files": len(rust_files),
        "users": len(users),
        "names": len(surface),
        "programs": programs,
        "entry_points": [manifest["lib"]] if lib_read else [],
        "entry_points_not_found": [manifest["lib"]] if manifest["lib"] is not None and not lib_read else [],
        "private_names": [],
        "unresolved": all_unresolved[:MAX_LISTED],
        "unresolved_more": max(0, len(all_unresolved) - MAX_LISTED),
        "unwritten": [],
        "unfollowed": [],
        "unfollowed_capabilities": [],
        "unreadable": unreadable,
        "covered_files": covered,
    }
