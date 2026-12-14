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
_MOD_RE = re.compile(r"\b(pub(?:\([^)]*\))?\s+)?mod\s+(" + _IDENT + r")\s*([;{])")
_USE_RE = re.compile(r"\bpub\s+use\s+([^;]+);")
_ITEM_RE = re.compile(
    r"\bpub\s+(?:unsafe\s+|async\s+|const\s+)*(fn|struct|enum|trait|const|static|type)\s+(?:mut\s+)?(" + _IDENT + r")")
_USE_ANY_RE = re.compile(r"\buse\s+(" + _IDENT + r")::([^;]+);")
_OTHER_BLOCK_RE = re.compile(
    r"\b(?:unsafe\s+)?impl\b|\bmacro_rules!\s*" + _IDENT + r"|\bmacro\s+" + _IDENT + r"")
_PATH_ATTR_RE = re.compile(r"#\s*\[\s*path\s*=\s*\"([^\"]+)\"\s*\]")
_BIN_AUTO_RE = re.compile(r"src/bin/(?:(" + _IDENT + r")\.rs|(" + _IDENT + r")/main\.rs)\Z")


def _join_cfg(*parts):
    found = [p for p in parts if p]
    return " && ".join(dict.fromkeys(found)) or None


def _blank(match):
    text = match.group(0)
    return "".join("\n" if ch == "\n" else " " for ch in text)


_CHAR_RE = re.compile(r"'(?:\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]{1,6}\}|.)|[^'\\\n])'")
_RAW_START_RE = re.compile(r'(?:br|rb|r|b)?(#*)"')


def _blank_span(chars, start, end):
    for i in range(start, end):
        if chars[i] != "\n":
            chars[i] = " "


def _lex(text):
    """(code with comments and literals blanked, doc-hidden and cfg attributes by byte offset).

    Single linear pass: Rust block comments nest, raw strings carry any number of `#`s, and a
    lifetime (`'a`) is not a char literal. Byte offsets and newlines are preserved.
    """
    chars = list(text)
    n, i = len(text), 0
    while i < n:
        ch = text[i]
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end == -1 else end
            _blank_span(chars, i, end)
            i = end
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth += 1
                    j += 2
                elif text.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            _blank_span(chars, i, j)
            i = j
        elif ch in "rb" and (m := _RAW_START_RE.match(text, i)) and (m.group(0).startswith(("r", "br", "rb"))):
            hashes = m.group(1)
            close = '"' + hashes
            end = text.find(close, m.end())
            end = n if end == -1 else end + len(close)
            _blank_span(chars, i, end)
            i = end
        elif ch == "b" and i + 1 < n and text[i + 1] == '"':
            j = i + 2
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            end = min(n, j + 1)
            _blank_span(chars, i, end)
            i = end
        elif ch == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            end = min(n, j + 1)
            _blank_span(chars, i, end)
            i = end
        elif ch == "'" and (m := _CHAR_RE.match(text, i)):
            _blank_span(chars, i, m.end())
            i = m.end()
        else:
            i += 1
    code = "".join(chars)
    hidden = [m.start() for m in re.finditer(r"#\s*!\s*\[\s*doc\s*\(\s*hidden\s*\)\s*\]|"
                                            r"#\s*\[\s*doc\s*\(\s*hidden\s*\)\s*\]", code)]
    # Read the cfg condition from the original text at the code's offsets so string literals
    # such as `feature = "extra"` keep their quotes.
    cfgs = [(m.start(), " ".join(text[m.start(1):m.end(1)].split()))
            for m in re.finditer(r"#\s*\[\s*cfg(?:_attr\s*\([^,]+,\s*)?\s*\(([^]]+)\)\s*\]", code)]
    return code, hidden, cfgs


def _matching_brace(code, start):
    depth = 0
    for index in range(start, len(code)):
        if code[index] == "{":
            depth += 1
        elif code[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return len(code)


def _signature(code, start, end):
    text = " ".join(code[start:end].split())
    return text[:MAX_ENTRY]


def _split_use(body):
    """Split a use tree's top-level comma-separated parts (respecting nested braces)."""
    parts, depth, start = [], 0, 0
    for index, ch in enumerate(body):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(body[start:index].strip())
            start = index + 1
    tail = body[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _use_leaves(body, prefix=()):
    """Expand `a::{b, c as d}` / `a::*` / `a::b` into (module_parts, orig_name, local_name, is_glob)."""
    body = body.strip()
    brace = body.find("{")
    if brace == -1:
        if " as " in body:
            left, alias = body.rsplit(" as ", 1)
            segs = [p for p in left.split("::") if p]
            if not segs:
                return []
            if segs[-1] == "self":
                return [(prefix + tuple(segs[:-2]), segs[-2], alias.strip(), False)] if len(segs) >= 2 else []
            return [(prefix + tuple(segs[:-1]), segs[-1], alias.strip(), False)]
        parts = [p for p in body.split("::") if p]
        if not parts:
            return []
        if parts[-1] == "*":
            return [(prefix + tuple(parts[:-1]), None, None, True)]
        if parts[-1] == "self":
            return [(prefix + tuple(parts[:-2]), parts[-2], parts[-2], False)] if len(parts) >= 2 else []
        return [(prefix + tuple(parts[:-1]), parts[-1], parts[-1], False)]
    raw_head = body[:brace].strip()
    if raw_head.endswith(" as "):
        return []
    head = prefix + tuple(p for p in raw_head.split("::") if p)
    close = body.rfind("}")
    leaves = []
    for part in _split_use(body[brace + 1:close]):
        if part == "self":
            if head:
                leaves.append((head[:-1], head[-1], head[-1], False))
        elif part.startswith("self as ") and head:
            leaves.append((head[:-1], head[-1], part.split(" as ", 1)[1].strip(), False))
        else:
            leaves.extend(_use_leaves(part, head))
    return leaves


class _Crate:
    def __init__(self, name, files):
        self.name = name
        self.ident = name.replace("-", "_")
        self.files = files  # {repo-relative path: source text}
        self.code = {}      # path -> (code, hidden_offsets, cfg_offsets)
        self.modules = {}   # module tuple -> file path
        self.pub_mods = {}  # (module tuple, child name) -> (target module tuple, cfg)
        self.reexports = [] # (module tuple, target module parts, local name, glob, cfg)
        self.items = {}     # (module tuple, name) -> (kind, signature, file, cfg)
        self.bin_names = set()

    def read(self, path):
        if path not in self.code:
            self.code[path] = _lex(self.files[path])
        return self.code[path]

    def parse_file(self, path, module, is_root=False):
        code, hidden, cfgs = self.read(path)
        self.modules.setdefault(module, path)
        base_dir = PurePosixPath(path).parent
        if not is_root and PurePosixPath(path).name not in ("lib.rs", "main.rs", "mod.rs"):
            base_dir = base_dir / PurePosixPath(path).stem
        # Walk module-level declarations only: never descend into fn/struct/impl/trait/macro bodies.
        def walk(text, offset, current, dir_rel):
            pos = 0
            while pos < len(text):
                mod = _MOD_RE.search(text, pos)
                use = _USE_RE.search(text, pos)
                item = _ITEM_RE.search(text, pos)
                other = _OTHER_BLOCK_RE.search(text, pos)
                candidates = [(m.start(), kind, m) for kind, m in
                              (("mod", mod), ("use", use), ("item", item), ("other", other)) if m]
                if not candidates:
                    break
                _, kind, match = min(candidates, key=lambda row: row[0])
                start = offset + match.start()
                before = text[max(0, match.start() - 400):match.start()]
                attr_start = max(before.rfind(";"), before.rfind("}"), before.rfind("{"))
                cfg = next((cond for at, cond in cfgs if at >= offset + attr_start + 1 and at < start), None)
                is_hidden = any(offset + attr_start + 1 <= at < start for at in hidden)
                if kind == "other":
                    brace = text.find("{", match.end())
                    semi = text.find(";", match.end())
                    if semi != -1 and (brace == -1 or semi < brace):
                        pos = semi + 1
                    elif brace != -1:
                        pos = _matching_brace(text, brace) + 1
                    else:
                        break
                    continue
                if kind == "mod":
                    is_pub, name, tail = bool(match.group(1)), match.group(2), match.group(3)
                    path_attr = _PATH_ATTR_RE.search(before[attr_start + 1:])
                    if tail == ";":
                        if not is_hidden:
                            child = (*current, name)
                            if path_attr:
                                found = (dir_rel / path_attr.group(1)).as_posix()
                                if found not in self.files:
                                    found = None
                            else:
                                target = dir_rel / f"{name}.rs"
                                alt = dir_rel / name / "mod.rs"
                                found = target.as_posix() if target.as_posix() in self.files else (
                                    alt.as_posix() if alt.as_posix() in self.files else None)
                            if found is not None:
                                if is_pub:
                                    self.pub_mods[(current, name)] = (child, cfg)
                                if found not in self.modules:
                                    self.parse_file(found, child)
                    else:
                        end = _matching_brace(text, match.end() - 1)
                        if not is_hidden:
                            if is_pub:
                                self.pub_mods[(current, name)] = ((*current, name), cfg)
                            walk(text[match.end():end], offset + match.end(), (*current, name), dir_rel / name)
                        pos = end + 1
                        continue
                    pos = match.end()
                elif kind == "use":
                    if not is_hidden:
                        for target, orig, local, glob in _use_leaves(match.group(1)):
                            self.reexports.append((current, target, orig, local, glob, cfg))
                    pos = match.end()
                else:
                    item_kind, name = match.group(1), match.group(2)
                    stop = match.end()
                    while stop < len(text) and text[stop] not in "{;":
                        stop += 1
                    if not is_hidden:
                        sig = _signature(text, match.end(), stop)
                        label = "function" if item_kind == "fn" else item_kind
                        if item_kind in ("const", "static") and ":" in sig:
                            ty = sig.split(":", 1)[1].split("=", 1)[0].strip()
                            wording = f"Public {label} {{path}}::{name}: {ty}"
                        elif sig:
                            sep = "" if sig.startswith(("<", "(")) else " "
                            wording = f"Public {label} {{path}}::{name}{sep}{sig}"
                        else:
                            wording = f"Public {label} {{path}}::{name}"
                        self.items[(current, name)] = (item_kind, wording, path, cfg)
                    if stop < len(text) and text[stop] == "{":
                        pos = _matching_brace(text, stop) + 1
                    else:
                        pos = stop + 1
        walk(code, 0, module, base_dir)

    def resolve(self, module, name, depth=0):
        """Follow pub use re-exports from ``module`` to (defining module tuple, name, cfg) or None."""
        if depth > _DEPTH:
            return None
        if (module, name) in self.items:
            return module, name, None
        for owner, target, orig, local, glob, use_cfg in self.reexports:
            if owner != module:
                continue
            if local == name:
                base = self._module_of(module, target) or ((*module, *target) if target else module)
                found = self.resolve(base, orig, depth + 1)
                if found is not None:
                    return found[0], found[1], _join_cfg(use_cfg, found[2])
            elif glob and local is None:
                target_mod = self._module_of(module, target)
                if target_mod is not None:
                    found = self.resolve(target_mod, name, depth + 1)
                    if found is not None:
                        return found[0], found[1], _join_cfg(use_cfg, found[2])
        return None

    def _module_of(self, owner, target, seen=frozenset()):
        if not target:
            return owner
        if target[0] not in ("self", "crate", "super"):
            candidate = (*owner, *target)
            if candidate not in self.modules:
                candidate = target
        else:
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
        if candidate in self.modules:
            return candidate
        if candidate in seen:
            return None
        # A path through a named module alias (`pub use a::b as x` then `pub use c::x as y`):
        # follow the alias to the defining module.
        for re_owner, re_target, re_orig, re_local, _g, _c in self.reexports:
            if candidate == (*re_owner, re_local) and re_orig:
                return self._module_of(re_owner, (*re_target, re_orig), seen | {candidate})
        return None

    def public_surface(self):
        """(module, name) pairs exported from the crate root, following pub mods and pub use."""
        seen, surface = set(), {}
        self.reexport_files = {}

        def visit(module, prefix, depth, inherited_cfg=None, via=frozenset()):
            if depth > _DEPTH or (module, prefix) in seen:
                return
            seen.add((module, prefix))
            base_path = self.ident + ("::" + "::".join(prefix) if prefix else "")
            for name in sorted({n for (m, n) in self.items if m == module}):
                _kind, wording, path, cfg = self.items[(module, name)]
                surface[(*prefix, name)] = (wording.format(path=base_path), path, _join_cfg(inherited_cfg, cfg))
            for (owner, child), (_target, mod_cfg) in sorted(self.pub_mods.items()):
                if owner == module:
                    visit((*module, child), (*prefix, child), depth + 1, _join_cfg(inherited_cfg, mod_cfg), via)
            candidates = {local for owner, _t, _o, local, _g, _c in self.reexports
                          if owner == module and local is not None}
            for (m, n) in self.items:
                if any(owner == module and glob
                       and self._module_of(module, target) == m for owner, target, _o, _l, glob, _c in self.reexports):
                    candidates.add(n)
            for name in sorted(candidates):
                resolved = self.resolve(module, name)
                if resolved is None:
                    # Named module re-export (`pub use imp as v1;` / `pub use imp::{self};`):
                    # expose the target module's public items under the alias prefix, stopping
                    # alias cycles (`a` <-> `b`) from expanding the same module twice along one alias chain.
                    for owner, target, orig, local, _glob, use_cfg in self.reexports:
                        if owner == module and local == name:
                            target_mod = self._module_of(module, (*target, orig))
                            if (target_mod is not None and target_mod != module and target_mod not in via
                                    and (target_mod, orig) not in self.items):
                                visit(target_mod, (*prefix, name), depth + 1, _join_cfg(inherited_cfg, use_cfg),
                                      via | {target_mod})
                                break
                    continue
                def_mod, def_name, use_cfg = resolved
                _kind, wording, path, own_cfg = self.items[(def_mod, def_name)]
                head, tail = wording.split("{path}::", 1)
                shown = name if name != def_name else tail
                if name != def_name:
                    shown = name + tail[len(def_name):]
                surface[(*prefix, name)] = (head + base_path + "::" + shown, path,
                                            _join_cfg(inherited_cfg, use_cfg, own_cfg))
                barrel = self.modules.get(module)
                if barrel is not None and barrel != path:
                    self.reexport_files.setdefault((*prefix, name), set()).add(barrel)

        visit((), (), 0)
        return surface


def _read_manifest(root, every):
    manifest_path = Path(root) / "Cargo.toml"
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
    lib = data.get("lib")
    has_lib = isinstance(lib, dict) or (Path(root) / "src" / "lib.rs").is_file()
    lib_path = None
    if isinstance(lib, dict) and isinstance(lib.get("path"), str):
        lib_path = lib["path"]
    elif has_lib:
        lib_path = "src/lib.rs"
    bins, seen_bins = [], set()
    for entry in data.get("bin") or ():
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            bin_name = entry["name"]
            bin_path = entry.get("path") if isinstance(entry.get("path"), str) else None
            if bin_path is None:
                candidates = [f"src/bin/{bin_name}.rs", f"src/bin/{bin_name}/main.rs"]
                if bin_name == name:
                    candidates.append("src/main.rs")
                bin_path = next((c for c in candidates if (Path(root) / c).is_file()), candidates[0])
            bins.append((bin_name, bin_path))
            seen_bins.add(bin_name)
    if not bins and (Path(root) / "src" / "main.rs").is_file():
        bins.append((name, "src/main.rs"))
        seen_bins.add(name)
    for rel in sorted(every):
        matched = _BIN_AUTO_RE.match(rel)
        if matched:
            bin_name = matched.group(1) or matched.group(2)
            if bin_name not in seen_bins:
                bins.append((bin_name, rel))
                seen_bins.add(bin_name)
    return {"name": name, "lib": lib_path, "bins": bins}


def evidence(root, every, inventory, owner):
    """The entries a conversion proposes for a Rust crate: {"entries": {capability: [entries]}, ...}."""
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
    crate = _Crate(manifest["name"], rust_files)
    lib_read = manifest["lib"] is not None and manifest["lib"] in rust_files
    if lib_read:
        crate.parse_file(manifest["lib"], (), is_root=True)
    for bin_name, bin_path in manifest["bins"]:
        if bin_path in rust_files:
            crate.bin_names.add(bin_name)
    surface = crate.public_surface()

    entries, users, unresolved, programs = {}, [], [], []
    for bin_name, bin_path in manifest["bins"]:
        owner_cap = owner.get(bin_path)
        if owner_cap:
            entries.setdefault(owner_cap, []).append(
                f"Public binary {bin_name} (command-line interface: subcommands, options, exit codes and output formats)")
            programs.append(bin_name)

    taken = set()
    for user in sorted(name for name in every if name not in inventory and name.endswith(".rs")):
        try:
            text = (root / user).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            unreadable.append(user)
            continue
        users.append(user)
        for matched in _USE_ANY_RE.finditer(text):
            if matched.group(1) != crate.ident:
                continue
            for target, orig, local, glob in _use_leaves(matched.group(2)):
                if local is not None:
                    taken.add((crate._module_of((), target) or target, orig))
                elif glob:
                    mod = crate._module_of((), target)
                    for path_key in surface:
                        if path_key[:-1] == mod:
                            taken.add((mod, path_key[-1]))
        for bin_name in crate.bin_names:
            if f"CARGO_BIN_EXE_{bin_name}" in text or f'cargo_bin("{bin_name}")' in text:
                cap = owner.get(manifest["lib"]) or next(iter(entries), None)
                if cap and not any(bin_name in e for e in entries.get(cap, [])):
                    entries.setdefault(cap, []).append(
                        f"Public binary {bin_name} (command-line interface: subcommands, options, exit codes and output formats)")

    for _path_key, (wording, path, cfg) in sorted(surface.items()):
        if cfg:
            wording += f" [cfg: {cfg}]"
        targets = {owner.get(path), *(owner.get(f) for f in crate.reexport_files.get(_path_key, ()))}
        for cap in sorted(targets):
            if cap is not None:
                entries.setdefault(cap, []).append(wording)
    mod_aliases = {(owner, local) for owner, target, orig, local, _g, _c in crate.reexports
                   if local and crate._module_of(owner, (*target, orig)) in crate.modules}
    for module, name in sorted(taken):
        if ((*module, name) in surface or (*module, name) in crate.modules
                or (module, name) in mod_aliases or crate.resolve(module, name) is not None):
            continue  # a public module import or an item reached through a module alias (`use crate::v1::f`)
        unresolved.append(f"{crate.ident}::{'::'.join((*module, name))}")

    # Files actually read into the module tree, plus binary targets whose CLI contract was stated.
    covered = sorted(set(crate.modules.values()) | {bp for _bn, bp in manifest["bins"] if bp in rust_files})
    all_unresolved = sorted(set(unresolved))
    return {
        "entries": entries, "user_files": users, "files": len(rust_files), "users": len(users),
        "names": len(surface), "programs": programs, "entry_points": [manifest["lib"]] if lib_read else [],
        "entry_points_not_found": [manifest["lib"]] if manifest["lib"] is not None and not lib_read else [],
        "private_names": [], "unresolved": all_unresolved[:MAX_LISTED],
        "unresolved_more": max(0, len(all_unresolved) - MAX_LISTED),
        "unwritten": [], "unfollowed": [], "unfollowed_capabilities": [], "unreadable": unreadable,
        "covered_files": sorted(covered),
    }
