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
    r"\bpub\s+(?:unsafe\s+|async\s+|const\s+)*(fn|struct|enum|trait|const|static|type)\s+(" + _IDENT + r")")
_USE_ANY_RE = re.compile(r"\buse\s+(" + _IDENT + r")::([^;]+);")


def _blank(match):
    text = match.group(0)
    return "".join("\n" if ch == "\n" else " " for ch in text)


# Comments and literals are blanked before items are read, keeping every byte offset and newline.
_LEX = re.compile(
    r"//[^\n]*"
    r"|/\*.*?\*/"
    r"|(?<![A-Za-z0-9_])br?#*\".*?\"#*"
    r"|(?<![A-Za-z0-9_])b?\"(?:\\.|[^\"\\])*\""
    r"|(?<![A-Za-z0-9_])b?'(?:\\.|[^'\\\n])'",
    re.DOTALL,
)


def _lex(text):
    """(code with comments and literals blanked, doc-hidden and cfg attributes by byte offset)."""
    code = _LEX.sub(_blank, text)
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
            return [(prefix + tuple(segs[:-1]), segs[-1], alias.strip(), False)] if segs else []
        parts = [p for p in body.split("::") if p]
        if not parts:
            return []
        if parts[-1] == "*":
            return [(prefix + tuple(parts[:-1]), None, None, True)]
        return [(prefix + tuple(parts[:-1]), parts[-1], parts[-1], False)]
    raw_head = body[:brace].strip()
    if raw_head.endswith(" as "):
        return []
    head = prefix + tuple(p for p in raw_head.split("::") if p)
    close = body.rfind("}")
    leaves = []
    for part in _split_use(body[brace + 1:close]):
        if part == "self":
            continue  # `use a::{self, B}` binds module `a`, not an item named `self`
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

    def parse_file(self, path, module):
        code, hidden, cfgs = self.read(path)
        self.modules.setdefault(module, path)
        base_dir = PurePosixPath(path).parent
        if PurePosixPath(path).name not in ("lib.rs", "main.rs", "mod.rs"):
            base_dir = base_dir / PurePosixPath(path).stem
        # Walk module-level declarations; inline `mod name { ... }` recurses with its body.
        def walk(text, offset, current):
            pos = 0
            while pos < len(text):
                mod = _MOD_RE.search(text, pos)
                use = _USE_RE.search(text, pos)
                item = _ITEM_RE.search(text, pos)
                candidates = [(m.start(), kind, m) for kind, m in (("mod", mod), ("use", use), ("item", item)) if m]
                if not candidates:
                    break
                _, kind, match = min(candidates, key=lambda row: row[0])
                start = offset + match.start()
                # Attributes immediately preceding the item (within 400 bytes of whitespace/attrs).
                before = text[max(0, match.start() - 400):match.start()]
                attr_start = max(before.rfind(";"), before.rfind("}"), before.rfind("{"))
                cfg = next((cond for at, cond in cfgs if at >= offset + attr_start + 1 and at < start), None)
                is_hidden = any(offset + attr_start + 1 <= at < start for at in hidden)
                if kind == "mod":
                    is_pub, name, tail = bool(match.group(1)), match.group(2), match.group(3)
                    if tail == ";":
                        if not is_hidden:
                            child = (*current, name)
                            target = base_dir / f"{name}.rs"
                            alt = base_dir / name / "mod.rs"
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
                            walk(text[match.end():end], offset + match.end(), (*current, name))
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
                    if not is_hidden:
                        stop = match.end()
                        while stop < len(text) and text[stop] not in "{;":
                            stop += 1
                        sig = _signature(text, match.end(), stop)
                        label = "function" if item_kind == "fn" else item_kind
                        if item_kind in ("const", "static") and ":" in sig:
                            ty = sig.split(":", 1)[1].split("=", 1)[0].strip()
                            wording = f"Public {label} {{path}}::{name}: {ty}"
                        elif sig:
                            wording = f"Public {label} {{path}}::{name} {sig}"
                        else:
                            wording = f"Public {label} {{path}}::{name}"
                        self.items[(current, name)] = (item_kind, wording, path, cfg)
                    pos = match.end()
        walk(code, 0, module)

    def resolve(self, module, name, depth=0):
        """Follow pub use re-exports from ``module`` to (defining module tuple, name) or None."""
        if depth > _DEPTH:
            return None
        if (module, name) in self.items:
            return module, name
        for owner, target, orig, local, glob, _cfg in self.reexports:
            if owner != module:
                continue
            if local == name:
                if not target or target[0] not in ("self", "crate", "super"):
                    base = (*module, *target)
                else:
                    base = list(module)
                    for part in target:
                        if part == "crate":
                            base = []
                        elif part == "self":
                            continue
                        elif part == "super":
                            if base:
                                base.pop()
                        else:
                            base.append(part)
                    base = tuple(base)
                found = self.resolve(base, orig, depth + 1)
                if found is not None:
                    return found
            elif glob and local is None:
                target_mod = self._module_of(module, target)
                if target_mod is not None:
                    found = self.resolve(target_mod, name, depth + 1)
                    if found is not None:
                        return found
        return None

    def _module_of(self, owner, target):
        if not target:
            return owner
        if target[0] not in ("self", "crate", "super"):
            candidate = (*owner, *target)
            if candidate in self.modules:
                return candidate
            candidate = target
            return candidate if candidate in self.modules else None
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
        return tuple(parts)

    def public_surface(self):
        """(module, name) pairs exported from the crate root, following pub mods and pub use."""
        seen, surface = set(), {}
        self.reexport_files = {}

        def visit(module, prefix, depth):
            if depth > _DEPTH or (module, prefix) in seen:
                return
            seen.add((module, prefix))
            base_path = self.ident + ("::" + "::".join(prefix) if prefix else "")
            for name in sorted({n for (m, n) in self.items if m == module}):
                _kind, wording, path, cfg = self.items[(module, name)]
                surface[(module, name)] = (wording.format(path=base_path), path, cfg)
            for (owner, child), (_target, _cfg) in sorted(self.pub_mods.items()):
                if owner == module:
                    visit((*module, child), (*prefix, child), depth + 1)
            # Re-exported names at this module that resolve to an item (including glob re-exports).
            candidates = {local for owner, _t, _o, local, _g, _c in self.reexports
                          if owner == module and local is not None}
            for (m, n) in self.items:
                if any(owner == module and glob
                       and self._module_of(module, target) == m for owner, target, _o, _l, glob, _c in self.reexports):
                    candidates.add(n)
            for name in sorted(candidates):
                resolved = self.resolve(module, name)
                if resolved is None:
                    continue
                _kind, wording, path, cfg = self.items[resolved]
                head, tail = wording.split("{path}::", 1)
                shown = name if name != resolved[1] else tail
                if name != resolved[1]:
                    shown = name + tail[len(resolved[1]):]
                surface[(module, name)] = (head + base_path + "::" + shown, path, cfg)
                barrel = self.modules.get(module)
                if barrel is not None and barrel != path:
                    self.reexport_files.setdefault((module, name), set()).add(barrel)

        visit((), (), 0)
        return surface


def _read_manifest(root):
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
    lib = data.get("lib") or {}
    lib_path = lib.get("path") if isinstance(lib.get("path"), str) else "src/lib.rs"
    bins = []
    for entry in data.get("bin") or ():
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            bins.append((entry["name"], entry.get("path") if isinstance(entry.get("path"), str) else None))
    if not bins and (Path(root) / "src" / "main.rs").is_file():
        bins.append((name, "src/main.rs"))
    return {"name": name, "lib": lib_path, "bins": bins}


def evidence(root, every, inventory, owner):
    """The entries a conversion proposes for a Rust crate: {"entries": {capability: [entries]}, ...}."""
    empty = {"entries": {}, "user_files": [], "files": 0, "users": 0, "names": 0, "programs": [],
             "entry_points": [], "entry_points_not_found": [], "private_names": [], "unresolved": [],
             "unwritten": [], "unfollowed": [], "unfollowed_capabilities": [], "unreadable": [],
             "covered_files": []}
    manifest = _read_manifest(root)
    if manifest is None:
        return {**empty, "unreadable": ["Cargo.toml"]}
    rust_files = {name: (root / name).read_text(encoding="utf-8")
                  for name in sorted(inventory) if name.endswith(".rs")}
    unreadable = []
    for name in list(rust_files):
        try:
            _lex(rust_files[name])
        except (ValueError, RecursionError):
            unreadable.append(name)
            del rust_files[name]
    crate = _Crate(manifest["name"], rust_files)
    lib_read = manifest["lib"] in rust_files
    if lib_read:
        crate.parse_file(manifest["lib"], ())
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

    user_files = sorted(name for name in every
                        if name not in inventory and name.endswith(".rs"))
    taken = set()
    for user in user_files:
        text = (root / user).read_text(encoding="utf-8")
        users.append(user)
        for matched in _USE_ANY_RE.finditer(text):
            if matched.group(1) != crate.ident:
                continue
            for target, orig, local, glob in _use_leaves(matched.group(2)):
                if local is not None:
                    taken.add((crate._module_of((), target) or target, orig))
                elif glob:
                    mod = crate._module_of((), target)
                    for (m, n) in surface:
                        if m == mod:
                            taken.add((m, n))
        for bin_name in crate.bin_names:
            if f"CARGO_BIN_EXE_{bin_name}" in text or f'cargo_bin("{bin_name}")' in text:
                cap = owner.get(manifest["lib"]) or next(iter(entries), None)
                if cap and not any(bin_name in e for e in entries.get(cap, [])):
                    entries.setdefault(cap, []).append(
                        f"Public binary {bin_name} (command-line interface: subcommands, options, exit codes and output formats)")

    for (module, name), (wording, path, cfg) in sorted(surface.items()):
        if cfg:
            wording += f" [cfg: {cfg}]"
        targets = {owner.get(path), *(owner.get(f) for f in crate.reexport_files.get((module, name), ()))}
        for cap in sorted(targets):
            if cap is not None:
                entries.setdefault(cap, []).append(wording)
    for module, name in sorted(taken - set(surface)):
        if (*module, name) in crate.modules:
            continue  # a public module import (`use crate::{api}`); its own items are listed above
        unresolved.append(f"{crate.ident}::{'::'.join((*module, name))}")

    return {
        "entries": entries, "user_files": users, "files": len(rust_files), "users": len(users),
        "names": len(surface), "programs": programs, "entry_points": [manifest["lib"]] if lib_read else [],
        "entry_points_not_found": [] if lib_read else [manifest["lib"]],
        "private_names": [], "unresolved": sorted(set(unresolved))[:MAX_LISTED],
        "unwritten": [], "unfollowed": [], "unfollowed_capabilities": [], "unreadable": unreadable,
        "covered_files": sorted(rust_files),
    }
